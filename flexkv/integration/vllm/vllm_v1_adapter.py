import hashlib
import os
import struct
import threading
import time
from typing import TYPE_CHECKING, Optional, Literal, Iterable, Any, List
from dataclasses import dataclass, field, replace
from abc import ABC, abstractmethod

import numpy as np
import torch

from flexkv.kvmanager import KVManager
from flexkv.server.client import KVTPClient
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, LayerGroupSpec, RankInfo
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.request import KVResponseStatus
from flexkv.common.debug import flexkv_logger
from flexkv.integration.stats import FlexKVStats
from flexkv.integration.config import FlexKVConfig
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.integration.vllm.layerwise_sync import (
    LayerwiseCounterPool,
    LayerwiseLoadMetadata,
    LayerwiseStepCoordinator,
)
from flexkv.transfer_manager import TransferManagerOnRemote
from flexkv.transfer.layerwise import build_layerwise_eventfd_socket_path

# vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.engine import FinishReason

# KVConnectorStats: available since v0.11.0
try:
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats

    class _FlexKVConnectorStats(KVConnectorStats):
        """Serializable vLLM stats snapshot for the FlexKV scheduler side."""

        _RATIO_KEYS = {"get_gpu_match_ratio", "get_flexkv_match_ratio"}

        def reset(self):
            for key in self.data:
                self.data[key] = 0

        def aggregate(self, other: "KVConnectorStats") -> "KVConnectorStats":
            if other.is_empty():
                return self
            for key, value in other.data.items():
                if key not in self._RATIO_KEYS:
                    self.data[key] = self.data.get(key, 0) + value
            query_tokens = self.data.get("num_get_query_tokens", 0)
            self.data["get_gpu_match_ratio"] = (
                self.data.get("num_gpu_matched_tokens", 0) / query_tokens
                if query_tokens else 0.0
            )
            self.data["get_flexkv_match_ratio"] = (
                self.data.get("num_flexkv_matched_tokens", 0) / query_tokens
                if query_tokens else 0.0
            )
            return self

        def reduce(self) -> dict[str, int | float]:
            return dict(self.data)

        def is_empty(self) -> bool:
            return not any(
                value for key, value in self.data.items()
                if key not in self._RATIO_KEYS
            )

    class _FlexKVWorkerSentinelStats(KVConnectorStats):
        """Sentinel stats returned from the worker side so that
        KVConnectorOutput.is_empty() returns False.  The scheduler
        aggregates worker stats with its own; this implementation
        simply forwards to the other side so no real data is lost."""

        def aggregate(self, other: "KVConnectorStats") -> "KVConnectorStats":
            return other

        def reduce(self) -> dict[str, int | float]:
            return {}

        def reset(self):
            pass

        def is_empty(self) -> bool:
            return True

except ImportError:
    KVConnectorStats = None  # type: ignore[misc,assignment]
    _FlexKVConnectorStats = None  # type: ignore[misc,assignment]
    _FlexKVWorkerSentinelStats = None  # type: ignore[misc,assignment]

# KVConnectorOutput: available since v0.10.1
try:
    from vllm.v1.outputs import KVConnectorOutput as _KVConnectorOutput
    _HAS_KV_CONNECTOR_OUTPUT = True
except ImportError:
    _HAS_KV_CONNECTOR_OUTPUT = False

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    try:
        from vllm.v1.attention.backend import AttentionMetadata
    except ImportError:
        # vllm <= 0.13.x used the old path
        from vllm.attention.backends.abstract import AttentionMetadata  # type: ignore[no-redef]
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
    if _HAS_KV_CONNECTOR_OUTPUT:
        from vllm.v1.outputs import KVConnectorOutput


logger = flexkv_logger


def _assert_token_major(kv_cache: torch.Tensor, token_dim: int,
                        head_dim: int) -> None:
    """Reject a KV cache whose heads outrank its tokens in memory.

    A cache has the same logical shape under both of vLLM's cache layouts;
    only the strides differ.  NHD stores it token-major, which is the order
    FlexKV's workers assume, while HND stores it head-major.  Since the
    workers derive addresses from KVCacheLayout's shape-implied strides and
    never read ``tensor.stride()``, an HND cache would be read at the wrong
    offsets and silently corrupt KV, so refuse it here.

    Either extent being 1 makes the two layouts byte-identical, so those are
    accepted -- a rank of a GQA model with one KV head is the common case.

    Args:
        kv_cache (torch.Tensor): one layer's KV cache.
        token_dim (int): index of the tokens-per-block dimension.
        head_dim (int): index of the KV-heads dimension.

    Raises:
        ValueError: if the cache is head-major (HND) rather than token-major.
    """
    if kv_cache.shape[head_dim] == 1 or kv_cache.shape[token_dim] == 1:
        return
    strides = kv_cache.stride()
    if strides[head_dim] > strides[token_dim]:
        raise ValueError(
            "KV cache is head-major (HND); FlexKV addresses KV token-major. "
            "Leave VLLM_KV_CACHE_LAYOUT unset to get the NHD default. "
            f"shape={tuple(kv_cache.shape)} stride={strides}"
        )


@dataclass
class FlexKVResponse:
    task_id: int
    task_type: Literal["get", "put"]
    request: "Request"
    success: bool


@dataclass
class FlexKVConnectorMetadata(KVConnectorMetadata):
    """Scheduler-to-worker state for one vLLM model step."""

    layerwise: LayerwiseLoadMetadata = field(
        default_factory=LayerwiseLoadMetadata)


@dataclass(slots=True)
class FlexKVTask(ABC):
    task_id: int = 0
    request: "Request" = 0

    # slot mapping
    slot_mapping: Optional[np.ndarray] = None
    # block ids for tracking errors
    block_ids: list[int] = field(default_factory=list)
    # Extra FlexKV tasks attached to this vLLM request (e.g. HMA SWA/compressor tail window)
    extra_task_ids: list[int] = field(default_factory=list)
    extra_slot_mappings: list[np.ndarray] = field(default_factory=list)
    extra_block_ids: list[int] = field(default_factory=list)
    pinned_gpu_blocks: list[Any] = field(default_factory=list)
    tail_boundary_tokens: int = 0

    # timer
    match_start_time: float = 0
    match_end_time: float = 0
    task_launch_time: float = 0
    task_finished_time: float = 0

    @property
    def match_cost(self) -> float:
        return (self.match_end_time - self.match_start_time)

    @property
    def task_execute_cost(self) -> float:
        return (self.task_finished_time - self.task_launch_time)

    @property
    @abstractmethod
    def task_type(self) -> str:
        ...

    def __str__(self):
        return (f"FlexKVTask(task_id={self.task_id}, "
                f"request={self.request.request_id}, "
                f"match_cost {self.match_cost*1000:.2f} ms, "
                f"task execute cost {self.task_execute_cost*1000:.2f} ms)")


@dataclass(kw_only=True, slots=True)
class FlexKVGetTask(FlexKVTask):
    num_computed_tokens: int
    num_new_matched_tokens: int

    @property
    def task_type(self) -> str:
        return "get"

    def __str__(self):
        return (f"FlexKVGetTask(task_id={self.task_id}, "
                f"request={self.request.request_id}, "
                f"num_computed_tokens={self.num_computed_tokens}, "
                f"num_new_matched_tokens={self.num_new_matched_tokens}, "
                f"match_cost {self.match_cost*1000:.2f} ms, "
                f"task execute cost {self.task_execute_cost*1000:.2f} ms)")


@dataclass(kw_only=True, slots=True)
class FlexKVPutTask(FlexKVTask):
    num_matched_tokens: int
    num_unmatched_tokens: int

    @property
    def task_type(self) -> str:
        return "put"

    def __str__(self):
        return (f"FlexKVPutTask(task_id={self.task_id}, "
                f"request={self.request.request_id}, "
                f"num_matched_tokens={self.num_matched_tokens}, "
                f"num_unmatched_tokens={self.num_unmatched_tokens}, "
                f"match_cost {self.match_cost*1000:.2f} ms, "
                f"task execute cost {self.task_execute_cost*1000:.2f} ms)")


class FlexKVSchedulerConnector:
    def __init__(
        self,
        flexkv_config: FlexKVConfig,
        rank_info: "RankInfo",
        enable_layerwise_transfer: Optional[bool] = None,
    ):
        logger.info(f"Start init FlexKVSchedulerConnector with {flexkv_config}, {rank_info}")
        self.server_recv_port = flexkv_config.server_recv_port
        self.block_size = flexkv_config.cache_config.tokens_per_block
        self.cache_config = flexkv_config.cache_config
        self.rank_info = rank_info
        self.full_attn_group_idx = getattr(flexkv_config, "hma_full_attn_group_idx", 0)
        self.hma_swa_groups: list[tuple[int, int, int]] = list(
            getattr(flexkv_config, "hma_swa_groups", []) or []
        )
        self._gpu_block_pool: Any = None

        if os.getenv('DYNAMO_USE_FLEXKV', '0') == '1':
            self.collector = KVEventCollector()
        else:
            self.collector = None
        self.flexkv_manager = KVManager(model_config=self.rank_info.model_config,
                                        cache_config=flexkv_config.cache_config,
                                        dp_client_id=self.rank_info.dp_client_id,
                                        server_recv_port=flexkv_config.server_recv_port,
                                        event_collector=self.collector)
        self.flexkv_manager.start()
        # self.dp_client = KVDPClient(self.server_recv_port, self.model_config)

        # request_id -> task_id
        self.req_id_to_task_dict: dict[str, int] = {}
        # request_id -> set of launched FlexKV task ids still in flight
        self.req_pending_launched_ids: dict[str, set[int]] = {}
        self.req_failed_flags: dict[str, bool] = {}
        # launched but unfinished tasks
        self.get_tasks: dict[int, list[FlexKVGetTask]] = {}
        self.put_tasks: dict[int, list[FlexKVPutTask]] = {}
        # unlaunched tasks
        self.tasks_to_launch: dict[int, FlexKVTask] = {}
        self.tasks_to_cancel: dict[int, FlexKVTask] = {}
        # A very short request may finish after its final layer eventfd but
        # before the GET graph's completion callback is observed. vLLM calls
        # request_finished only once, so retain enough state to create the PUT
        # after the GET tail completes instead of losing the generated suffix.
        self.deferred_layerwise_puts: dict[
            str, tuple[Any, list[int]]
        ] = {}

        self.flexkv_stats = FlexKVStats(int(os.getenv('FLEXKV_NUM_LOG_INTERVAL_REQUESTS', '200')))
        self.failed_block_ids: set[int] = set()

        self.maybe_skip_put = os.getenv('FLEXKV_MAYBE_SKIP_PUT', '0') == '1'
        self.enable_layerwise_transfer = (
            bool(int(os.getenv('FLEXKV_ENABLE_LAYERWISE_TRANSFER', '0')))
            if enable_layerwise_transfer is None
            else enable_layerwise_transfer
        )
        self.layerwise_steps = LayerwiseStepCoordinator(
            self.enable_layerwise_transfer)

        # only support local batching for now
        self.enable_batch = (not self.cache_config.enable_kv_sharing
                             and not self.cache_config.enable_remote
                             and not self.cache_config.enable_gds)

        while not self.is_ready():
            logger.info("Waiting for flexkv init...")
            time.sleep(5)

        logger.info("Finish init FlexKVSchedulerConnector")

    def is_ready(
        self,
    ) -> bool:
        " Ask flexkv is ready "
        return self.flexkv_manager.is_ready()

    def shutdown(self) -> None:
        self.flexkv_manager.shutdown()
        if self.collector is not None:
            self.collector.close()

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_block_pool = gpu_block_pool

    def _release_pinned_gpu_blocks(self, task: FlexKVTask) -> None:
        if task.pinned_gpu_blocks and self._gpu_block_pool is not None:
            self._gpu_block_pool.free_blocks(task.pinned_gpu_blocks)
        task.pinned_gpu_blocks.clear()

    def _hma_tail_group_ranges(self, boundary_tokens: int) -> list[tuple[int, int, int]]:
        """Return (group_idx, start_block_idx, end_block_idx) for every HMA SWA/compressor group
        covering the active sliding window ending at `boundary_tokens`."""
        ranges: list[tuple[int, int, int]] = []
        for group_idx, bs_g, sw_g in self.hma_swa_groups:
            skipped_blocks = max(0, boundary_tokens - sw_g + 1) // bs_g
            end_blocks = boundary_tokens // bs_g
            if end_blocks > skipped_blocks:
                ranges.append((group_idx, skipped_blocks, end_blocks))
        return ranges

    def _build_hma_tail_key(
        self,
        token_ids: Any,
        boundary_tokens: int,
        num_tail_blocks: int,
        namespace: Optional[List[str]],
    ) -> tuple[np.ndarray, List[str]]:
        arr = np.asarray(token_ids[:boundary_tokens], dtype=np.int64)
        digest = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
        u0, u1 = struct.unpack("<QQ", digest)
        h0 = int(u0 & 0x7FFFFFFFFFFFFFFF)
        h1 = int(u1 & 0x7FFFFFFFFFFFFFFF)
        key = np.zeros((num_tail_blocks, self.block_size), dtype=np.int64)
        key[:, 0] = h0
        key[:, 1] = h1
        key[:, 2] = boundary_tokens
        key[:, 3] = np.arange(num_tail_blocks, dtype=np.int64)
        tail_ns = list(namespace) if namespace else []
        tail_ns.append("__hma_swa_tail__")
        return key.reshape(-1), tail_ns

    def _collect_hma_tail_put_blocks(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        boundary_tokens: int,
    ) -> tuple[Optional[list[int]], list[Any]]:
        ranges = self._hma_tail_group_ranges(boundary_tokens)
        if not ranges:
            return None, []
        bs_by_group = {g: bs_g for g, bs_g, _ in self.hma_swa_groups}
        tail_block_ids: list[int] = []
        pinned_blocks: list[Any] = []
        resolve_fn = None
        hash_block_size = 0
        if self._gpu_block_pool is not None:
            from vllm.v1.core.kv_cache_utils import resolve_block_hashes
            resolve_fn = resolve_block_hashes
            hash_block_size = getattr(self._gpu_block_pool, "hash_block_size", 0)

        for group_idx, start_idx, end_idx in ranges:
            g_ids = block_ids[group_idx] if group_idx < len(block_ids) else []
            resolved_hashes = None
            for idx in range(start_idx, end_idx):
                bid = g_ids[idx] if idx < len(g_ids) else 0
                if bid != 0:
                    tail_block_ids.append(bid)
                    continue
                if resolve_fn is None or hash_block_size <= 0:
                    if pinned_blocks and self._gpu_block_pool is not None:
                        self._gpu_block_pool.free_blocks(pinned_blocks)
                    return None, []
                if resolved_hashes is None:
                    resolved_hashes = resolve_fn(
                        request.block_hashes, hash_block_size, bs_by_group[group_idx]
                    )
                if idx >= len(resolved_hashes):
                    if pinned_blocks and self._gpu_block_pool is not None:
                        self._gpu_block_pool.free_blocks(pinned_blocks)
                    return None, []
                cached = self._gpu_block_pool.get_cached_block(
                    resolved_hashes[idx], [group_idx]
                )
                if not cached:
                    if pinned_blocks and self._gpu_block_pool is not None:
                        self._gpu_block_pool.free_blocks(pinned_blocks)
                    return None, []
                blk = cached[0]
                self._gpu_block_pool.touch([blk])
                pinned_blocks.append(blk)
                tail_block_ids.append(blk.block_id)
        return tail_block_ids, pinned_blocks

    def reset_cache(self) -> bool:
        """Invalidate the FlexKV cache: drop the radix tree + mempool on every
        tier, so KV computed against stale weights can no longer be matched.

        Invoked from vLLM's scheduler via reset_prefix_cache(reset_connector=True)
        after a weight update. Safety relies only on the radix tree being
        cleared (get_match can no longer hit stale KV); in-flight transfers need
        not be drained.

        We also clear this connector's own per-request bookkeeping. These dicts
        map vLLM request_id -> flexkv task_id for requests currently in flight;
        after a reset those task_ids reference dropped cache, so we clear them to
        avoid dangling references (they are normally empty at a reset boundary).
        """
        for task in list(self.tasks_to_launch.values()) + list(self.tasks_to_cancel.values()):
            self._release_pinned_gpu_blocks(task)
        for tasks in list(self.put_tasks.values()) + list(self.get_tasks.values()):
            for task in tasks:
                self._release_pinned_gpu_blocks(task)
        self.flexkv_manager.reset()
        self.req_id_to_task_dict.clear()
        self.req_pending_launched_ids.clear()
        self.req_failed_flags.clear()
        self.get_tasks.clear()
        self.put_tasks.clear()
        self.tasks_to_launch.clear()
        self.tasks_to_cancel.clear()
        self.failed_block_ids.clear()
        return True

    ####################
    #### Get Method ####
    ####################

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Args:
            request: Request to get.
            num_computed_tokens: Number of prefix tokens have already been computed,
                                which means not need to transfer from flexkv.

        Returns:
            tuple[int, bool]: A tuple containing an integer and a bool representing the
                            number of new matched tokens and whether it is necessary
                            to get the new matched blocks from flexkv, respectively.
        """
        task_id, num_new_matched_tokens = self._get_match(request=request,
                                                          num_computed_tokens=num_computed_tokens)
        self.flexkv_stats.record_get(num_prompt_tokens=request.num_tokens,
                                     num_gpu_matched_tokens=num_computed_tokens,
                                     num_flexkv_matched_tokens=num_new_matched_tokens)

        if not self._need_to_get(num_prompt_tokens=request.num_tokens,
                                   num_computed_tokens=num_computed_tokens,
                                   num_new_matched_tokens=num_new_matched_tokens):
            return 0, False

        return num_new_matched_tokens, True

    def _extract_namespace(self, request: "Request") -> Optional[List[str]]:
        """
        Extract namespace information from vLLM Request for cache isolation.

        Order: lora_request.lora_name → cache_salt → namespace_info (list or single).
        Returns None if no namespace information is available.

        Hot path: most workloads have none of the three fields set on the
        request, so we read all three with `getattr` (avoids `hasattr` + attribute
        lookup) and bail out immediately on the common case.
        """
        lora_req = getattr(request, 'lora_request', None)
        cache_salt = getattr(request, 'cache_salt', None)
        user_namespace = getattr(request, 'namespace_info', None)
        if lora_req is None and cache_salt is None and user_namespace is None:
            return None

        namespace_info: List[str] = []
        if lora_req is not None:
            lora_id = lora_req.lora_name
            if lora_id is not None:
                namespace_info.append(str(lora_id))
        if cache_salt is not None:
            namespace_info.append(str(cache_salt))
        if user_namespace is not None:
            if isinstance(user_namespace, list):
                namespace_info.extend(str(item) for item in user_namespace)
            else:
                namespace_info.append(str(user_namespace))

        return namespace_info if namespace_info else None

    def _get_match(
        self,
        request: "Request",
        num_computed_tokens: int = 0,
    ) -> tuple[int, int]:
        """
        Args:
            request: Request to get.
            num_computed_tokens: Number of prefix tokens have already been computed,
                                which means not need to transfer from flexkv.

        Returns:
            tuple[int, int]:  A tuple containing two integer values representing
                            the task_id and number of new matched tokens.
        """
        match_start_time = time.perf_counter()
        num_tokens_to_get = (request.num_tokens//self.block_size)*self.block_size
        token_ids = request.all_token_ids[:num_tokens_to_get]

        assert num_computed_tokens <= num_tokens_to_get, (
            f"{num_computed_tokens=} must less equal to {num_tokens_to_get=}")
        assert num_computed_tokens % self.block_size == 0

        if num_tokens_to_get == num_computed_tokens:
            return -1, 0

        np_token_ids = np.asarray(token_ids, dtype=np.int64)
        np_token_mask = np.empty(num_tokens_to_get, dtype=bool)
        np_token_mask[:num_computed_tokens] = False
        np_token_mask[num_computed_tokens:] = True
        namespace = self._extract_namespace(request)
        task_id, matched_mask = self.flexkv_manager.get_match(
            token_ids=np_token_ids,
            token_mask=np_token_mask,
            namespace=namespace,
        )
        num_new_matched_tokens = int(np.count_nonzero(matched_mask))

        # Auto cancel if not call update_state_after_alloc()
        match_end_time = time.perf_counter()
        # logger.debug(f"Get match cost {(match_end_time-match_start_time)*1000:.2f} ms.")
        if num_new_matched_tokens > 0:
            extra_task_ids: list[int] = []
            tail_boundary = num_computed_tokens + num_new_matched_tokens
            if self.hma_swa_groups:
                ranges = self._hma_tail_group_ranges(tail_boundary)
                num_tail_blocks = sum(e - s for _, s, e in ranges)
                if num_tail_blocks > 0:
                    tail_tokens, tail_ns = self._build_hma_tail_key(
                        np_token_ids, tail_boundary, num_tail_blocks, namespace
                    )
                    tail_mask_in = np.ones(num_tail_blocks * self.block_size, dtype=bool)
                    tail_task_id, tail_matched_mask = self.flexkv_manager.get_match(
                        token_ids=tail_tokens,
                        token_mask=tail_mask_in,
                        namespace=tail_ns,
                    )
                    if int(np.count_nonzero(tail_matched_mask)) != num_tail_blocks * self.block_size:
                        logger.warning(
                            "FlexKV HMA SWA tail miss at boundary=%d (matched %d/%d blocks) "
                            "for req %s; cancelling main GET to prevent stale SWA blocks.",
                            tail_boundary,
                            int(np.count_nonzero(tail_matched_mask)) // self.block_size,
                            num_tail_blocks,
                            request.request_id,
                        )
                        self.flexkv_manager.cancel(task_ids=[task_id, tail_task_id])
                        return -1, 0
                    extra_task_ids.append(tail_task_id)
            match_end_time = time.perf_counter()
            self.req_id_to_task_dict[request.request_id] = task_id
            self.tasks_to_cancel[task_id] = FlexKVGetTask(task_id=task_id,
                                                        request=request,
                                                        num_computed_tokens=num_computed_tokens,
                                                        num_new_matched_tokens=num_new_matched_tokens,
                                                        match_start_time=match_start_time,
                                                        match_end_time=match_end_time,
                                                        extra_task_ids=extra_task_ids,
                                                        tail_boundary_tokens=tail_boundary)

            # logger.debug(f"FlexKV create get task: {self.tasks_to_cancel[task_id]}")
        else:
            self.flexkv_manager.cancel(task_ids=[task_id])

        return task_id, num_new_matched_tokens

    def _need_to_get(
        self,
        num_prompt_tokens: int,
        num_computed_tokens: int,
        num_new_matched_tokens: int,
    ) -> bool:
        """
        Determine whether it is necessary to get the new matched blocks from flexkv.
        """
        return num_new_matched_tokens > 0

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_new_matched_tokens: int,
    ) -> None:
        """
        Compute slot mapping and prepare to launch task.
        Only call after get_num_new_matched_tokens().

        Args:
            request: Request to get.
            blocks: All blocks of the request.
            num_new_matched_tokens: Number of new matched tokens returned by
            get_num_new_matched_tokens().

        Returns:
            None.
        """
        if num_new_matched_tokens == 0:
            return
        # prepare to launch task
        task_id = self.req_id_to_task_dict[request.request_id]
        task: FlexKVGetTask = self.tasks_to_cancel.pop(task_id)
        self.tasks_to_launch[task_id] = task

        # compute slot_mapping
        num_computed_blocks = task.num_computed_tokens // self.block_size
        num_blocks_to_get = num_new_matched_tokens // self.block_size
        all_block_ids_by_group = blocks.get_block_ids()
        all_block_ids = all_block_ids_by_group[self.full_attn_group_idx]
        block_ids_to_get = all_block_ids[num_computed_blocks:num_computed_blocks+num_blocks_to_get]
        task.block_ids = block_ids_to_get
        task.slot_mapping = np.array(block_ids_to_get, dtype=np.int64).repeat(self.block_size)*self.block_size

        if task.extra_task_ids and self.hma_swa_groups:
            ranges = self._hma_tail_group_ranges(task.tail_boundary_tokens)
            tail_block_ids: list[int] = []
            for group_idx, start_idx, end_idx in ranges:
                g_ids = all_block_ids_by_group[group_idx][start_idx:end_idx]
                if len(g_ids) != (end_idx - start_idx) or any(bid == 0 for bid in g_ids):
                    raise RuntimeError(
                        f"FlexKV HMA GET tail blocks invalid for req {request.request_id} "
                        f"group={group_idx} range=[{start_idx},{end_idx}) got={g_ids}"
                    )
                tail_block_ids.extend(g_ids)
            task.extra_block_ids = tail_block_ids
            task.extra_slot_mappings = [
                np.array(tail_block_ids, dtype=np.int64).repeat(self.block_size) * self.block_size
            ]

    def wait_for_all_get_tasks(self) -> list[FlexKVResponse]:
        """
        Blocking wait for all get tasks.

        Returns:
            list[FlexKVResponse]: Responses of all get tasks.
        """
        return self._blocking_waiting_for_tasks(self.get_tasks)

    ####################
    #### Put Method ####
    ####################

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> bool:
        if not self.hma_swa_groups:
            return self.request_finished(request, block_ids[self.full_attn_group_idx])

        fa_block_ids = block_ids[self.full_attn_group_idx]
        if request.request_id in self.req_id_to_task_dict:
            if self.enable_layerwise_transfer:
                self.deferred_layerwise_puts[request.request_id] = (
                    request, list(fa_block_ids))
            return True

        finish_reason = request.get_finished_reason()
        normal_finish = finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
        requested_abort_offload = (
            finish_reason == FinishReason.ABORT
            and bool(getattr(request, "offload_kv_on_finish", False))
        )
        should_put = request.is_finished() and (normal_finish or requested_abort_offload)
        if not should_put:
            return False

        if self.maybe_skip_put and os.path.exists('/tmp/flexkv_skip_put'):
            return False

        max_backed_tokens = len(fa_block_ids) * self.block_size
        num_tokens_to_put = min(
            ((request.num_tokens - 1) // self.block_size) * self.block_size,
            max_backed_tokens,
        )
        if num_tokens_to_put == 0:
            return False

        # 1) Full-attention group (G2) put_match
        main_task_id, num_matched_tokens, num_unmatched_tokens = self._put_match(
            request=request,
            num_tokens_to_put=num_tokens_to_put,
        )
        self.flexkv_stats.record_put(
            num_all_tokens=num_tokens_to_put,
            num_unmatched_tokens=num_unmatched_tokens,
        )
        main_task: Optional[FlexKVPutTask] = None
        if self._need_to_put(
            num_all_tokens=num_tokens_to_put,
            num_matched_tokens=num_matched_tokens,
            num_unmatched_tokens=num_unmatched_tokens,
        ):
            num_matched_blocks = num_matched_tokens // self.block_size
            num_unmatched_blocks = num_unmatched_tokens // self.block_size
            block_ids_to_put = fa_block_ids[
                num_matched_blocks : num_matched_blocks + num_unmatched_blocks
            ]
            if len(block_ids_to_put) != num_unmatched_blocks:
                logger.warning(
                    "FlexKV put for req %s expects %d blocks but vLLM provided %d "
                    "(total %d); cancelling put.",
                    request.request_id, num_unmatched_blocks,
                    len(block_ids_to_put), len(fa_block_ids))
                return False
            main_task = self.tasks_to_cancel.pop(main_task_id)
            main_task.slot_mapping = (
                np.array(block_ids_to_put, dtype=np.int64).repeat(self.block_size)
                * self.block_size
            )

        # 2) SWA/Compressor tail-window blocks (G0/G1/G3/G4) at prompt_boundary (and end boundary if different)
        prompt_boundary = min(
            ((request.num_prompt_tokens - 1) // self.block_size) * self.block_size,
            max_backed_tokens,
        )
        boundaries = [b for b in dict.fromkeys([prompt_boundary, num_tokens_to_put]) if b > 0]
        namespace = self._extract_namespace(request)
        tail_entries: list[tuple[int, np.ndarray, list[Any]]] = []
        for boundary in boundaries:
            tail_block_ids, pinned_blocks = self._collect_hma_tail_put_blocks(
                request, block_ids, boundary
            )
            if not tail_block_ids:
                logger.warning(
                    "FlexKV HMA could not collect SWA tail blocks at boundary=%d for req %s; skipping tail put.",
                    boundary, request.request_id,
                )
                continue
            num_tail_blocks = len(tail_block_ids)
            tail_tokens, tail_ns = self._build_hma_tail_key(
                request.all_token_ids, boundary, num_tail_blocks, namespace
            )
            tail_task_id, tail_unmatched_mask = self.flexkv_manager.put_match(
                token_ids=tail_tokens,
                namespace=tail_ns,
            )
            tail_unmatched_tokens = int(np.count_nonzero(tail_unmatched_mask))
            if tail_unmatched_tokens == 0:
                self.flexkv_manager.cancel(task_ids=[tail_task_id])
                if pinned_blocks and self._gpu_block_pool is not None:
                    self._gpu_block_pool.free_blocks(pinned_blocks)
                continue
            tail_matched_blocks = (num_tail_blocks * self.block_size - tail_unmatched_tokens) // self.block_size
            tail_unmatched_blocks = tail_unmatched_tokens // self.block_size
            selected_tail_ids = tail_block_ids[
                tail_matched_blocks : tail_matched_blocks + tail_unmatched_blocks
            ]
            tail_slot_mapping = (
                np.array(selected_tail_ids, dtype=np.int64).repeat(self.block_size)
                * self.block_size
            )
            tail_entries.append((tail_task_id, tail_slot_mapping, pinned_blocks))

        if main_task is not None:
            for tid, sm, pinned in tail_entries:
                main_task.extra_task_ids.append(tid)
                main_task.extra_slot_mappings.append(sm)
                main_task.pinned_gpu_blocks.extend(pinned)
            self.tasks_to_launch[main_task.task_id] = main_task
            return True

        if tail_entries:
            first_tid, first_sm, first_pinned = tail_entries[0]
            now = time.perf_counter()
            tail_only_task = FlexKVPutTask(
                task_id=first_tid,
                request=request,
                slot_mapping=first_sm,
                num_matched_tokens=num_matched_tokens,
                num_unmatched_tokens=0,
                match_start_time=now,
                match_end_time=now,
                pinned_gpu_blocks=list(first_pinned),
            )
            for tid, sm, pinned in tail_entries[1:]:
                tail_only_task.extra_task_ids.append(tid)
                tail_only_task.extra_slot_mappings.append(sm)
                tail_only_task.pinned_gpu_blocks.extend(pinned)
            self.req_id_to_task_dict[request.request_id] = first_tid
            self.tasks_to_launch[first_tid] = tail_only_task
            return True

        return False

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> bool:
        """Handle a vLLM request before its KV cache blocks are freed.

        Args:
            request: The vLLM scheduler request being finalized.
            block_ids: IDs of all GPU KV cache blocks owned by the request.

        Returns:
            True if a FlexKV transfer still needs the request's blocks and
            vLLM must defer freeing them; False if the blocks can be freed.
        """
        # A GET task still owns the blocks until its graph completion callback
        # runs. In layer-wise mode this is normally only a short tail after the
        # final eventfd; query_finished_task() will return this finished request
        # id so vLLM can release the deferred blocks.
        if request.request_id in self.req_id_to_task_dict:
            if self.enable_layerwise_transfer:
                self.deferred_layerwise_puts[request.request_id] = (
                    request, list(block_ids))
            return True

        finish_reason = request.get_finished_reason()
        normal_finish = finish_reason in (FinishReason.STOP, FinishReason.LENGTH)
        requested_abort_offload = (
            finish_reason == FinishReason.ABORT
            and bool(getattr(request, "offload_kv_on_finish", False))
        )
        should_put = request.is_finished() and (normal_finish or requested_abort_offload)
        if not should_put:
            return False

        if self.maybe_skip_put and os.path.exists('/tmp/flexkv_skip_put'):
            return False

        # vLLM passes only blocks backed by completed model execution. During
        # abort, request.num_tokens can also include tokens still in flight or
        # waiting on a remote-KV load, so it is not a valid upper bound for a
        # GPU-to-host transfer.
        max_backed_tokens = len(block_ids) * self.block_size
        num_tokens_to_put = min(
            ((request.num_tokens - 1) // self.block_size) * self.block_size,
            max_backed_tokens,
        )
        if num_tokens_to_put == 0:
            return False

        task_id, num_matched_tokens, num_unmatched_tokens = self._put_match(
            request=request,
            num_tokens_to_put=num_tokens_to_put,
        )

        self.flexkv_stats.record_put(num_all_tokens=num_tokens_to_put,
                                     num_unmatched_tokens=num_unmatched_tokens)

        if not self._need_to_put(num_all_tokens=num_tokens_to_put,
                                num_matched_tokens=num_matched_tokens,
                                num_unmatched_tokens=num_unmatched_tokens):
            return False

        # compute slot mapping
        num_matched_blocks = num_matched_tokens // self.block_size
        num_unmatched_blocks = num_unmatched_tokens // self.block_size
        block_ids_to_put = block_ids[
            num_matched_blocks : num_matched_blocks + num_unmatched_blocks
        ]

        # vLLM >= 0.25 returns only the blocks covering num_computed_tokens,
        # after pruning out-of-window prefix blocks -- see
        # Scheduler._connector_finished(). On abort / preemption / lookahead
        # over-allocation this is shorter than the put plan (possibly empty).
        # Slicing truncates silently and blows the src/dst size assert in
        # TransferOpGraph.set_gpu_blocks(), so bail out instead.
        if len(block_ids_to_put) != num_unmatched_blocks:
            logger.warning(
                "FlexKV put for req %s expects %d blocks but vLLM provided %d "
                "(total %d); cancelling put.",
                request.request_id, num_unmatched_blocks,
                len(block_ids_to_put), len(block_ids))
            return False

        # prepare to launch task
        task: FlexKVPutTask = self.tasks_to_cancel.pop(task_id)
        self.tasks_to_launch[task_id] = task
        task.slot_mapping = (
            np.array(block_ids_to_put, dtype=np.int64).repeat(self.block_size)
            * self.block_size
        )

        return True

    def _put_match(
        self,
        request: "Request",
        num_tokens_to_put: int,
    ) -> tuple[int, int, int]:
        """
        Args:
            request: Request to put.

        Returns:
            tuple[int, int, int]:  A tuple containing three integer values representing
                            the task_id, number of matched tokens and number of unmatched tokens.
        """
        match_start_time = time.perf_counter()
        token_ids = request.all_token_ids[:num_tokens_to_put]

        if num_tokens_to_put == 0:
            return -1, 0, 0

        np_token_ids = np.asarray(token_ids, dtype=np.int64)
        namespace = self._extract_namespace(request)
        task_id, unmatched_mask = self.flexkv_manager.put_match(
            token_ids=np_token_ids,
            namespace=namespace,
        )

        num_unmatched_tokens = int(np.count_nonzero(unmatched_mask))
        num_matched_tokens = num_tokens_to_put - num_unmatched_tokens

        # Auto cancel if not need to put.
        match_end_time = time.perf_counter()
        # logger.debug(f"Put match cost {(match_end_time-match_start_time)*1000:.2f} ms.")

        if num_unmatched_tokens > 0:
            self.req_id_to_task_dict[request.request_id] = task_id
            self.tasks_to_cancel[task_id] = FlexKVPutTask(task_id=task_id,
                                                        request=request,
                                                        num_matched_tokens=num_matched_tokens,
                                                        num_unmatched_tokens=num_unmatched_tokens,
                                                        match_start_time=match_start_time,
                                                        match_end_time=match_end_time)
            # logger.debug(f"FlexKV create put task: {self.tasks_to_cancel[task_id]}")
        else:
            self.flexkv_manager.cancel(task_ids=[task_id])
        return task_id, num_matched_tokens, num_unmatched_tokens

    def _need_to_put(
        self,
        num_all_tokens: int,
        num_matched_tokens: int,
        num_unmatched_tokens: int,
    ) -> bool:
        """
        Determine whether it is necessary to put the unmatched blocks from flexkv.
        """
        return num_unmatched_tokens > 0

    def wait_for_all_put_tasks(self) -> list[FlexKVResponse]:
        """
        Blocking wait for all put tasks.

        Returns:
            list[FlexKVResponse]: Responses of all put tasks.
        """
        return self._blocking_waiting_for_tasks(self.put_tasks)

    #######################
    #### Common Method ####
    #######################

    def cancel_tasks(self) -> None:
        """
        Cancel tasks in self.cancel_tasks.
        Call before launch_tasks() to delete req_id in self.req_id_to_task_dict
        """
        # TODO: check if this method is inproc.
        if len(self.tasks_to_cancel) == 0:
            return
        ids_to_cancel: list[int] = []
        for task in self.tasks_to_cancel.values():
            self.req_id_to_task_dict.pop(task.request.request_id, None)
            self._release_pinned_gpu_blocks(task)
            ids_to_cancel.append(task.task_id)
            ids_to_cancel.extend(task.extra_task_ids)
            logger.info(f"FlexKV Cancel task: {task}")
        self.flexkv_manager.cancel(task_ids=ids_to_cancel)
        self.tasks_to_cancel.clear()

    def launch_tasks(self) -> LayerwiseLoadMetadata:
        """
        Launch tasks in self.tasks_to_launch
        """
        if len(self.tasks_to_launch) == 0:
            return LayerwiseLoadMetadata(
                enabled=self.enable_layerwise_transfer)
        task_launch_time = time.perf_counter()
        get_task_ids: list[int] = []
        get_slot_mappings: list[np.ndarray] = []
        get_tasks_expanded: list[FlexKVGetTask] = []
        get_tasks_unique: list[FlexKVGetTask] = []
        put_task_ids: list[int] = []
        put_slot_mappings: list[np.ndarray] = []
        put_tasks_expanded: list[FlexKVPutTask] = []
        put_tasks_unique: list[FlexKVPutTask] = []

        for task_id, task in self.tasks_to_launch.items():
            task.task_launch_time = task_launch_time
            if isinstance(task, FlexKVGetTask):
                get_tasks_unique.append(task)
                get_task_ids.append(task_id)
                get_slot_mappings.append(task.slot_mapping)
                get_tasks_expanded.append(task)
                for extra_tid, extra_sm in zip(task.extra_task_ids, task.extra_slot_mappings, strict=True):
                    get_task_ids.append(extra_tid)
                    get_slot_mappings.append(extra_sm)
                    get_tasks_expanded.append(task)
            else:
                put_tasks_unique.append(task)
                put_task_ids.append(task_id)
                put_slot_mappings.append(task.slot_mapping)
                put_tasks_expanded.append(task)
                for extra_tid, extra_sm in zip(task.extra_task_ids, task.extra_slot_mappings, strict=True):
                    put_task_ids.append(extra_tid)
                    put_slot_mappings.append(extra_sm)
                    put_tasks_expanded.append(task)
        if get_task_ids:
            layerwise_metadata = self.layerwise_steps.build_metadata(True)
            layerwise_launch = self.layerwise_steps.launch_kwargs(
                layerwise_metadata)
            launched_get_task_ids = self.flexkv_manager.launch(task_ids=get_task_ids,
                                       slot_mappings=get_slot_mappings,
                                       as_batch=(
                                           bool(layerwise_launch["as_batch"])
                                           or (self.enable_batch
                                               and len(get_task_ids) > 1)),
                                       layerwise_transfer=bool(
                                           layerwise_launch[
                                               "layerwise_transfer"]),
                                       counter_id=int(
                                           layerwise_launch["counter_id"]))
            if len(launched_get_task_ids) == 1 and len(get_tasks_expanded) > 1:
                batch_tid = launched_get_task_ids[0]
                self.get_tasks[batch_tid] = get_tasks_unique
                for task in get_tasks_unique:
                    self.req_pending_launched_ids.setdefault(
                        task.request.request_id, set()
                    ).add(batch_tid)
            elif len(launched_get_task_ids) == len(get_tasks_expanded):
                for launched_task_id, task in zip(
                    launched_get_task_ids, get_tasks_expanded, strict=True
                ):
                    self.get_tasks[launched_task_id] = [task]
                    self.req_pending_launched_ids.setdefault(
                        task.request.request_id, set()
                    ).add(launched_task_id)
            else:
                raise ValueError("KVTaskManager returned unexpected number of launched get task ids.")
        if put_task_ids:
            launched_put_task_ids = self.flexkv_manager.launch(task_ids=put_task_ids,
                                       slot_mappings=put_slot_mappings,
                                       as_batch=self.enable_batch and len(put_task_ids) > 1)
            if len(launched_put_task_ids) == 1 and len(put_tasks_expanded) > 1:
                batch_tid = launched_put_task_ids[0]
                self.put_tasks[batch_tid] = put_tasks_unique
                for task in put_tasks_unique:
                    self.req_pending_launched_ids.setdefault(
                        task.request.request_id, set()
                    ).add(batch_tid)
            elif len(launched_put_task_ids) == len(put_tasks_expanded):
                for launched_task_id, task in zip(
                    launched_put_task_ids, put_tasks_expanded, strict=True
                ):
                    self.put_tasks[launched_task_id] = [task]
                    self.req_pending_launched_ids.setdefault(
                        task.request.request_id, set()
                    ).add(launched_task_id)
            else:
                raise ValueError("KVTaskManager returned unexpected number of launched put task ids.")
        self.tasks_to_launch.clear()
        return (
            layerwise_metadata if get_task_ids
            else self.layerwise_steps.build_metadata(False)
        )

    def query_finished_task(self) -> tuple[set[str], set[str]]:
        """
        Get response of finished task.

        Returns:
            list[FlexKVResponse]: Responses of finished tasks.
        """
        if len(self.req_id_to_task_dict) == 0:
            return set(), set()
        # logger.debug(f"unfinished task: {self.req_id_to_task_dict}")
        task_ids = list(self.get_tasks.keys()) + list(self.put_tasks.keys())
        responses_from_manager = self.flexkv_manager.try_wait(task_ids)
        task_finished_time = time.perf_counter()
        # responses_to_return: list[FlexKVResponse] = []
        finished_sending = set()
        finished_recving = set()
        num_failed_tasks = 0
        for task_id, response in responses_from_manager.items():
            success = (response.status == KVResponseStatus.SUCCESS)
            is_get = task_id in self.get_tasks
            if is_get:
                tasks = self.get_tasks.pop(task_id)
            else:
                tasks = self.put_tasks.pop(task_id)
            for task in tasks:
                req_id = task.request.request_id
                if not success:
                    logger.error(f"{task} failed, status: {response.status}.")
                    self.req_failed_flags[req_id] = True
                pending = self.req_pending_launched_ids.get(req_id)
                if pending is not None:
                    pending.discard(task_id)
                    if pending:
                        continue
                    self.req_pending_launched_ids.pop(req_id, None)
                req_failed = self.req_failed_flags.pop(req_id, False)
                self.req_id_to_task_dict.pop(req_id, None)
                self._release_pinned_gpu_blocks(task)
                task.task_finished_time = task_finished_time
                if req_failed:
                    num_failed_tasks += 1
                    if isinstance(task, FlexKVGetTask):
                        self.failed_block_ids.update(task.block_ids)
                        self.failed_block_ids.update(task.extra_block_ids)
                if is_get:
                    if not self.enable_layerwise_transfer:
                        finished_recving.add(req_id)
                else:
                    finished_sending.add(req_id)
                deferred = self.deferred_layerwise_puts.pop(req_id, None)
                if deferred is not None:
                    request, block_ids = deferred
                    if (req_failed
                            or not self.request_finished(request, block_ids)):
                        # No PUT was needed (or the request ended abnormally);
                        # release the blocks that vLLM deferred for the GET.
                        finished_sending.add(request.request_id)
        self.flexkv_stats.record_faild(num_failed_requests=num_failed_tasks)
        return finished_sending, finished_recving

    def get_and_clear_failed_block_ids(self) -> set[int]:
        failed = self.failed_block_ids
        self.failed_block_ids = set()
        return failed

    def handle_preemptions(self, preempted_req_ids: set[str]):
        """
        Handle preempted requests.
        Cancel pending tasks for preempted requests to avoid unnecessary transfers
        and potential race conditions with block reuse.
        """
        for req_id in preempted_req_ids:
            if req_id in self.req_id_to_task_dict:
                task_id = self.req_id_to_task_dict[req_id]
                # If the task is waiting to be launched, we can safely cancel it.
                if task_id in self.tasks_to_launch:
                    # Move to tasks_to_cancel to ensure underlying resources are freed
                    # by cancel_tasks() which is called right after this.
                    task = self.tasks_to_launch.pop(task_id)
                    self.tasks_to_cancel[task_id] = task
                    logger.info(f"Moved pending task {task_id} for preempted request {req_id} to cancel list")
                # If the task is already launched (in self.get_tasks or self.put_tasks),
                # we currently cannot cancel the underlying transfer in FlexKV.
                # However, since the request is preempted, vLLM might reuse these blocks.
                # Ideally, FlexKV should support cancelling running tasks.

    def _blocking_waiting_for_tasks(self, task_dict: dict[int, FlexKVTask]) -> list[FlexKVResponse]:
        """
        Blocking wait for tasks in task_dict.

        Returns:
            list[FlexKVResponse]: Responses of all tasks in task_dict.
        """
        if len(task_dict) == 0:
            return []

        task_ids = list(task_dict.keys())
        response_from_manager = self.flexkv_manager.wait(task_ids=task_ids)
        task_finished_time = time.perf_counter()
        responses_to_return: list[FlexKVResponse] = []
        for task_id, response in response_from_manager.items():
            success = (response.status == KVResponseStatus.SUCCESS)
            tasks = task_dict.pop(task_id)
            for task in tasks:
                req_id = task.request.request_id
                pending = self.req_pending_launched_ids.get(req_id)
                if pending is not None:
                    pending.discard(task_id)
                    if pending:
                        continue
                    self.req_pending_launched_ids.pop(req_id, None)
                self.req_id_to_task_dict.pop(req_id, None)
                self._release_pinned_gpu_blocks(task)
                task.task_finished_time = task_finished_time
                if not success:
                    logger.error(f"{task} failed, status: {response.status}.")
                responses_to_return.append(FlexKVResponse(task_id=task.task_id, task_type=task.task_type,
                                           request=task.request, success=success))
        return responses_to_return


class FlexKVWorkerConnector:
    def __init__(
        self,
        flexkv_config: FlexKVConfig,
        rank_info: "RankInfo",
        enable_layerwise_transfer: Optional[bool] = None,
    ):
        from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV


        # Determine if server_client_mode (same logic as KVManager)
        server_client_mode = (GLOBAL_CONFIG_FROM_ENV.instance_num > 1 or
                              rank_info.model_config.dp_size > 1 or
                              GLOBAL_CONFIG_FROM_ENV.server_client_mode)

        instance_id = rank_info.instance_id

        self.flexkv_config = flexkv_config
        self.rank_info = rank_info
        if (rank_info.model_config.nnodes > 1
                and rank_info.node_rank > 0
                and rank_info.local_rank == 0):
            self.remote_transfer_manager_process = TransferManagerOnRemote.create_process(
                master_host=rank_info.model_config.master_host,
                master_ports=rank_info.model_config.master_ports,
            )

        logger.info(f"Start init FlexKVWorkerConnector to {flexkv_config.gpu_register_port}, "
                    f"server_client_mode={server_client_mode}, dp_rank={rank_info.dp_rank}, "
                    f"instance_id={instance_id}, local_rank={rank_info.local_rank}")
        self.tp_client = KVTPClient(
            flexkv_config.gpu_register_port,
            dp_client_id=rank_info.dp_client_id,
            pp_rank=rank_info.pp_rank,
            intra_client_id=rank_info.intra_client_id,
            device_id=rank_info.local_rank,
        )
        self.enable_layerwise_transfer = (
            bool(int(os.getenv('FLEXKV_ENABLE_LAYERWISE_TRANSFER', '0')))
            if enable_layerwise_transfer is None
            else enable_layerwise_transfer
        )
        self.layerwise_counter_pool: Optional[LayerwiseCounterPool] = None
        self._layerwise_sender_thread: Optional[threading.Thread] = None
        self._layerwise_sender_error: Optional[BaseException] = None
        self._layerwise_sender_cancel = threading.Event()
        logger.info("Finish init FlexKVWorkerConnector")

    def register_to_server(
        self, kv_caches: dict[str, torch.Tensor], *, resume: bool = False
    ):
        logger.info("Start register kv_caches")

        if getattr(self.flexkv_config, "hma_unified_pool", False):
            target_name = self.flexkv_config.hma_target_layer_name
            sample_tensor = kv_caches.get(target_name)
            if sample_tensor is None:
                sample_tensor = next(iter(kv_caches.values()))
            if isinstance(sample_tensor, list):
                sample_tensor = sample_tensor[0]
            block_stride = self.flexkv_config.hma_block_stride_bytes
            num_blocks = self.flexkv_config.hma_num_blocks
            block_size = self.flexkv_config.cache_config.tokens_per_block
            head_size = block_stride // block_size
            raw_u8 = torch.empty(
                0, dtype=torch.uint8, device=sample_tensor.device
            ).set_(
                sample_tensor.untyped_storage(),
                0,
                (num_blocks, block_size, head_size),
                (block_stride, head_size, 1),
            )
            gpu_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=1,
                num_block=num_blocks,
                tokens_per_block=block_size,
                num_head=1,
                head_size=head_size,
                kv_dim=1,
                num_kv_heads=self.flexkv_config.model_config.num_kv_heads,
            )
            logger.info(
                f"[FlexKV vllm HMA] Registering unified pool tensor: "
                f"shape={tuple(raw_u8.shape)}, dtype={raw_u8.dtype}, "
                f"is_contiguous={raw_u8.is_contiguous()}, "
                f"data_ptr=0x{raw_u8.data_ptr():x}, layout={gpu_layout}"
            )
            self.tp_client.register_to_server(
                kv_caches=[raw_u8],
                kv_layout=gpu_layout,
                resume=resume,
            )
            return

        # Separate main KV caches from indexer caches by layer name.
        main_kv_caches: dict[str, torch.Tensor] = {}
        indexer_kv_caches: dict[str, torch.Tensor] = {}
        for layer_name, tensor in kv_caches.items():
            if ".k_cache" in layer_name:
                indexer_kv_caches[layer_name] = tensor
            else:
                main_kv_caches[layer_name] = tensor

        if self.enable_layerwise_transfer:
            self._start_layerwise_eventfd_sender(tuple(main_kv_caches))

        # Build main KV cache layout. Match SGLang:
        #   num_head     = physical heads on this rank's GPU tensor
        #   num_kv_heads = model-wide heads (1 = KV shared across TP / MLA)
        # Packed GQA after TP can have physical_num_heads_per_rank == 1 while
        # model_config.num_kv_heads == tp; that is not MLA.
        gpu_blocks = list(main_kv_caches.values())
        num_layer = len(main_kv_caches)
        if gpu_blocks[0].ndim == 3:
            gpu_layout_type = KVCacheLayoutType.LAYERFIRST
            num_blocks = gpu_blocks[0].shape[0]
            block_size = gpu_blocks[0].shape[1]
            physical_num_heads_per_rank = 1
            head_size = gpu_blocks[0].shape[2]
            kv_dim = 1
        elif gpu_blocks[0].ndim == 4:
            # Packed vLLM caches have no separate K/V axis. Regular backends
            # use (num_blocks, H, block_size, 2 * D), while FlashInfer NVFP4
            # uses (num_blocks, 2 * H, block_size, Dpacked). Preserve the
            # backend's physical head count and width in both cases.
            if self.flexkv_config.model_config.kv_dim != 1:
                raise ValueError(
                    "received a packed 4D vLLM KV cache but model_config.kv_dim "
                    f"is not 1: kv_dim={self.flexkv_config.model_config.kv_dim}, "
                    f"shape={tuple(gpu_blocks[0].shape)}")
            _assert_token_major(gpu_blocks[0], token_dim=2, head_dim=1)
            # LAYERFIRST [L, 1, B, T, H, D] and LAYERBLOCK [L, B, 1, T, H, D]
            # then have identical layer, block, and chunk strides; only the
            # unused kv_stride differs. Use LAYERFIRST as the canonical
            # single-region representation, matching MLA and the packed
            # tensor's physical NHD order.
            gpu_layout_type = KVCacheLayoutType.LAYERFIRST
            num_blocks = gpu_blocks[0].shape[0]
            physical_num_heads_per_rank = gpu_blocks[0].shape[1]
            block_size = gpu_blocks[0].shape[2]
            head_size = gpu_blocks[0].shape[3]
            kv_dim = 1
        else:
            assert gpu_blocks[0].ndim == 5, (
                f"expect kv cached tensor has 3, 4 or 5 dim "
                f"but get shape={gpu_blocks[0].shape}.")
            _assert_token_major(gpu_blocks[0], token_dim=2, head_dim=3)
            # Detect GPU layout from the kv dim position (which holds size 2):
            #   vLLM <= 0.21: (kv=2, num_blocks, ...)  -> LAYERFIRST
            #   vLLM >= 0.23: (num_blocks, kv=2, ...)  -> LAYERBLOCK
            if gpu_blocks[0].shape[1] == 2:
                gpu_layout_type = KVCacheLayoutType.LAYERBLOCK
                num_blocks = gpu_blocks[0].shape[0]
            elif gpu_blocks[0].shape[0] == 2:
                gpu_layout_type = KVCacheLayoutType.LAYERFIRST
                num_blocks = gpu_blocks[0].shape[1]
            else:
                raise ValueError(
                    f"cannot infer non-MLA kv layout from shape={tuple(gpu_blocks[0].shape)}")
            block_size = gpu_blocks[0].shape[2]
            physical_num_heads_per_rank = gpu_blocks[0].shape[3]
            head_size = gpu_blocks[0].shape[4]
            kv_dim = 2
        gpu_layout = KVCacheLayout(
            type=gpu_layout_type,
            num_layer=num_layer,
            num_block=num_blocks,
            tokens_per_block=block_size,
            num_head=physical_num_heads_per_rank,
            head_size=head_size,
            kv_dim=kv_dim,
            num_kv_heads=self.flexkv_config.model_config.num_kv_heads,
        )

        if not indexer_kv_caches:
            self.tp_client.register_to_server(
                kv_caches=gpu_blocks,
                kv_layout=gpu_layout,
                resume=resume,
            )
        else:
            indexer_buffers = list(indexer_kv_caches.values())
            first_indexer_buffer = indexer_buffers[0]
            assert first_indexer_buffer.ndim == 3, (
                f"expect indexer cache tensor has 3 dim but get shape={first_indexer_buffer.shape}.")
            indexer_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(indexer_buffers),
                num_block=first_indexer_buffer.shape[0],
                tokens_per_block=first_indexer_buffer.shape[1],
                num_head=1,
                head_size=first_indexer_buffer.shape[2],
                # Indexer is a single-region single-head sidecar (kv_dim=1,
                # num_kv_heads=1), like MLA/SWA.
                kv_dim=1,
                num_kv_heads=1,
            )

            layer_groups = [
                LayerGroupSpec(
                    num_layers=num_layer,
                    num_kv_heads=physical_num_heads_per_rank,
                    head_size=head_size,
                    layer_indices=list(range(num_layer)),
                    dtype=gpu_blocks[0].dtype,
                ),
                LayerGroupSpec(
                    num_layers=len(indexer_buffers),
                    num_kv_heads=1,
                    head_size=first_indexer_buffer.shape[2],
                    layer_indices=list(range(len(indexer_buffers))),
                    dtype=first_indexer_buffer.dtype,
                    compress_ratio=(
                        block_size // first_indexer_buffer.shape[1]
                    ),
                ),
            ]
            self.flexkv_config.model_config.layer_groups = layer_groups

            self.tp_client.register_to_server(
                kv_caches=gpu_blocks,
                kv_layout=gpu_layout,
                layer_groups=layer_groups,
                gpu_layouts=[gpu_layout, indexer_layout],
                handles_per_group=[gpu_blocks, indexer_buffers],
                resume=resume,
            )

        # NOTE: deliberately NOT joining the eventfd sender here.
        #
        # In vLLM the worker registers its KV caches from inside
        # EngineCore._initialize_kv_caches() -> initialize_from_config(), which
        # runs BEFORE the Scheduler (and therefore before
        # FlexKVSchedulerConnector -> KVManager.start() -> TransferManager ->
        # LayerwiseTransferWorker) is ever constructed. The eventfd listener
        # that this handshake connects to is created by that worker, so joining
        # the sender thread here deadlocks: the engine cannot proceed to build
        # the scheduler that would bind the socket. It fails only when
        # send_to_worker() gives up after timeout_s, which is what surfaced as
        # "timed out sending layer-wise eventfds ... No such file or directory".
        #
        # KV-cache registration is fire-and-forget by design (KVTPClient sends
        # with zmq.NOBLOCK), so the handshake is joined lazily at first use
        # instead -- see _require_layerwise_eventfds().
        logger.info("Finish register kv_caches")
        self._registered_kv_caches = dict(kv_caches)

    def before_device_sleep(self) -> int:
        return self.tp_client.suspend_gpu_mappings()

    def after_device_wake(self) -> None:
        if not hasattr(self, "_registered_kv_caches"):
            raise RuntimeError("KV caches were not registered before wake")
        self.register_to_server(self._registered_kv_caches, resume=True)

    def _start_layerwise_eventfd_sender(
        self, layer_names: tuple[str, ...]
    ) -> None:
        """Start the eventfd handshake before GPU registration can block.

        Registering GPU caches may cause the FlexKV server to construct a
        LayerwiseTransferWorker, whose initialization waits for eventfds.  The
        sender therefore has to run concurrently with register_to_server().
        """
        if self.layerwise_counter_pool is not None:
            if self.layerwise_counter_pool.layer_names != layer_names:
                raise ValueError(
                    "KV cache layer order changed after layerwise setup: "
                    f"{self.layerwise_counter_pool.layer_names!r} -> "
                    f"{layer_names!r}"
                )
            return

        pool = LayerwiseCounterPool(layer_names)
        self.layerwise_counter_pool = pool
        socket_path = build_layerwise_eventfd_socket_path(
            dp_client_id=self.rank_info.dp_client_id,
            pp_rank=self.rank_info.pp_rank,
            model_config=self.rank_info.model_config,
        )
        effective_tp_size = (
            self.rank_info.model_config.effective_tp_size_per_node)
        effective_tp_rank = (
            self.rank_info.effective_tp_rank % effective_tp_size)

        def _send() -> None:
            try:
                pool.send_to_worker(
                    socket_path=socket_path,
                    tp_rank_per_node=effective_tp_rank,
                    tp_size_per_node=effective_tp_size,
                    cancel_event=self._layerwise_sender_cancel,
                )
            except BaseException as exc:
                self._layerwise_sender_error = exc

        self._layerwise_sender_thread = threading.Thread(
            target=_send,
            name="flexkv-vllm-layerwise-eventfd",
            daemon=True,
        )
        self._layerwise_sender_thread.start()

    def _finish_layerwise_eventfd_sender(self, timeout: Optional[float] = None
                                         ) -> bool:
        """Join the handshake thread. Returns True once it has completed.

        With ``timeout=None`` this blocks until the handshake finishes (or the
        sender's own deadline expires) and raises on failure. With a timeout it
        returns False if the handshake is still in flight, leaving the thread
        running so a later call can pick it up.
        """
        if self._layerwise_sender_thread is None:
            return True
        self._layerwise_sender_thread.join(timeout)
        if self._layerwise_sender_thread.is_alive():
            return False
        self._layerwise_sender_thread = None
        if self._layerwise_sender_error is not None:
            raise RuntimeError(
                "layerwise eventfd handshake failed"
            ) from self._layerwise_sender_error
        return True

    def _cancel_layerwise_eventfd_sender(self) -> None:
        """Ask the handshake thread to stop retrying and return promptly.

        Without this the sender keeps retrying until its own deadline (360s by
        default), which is far longer than any sane shutdown grace period.
        """
        self._layerwise_sender_cancel.set()

    def _require_layerwise_eventfds(self) -> None:
        """Ensure the eventfd handshake completed before the first layer-wise load.

        Called from bind_layerwise_metadata() on the step that actually carries
        a layer-wise load. By then the scheduler exists, so the
        LayerwiseTransferWorker has had a chance to bind the socket. Blocks (and
        raises) rather than letting a forward pass wait on eventfds the data
        plane never received.
        """
        self._finish_layerwise_eventfd_sender()

    def bind_layerwise_metadata(
        self, metadata: LayerwiseLoadMetadata
    ) -> None:
        if self.layerwise_counter_pool is None:
            if metadata.has_load:
                raise RuntimeError(
                    "received layerwise load metadata before KV caches/eventfds "
                    "were registered"
                )
            return
        if metadata.has_load:
            # First real load: the handshake must be done before any attention
            # layer blocks on an eventfd the worker never received.
            self._require_layerwise_eventfds()
        else:
            # Opportunistic progress check on idle/no-load steps so a handshake
            # failure surfaces promptly instead of at the first load.
            self._finish_layerwise_eventfd_sender(timeout=0.0)
        if self._layerwise_sender_error is not None:
            raise RuntimeError(
                "layerwise eventfd handshake failed"
            ) from self._layerwise_sender_error
        self.layerwise_counter_pool.bind(metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.layerwise_counter_pool is not None:
            self.layerwise_counter_pool.wait(layer_name)

    def shutdown(self) -> None:
        if self.layerwise_counter_pool is not None:
            # The sender thread still holds these fds; closing them underneath
            # it would make sendmsg(SCM_RIGHTS) fail or, worse, hand the peer a
            # descriptor number that has since been recycled onto an unrelated
            # file. So cancel first, then join, and only close once the thread
            # is actually gone -- a bounded join whose result we ignore is not
            # enough, because the sender retries for its full deadline.
            self._cancel_layerwise_eventfd_sender()
            try:
                finished = self._finish_layerwise_eventfd_sender(timeout=5.0)
            except Exception as exc:  # noqa: BLE001 - shutdown must not raise
                logger.warning(
                    f"layerwise eventfd handshake failed during shutdown: {exc}")
                finished = True
            if finished:
                self.layerwise_counter_pool.close()
            else:
                # Cancellation did not take within the grace period. Leaking a
                # handful of eventfds for the remaining life of the process is
                # strictly better than closing fds a live thread is about to
                # pass over a socket.
                logger.warning(
                    "layerwise eventfd sender still running at shutdown; "
                    "leaving its descriptors open to avoid reuse-after-close")
            self.layerwise_counter_pool = None

    def __del__(self):
        self.shutdown()
        if hasattr(self, "remote_transfer_manager_process") and \
            self.remote_transfer_manager_process is not None:
            self.remote_transfer_manager_process.join()
            self.remote_transfer_manager_process.close()
            self.remote_transfer_manager_process = None

class FlexKVConnectorV1Impl:
    def __init__(self, vllm_config: "VllmConfig", role: "KVConnectorRole",
                 kv_cache_config: Optional["KVCacheConfig"] = None):
        self.role = role
        flexkv_config = FlexKVConfig.from_env()
        rank_info = flexkv_config.post_init_from_vllm_config(
            vllm_config, kv_cache_config)
        transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        layerwise_from_vllm = (
            transfer_config.get_from_extra_config("use_layerwise", False)
            if transfer_config is not None
            else False
        )
        env_layerwise = bool(
            int(os.getenv('FLEXKV_ENABLE_LAYERWISE_TRANSFER', '0')))
        if env_layerwise and not layerwise_from_vllm:
            logger.warning(
                "Ignoring FLEXKV_ENABLE_LAYERWISE_TRANSFER=1 for vLLM because "
                "kv_connector_extra_config.use_layerwise is false. The vLLM "
                "wrapper must select PIECEWISE CUDA graph mode before per-layer "
                "eventfd waits are safe."
            )
        self.enable_layerwise_transfer = bool(layerwise_from_vllm)
        if (self.enable_layerwise_transfer
                and rank_info.model_config.cp_size != 1):
            raise NotImplementedError(
                "vLLM FlexKV layer-wise transfer currently requires "
                "context_parallel_size=1; runtime DCP/PCP rank mapping is not "
                "yet wired into the eventfd index space"
            )
        if self.enable_layerwise_transfer and flexkv_config.cache_config.enable_gds:
            raise NotImplementedError(
                "vLLM FlexKV layer-wise transfer is incompatible with GDS; "
                "the fused LAYERWISE graph expects CPU/SSD/remote staging, not "
                "DISK2D operations"
            )
        # TransferEngine reads the process-global config, while the vLLM
        # connector reads kv_connector_extra_config. Keep both sides on one
        # authoritative value before KVManager/TransferEngine construction.
        GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer = (
            self.enable_layerwise_transfer)
        # The in-process assignment above does NOT survive a process boundary:
        # TransferManager and every transfer worker are created with
        # mp.get_context('spawn'), so the child re-imports flexkv and rebuilds
        # GLOBAL_CONFIG_FROM_ENV from the environment alone. Without this
        # export, transfer_engine._init_workers() reads
        # enable_layerwise_transfer=False in the child and never constructs the
        # LayerwiseTransferWorker (hence never binds the eventfd socket), while
        # the parent still thinks layer-wise is on.
        os.environ['FLEXKV_ENABLE_LAYERWISE_TRANSFER'] = (
            '1' if self.enable_layerwise_transfer else '0')
        self._bound_metadata: Optional[FlexKVConnectorMetadata] = None

        if role == KVConnectorRole.SCHEDULER:
            self.connector = FlexKVSchedulerConnector(
                flexkv_config, rank_info, self.enable_layerwise_transfer)
            # Track scheduled requests to detect preemptions in build_connector_meta
            self.previous_scheduled_req_ids: set[str] = set()
        elif role == KVConnectorRole.WORKER:
            try:
                overrides: dict[str, int] = {
                    "tp_rank": get_tp_group().rank_in_group
                }
                if int(os.environ.get("LOCAL_RANK", -1)) < 0:
                    overrides["local_rank"] = -1
                rank_info = replace(rank_info, **overrides)
            except Exception as _e:
                logger.error(
                    f"FlexKV: could not derive ranks from vllm process groups: "
                    f"{_e}. device_id will collide across workers and GPU "
                    f"registration will hang at 1/N.")
            self.connector = FlexKVWorkerConnector(
                flexkv_config, rank_info, self.enable_layerwise_transfer)
        else:
            raise ValueError(f"Unrecognized KVConnectorRole: {role}.")

    def shutdown(self):
        self.connector.shutdown()

    def reset_cache(self) -> Optional[bool]:
        """Reset the FlexKV cache. Only meaningful on the scheduler side
        (vLLM invokes connector.reset_cache() from the scheduler process).
        """
        if self.role == KVConnectorRole.SCHEDULER:
            return self.connector.reset_cache()
        return None

    def bind_connector_metadata(
        self, metadata: FlexKVConnectorMetadata
    ) -> None:
        self._bound_metadata = metadata

    def clear_connector_metadata(self) -> None:
        self._bound_metadata = None

    # ==============================
    # Worker-side methods
    # ==============================
    def start_load_kv(self, forward_context: "ForwardContext",
                      **kwargs) -> None:
        """
        Start loading the KV cache from the connector to vLLM's paged
        KV buffer. This is called from the forward context before the
        forward pass to enable async loading during model execution.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        if self.role != KVConnectorRole.WORKER:
            return
        metadata = kwargs.get("connector_metadata")
        if metadata is None:
            metadata = self._bound_metadata
        if metadata is None:
            # vLLM binds metadata on the outer FlexKVConnectorV1 wrapper before
            # delegating this hook to the installed FlexKV implementation.
            from vllm.distributed.kv_transfer import get_kv_transfer_group
            outer_connector = get_kv_transfer_group()
            metadata = outer_connector._get_connector_metadata()
        if not isinstance(metadata, FlexKVConnectorMetadata):
            raise TypeError(
                "expected FlexKVConnectorMetadata, got "
                f"{type(metadata).__name__}"
            )
        self.connector.bind_layerwise_metadata(metadata.layerwise)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """
        Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        if self.role == KVConnectorRole.WORKER:
            self.connector.wait_for_layer_load(layer_name)

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata", **kwargs) -> None:
        """
        Start saving the a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        pass

    def wait_for_save(self):
        """
        Block until all the save operations is done. This is called
        as the forward context exits to ensure that the async saving
        from save_kv_layer is complete before finishing the forward.

        This prevents overwrites of paged KV buffer before saving done.
        """
        pass

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """
        return None, None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args: kv_caches:
            dictionary of layer names, kv cache
        """
        self.connector.register_to_server(kv_caches)

    def before_device_sleep(self) -> None:
        if self.role == KVConnectorRole.WORKER:
            self.connector.before_device_sleep()

    def after_device_wake(self) -> None:
        if self.role == KVConnectorRole.WORKER:
            self.connector.after_device_wake()

    # ==============================
    # Scheduler-side methods
    # ==============================
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        matched_tokens, needs_load = self.connector.get_num_new_matched_tokens(
            request, num_computed_tokens)
        # Layer-wise loads enter the same model step. Per-layer eventfds,
        # consumed by wait_for_layer_load(), provide the data dependency
        # instead of WAITING_FOR_REMOTE_KVS.
        return (
            matched_tokens,
            self.connector.layerwise_steps.external_match_is_async(needs_load),
        )

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        """
        Update KVConnector state after block allocation.
        """
        self.connector.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(
            self, scheduler_output: "SchedulerOutput") -> "KVConnectorMetadata":
        """
        Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        # Handle preemptions
        # Try to get preempted_req_ids from scheduler_output (available in v2)
        preempted_req_ids = getattr(scheduler_output, "preempted_req_ids", None)

        # Fallback for v1 or if not populated: calculate from state difference
        if preempted_req_ids is None:
            current_req_ids = set()
            for req in scheduler_output.scheduled_new_reqs:
                current_req_ids.add(req.req_id)
            if scheduler_output.scheduled_cached_reqs:
                current_req_ids.update(scheduler_output.scheduled_cached_reqs.req_ids)

            finished_req_ids = scheduler_output.finished_req_ids

            # Preempted = Previous - Current - Finished
            preempted_req_ids = self.previous_scheduled_req_ids - current_req_ids - finished_req_ids

            # Update previous for next step
            self.previous_scheduled_req_ids = current_req_ids

        if preempted_req_ids:
            self.connector.handle_preemptions(preempted_req_ids)

        self.connector.cancel_tasks()
        layerwise_metadata = self.connector.launch_tasks()

        # Optional: Synchronous wait for get tasks to ensure data consistency.
        # This is a safety fallback because currently FlexKV worker does not support
        # waiting for tasks in start_load_kv().
        if os.getenv('FLEXKV_SYNC_GET', '0') == '1':
            self.connector.wait_for_all_get_tasks()

        return FlexKVConnectorMetadata(layerwise=layerwise_metadata)

    def update_connector_output(self, connector_output: "KVConnectorOutput"):
        """
        Update KVConnector state from worker-side connectors output.
        Available since vLLM v0.10.1.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """
        if not _HAS_KV_CONNECTOR_OUTPUT:
            return

        finished_sending, finished_recving = self.connector.query_finished_task()
        connector_output.finished_sending = finished_sending
        connector_output.finished_recving = finished_recving


    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        if self.role == KVConnectorRole.SCHEDULER:
            self.connector.bind_gpu_block_pool(gpu_block_pool)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        return self.connector.request_finished_all_groups(request, block_ids), None

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        return self.connector.request_finished(request, block_ids), None

    def take_events(self) -> Iterable['KVCacheEvent']:
        '''
        Collect buffered KV cache events.
        '''
        collector: Optional[KVEventCollector] = getattr(self.connector, "collector", None)
        if collector is None:
            return []
        return collector.take_events()

    def get_kv_connector_stats(self) -> Optional["KVConnectorStats"]:
        """
        Get the KV connector stats collected during the last interval.
        Available since vLLM v0.11.0.
        """
        if KVConnectorStats is None:
            return None

        if self.role != KVConnectorRole.SCHEDULER:
            # Must return non-None so KVConnectorOutput.is_empty() returns
            # False on the worker side.  Otherwise, when
            # total_num_scheduled_tokens == 0, no_forward() discards the
            # output and the scheduler never polls query_finished_task(),
            # causing requests in WAITING_FOR_REMOTE_KVS to hang forever.
            # Use sentinel subclass whose aggregate() delegates to the
            # scheduler's stats, avoiding NotImplementedError.
            return _FlexKVWorkerSentinelStats(data={})

        stats = self.connector.flexkv_stats
        data = {
            "num_get_requests": stats.num_get_requests,
            "num_get_query_tokens": stats.num_get_query_tokens,
            "num_gpu_matched_tokens": stats.num_gpu_matched_tokens,
            "num_flexkv_matched_tokens": stats.num_flexkv_matched_tokens,
            "num_put_requests": stats.num_put_requests,
            "num_put_query_tokens": stats.num_put_query_tokens,
            "num_put_unmatched_tokens": stats.num_put_unmatched_tokens,
            "num_failed_requests": stats.num_failed_requests,
            "get_gpu_match_ratio": stats.get_gpu_match_ratio,
            "get_flexkv_match_ratio": stats.get_flexkv_match_ratio,
        }
        return _FlexKVConnectorStats(data=data)

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self.role == KVConnectorRole.SCHEDULER:
            return self.connector.get_and_clear_failed_block_ids()
        return set()
