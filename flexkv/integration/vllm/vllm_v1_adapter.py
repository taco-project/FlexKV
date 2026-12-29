import os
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
from flexkv.integration.config import FlexKVConfig, VllmKVGroup
from flexkv.integration.namespace import build_namespace, vllm_input_digests
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.server.shm_radix_bootstrap import radix_server_is_distributed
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

# KVConnectorTransferResults: lets a worker report a failed load per request,
# the one report vLLM 0.33 takes once a model has several KV cache groups
try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults)
except ImportError:
    KVConnectorTransferResults = None  # type: ignore[misc,assignment]

# KVConnectorStats: available since v0.11.0
try:
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats

    class _FlexKVConnectorStats(KVConnectorStats):
        """FlexKV's counts (FlexKVStats) over an interval. vLLM sums the
        scheduler side's per-step reports and logs them with their ratios."""

        def reset(self):
            self.data = {}

        def aggregate(self, other: "KVConnectorStats") -> "KVConnectorStats":
            for key, value in other.data.items():
                self.data[key] = self.data.get(key, 0) + value
            return self

        def reduce(self) -> dict[str, int | float]:
            query_tokens = self.data.get("num_get_query_tokens", 0)

            def ratio(key: str) -> float:
                return self.data.get(key, 0) / query_tokens if query_tokens else 0.0

            return {
                **self.data,
                "get_gpu_match_ratio": ratio("num_gpu_matched_tokens"),
                "get_flexkv_match_ratio": ratio("num_flexkv_matched_tokens"),
            }

        def is_empty(self) -> bool:
            return not any(self.data.values())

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
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.config.kv_transfer import KVCacheAccess
    from vllm.v1.core.sched.output import SchedulerOutput
    try:
        from vllm.v1.attention.backend import AttentionMetadata
    except ImportError:
        # vllm <= 0.13.x used the old path
        from vllm.attention.backends.abstract import AttentionMetadata  # type: ignore[no-redef]
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.forward_context import ForwardContext
    from vllm.lora.request import LoRARequest
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
    if _HAS_KV_CONNECTOR_OUTPUT:
        from vllm.v1.outputs import KVConnectorOutput


logger = flexkv_logger

# FLEXKV_HASH_SCHEME for blocks named by vLLM's own block hashes: a router
# recomputes those from the tokens for sha256_cbor without lookahead tokens.
VLLM_SHA256_CBOR_I64 = "vllm-sha256-cbor-i64-v1"


def _lora_identity(lora_request: "LoRARequest") -> str:
    """The adapter a request's KV was computed with: its name, path and, when
    set, version, as in vLLM's own block hashes. A name re-pointed at another
    path, or new weights loaded under the same name and path (a new
    ``lora_version``), must not reach KV computed with the old weights."""
    parts = [lora_request.lora_name, getattr(lora_request, "lora_path", None) or ""]
    version = getattr(lora_request, "lora_version", None)
    if version is not None:
        parts.append(version)
    return "\0".join(str(part) for part in parts)


def _check_hash_scheme(vllm_config: "VllmConfig") -> None:
    scheme = GLOBAL_CONFIG_FROM_ENV.hash_scheme
    algo = vllm_config.cache_config.prefix_caching_hash_algo
    lookahead = vllm_config.num_hash_lookahead_tokens
    if scheme != VLLM_SHA256_CBOR_I64 or algo != "sha256_cbor" or lookahead:
        raise ValueError(
            f"FLEXKV_HASH_SCHEME={scheme!r}: the vLLM connector names blocks by vLLM's "
            f"block hashes as {VLLM_SHA256_CBOR_I64!r}, which needs "
            f"--prefix-caching-hash-algo sha256_cbor and no lookahead block hashes "
            f"(got {algo!r}, {lookahead} lookahead tokens)")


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


def _attention_waits_for_layers(forward_context: Optional[dict],
                                layer_names: Iterable[str]) -> bool:
    """Whether vLLM's attention calls ``wait_for_layer_load`` before it reads
    each of these layers: Attention and MLAAttention do through their custom
    ops, which MLAAttention's direct call and a subclass's own forward
    (DeepSeek-V3.2, GLM-5) skip; DeepSeek-V4.1's and DeepSeek-V3.2's attention
    do with the deepseek-v41/v32-layerwise patches in examples/vllm_adaption/."""
    if forward_context is None:
        return True
    try:
        from vllm.model_executor.layers.attention.attention import Attention
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    except ImportError:  # vLLM before 0.33: only its generic attention layers
        return True

    def waits(layer) -> bool:
        if hasattr(layer, "_wait_for_kv_layer_load"):
            return True
        if isinstance(layer, MLAAttention):
            return not layer.use_direct_call and type(layer).forward is MLAAttention.forward
        return isinstance(layer, Attention)

    return all(waits(forward_context.get(name)) for name in layer_names)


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
    # Requests whose async GET failed, for the workers to report: vLLM takes a
    # failed load only from them (FlexKVConnectorV1Impl.get_transfer_results).
    failed_recving: frozenset[str] = frozenset()


@dataclass(slots=True)
class FlexKVTask(ABC):
    task_id: int = 0
    request: "Request" = 0

    # slot mapping
    slot_mapping: Optional[np.ndarray] = None
    swa_slot_mapping: Optional[np.ndarray] = None
    # block ids for tracking errors
    block_ids: list[int] = field(default_factory=list)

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


@dataclass(slots=True, eq=False)
class WindowSnapshot:
    """A PUT of a request's KV before token ``end``, in the stored group's
    ``block_ids``, with the sliding windows before it. Its blocks stay pinned
    until it completes or is dropped. It matches and launches once vLLM has
    processed the step that computed token ``end - 1``, when that token's id
    is known too; without ``launch``, only if the request ends there."""
    request: "Request"
    end: int
    block_ids: list[int]
    swa_slot_mapping: np.ndarray
    launch: bool = True
    task_id: int = -1


def _processed_tokens(request: "Request") -> int:
    """The tokens whose KV the steps vLLM has processed computed."""
    return (request.num_computed_tokens - request.num_in_flight_tokens
            + request.num_stale_output_tokens)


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
        # The vLLM KV cache group whose blocks FlexKV stores.
        self.group_id = (flexkv_config.vllm_kv_group.group_id
                         if flexkv_config.vllm_kv_group is not None else 0)
        self.swa = (flexkv_config.vllm_kv_group.swa
                    if flexkv_config.vllm_kv_group is not None else None)
        self.block_pool = None
        self.requests: dict[str, Request] = {}
        self.pending_snapshots: dict[str, list[WindowSnapshot]] = {}
        self.running_snapshots: dict[int, list[WindowSnapshot]] = {}

        if os.getenv('DYNAMO_USE_FLEXKV', '0') == '1':
            self.collector = KVEventCollector()
        else:
            self.collector = None
        self.flexkv_manager = KVManager(model_config=self.rank_info.model_config,
                                        cache_config=flexkv_config.cache_config,
                                        dp_client_id=self.rank_info.dp_client_id,
                                        server_recv_port=flexkv_config.server_recv_port,
                                        gpu_register_port=flexkv_config.gpu_register_port,
                                        event_collector=self.collector)
        self.flexkv_manager.start()
        # self.dp_client = KVDPClient(self.server_recv_port, self.model_config)

        # request_id -> task_id
        self.req_id_to_task_dict: dict[str, int] = {}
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
        self.hash_scheme = GLOBAL_CONFIG_FROM_ENV.hash_scheme
        # Requests whose async GET failed. vLLM takes a failed load only from a
        # worker (FlexKVConnectorV1Impl.get_transfer_results), and FlexKV sees
        # a GET end only after vLLM has read the step's worker reports, so a
        # failed request goes to the workers in the next step's metadata
        # (take_failed_loads), its finished_recving held back until they
        # report it (failed_loads_reported). vLLM then recomputes the request,
        # which is not loaded again. A vLLM without KVConnectorTransferResults
        # cannot take the report: there a failed GET is reported as finished.
        self.report_failed_loads = KVConnectorTransferResults is not None
        # GET responses that FLEXKV_SYNC_GET=1 took from KVManager.wait in
        # build_connector_meta, for query_finished_task to report.
        self.sync_get_responses: dict[int, Any] = {}
        self.failed_loads_to_send: set[str] = set()
        self.failed_loads_unreported: set[str] = set()
        self.failed_load_req_ids: set[str] = set()

        self.maybe_skip_put = os.getenv('FLEXKV_MAYBE_SKIP_PUT', '0') == '1'
        # How long vLLM may wait for a PUT to free its blocks rather than
        # preempt a request (has_pending_block_frees); 0 never waits.
        self.pending_free_wait_s = float(os.getenv('FLEXKV_PENDING_FREE_WAIT_S', '5'))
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

        # A radixshmem GET reads only the local tiers: a peer's CPU or SSD
        # blocks reach a request through a prefetch into the local CPU tier,
        # started while it waits (as the SGLang connector does).
        self.enable_prefetch = bool(GLOBAL_CONFIG_FROM_ENV.enable_radixshmem and (
            self.cache_config.enable_ssd or radix_server_is_distributed(
                rank_info.model_config, self.cache_config,
                label="FlexKVSchedulerConnector")))
        # request_id -> prefetch task id, from the request's arrival
        # (on_new_request) until a scheduling attempt sees it finished
        self.prefetch_tasks: dict[str, int] = {}

        logger.info(f"Finish init FlexKVSchedulerConnector, prefetch={self.enable_prefetch}")

    def is_ready(
        self,
    ) -> bool:
        " Ask flexkv is ready "
        return self.flexkv_manager.is_ready()

    def shutdown(self) -> None:
        self.flexkv_manager.shutdown()
        if self.collector is not None:
            self.collector.close()

    def reset_cache(self) -> bool:
        """Invalidate the FlexKV cache: drop the radix tree + mempool on every
        tier, so KV computed against stale weights can no longer be matched.

        Invoked from vLLM's scheduler via reset_prefix_cache(reset_connector=True)
        after a weight update. FlexKV cannot recycle blocks that a transfer still
        uses, so like vLLM's own prefix cache reset this returns False while any
        request has a task in flight; the caller retries once the scheduler has
        reported their completions and freed their GPU blocks.
        """
        if (self.req_id_to_task_dict or self.prefetch_tasks
                or self.pending_snapshots or self.running_snapshots):
            return False
        self.flexkv_manager.reset()
        return True

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        self.block_pool = kv_cache_manager.block_pool

    ####################
    #### Get Method ####
    ####################

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[Optional[int], bool]:
        """
        Args:
            request: Request to get.
            num_computed_tokens: Number of prefix tokens have already been computed,
                                which means not need to transfer from flexkv.

        Returns:
            tuple[Optional[int], bool]: The number of new matched tokens (None
                            while the request's prefetch runs: vLLM asks again)
                            and whether it is necessary to get the new matched
                            blocks from flexkv.
        """
        if request.request_id in self.failed_load_req_ids:
            # vLLM recomputes a request whose load failed.
            return 0, False
        if not self._prefetch_done(request):
            return None, False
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

    def on_new_request(self, request: "Request") -> None:
        """Start the prefetch of an arriving request's prompt (peer CPU, local
        and peer SSD into the local CPU tier) while it waits in vLLM's queue;
        get_num_new_matched_tokens waits for it. Its local GPU hit is not known
        yet, so the prefetch covers all of the prompt's full blocks."""
        if self.swa is not None:
            self.requests[request.request_id] = request
        if not self.enable_prefetch:
            return
        num_tokens = request.num_tokens // self.block_size * self.block_size
        if num_tokens == 0:
            return
        try:
            task_id = self.flexkv_manager.prefetch_async(
                token_ids=np.asarray(request.all_token_ids[:num_tokens], dtype=np.int64),
                namespace=self._extract_namespace(request),
                swa_aware=self.swa is not None,
                **self._block_hashes(request, num_tokens))
        except Exception as e:  # noqa: BLE001 - serve from the local tiers
            logger.warning(f"FlexKV prefetch of {request.request_id} failed: {e}")
            return
        if task_id is not None and task_id >= 0:
            self.prefetch_tasks[request.request_id] = task_id

    def _prefetch_done(self, request: "Request") -> bool:
        """Whether the prefetch on_new_request started for a waiting request has
        finished, so that the GET reads what it brought. A request without one
        (no full block, or a vLLM that does not call on_new_request) has none
        to wait for."""
        task_id = self.prefetch_tasks.get(request.request_id)
        if task_id is None:
            return True
        if task_id not in self.flexkv_manager.try_wait([task_id]):
            return False
        del self.prefetch_tasks[request.request_id]
        return True

    def _forget_prefetch(self, req_id: str) -> None:
        task_id = self.prefetch_tasks.pop(req_id, None)
        if task_id is not None:
            # A running prefetch keeps its blocks until its graph drains.
            self.flexkv_manager.cancel(task_ids=[task_id])

    def has_pending_work(self) -> bool:
        """Whether vLLM must keep stepping with no request left: a returned
        task's graph (a PUT's SSD write) completes only when polled."""
        return (bool(self.pending_snapshots or self.running_snapshots)
                or self.flexkv_manager.has_running_graphs())

    def has_pending_block_frees(self) -> bool:
        """Whether a PUT will soon free a finished request's blocks, so that
        vLLM, short of blocks, can wait for them instead of preempting a
        request. Not once the oldest PUT has run for pending_free_wait_s: one
        that hangs must not keep vLLM from preempting for good."""
        if self.pending_free_wait_s <= 0:
            return False
        launched = [task.task_launch_time
                    for tasks in self.put_tasks.values() for task in tasks]
        if launched:
            return time.perf_counter() - min(launched) < self.pending_free_wait_s
        return any(isinstance(task, FlexKVPutTask)
                   for task in self.tasks_to_launch.values())

    def _block_hashes(self, request: "Request", num_tokens: int) -> dict:
        """``block_hashes`` under FLEXKV_HASH_SCHEME: vLLM's own hashes of the
        request's first ``num_tokens`` tokens (they carry its LoRA, cache salt
        and multimodal keys), first 8 bytes as a big-endian int64."""
        if not self.hash_scheme:
            return {}
        hashes = request.block_hashes[:num_tokens // self.block_size]
        return {"block_hashes": np.frombuffer(
            b"".join(h[:8] for h in hashes), dtype=">i8").astype(np.int64)}

    def _extract_namespace(self, request: "Request") -> Optional[List[str]]:
        """
        Extract namespace information from vLLM Request for cache isolation.

        Order: lora_request.lora_name → cache_salt → multimodal and prompt-embeds
        digests (see ``vllm_input_digests``) → namespace_info (list or single).
        Each component is tagged with its source ("lora:", "salt:", "input:",
        "ns:"), so a cache_salt equal to an adapter's name cannot reach that
        adapter's blocks. Returns None if no namespace information is available.

        Hot path: most workloads have none of these fields set on the request,
        so we read them with `getattr` (avoids `hasattr` + attribute lookup) and
        bail out immediately on the common case. The input digests are computed
        once per request and cached on it.
        """
        lora_req = getattr(request, 'lora_request', None)
        cache_salt = getattr(request, 'cache_salt', None)
        user_namespace = getattr(request, 'namespace_info', None)
        inputs = vllm_input_digests(request)
        if (lora_req is None and cache_salt is None and user_namespace is None
                and not inputs):
            return None

        if user_namespace is None:
            user = ()
        elif isinstance(user_namespace, list):
            user = user_namespace
        else:
            user = (user_namespace,)
        return build_namespace(
            lora=_lora_identity(lora_req) if lora_req is not None else None,
            salt=cache_salt,
            user=user,
            inputs=inputs,
        )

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
        # A layer-wise load is synchronous, so its hit must leave vLLM a token
        # to compute in the same step.
        num_tokens = request.num_tokens - int(self.enable_layerwise_transfer)
        num_tokens_to_get = (num_tokens // self.block_size) * self.block_size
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
            swa_aware=self.swa is not None,
            **self._block_hashes(request, num_tokens_to_get),
        )
        num_new_matched_tokens = int(np.count_nonzero(matched_mask))
        if self.swa is not None and num_new_matched_tokens < self.swa.window_tokens:
            num_new_matched_tokens = 0

        # Auto cancel if not call update_state_after_alloc()
        match_end_time = time.perf_counter()
        # logger.debug(f"Get match cost {(match_end_time-match_start_time)*1000:.2f} ms.")
        if num_new_matched_tokens > 0:
            self.req_id_to_task_dict[request.request_id] = task_id
            self.tasks_to_cancel[task_id] = FlexKVGetTask(task_id=task_id,
                                                        request=request,
                                                        num_computed_tokens=num_computed_tokens,
                                                        num_new_matched_tokens=num_new_matched_tokens,
                                                        match_start_time=match_start_time,
                                                        match_end_time=match_end_time)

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
        all_block_ids = blocks.get_block_ids()[self.group_id]
        block_ids_to_get = all_block_ids[num_computed_blocks:num_computed_blocks+num_blocks_to_get]
        task.block_ids = block_ids_to_get
        task.slot_mapping = np.array(block_ids_to_get).repeat(self.block_size)*self.block_size
        if self.swa is not None:
            end = task.num_computed_tokens + num_new_matched_tokens
            task.swa_slot_mapping = self._swa_slot_mapping(blocks.get_block_ids(), end)
            if task.swa_slot_mapping is None:
                raise RuntimeError(
                    f"vLLM does not hold the sliding windows before token {end} "
                    f"of request {request.request_id}")

    def _swa_slot_mapping(self, block_ids: tuple[list[int], ...],
                          end: int) -> Optional[np.ndarray]:
        null = self.block_pool.null_block.block_id if self.block_pool is not None else 0
        return self.swa.slot_mapping(block_ids, end, self.block_size, null)

    def wait_for_all_get_tasks(self, task_ids: Optional[Iterable[int]] = None) -> None:
        """
        Blocking wait for the given get tasks (default: all of them).

        KVManager.wait releases a finished task, so its response is kept for
        query_finished_task, which reports it to vLLM like any other GET. A GET
        that is still running when the wait times out stays tracked, and
        query_finished_task polls it.
        """
        if task_ids is None:
            task_ids = self.get_tasks
        task_ids = [task_id for task_id in task_ids
                    if task_id in self.get_tasks and task_id not in self.sync_get_responses]
        if not task_ids:
            return
        responses = self.flexkv_manager.wait(task_ids=task_ids) or {}
        for task_id, response in responses.items():
            if response.status != KVResponseStatus.TIMEOUT:
                self.sync_get_responses[task_id] = response

    ####################
    #### Put Method ####
    ####################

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
        self._forget_prefetch(request.request_id)
        self.failed_load_req_ids.discard(request.request_id)
        self.requests.pop(request.request_id, None)
        snapshots = self.pending_snapshots.pop(request.request_id, [])
        keep = []
        if request.get_finished_reason() in (FinishReason.STOP, FinishReason.LENGTH):
            done = [s for s in snapshots if s.end <= _processed_tokens(request)]
            keep = [s for s in done if s.launch] + [s for s in done if not s.launch][-1:]
            for snapshot in keep:
                snapshot.launch = True
        for snapshot in snapshots:
            if snapshot not in keep:
                self._unpin(snapshot)
        if keep:
            self.pending_snapshots[request.request_id] = keep
        if request.request_id in self.failed_loads_unreported:
            # Its blocks hold no KV; vLLM frees them once the failed load's
            # report arrives.
            return False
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
        if num_tokens_to_put == 0 or any(s.end >= num_tokens_to_put for s in keep):
            # A window snapshot stores this prefix too, its blocks pinned.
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
            swa=False,
            **self._block_hashes(request, num_tokens_to_put),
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

    def plan_snapshots(self, scheduler_output: "SchedulerOutput") -> None:
        """Snapshot the sliding-window groups of each request at the block
        boundary this step's KV reaches: its prompt's last one; with
        ``swa.interval``, the last multiple of the interval inside a prefill
        chunk; and every block boundary in decode, stored at multiples of the
        interval and otherwise only where the request ends (request_finished).
        Pin the blocks the PUT reads, which vLLM frees as the window moves on,
        until the PUT launched once the step is processed (launch_ready_snapshots)
        lands or a deeper processed window supersedes them."""
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if self.swa is None or self.block_pool is None or block_state is None:
            return
        cached = scheduler_output.scheduled_cached_reqs
        scheduled = [(req.req_id, req.num_computed_tokens)
                     for req in scheduler_output.scheduled_new_reqs]
        scheduled += zip(cached.req_ids, cached.num_computed_tokens, strict=True)
        interval = self.swa.interval
        for req_id, num_computed in scheduled:
            request = self.requests.get(req_id)
            if request is None:
                continue
            num_prompt = request.num_prompt_tokens
            stop = num_computed + scheduler_output.num_scheduled_tokens[req_id]
            end = stop // self.block_size * self.block_size
            if num_computed < num_prompt <= stop:
                end, launch = (num_prompt - 1) // self.block_size * self.block_size, True
            elif num_prompt <= num_computed < end:
                launch = bool(interval) and end % interval == 0
            elif interval and num_computed < stop // interval * interval:
                end, launch = stop // interval * interval, True
            else:
                continue
            snapshots = self.pending_snapshots.get(req_id, [])
            block_ids = block_state.get_block_ids(req_id)
            swa_slot_mapping = (None if block_ids is None or end < self.swa.window_tokens
                                or any(s.end == end for s in snapshots)
                                else self._swa_slot_mapping(block_ids, end))
            if swa_slot_mapping is None:
                continue
            snapshot = WindowSnapshot(request, end,
                                      list(block_ids[self.group_id][:end // self.block_size]),
                                      swa_slot_mapping, launch)
            self.block_pool.touch([self.block_pool.blocks[i] for i in self._pinned(snapshot)])
            self.pending_snapshots[req_id] = self._supersede(snapshots + [snapshot])

    def _supersede(self, snapshots: list[WindowSnapshot]) -> list[WindowSnapshot]:
        """Drop the windows a request might end at below its deepest processed one."""
        processed = _processed_tokens(snapshots[0].request)
        deepest = max((s.end for s in snapshots if s.end <= processed), default=0)
        kept = [s for s in snapshots if s.launch or s.end >= deepest]
        for snapshot in snapshots:
            if snapshot not in kept:
                self._unpin(snapshot)
        return kept

    def launch_ready_snapshots(self) -> None:
        ready = []
        for req_id, snapshots in list(self.pending_snapshots.items()):
            processed = _processed_tokens(snapshots[0].request)
            launching = [s for s in snapshots if s.launch and s.end <= processed]
            if not launching:
                continue
            kept = [s for s in snapshots if s not in launching]
            if kept:
                self.pending_snapshots[req_id] = kept
            else:
                del self.pending_snapshots[req_id]
            for snapshot in launching:
                request, end = snapshot.request, snapshot.end
                snapshot.task_id, unmatched_mask = self.flexkv_manager.put_match(
                    token_ids=np.asarray(request.all_token_ids[:end], dtype=np.int64),
                    namespace=self._extract_namespace(request),
                    swa=True,
                    **self._block_hashes(request, end),
                )
                num_unmatched = int(np.count_nonzero(unmatched_mask))
                if num_unmatched:
                    ready.append((snapshot, snapshot.block_ids[(end - num_unmatched) // self.block_size:]))
                else:
                    self.flexkv_manager.cancel(task_ids=[snapshot.task_id])
                    self._unpin(snapshot)
        if not ready:
            return
        launched = self.flexkv_manager.launch(
            task_ids=[snapshot.task_id for snapshot, _ in ready],
            slot_mappings=[np.array(ids, dtype=np.int64).repeat(self.block_size) * self.block_size
                           for _, ids in ready],
            swa_slot_mappings=[snapshot.swa_slot_mapping for snapshot, _ in ready],
            as_batch=self.enable_batch and len(ready) > 1)
        snapshots = [snapshot for snapshot, _ in ready]
        if len(launched) == len(snapshots):
            for task_id, snapshot in zip(launched, snapshots, strict=True):
                self.running_snapshots[task_id] = [snapshot]
        elif len(launched) == 1:
            self.running_snapshots[launched[0]] = snapshots
        else:
            for snapshot in snapshots:
                self._unpin(snapshot)

    def _pinned(self, snapshot: WindowSnapshot) -> list[int]:
        return snapshot.block_ids + (snapshot.swa_slot_mapping[::self.block_size]
                                     // self.block_size).tolist()

    def _unpin(self, snapshot: WindowSnapshot) -> None:
        self.block_pool.free_blocks(
            self.block_pool.blocks[i] for i in reversed(self._pinned(snapshot)))

    def cancel_tasks(self) -> None:
        """
        Cancel tasks in self.cancel_tasks.
        Call before launch_tasks() to delete req_id in self.req_id_to_task_dict
        """
        # TODO: check if this method is inproc.
        if len(self.tasks_to_cancel) == 0:
            return
        for task in self.tasks_to_cancel.values():
            del self.req_id_to_task_dict[task.request.request_id]
            logger.info(f"FlexKV Cancel task: {task}")
        self.flexkv_manager.cancel(task_ids=list(self.tasks_to_cancel.keys()))
        self.tasks_to_cancel.clear()

    def keep_loads_from_zeroing(self, scheduler_output: "SchedulerOutput") -> None:
        """Take the blocks this step's layer-wise GETs write out of vLLM's zeroing.

        vLLM zeroes a step's new blocks in the worker when the cache mixes
        precisions (e.g. DeepSeek-V4.1), while the GET's H2D launched here is
        already writing them. ``KVConnectorBase_V1.build_connector_meta`` lets
        a synchronous reader keep the blocks it overwrites whole out of
        ``new_block_ids_to_zero`` if it completes those loads before they are
        read and fails the step when a load fails. A GET writes every page of
        its blocks; every layer waits for its load before reading them
        (``use_layerwise`` refuses an attention that does not); and a layer is
        signalled only once its H2D has landed, so a GET that fails leaves the
        layers it did not land unsignalled: the first wait on one raises after
        ``FLEXKV_LAYERWISE_WAIT_TIMEOUT_S`` and fails the step, instead of
        letting it compute on blocks that were neither loaded nor zeroed.
        """
        zero = getattr(scheduler_output, "new_block_ids_to_zero", None)
        if not zero or not self.enable_layerwise_transfer:
            return
        loaded = set()
        for task in self.tasks_to_launch.values():
            if isinstance(task, FlexKVGetTask):
                loaded.update(task.block_ids)
                if task.swa_slot_mapping is not None:
                    loaded.update((task.swa_slot_mapping[::self.block_size]
                                   // self.block_size).tolist())
        if loaded:
            scheduler_output.new_block_ids_to_zero = [
                block_id for block_id in zero if block_id not in loaded
            ]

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
        get_swa_slot_mappings: list[Optional[np.ndarray]] = []
        get_tasks_to_launch: list[FlexKVGetTask] = []
        put_task_ids: list[int] = []
        put_slot_mappings: list[np.ndarray] = []
        put_tasks_to_launch: list[FlexKVPutTask] = []

        for task_id, task in self.tasks_to_launch.items():
            task.task_launch_time = task_launch_time
            if isinstance(task, FlexKVGetTask):
                get_task_ids.append(task_id)
                get_slot_mappings.append(task.slot_mapping)
                get_swa_slot_mappings.append(task.swa_slot_mapping)
                get_tasks_to_launch.append(task)
            else:
                put_task_ids.append(task_id)
                put_slot_mappings.append(task.slot_mapping)
                put_tasks_to_launch.append(task)
        if get_task_ids:
            layerwise_metadata = self.layerwise_steps.build_metadata(True)
            layerwise_launch = self.layerwise_steps.launch_kwargs(
                layerwise_metadata)
            launched_get_task_ids = self.flexkv_manager.launch(task_ids=get_task_ids,
                                       slot_mappings=get_slot_mappings,
                                       swa_slot_mappings=get_swa_slot_mappings,
                                       as_batch=(
                                           bool(layerwise_launch["as_batch"])
                                           or (self.enable_batch
                                               and len(get_task_ids) > 1)),
                                       layerwise_transfer=bool(
                                           layerwise_launch[
                                               "layerwise_transfer"]),
                                       counter_id=int(
                                           layerwise_launch["counter_id"]))
            if len(launched_get_task_ids) == 1 and len(get_tasks_to_launch) > 1:
                self.get_tasks[launched_get_task_ids[0]] = get_tasks_to_launch
            elif len(launched_get_task_ids) == len(get_tasks_to_launch):
                for launched_task_id, task in zip(
                    launched_get_task_ids, get_tasks_to_launch, strict=True
                ):
                    self.get_tasks[launched_task_id] = [task]
            else:
                raise ValueError("KVTaskManager returned unexpected number of launched get task ids.")
        if put_task_ids:
            launched_put_task_ids = self.flexkv_manager.launch(task_ids=put_task_ids,
                                       slot_mappings=put_slot_mappings,
                                       as_batch=self.enable_batch and len(put_task_ids) > 1)
            if len(launched_put_task_ids) == 1 and len(put_tasks_to_launch) > 1:
                self.put_tasks[launched_put_task_ids[0]] = put_tasks_to_launch
            elif len(launched_put_task_ids) == len(put_tasks_to_launch):
                for launched_task_id, task in zip(
                    launched_put_task_ids, put_tasks_to_launch, strict=True
                ):
                    self.put_tasks[launched_task_id] = [task]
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
        if len(self.req_id_to_task_dict) == 0 and not self.running_snapshots:
            if self.flexkv_manager.has_running_graphs():
                self.flexkv_manager.try_wait([])
            return set(), set()
        # logger.debug(f"unfinished task: {self.req_id_to_task_dict}")
        sync_get_responses, self.sync_get_responses = self.sync_get_responses, {}
        task_ids = [task_id for task_id in (list(self.get_tasks.keys()) + list(self.put_tasks.keys())
                                            + list(self.running_snapshots))
                    if task_id not in sync_get_responses]
        responses_from_manager = dict(self.flexkv_manager.try_wait(task_ids))
        responses_from_manager.update(sync_get_responses)
        task_finished_time = time.perf_counter()
        # responses_to_return: list[FlexKVResponse] = []
        finished_sending = set()
        finished_recving = set()
        num_failed_tasks = 0
        for task_id, response in responses_from_manager.items():
            success = (response.status == KVResponseStatus.SUCCESS)
            snapshots = self.running_snapshots.pop(task_id, None)
            if snapshots is not None:
                for snapshot in snapshots:
                    self._unpin(snapshot)
                if not success:
                    logger.warning(
                        "FlexKV window snapshots of "
                        f"{[s.request.request_id for s in snapshots]} failed, "
                        f"status: {response.status}")
                continue
            if task_id in self.get_tasks:
                tasks = self.get_tasks.pop(task_id)
                if not self.enable_layerwise_transfer:
                    req_ids = {task.request.request_id for task in tasks}
                    if success or not self.report_failed_loads:
                        finished_recving |= req_ids
                    else:
                        self.failed_loads_to_send |= req_ids
                        self.failed_loads_unreported |= req_ids
                        self.failed_load_req_ids |= req_ids
            else:
                tasks = self.put_tasks.pop(task_id)
                finished_sending.update(task.request.request_id for task in tasks)
            for task in tasks:
                del self.req_id_to_task_dict[task.request.request_id]
                task.task_finished_time = task_finished_time
                if not success:
                    logger.error(f"{task} failed, status: {response.status}.")
                    num_failed_tasks += 1
                # responses_to_return.append(FlexKVResponse(task_id=task_id, task_type=task.task_type,
                #                                             request=task.request, success=success))
                deferred = self.deferred_layerwise_puts.pop(
                    task.request.request_id, None)
                if deferred is not None:
                    request, block_ids = deferred
                    if (not success
                            or not self.request_finished(request, block_ids)):
                        # No PUT was needed (or the request ended abnormally);
                        # release the blocks that vLLM deferred for the GET.
                        finished_sending.add(request.request_id)
        self.flexkv_stats.record_faild(num_failed_requests=num_failed_tasks)
        return finished_sending, finished_recving

    def take_failed_loads(self) -> frozenset[str]:
        """The failed loads for this step's connector metadata, each sent once:
        vLLM fails on a request reported received twice."""
        failed = frozenset(self.failed_loads_to_send)
        self.failed_loads_to_send.clear()
        return failed

    def failed_loads_reported(self, req_ids: set[str]) -> None:
        """The workers reported these failed loads to vLLM."""
        self.failed_loads_unreported -= req_ids

    def handle_preemptions(self, preempted_req_ids: set[str]):
        """
        Handle preempted requests.
        Cancel pending tasks for preempted requests to avoid unnecessary transfers
        and potential race conditions with block reuse.
        """
        for req_id in preempted_req_ids:
            for snapshot in self.pending_snapshots.pop(req_id, []):
                self._unpin(snapshot)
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
                del self.req_id_to_task_dict[task.request.request_id]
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
        forward_context: Optional[dict] = None,
    ):
        from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV

        # vLLM's layers by name, to check that attention waits per layer
        self._forward_context = forward_context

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

        group = self.flexkv_config.vllm_kv_group
        if group is not None and group.layer_names:
            self._register_layer_groups(kv_caches, group, resume)
            logger.info("Finish register kv_caches")
            self._registered_kv_caches = dict(kv_caches)
            return
        swa_registration = self._swa_registration(kv_caches, group)
        if group is not None:
            # Under vLLM's hybrid KV cache manager the caches of every group
            # arrive here; FlexKV stores one of them.
            names = set(group.cache_layer_names)
            kv_caches = {
                name: tensor for name, tensor in kv_caches.items()
                if name in names
            }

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
                **swa_registration,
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
                **swa_registration,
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

    def _register_layer_groups(
        self, kv_caches: dict[str, torch.Tensor], group: VllmKVGroup,
        resume: bool,
    ) -> None:
        """Register the GPU caches of a vLLM KV cache group with mixed page sizes
        (e.g. DeepSeek-V4.1) by ``model_config.layer_groups``: layer group
        ``g`` gets ``group.group_layer_names[g]``, one tensor per layer.

        FlexKV moves each page as opaque bytes, padding included: block ``b``
        of a cache is the page at ``data_ptr() + b * stride(0)``, where vLLM's
        ``[B, H, N, C]`` view makes ``stride(0)`` the whole packed block in
        BLHNC and one page in LBHNC. A view vLLM split into kernel blocks has
        several rows per block, back to back, so a block is still one page.
        """
        model_config = self.flexkv_config.model_config
        if self.enable_layerwise_transfer:
            self._start_layerwise_eventfd_sender(group.layer_names)

        gpu_layouts, handles_per_group = [], []
        for spec, names in zip(model_config.layer_groups,
                               group.group_layer_names, strict=True):
            tensors = [kv_caches[name] for name in names]
            for name, tensor in zip(names, tensors):
                rows, rest = divmod(tensor.shape[0], group.num_blocks)
                block_stride = tensor.stride(0) * tensor.element_size() * rows
                if (rest or not rows or block_stride < spec.head_size
                        or (rows > 1 and block_stride != spec.head_size)):
                    raise ValueError(
                        f"KV cache {name}: shape={tuple(tensor.shape)} with a "
                        f"{block_stride} B block stride does not hold "
                        f"{group.num_blocks} blocks of {spec.head_size} B")
            heads = tensors[0].shape[1]
            # One head when padding keeps the page from splitting into H heads.
            num_head = heads if spec.head_size % heads == 0 else 1
            gpu_layouts.append(KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(names),
                num_block=group.num_blocks,
                tokens_per_block=1,
                num_head=num_head,
                head_size=spec.head_size // num_head,
                kv_dim=model_config.kv_dim,
                num_kv_heads=(1 if group.kv_shared_across_ranks
                              else num_head * model_config.tp_size),
            ))
            handles_per_group.append(tensors)

        self.tp_client.register_to_server(
            kv_caches=[t for tensors in handles_per_group for t in tensors],
            kv_layout=KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=model_config.num_layers,
                num_block=group.num_blocks,
                tokens_per_block=1,
                num_head=gpu_layouts[0].num_head,
                head_size=model_config.head_size // gpu_layouts[0].num_head,
                kv_dim=model_config.kv_dim,
                num_kv_heads=gpu_layouts[0].num_kv_heads,
            ),
            layer_groups=model_config.layer_groups,
            gpu_layouts=gpu_layouts,
            handles_per_group=handles_per_group,
            resume=resume,
            **self._swa_registration(kv_caches, group),
        )

    def _swa_registration(
        self, kv_caches: dict[str, torch.Tensor], group: VllmKVGroup,
    ) -> dict:
        """The KV cache as SWA pages, one per vLLM block in each of its
        regions: a sliding-window group's window blocks are pages of it."""
        swa = group.swa if group is not None else None
        if swa is None:
            return {}
        regions = []
        for name in swa.region_layer_names:
            view = kv_caches[name]
            storage = view.untyped_storage()
            base = view.storage_offset() * view.element_size()
            if base + group.num_blocks * swa.block_bytes > storage.nbytes():
                raise ValueError(
                    f"KV cache {name} does not start {group.num_blocks} "
                    f"blocks of {swa.block_bytes} B")
            regions.append(torch.empty(0, dtype=torch.uint8, device=view.device).set_(
                storage, base, (group.num_blocks, swa.block_bytes), (swa.block_bytes, 1)))
        tokens_per_block = self.flexkv_config.cache_config.tokens_per_block
        return {
            "swa_caches": regions,
            "swa_layout": KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(regions),
                num_block=group.num_blocks,
                tokens_per_block=tokens_per_block,
                num_head=1,
                head_size=swa.block_bytes // tokens_per_block,
                kv_dim=1,
                num_kv_heads=1,
            ),
        }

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

        if not _attention_waits_for_layers(self._forward_context, layer_names):
            raise NotImplementedError(
                "use_layerwise needs a model whose attention waits for every "
                "layer it reads (wait_for_layer_load); this one does not. For "
                "DeepSeek-V4.1 or DeepSeek-V3.2/GLM-5 apply the deepseek-v41- or "
                "deepseek-v32-layerwise patch in examples/vllm_adaption/ (on "
                "vLLM main, adapt the 0.33.0 one), otherwise set use_layerwise "
                "to false")
        pool = LayerwiseCounterPool(layer_names)
        swa = self.flexkv_config.vllm_kv_group and self.flexkv_config.vllm_kv_group.swa
        if swa is not None:
            pool.layer_to_index.update(swa.layer_regions)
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
        pool = self.layerwise_counter_pool
        # A layer FlexKV loads nothing for (another KV cache group) has no wait.
        if pool is not None and layer_name in pool.layer_to_index:
            pool.wait(layer_name)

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
            if GLOBAL_CONFIG_FROM_ENV.hash_scheme:
                _check_hash_scheme(vllm_config)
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
                flexkv_config, rank_info, self.enable_layerwise_transfer,
                forward_context=vllm_config.compilation_config.static_forward_context)
        else:
            raise ValueError(f"Unrecognized KVConnectorRole: {role}.")

    def shutdown(self):
        self.connector.shutdown()

    @property
    def requires_kv_delivery(self) -> bool:
        """A dropped save is only a later cache miss."""
        return False

    @classmethod
    def supports_lookahead_block_hashes(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """FlexKV keys a block by its own tokens, not by the ones after it."""
        return False

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: "KVTransferConfig") -> "KVCacheAccess":
        """The transfer engine opens the KV cache through CUDA IPC."""
        from vllm.config.kv_transfer import KVCacheAccess

        return KVCacheAccess.LEGACY_IPC

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> Optional[str]:
        """FlexKV addresses each layer's blocks token-major."""
        return "LBNHC"

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """Layer-wise loads wait for each layer between CUDA graph pieces."""
        return bool(extra_config.get("use_layerwise", False))

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """unregister_kv_caches / restore_kv_caches follow the sleep remap."""
        return True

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

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        if self.role == KVConnectorRole.SCHEDULER:
            self.connector.bind_kv_cache_manager(kv_cache_manager)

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
            metadata = self._step_metadata()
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

        The scheduler side reports every other finished transfer. The failed
        loads this step's metadata carries are reported here as received, so
        that a vLLM wrapper not forwarding get_transfer_results still releases
        them, if only as received.
        """
        return None, (self._failed_loads() or None)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> "KVConnectorTransferResults":
        """Report the failed loads this step's metadata carries as received
        and failed.

        vLLM takes a failed load only from a worker, and per request once a
        model has several KV cache groups. FlexKV sees a GET end on the
        scheduler side, after vLLM has read the step's worker reports, so the
        scheduler side passes the failure here a step later.
        """
        failed = self._failed_loads()
        return KVConnectorTransferResults(
            finished_recving=failed, failed_recving=failed)

    def _failed_loads(self) -> set[str]:
        """The failed loads this step's metadata carries, on a worker."""
        if self.role != KVConnectorRole.WORKER:
            return set()
        metadata = self._step_metadata()
        return set(metadata.failed_recving) if metadata is not None else set()

    def _step_metadata(self) -> Optional[FlexKVConnectorMetadata]:
        """This step's connector metadata. A vLLM wrapper that does not forward
        bind_connector_metadata binds it on itself before delegating."""
        if self._bound_metadata is not None:
            return self._bound_metadata
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        outer_connector = get_kv_transfer_group()
        if not outer_connector.has_connector_metadata():
            return None
        return outer_connector._get_connector_metadata()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """
        Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args: kv_caches:
            dictionary of layer names, kv cache
        """
        self.connector.register_to_server(kv_caches)

    def unregister_kv_caches(self) -> None:
        """Release the transfer engine's mappings of the KV caches before
        vLLM sleeps and frees them."""
        if self.role == KVConnectorRole.WORKER:
            self.connector.before_device_sleep()

    def restore_kv_caches(self) -> None:
        """Register the KV caches again after vLLM wakes up."""
        if self.role == KVConnectorRole.WORKER:
            self.connector.after_device_wake()

    def on_kv_cache_ready(self) -> None:
        """Nothing deferred: register_kv_caches gets the final KV caches, as
        LEGACY_IPC keeps vLLM's extensible KV cache off."""
        pass

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        """Nothing on the worker: the scheduler side handles a preemption in
        build_connector_meta (FlexKVSchedulerConnector.handle_preemptions)."""
        pass

    # ==============================
    # Scheduler-side methods
    # ==============================
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[Optional[int], bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed, or None
            while the request's prefetch is still running.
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

    def on_new_request(self, request: "Request") -> None:
        """Start FlexKV's prefetch of a request as it arrives."""
        if self.role == KVConnectorRole.SCHEDULER:
            self.connector.on_new_request(request)

    def build_connector_meta(
            self, scheduler_output: "SchedulerOutput") -> "KVConnectorMetadata":
        """
        Build the connector metadata for this step.

        This function modifies no field of the scheduler_output but
        new_block_ids_to_zero, which vLLM lets a synchronous reader trim (see
        FlexKVSchedulerConnector.keep_loads_from_zeroing).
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
        self.connector.plan_snapshots(scheduler_output)
        self.connector.keep_loads_from_zeroing(scheduler_output)
        get_task_ids_before = set(self.connector.get_tasks)
        layerwise_metadata = self.connector.launch_tasks()

        # Optional: Synchronous wait for get tasks to ensure data consistency.
        # This is a safety fallback because currently FlexKV worker does not support
        # waiting for tasks in start_load_kv().
        # Only the GETs launched in this step: an older one that outlived its
        # wait is polled by query_finished_task.
        if os.getenv('FLEXKV_SYNC_GET', '0') == '1':
            self.connector.wait_for_all_get_tasks(
                set(self.connector.get_tasks) - get_task_ids_before)

        return FlexKVConnectorMetadata(
            layerwise=layerwise_metadata,
            failed_recving=self.connector.take_failed_loads())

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

        self.connector.launch_ready_snapshots()
        finished_sending, finished_recving = self.connector.query_finished_task()
        # What the workers report as received are the failed loads of an
        # earlier step's metadata (get_transfer_results).
        reported = set(connector_output.finished_recving or ())
        self.connector.failed_loads_reported(reported)
        connector_output.finished_sending = finished_sending
        connector_output.finished_recving = finished_recving | reported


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

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """``request_finished`` under vLLM's hybrid KV cache manager: one block
        id list per KV cache group, of which FlexKV stores one."""
        return self.request_finished(request, block_ids[self.connector.group_id])

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        """The KV cache groups a FlexKV load restores. vLLM keeps an async
        load's blocks of them out of zeroing, and replays the sliding window of
        any group a hit does not restore."""
        swa = self.connector.swa
        return (self.connector.group_id,) + (swa.group_ids if swa is not None else ())

    def has_pending_push_work(self) -> bool:
        """Keep vLLM stepping while a FlexKV graph completes only when polled."""
        if self.role != KVConnectorRole.SCHEDULER:
            return False
        return self.connector.has_pending_work()

    def has_pending_block_frees(self) -> bool:
        """Let vLLM wait for a FlexKV PUT to free blocks instead of preempting."""
        if self.role != KVConnectorRole.SCHEDULER:
            return False
        return self.connector.has_pending_block_frees()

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

        # The counts since the previous step's report: vLLM sums them.
        return _FlexKVConnectorStats(
            data=self.connector.flexkv_stats.take_counts())

    @classmethod
    def build_kv_connector_stats(
        cls, data: Optional[dict[str, Any]] = None
    ) -> Optional["KVConnectorStats"]:
        """FlexKV's stats from the payload vLLM passes the process that logs
        them (see get_kv_connector_stats)."""
        if _FlexKVConnectorStats is None:
            return None
        return _FlexKVConnectorStats(data=dict(data or {}))

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[Any, Any],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        """None yet: FlexKV's stats go to the log (build_kv_connector_stats)."""
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """None: FlexKV reports a failed load per request
        (get_transfer_results), as vLLM refuses block ids once a model has
        several KV cache groups."""
        return set()
