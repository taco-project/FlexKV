"""Wrapper around FlexKV ``KVManager`` for sglang.

The public surface is small (see "Public API" below). The class owns:

* the FlexKV ``KVManager`` (server-client mode when ``dp_size > 1`` or
  multi-instance; in-process otherwise — handled by FlexKV itself);
* the per-rank ``KVTPClient`` that registers this rank's GPU KV cache
  with the FlexKV TransferManager;
* an optional ``FlexKVLayerDoneCounter`` plus the UDS-side handshake
  that wires its eventfds into the FlexKV layerwise transfer worker.

Cross-rank sync uses :class:`FlexKVComm`. Only the **sync leader**
(rank 0 of every PP × CP × TP axis) talks to ``KVManager``; other
ranks block on broadcast / barrier.

Modes:
  * **MP / synchronous** (default): ``retrieve_kv`` fires ``launch``
    and blocks on ``wait`` so the device slots are ready by the time
    sglang's prefill runs.
  * **Layerwise** (``FLEXKV_ENABLE_LAYERWISE_TRANSFER=1``): ``launch``
    is fired with ``layerwise_transfer=True`` and the per-layer hook
    registered via ``register_layer_transfer_counter`` blocks each
    forward layer on its own eventfd.
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import os
import hashlib
import queue
import signal
import socket
import struct
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import nullcontext, suppress
from dataclasses import dataclass, fields, replace
from itertools import count
from threading import Lock, Thread
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple
from weakref import WeakValueDictionary

import numpy as np
import torch
from flexkv.integration.sglang.lookup_metadata import selected_count as _l2_mask_count

from flexkv.integration.sglang.comm import (
    CMD_LAYERWISE,
    FlexKVComm,
    FlexKVLayerDoneCounter,
    FlexKVScatterChannel,
    send_fds,
)

from flexkv.common.block import as_immutable_int64_tokens
from flexkv.common.config import (
    GLOBAL_CONFIG_FROM_ENV,
    LayerGroupSpec,
    MambaPoolConfig,
    configure_mamba_pool,
    recompute_cache_block_counts,
    uses_server_client_mode,
)
from flexkv.common.request import KVLaunchPreDispatchError, KVResponseStatus
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.type import MatchResultAccel, PutTokenRange, PreparedStoreMatch, StoreMatch
from flexkv.integration.config import FlexKVConfig
from flexkv.integration.sglang.direct_l3_publisher import (
    DEFAULT_PAGE_SIZE as _DIRECT_L3_PAGE_SIZE,
    load_mooncake_store_config_and_settings,
    pack_dsv4_indexer_full_pages as _pack_dsv4_indexer_full_pages,
)
from flexkv.prefetch.types import PrefetchTicketAdmission
from flexkv.prefetch.queued import QueuedPrefetchResult
from flexkv.prefetch.recs import RECSPrefetchAdvisor, RECSPrefetchCandidate
from flexkv.prefetch.queued import QueuedPrefetchState

logger = logging.getLogger(__name__)

_SGLANG_REQ_ID_UNSET = object()
_PP_REPLY_SEQUENCE = count(1)
_EMPTY_RECS_DELTA = MappingProxyType({})
_UNAVAILABLE_QUEUED_PREFETCH = QueuedPrefetchState(
    ("unavailable", 0), 0, frozenset(), MappingProxyType({}), circuit_open=True
)
_INFO_STATUSES = {"hit", "miss", "skipped", "success"}
_WARNING_STATUSES = {"cancelled", "failed", "missing", "not_found", "timeout"}
_DEFAULT_STORE_ERROR_COOLDOWN_S = 5.0
_FAIL_OPEN_LOG_INTERVAL_S = 5.0


def _fail_open_on_cache_error() -> bool:
    """Return True when FlexKV should fail open (recompute on GPU) on cache faults."""
    return os.getenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _store_error_cooldown_s() -> float:
    raw = os.getenv("FLEXKV_STORE_ERROR_COOLDOWN_S")
    if raw is None or not raw.strip():
        return _DEFAULT_STORE_ERROR_COOLDOWN_S
    return max(0.0, float(raw.strip()))

_RECS_TRACE_KEYS = ("ts", "mono_ts", "bw_eff_mbps", "reserved_mb", "tail_excess_ms",
                    "stall_ewma", "stalled_chunks", "gpu_queue_wait_ms", "pd_inflight_mb", "pd_stall_ms", "decisions")
_RECS_DECISION_KEYS = ("rid", "total_tokens", "local_ready_tokens", "remaining_l3_tokens",
                       "should_wait", "should_seal_fallback", "effective_cached_tokens", "cap_end_tokens",
                       "etc_fetch_ms", "etc_recompute_ms")


def _recs_trace_writer(path, records, status):
    """Perform all serialization and file I/O away from the scheduler."""
    try:
        with open(path, "a", encoding="utf-8") as stream:
            count = 0
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    record = records.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    record = None
                if record is not None:
                    def clean(value):
                        return None if isinstance(value, float) and not math.isfinite(value) else value

                    *values, decisions = record
                    values = [clean(value) for value in values]
                    values.append([
                        dict(zip(_RECS_DECISION_KEYS, map(clean, item), strict=True))
                        for item in decisions
                    ])
                    row = dict(zip(_RECS_TRACE_KEYS, values, strict=True))
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    count += 1
                if count >= 32 or time.monotonic() >= deadline:
                    if count:
                        stream.flush()
                        count = 0
                    deadline = time.monotonic() + 0.5
    except Exception:
        status[0] = False
        logger.exception("RECS trace writer failed for %s", path)


def _dsv4_layer_group_specs(groups) -> List[LayerGroupSpec]:
    specs = []
    for group in groups:
        sample = group["buffers"][0]
        sub_page_size = group["sub_page_size"]
        if sample.shape[1] % sub_page_size != 0:
            raise RuntimeError(
                f"FlexKV DSv4 group {group['name']!r} has page bytes "
                f"{sample.shape[1]} not divisible by {sub_page_size}"
            )
        specs.append(
            LayerGroupSpec(
                num_layers=len(group["layer_ids"]),
                num_kv_heads=1,
                head_size=sample.shape[1] // sub_page_size,
                layer_indices=list(group["layer_ids"]),
                compress_ratio=group["ratio"],
                dtype=group["dtype"],
                tp_replicated=group.get("tp_replicated", False),
            )
        )
    return specs


@dataclass
class _CacheOpContext:
    operation: str
    sglang_req_id: Optional[str]
    start_ns: int
    task_id: int = -1
    mamba_draft_only: bool = False


@dataclass
class _PendingRetrieve:
    """One non-layerwise restore that has been launched but not waited on.

    The synchronous path (`retrieve_kv`) makes the scheduler thread block in
    ``kv_manager.wait`` for the whole H2D, serialised in front of the forward
    that needs the data. That is exactly the blocking handoff the layerwise
    path exists to avoid, and it is why turning layerwise off costs more than
    the copy itself.

    Deferring only the wait, not the launch, is enough to overlap it: the
    scheduler assembles batch N+1 while batch N is still in forward, so a wait
    issued at the batch seal finds the copy already finished. Data safety does
    not depend on the timing -- the destination slots are owned by the restore
    lease from launch until commit, and nothing reads them before the forward.
    """

    rid: str
    task_id: int
    context: _CacheOpContext
    start_ns: int
    slots: int
    swa_slots: int
    transfer_mode: str
    mapping_source: Optional[torch.Tensor] = None
    slot_mapping: Optional[torch.Tensor] = None
    swa_slot_mapping: Optional[torch.Tensor] = None
    mamba_slot_mapping: Optional[np.ndarray] = None
    mamba_draft_gpu_blocks: Optional[np.ndarray] = None
    launch_confirmed: bool = False
    drain_status: Optional[str] = None


@dataclass
class _StoreAdmission:
    """Owned CPU snapshots retained through reservation, launch, and reset."""

    stores: List[dict]
    prepared: list
    contexts: List[_CacheOpContext]
    positions: list
    requests: list
    future: Optional[Future] = None
    matches: Optional[list] = None
    starts: Optional[list] = None
    asynchronous: bool = False
    launch_started: bool = False
    resetting: bool = False
    result: Optional[List[int]] = None
    error: str = ""
    local_error: str = ""
    retain_slots: bool = False
    reset: bool = False


@dataclass
class _PreparedLayerwiseLoad:
    task_id: int
    producer_id: int
    slot_mapping: torch.Tensor
    swa_slot_mapping: Optional[torch.Tensor]
    context: _CacheOpContext
    start_ns: int
    rid: Optional[str] = None


class LayerwiseLoadRolledBack(RuntimeError):
    """Every rank rolled back these requests before any DMA was dispatched."""

    def __init__(self, reason: str, request_ids: Tuple[str, ...]) -> None:
        super().__init__(reason)
        self.request_ids = request_ids


@dataclass(frozen=True)
class _IndexerBufferGroup:
    """Physical Index-K buffers and their positions in the Full attention pool."""

    buffers: Tuple[torch.Tensor, ...]
    layer_indices: Tuple[int, ...]
    logical_layer_count: int


class PPStageRegistration(NamedTuple):
    """Metadata only, in PP rank order; only the last stage owns a draft."""
    full_specs: list[LayerGroupSpec]
    state_specs: list[LayerGroupSpec]
    stage_layers: int
    fingerprint: str | None = None
    draft_layers: int = 0
    tail_pages: int = 0
    draft_ring: bool = False
    weight_digests: tuple[str | None, str | None] | None = None
    full_formats: tuple = ()
    state_formats: tuple = ()


def _status_value(response: Any) -> str:
    status = getattr(response, "status", None)
    value = getattr(status, "value", status)
    return str(value).lower() if value is not None else "missing"


def _is_terminal_status(status: str) -> bool:
    return status in {"success", "failed", "cancelled", "not_found"}


class FlexKVHostReleaseShim:
    """HiCache-compatible host-release hook for ``release_host_resources``.

    Scheduler already does::

        host_pool = getattr(tree_cache, "token_to_kv_pool_host", None)
        if host_pool is not None:
            host_pool.destroy()

    FlexKV has no local pinned HostKVCache; ``destroy()`` forwards to
    ``FlexKVConnector.shutdown()`` so unpin stays on that same path.
    """

    def __init__(self, connector: FlexKVConnector) -> None:
        self._connector = connector

    def destroy(self) -> None:
        print(
            f"[FLEXKV] HostReleaseShim.destroy begin {self._connector._label}",
            flush=True,
        )
        self._connector.shutdown()
        print(
            f"[FLEXKV] HostReleaseShim.destroy done {self._connector._label}",
            flush=True,
        )


@dataclass
class StoreKVRequest:
    """One producer-ready writeback; ownership and completion stay per rid."""

    rid: str
    token_ids: Sequence[int]
    kv_indices: torch.Tensor
    sglang_req_id: Any = _SGLANG_REQ_ID_UNSET
    namespace: Optional[List[str]] = None
    swa_indices: Optional[torch.Tensor] = None


@dataclass
class _StoreLaunch:
    start: dict
    context: _CacheOpContext
    slots: torch.Tensor
    swa_slots: Optional[torch.Tensor]


class _AdmissionPrefixWindow:
    """One scheduler scan; only the leader predicts read-only queries."""

    def __init__(self, connector, candidates_after):
        self.connector = connector
        self.candidates_after = candidates_after
        self.hints = {}

    def peek(self, handle, query):
        # All ranks consume one result for each actual lookup, including a hint hit.
        return self.connector.peek_cpu_prefix_batch([query], admission_window=self, request_handle=handle)[0]

    def observe_on_leader(self, handle, query):
        if handle in self.hints:
            saved = self.hints.pop(handle)
            if saved is not None:
                tokens, begin, end, namespace = query[:4]
                previous, hit = saved
                expected_namespace = None if namespace is None else tuple(namespace)
                if previous[1:] == (begin, end, expected_namespace) and np.array_equal(previous[0], tokens):
                    return hit
            # A negative, unknown or changed hint must be read again at admission.
            return self.connector._observe_cpu_prefix_batch([query])["hits"][0]

        # The scan advanced beyond the last small window. Forget skipped entries
        # to bound retained token snapshots even when many candidates conflict.
        self.hints.clear()
        try:
            extras = list(self.candidates_after(handle))
        except Exception:
            # Invalid speculative input must not suppress a valid actual lookup.
            extras = []
        queries = [query, *(spec for _, spec in extras)]
        hits = self.connector._observe_cpu_prefix_batch(queries)["hits"]
        for (candidate, spec), hit in zip(extras, hits[1:], strict=False):
            self.hints[candidate] = None
            if hit is not None and hit > 0:
                tokens, begin, end, namespace = spec[:4]
                # A later mutation must invalidate the observation even when the handle is unchanged.
                snapshot = (
                    np.array(tokens, dtype=np.int64, copy=True),
                    begin,
                    end,
                    None if namespace is None else tuple(namespace),
                )
                self.hints[candidate] = (snapshot, hit)
        if extras and hits[0] is None:
            return self.connector._observe_cpu_prefix_batch([query])["hits"][0]
        return hits[0]


class FlexKVConnector:
    """A FlexKV-side façade used by :class:`FlexKVRadixCache`.

    This class manages connection lifecycle and provides a small,
    sgl-friendly contract over FlexKV's task-based API:

      * ``lookup_kv`` — page-aligned hit count + a held task id.
      * ``retrieve_kv`` — synchronous load (launch + wait).
      * ``start_load_kv_layerwise`` — layerwise async load.
      * ``store_kv`` — page-aligned write back.
      * ``check_completed_stores`` — drain async store completions.
      * ``prefetch_async`` / ``check_prefetch_progress`` /
        ``pop_prefetch_loaded_tokens`` / ``cancel_prefetch`` —
        opportunistic SSD/Remote → CPU staging (wired from the scheduler
        when ``--enable-flexkv`` is set).
      * ``release_pending`` — cancel a held task whose load won't run.
      * ``reset`` / ``shutdown``.
    """

    supports_native_l2_optimizations = True
    supports_draft_cache = True
    supports_mamba_draft_cache = True
    supports_pp_mamba_draft_cache = True
    supports_pp_mamba_draft_ring = True
    _arrival_lookup_enabled = False
    supports_deferred_prefetch_release = True
    supports_recs_prefill_chunk_tokens = True
    supports_queued_prefetch_error_fail_open = True
    PREFETCH_SESSION_CAPACITY_EXHAUSTED = -2
    _chunked_namespace_supported = True
    _restore_retry_at = 0.0
    _server_client_mode = False
    _deferred_restore_mode_error = (
        "Deferred layerwise restore requires an in-process FlexKV engine. "
        "Set FLEXKV_BATCH_LAYERWISE_RESTORE=0 for server-client mode."
    )

    @property
    def has_mamba(self) -> bool:
        mamba_cfg = getattr(getattr(self, "cache_config", None), "mamba", None)
        return bool(getattr(self, "_mamba_state_groups", ())) or bool(
            mamba_cfg is not None and mamba_cfg.enabled
        )

    @property
    def has_mamba_draft_tail(self) -> bool:
        return getattr(self, "_mamba_draft_tail_pages", 0) > 0

    @property
    def supports_cache_namespace(self) -> bool:
        """All enabled lookup/store/prefetch paths accept ``namespace``.

        A chunked-prefetch connector must opt in separately after forwarding
        the namespace through every chunk and its session identity.
        """
        return not getattr(self, "_chunked_prefetch", False) or getattr(
            self, "_chunked_namespace_supported", False
        ) is True

    def __init__(
        self,
        *,
        sgl_model_config: Any,
        server_args: Any,
        page_size: int,
        kvcache: Any,
        tp_rank: int,
        dp_rank: Optional[int],
        pp_rank: int,
        attn_cp_rank: int,
        pp_group: Any = None,
        attn_tp_group: Any = None,
        attn_cp_group: Any = None,
        state_groups: Optional[List[Dict[str, Any]]] = None,
        attention_layer_ids: Optional[List[int]] = None,
        draft_kv_pools: Tuple[Any, ...] = (),
        pp_mamba_draft_cache: bool = False,
        mamba_identity_settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._pp_mamba_draft_cache = pp_mamba_draft_cache
        self.mamba_identity_settings = mamba_identity_settings
        self.page_size = int(page_size)
        self._mamba_state_groups = list(state_groups or ())
        self._attention_layer_ids = attention_layer_ids
        self._mamba_registration = {}
        self._pending_retrieves = []
        self._prefetch_admissions = {}
        self._admission_observation = True
        self._layerwise_load_tasks = {}
        self._layerwise_load_status = {}

        # 1. Resolve FlexKV config from env + sglang server args.
        self.flexkv_config = FlexKVConfig.from_env()
        self.rank_info = self.flexkv_config.post_init_from_sglang_config(
            sglang_config=sgl_model_config,
            server_args=server_args,
            page_size=self.page_size,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank if dp_rank is not None else 0,
            attn_cp_rank=attn_cp_rank,
        )
        self.model_config = self.flexkv_config.model_config
        self.cache_config = self.flexkv_config.cache_config
        self.enable_layerwise = bool(int(os.environ.get("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "0")))
        self.defer_retrieve_wait = (not self.enable_layerwise and
                                    os.getenv("FLEXKV_RESTORE_DEFER_WAIT", "0") == "1")
        self._server_client_mode = uses_server_client_mode(self.model_config)
        if (
            self._server_client_mode
            and self.enable_layerwise
            and attention_layer_ids is None
            and os.getenv("FLEXKV_BATCH_LAYERWISE_RESTORE", "1") == "1"
        ):
            raise ValueError(self._deferred_restore_mode_error)
        self._chunked_prefetch = bool(self.cache_config.enable_chunked_prefetch)
        if self._chunked_prefetch:
            from flexkv.prefetch.types import PrefetchOptions
            opts = dict(self.cache_config.prefetch_options or {})
            opts.setdefault(
                "policy",
                getattr(server_args, "hicache_storage_prefetch_policy", "wait_complete"),
            )
            # The scheduler can recompute while the coordinator keeps the
            # in-flight destination pages reserved until RDMA completion.
            if opts["policy"] in ("timeout", "dynamic_etc", "best_effort"):
                opts.setdefault("fallback_on_timeout", True)
            self._chunked_prefetch_options = PrefetchOptions(**opts)
            self._chunked_prefetch_options.validate()
            self.cache_config.prefetch_options = opts
            # wait_complete needs the original whole-task path. Disable the
            # chunk runtime before KVManager is created, including its threads.
            if self._chunked_prefetch_options.policy == "wait_complete":
                self._chunked_prefetch = False
                self.cache_config.enable_chunked_prefetch = False
        self._prefetch_sessions = {}
        self._prefetch_result_sessions = {}
        self._prefetch_loaded_spans = {}
        self._queued_prefetch_enabled = False
        self._queued_prefetch_retained_jobs: OrderedDict[str, int] = OrderedDict()
        self._queued_prefetch_known_jobs: OrderedDict[str, int] = OrderedDict()
        self._queued_prefetch_evicted_leases = 0
        self._prepared_prefix_lock = Lock()
        self._label = f"[model_config={self.model_config}, rank_info={self.rank_info}]"

        # 2. Cross-rank sync context.
        world_rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        self._sync_ctx = FlexKVComm(
            rank_info=self.rank_info,
            world_rank=world_rank,
            pp_group=pp_group,
            attn_tp_group=attn_tp_group,
            attn_cp_group=attn_cp_group,
            enable_collective_sync=GLOBAL_CONFIG_FROM_ENV.enable_collective_sync,
        )
        # Master switch: FLEXKV_ENABLE_COLLECTIVE_SYNC=0 disables all
        # cross-rank scatter/barrier/all_reduce. Every rank then acts
        # independently (TP-only deployments that share one FlexKV
        # instance per rank do not need collective sync).
        if not GLOBAL_CONFIG_FROM_ENV.enable_collective_sync:
            logger.info(
                "[FlexKV] Collective sync disabled "
                "(FLEXKV_ENABLE_COLLECTIVE_SYNC=0): "
                "scatter/barrier/all_reduce are skipped."
            )

        # 3. Align block counts across all ranks (MIN reduce) so each
        # rank's KVManager registers compatible sizes.
        for attr in ("num_cpu_blocks", "num_ssd_blocks", "num_remote_blocks"):
            orig = getattr(self.cache_config, attr, None)
            if orig is None or orig <= 0:
                continue
            aligned = self._sync_ctx.all_reduce_min(int(orig))
            if aligned != orig:
                logger.info(
                    "[FlexKV] Block count MIN alignment '%s': %d -> %d",
                    attr,
                    orig,
                    aligned,
                )
            setattr(self.cache_config, attr, aligned)

        # 4. Extract GPU buffers. DeepSeek V4 uses heterogeneous compressed
        # pools and is registered through FlexKV's multi-group API; regular
        # MLA/MHA models keep the single-layout path.
        self._kvcache = kvcache
        self._swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)
        self._is_dsv4 = (hasattr(kvcache, "compression_ratios") and
                          (hasattr(kvcache, "kv_pools") or hasattr(kvcache, "c4_kv_pool")))
        self._dsv4_layer_groups: List[Dict[str, Any]] = []
        self._dsv4_state_groups: List[Dict[str, Any]] = []
        self._draft_cache_plan = None
        self._draft_kv_pools = tuple(draft_kv_pools)
        self.cache_format_namespace = None
        self._deduplicate_indexer_group = os.getenv(
            "FLEXKV_DEDUP_INDEXER_GROUP", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._layer_split_registration = None
        if getattr(kvcache, "layer_shard_enabled", False):
            from flexkv.integration.sglang.layer_split import build_layer_split_registration

            self._layer_split_registration = build_layer_split_registration(
                kvcache, self.rank_info, self.cache_config, self.page_size
            )
        self._resolve_dsv4_swa_geometry()
        attention_pool = getattr(kvcache, "full_kv_pool", kvcache) if attention_layer_ids is not None else kvcache
        kv_caches, indexer_group = self._resolve_kv_buffers(attention_pool)

        if self.has_mamba or self._pp_mamba_draft_cache:
            if self._pp_mamba_draft_cache:
                self._validate_pp_mamba_draft_cache()
            plan_error = None
            if self._draft_kv_pools:
                try:
                    self._draft_cache_plan = self._build_local_draft_cache_plan(server_args, indexer_group)
                except (AttributeError, ValueError, RuntimeError) as exc:
                    if not self._pp_mamba_draft_cache:
                        raise
                    plan_error = exc
            if self._pp_mamba_draft_cache:
                fingerprint = self._draft_cache_plan.fingerprint if self._draft_cache_plan is not None else "0" * 64
                words = [int(fingerprint[i:i + 8], 16) for i in range(0, len(fingerprint), 8)]
                words.append(int(self._draft_cache_plan is not None and self._draft_cache_plan.mamba_draft_ring))
                low, high = self._sync_ctx.all_reduce_minmax_values(words, skip_pp=True)
                if not self._sync_ctx.all_reduce_min(int(plan_error is None and low == high)):
                    raise ValueError("Invalid or inconsistent FlexKV PP tail draft cache layout") from plan_error
            if self._draft_cache_plan is not None:
                if not self._pp_mamba_draft_cache:
                    self.cache_format_namespace = "sglang-draft-cache-v1:" + self._draft_cache_plan.fingerprint
                self._dsv4_layer_groups = self._draft_cache_plan.full_groups
                if not self.has_mamba:
                    kv_caches = [buffer for group in self._dsv4_layer_groups for buffer in group["buffers"]]
                    indexer_group = None
                if not self._pp_mamba_draft_cache:
                    model_config = replace(self.model_config,
                        num_layers=self._draft_cache_plan.transfer_layers, layer_groups=None)
                    model_config.freeze()
                    self.model_config = self.flexkv_config.model_config = model_config
                    self.rank_info = replace(self.rank_info, model_config=model_config,
                                             pp_end_layer=self._draft_cache_plan.transfer_layers)
                    self.cache_config._num_layers_per_pp_stage = self._draft_cache_plan.transfer_layers
                if self.cache_config.swa is not None:
                    self.cache_config.swa.num_swa_layers = self._draft_cache_plan.transfer_layers
                    if len(self._draft_cache_plan.swa_groups) > 1:
                        self.cache_config.swa.multi_group = True
                logger.info("[FlexKV] draft cache modes=%s target_layers=%d transfer_layers=%d format=%s",
                            self._draft_cache_plan.modes, self._draft_cache_plan.target_layers,
                            self._draft_cache_plan.transfer_layers, self.cache_format_namespace)
        elif self._draft_kv_pools:
            if self.model_config.pp_size != 1 or self.model_config.kv_dim != 1:
                raise NotImplementedError("FlexKV draft caches currently require PP1 MLA/DeepSeek pools")
            from flexkv.integration.sglang.draft_cache import (
                build_draft_cache_plan, standard_target_groups,
            )
            target_layers = self.rank_info.num_layers_per_pp_stage
            identity = {key: getattr(server_args, key, None) for key in (
                "model_path", "revision", "speculative_algorithm",
                "speculative_draft_model_path", "speculative_draft_model_revision",
                "kv_cache_dtype", "speculative_draft_kv_cache_dtype",
                "tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size",
                "dcp_size", "nnodes", "enable_dp_attention", "speculative_draft_tp_size")}
            if self._layer_split_registration is not None:
                from flexkv.integration.sglang.layer_split import append_layer_split_drafts

                self._layer_split_registration, self._draft_cache_plan = append_layer_split_drafts(
                    self._layer_split_registration, kvcache, self._draft_kv_pools,
                    self.rank_info, self.page_size, identity)
                kv_caches = [buffer for group in self._layer_split_registration.buffers for buffer in group]
            else:
                target_groups = (self._dsv4_layer_groups if self._is_dsv4 else
                                 standard_target_groups(kvcache, self.page_size, target_layers, indexer_group))
                self._draft_cache_plan = build_draft_cache_plan(
                    target_pool=kvcache, draft_pools=self._draft_kv_pools,
                    target_layers=target_layers, page_size=self.page_size,
                    target_groups=target_groups, is_dsv4=self._is_dsv4, identity=identity)
                self._dsv4_layer_groups = self._draft_cache_plan.full_groups
                kv_caches = [buffer for group in self._dsv4_layer_groups for buffer in group["buffers"]]
            self.cache_format_namespace = "sglang-draft-cache-v1:" + self._draft_cache_plan.fingerprint
            indexer_group = None
            model_config = replace(self.model_config,
                num_layers=self._draft_cache_plan.transfer_layers, layer_groups=None)
            model_config.freeze()
            self.model_config = self.flexkv_config.model_config = model_config
            self.rank_info = replace(self.rank_info, model_config=model_config,
                                     pp_end_layer=self._draft_cache_plan.transfer_layers)
            self.cache_config._num_layers_per_pp_stage = self._draft_cache_plan.transfer_layers
            if self.cache_config.swa is not None:
                self.cache_config.swa.num_swa_layers = self._draft_cache_plan.transfer_layers
                if len(self._draft_cache_plan.swa_groups) > 1:
                    self.cache_config.swa.multi_group = True
            logger.info("[FlexKV] draft cache modes=%s target_layers=%d transfer_layers=%d format=%s",
                        self._draft_cache_plan.modes, target_layers,
                        self._draft_cache_plan.transfer_layers, self.cache_format_namespace)
        else:
            self._maybe_bind_dsv4_full_only_namespace(
                kvcache, sgl_model_config, server_args
            )
        if self._swa_kv_pool is not None and self.cache_config.swa is not None:
            buffers = self._swa_kv_pool.kv_buffer
            snapshot_bytes = sum(
                buffer[0].numel() * buffer.element_size() for buffer in buffers
            )
            for group in self._dsv4_state_groups:
                snapshot_bytes += sum(
                    int(group["sub_page_size"]) * buffer[0].numel() * buffer.element_size()
                    for buffer in group["buffers"]
                )
            if getattr(self, "_draft_cache_plan", None) is not None:
                snapshot_bytes += sum(buffer[0].numel() * buffer.element_size()
                    for group in self._draft_cache_plan.swa_groups
                    for buffer in group["buffers"]
                    if not any(buffer is target for target in buffers))
            self.cache_config.swa.snapshot_bytes = snapshot_bytes

        # Heterogeneous groups change the bytes represented by one logical
        # FlexKV block. Recompute CPU/SSD capacities before KVManager starts.
        if attention_layer_ids is not None:
            self._configure_mamba_registration(kv_caches, indexer_group)
            if self._draft_cache_plan is not None:
                kv_caches = [buffer for group in self._dsv4_layer_groups for buffer in group["buffers"]]
        self._apply_layer_groups_for_cache_sizing(kv_caches, indexer_group)
        self._label = f"[model_config={self.model_config}, rank_info={self.rank_info}]"

        from flexkv.kvmanager import KVManager
        from flexkv.server.client import KVTPClient
        from flexkv.transfer.layerwise import build_layerwise_eventfd_socket_path
        from flexkv.transfer_manager import TransferManagerOnRemote

        # 5. On multi-node setups, every node beyond node 0 needs a
        # TransferManagerOnRemote process (FlexKV side) before any rank
        # on that node can register GPU buffers.
        self._remote_process = None
        if (
            self.model_config.nnodes > 1
            and self.rank_info.node_rank > 0
            and self.rank_info.local_rank == 0
        ):
            self._remote_process = TransferManagerOnRemote.create_process(
                master_host=self.model_config.master_host,
                master_ports=self.model_config.master_ports,
            )
            logger.info(
                "[FlexKV] Launched TransferManagerOnRemote on node_rank=%d %s",
                self.rank_info.node_rank,
                self._label,
            )

        # 6. Bring up KVManager on the sync leader only.
        self.kv_manager: Optional[KVManager] = None
        if self._sync_ctx.is_sync_leader:
            self._prepare_shared_decode_l3_store(server_args)
            try:
                self.kv_manager = KVManager(
                    model_config=self.model_config,
                    cache_config=self.cache_config,
                    dp_client_id=self.rank_info.dp_client_id,
                    server_recv_port=self.flexkv_config.server_recv_port,
                    gpu_register_port=self.flexkv_config.gpu_register_port,
                )
                self.kv_manager.start()
            except BaseException:
                self._decode_l3_store_owner = None
                raise

        if self._uses_pp_stage_mapping():
            self._init_pp_stage_control()

        # 7. Per-rank TP client registers this rank's GPU buffers.
        self.tp_client = KVTPClient(
            self.flexkv_config.gpu_register_port,
            dp_client_id=self.rank_info.dp_client_id,
            pp_rank=self.rank_info.pp_rank,
            intra_client_id=self.rank_info.intra_client_id,
            device_id=self.rank_info.local_rank,
        )
        self._register_with_retry(kv_caches, indexer_group)

        # 8. Layerwise transfer plumbing.
        self._profile_store_stages = os.getenv(
            "FLEXKV_PROFILE_STORE_STAGES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._layerwise_socket = build_layerwise_eventfd_socket_path(
            dp_client_id=self.rank_info.dp_client_id,
            pp_rank=self.rank_info.pp_rank,
            model_config=self.model_config,
        )
        self._layerwise_eventfd_connect_max_retries = max(
            360,
            int(os.environ.get("FLEXKV_LAYERWISE_EVENTFD_CONNECT_MAX_RETRIES", "0")),
        )
        self.layer_done_counter: Optional[FlexKVLayerDoneCounter] = None
        if self.enable_layerwise:
            self.layer_done_counter = FlexKVLayerDoneCounter(
                self.rank_info.num_layers_per_pp_stage,
                world_rank=world_rank,
            )
            self._send_eventfds_to_worker()
        self._layerwise_generation = 0

        # 9. Wait for the KVManager (and its remote subprocess) to be ready.
        if self._sync_ctx.is_sync_leader:
            self._wait_kv_manager_ready()

        if self._chunked_prefetch:
            status = {"error": None}
            if self._sync_ctx.is_sync_leader:
                try:
                    caps = self.kv_manager.prefetch_capabilities()
                    if not caps.stop_and_drain or caps.protocol_version != 1:
                        raise RuntimeError("server lacks chunked prefetch stop/drain support")
                    if self._swa_kv_pool is not None and not caps.partial_swa_checkpoints:
                        raise RuntimeError("server lacks SWA checkpoint prefetch support")
                except Exception as exc:
                    status["error"] = str(exc)
            if self._sync_ctx.needs_sync:
                status = self._sync_ctx.scatter(
                    status, channel=FlexKVScatterChannel.PREFETCH_START
                )
            if status["error"]:
                raise RuntimeError(status["error"])

        # 10. Per-rank in-flight tracking.
        # Loads
        self._pending_lookups: Dict[str, int] = {}  # rid -> fkv_task_id
        self._pending_lookup_contexts: Dict[str, _CacheOpContext] = {}
        self._inflight_loads: Dict[int, int] = {}  # producer_id -> rid hashlike
        self._completed_layerwise: List[int] = []
        self._launched_load_tids: List[int] = []  # leader-only, for periodic drain
        self._prepared_layerwise_loads: Dict[str, _PreparedLayerwiseLoad] = {}
        from .l2_config import configuration

        self._l2_features = configuration(self.cache_config)
        if self._sync_ctx.needs_sync:
            self._l2_features = {
                name: bool(self._sync_ctx.all_reduce_min(int(enabled)))
                for name, enabled in self._l2_features.items()
            }
        self.l2_features = self._l2_features
        self._async_store_ledger = None
        self._batch_mapping_snapshots = (
            not self.has_mamba
            and self._l2_features["FLEXKV_BATCH_MAPPING_SNAPSHOT"]
            and self.enable_layerwise
            and self._sync_ctx.pp_size == 1
        )
        self._layerwise_batch_launch_error: Optional[str] = None
        self._launched_load_contexts: Dict[int, _CacheOpContext] = {}
        # Stores
        self._inflight_stores: Dict[str, int] = {}  # rid -> fkv_task_id
        self._store_batch_error: Optional[str] = None
        self._store_cooldown_until: float = 0.0
        self._store_cooldown_reason: Optional[str] = None
        self._inflight_store_contexts: Dict[str, _CacheOpContext] = {}
        # GPU ownership ends at the PUT task-end (all D2H lanes). Storage
        # tails retain their engine-owned host buffers until the graph drains.
        self._store_tail_tasks: Dict[int, _CacheOpContext] = {}
        # Prefetches
        self._ongoing_prefetches: Dict[str, int] = {}  # rid -> fkv_task_id
        self._prefetch_contexts: Dict[str, _CacheOpContext] = {}
        self._prefetch_planned_tokens: Dict[str, int] = {}
        self._prefetch_loaded_tokens: Dict[str, int] = {}
        self._prefetch_enabled = bool(
            self.cache_config.enable_ssd
            or self.cache_config.enable_remote
            or self.cache_config.enable_kv_sharing
        )
        self._shutdown_done = False

        # Keep FlexKV lifecycle self-contained (avoid scattering hooks in
        # scheduler / tokenizer / http_server):
        #   * Ignore process-group Ctrl+C so this scheduler process stays
        #     alive until ShutdownReq → process exit → atexit unpin.
        #   * atexit runs kv_manager.shutdown() (cudaHostUnregister).
        #   * Stretch the parent's scheduler-exit wait so kill_process_tree
        #     does not SIGKILL mid-unpin (generic env, not FlexKV-named in TM).
        with suppress(Exception):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Graceful shutdown timeout hierarchy (see FlexKV config.py):
        #   tokenizer wait (this env)                   = 1200s
        #     > TM parent-side wait (FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S) = 900s
        #       > per-worker wait   (FLEXKV_WORKER_SHUTDOWN_TIMEOUT_S)           = 600s
        # If you tune one, keep the ordering: worker < TM < scheduler-wait.
        # This must be >= FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S + buffer,
        # otherwise tokenizer's kill_process_tree fires mid-unpin.
        os.environ.setdefault("SGLANG_SCHEDULER_SHUTDOWN_WAIT_S", "1200")
        # Compat with older server.sh / docs.
        os.environ.setdefault(
            "SGLANG_FLEXKV_SHUTDOWN_WAIT_S",
            os.environ["SGLANG_SCHEDULER_SHUTDOWN_WAIT_S"],
        )
        atexit.register(self.shutdown)

        logger.info(
            "[FlexKV] Connector ready %s: layerwise=%s, prefetch=%s",
            self._label,
            self.enable_layerwise,
            self._prefetch_enabled,
        )

    def _prepare_shared_decode_l3_store(self, server_args: Any) -> None:
        """Keep the native watch alive while query and publisher clients come and go."""
        if getattr(self, "_decode_l3_store_owner", None) is not None:
            return
        self._decode_l3_store_owner = None
        if not (
            self.cache_config.use_mooncake_store_backend
            and self.cache_config.enable_remote
            and not GLOBAL_CONFIG_FROM_ENV.server_client_mode
            and self.model_config.dp_size == self.model_config.instance_num == 1
            and self._is_dsv4
            and self.page_size == _DIRECT_L3_PAGE_SIZE
            and getattr(server_args, "enable_dp_attention", False)
            and not getattr(server_args, "strip_thinking_cache", False)
            and getattr(server_args, "tp_size", None) == getattr(server_args, "dp_size", None) == 1
            and getattr(server_args, "pp_size", None) == getattr(server_args, "attn_cp_size", None) == 1
        ):
            return
        mode = getattr(server_args, "disaggregation_mode", None)
        mode = getattr(mode, "value", mode)
        write_enabled = os.getenv("SGLANG_DSV41_DECODE_L3", "1" if mode == "decode" else "0")
        pull_enabled = os.getenv("SGLANG_DSV41_DECODE_L3_PULL", "0")
        truthy = {"true", "1", "yes", "y"}
        if mode not in ("decode", "null") or (
            write_enabled.strip().lower() not in truthy
            and pull_enabled.strip().lower() not in truthy
        ):
            return

        from flexkv.external.mooncake_store_utils import (
            MooncakeStoreClient, MooncakeStoreConfig, _canonical_master_addr,
        )
        from flexkv.integration.sglang.direct_l3_publisher import (
            load_mooncake_store_config_and_settings as _default_load_store_config,
        )
        from flexkv.integration.sglang.dsv41_decode_l3_common import (
            _load_store_config_and_settings,
        )
        try:
            query_config = MooncakeStoreConfig.from_file(self.cache_config)
            query_master = _canonical_master_addr(query_config.master_addr)
            if not query_master.startswith("etcd://"):
                return
            if load_mooncake_store_config_and_settings is _default_load_store_config:
                local_rank = getattr(getattr(self, "rank_info", None), "local_rank", 0)
                ib_device = getattr(server_args, "disaggregation_ib_device", None)
                publisher_config, _ = _load_store_config_and_settings(local_rank, ib_device)
            else:
                publisher_config, _ = load_mooncake_store_config_and_settings()
            if query_master == _canonical_master_addr(publisher_config.master_addr):
                owner = MooncakeStoreClient(publisher_config)
                # This wrapper only owns the store. Each consumer has its own GET workers.
                owner.shutdown_get_workers()
                self._decode_l3_store_owner = owner
        except Exception:
            logger.warning("Could not prepare the shared Decode L3 store at startup", exc_info=True)

    def _maybe_bind_dsv4_full_only_namespace(
        self,
        kvcache: Any,
        sgl_model_config: Any,
        server_args: Any,
    ) -> None:
        if not (
            self.cache_format_namespace is None
            and self._is_dsv4
            and self._dsv4_layer_groups
            and getattr(kvcache, "request_window", None) is not None
            and self._swa_kv_pool is None
        ):
            return
        from flexkv.integration.sglang.direct_l3_publisher import (
            build_dsv4_full_groups,
            extract_pool_kv_dtype,
            resolve_kv_cache_dtype,
        )
        from flexkv.integration.sglang.dsv41_decode_l3_common import full_cache_identity

        resolved_dtype = resolve_kv_cache_dtype(
            extract_pool_kv_dtype(kvcache),
            getattr(sgl_model_config, "kv_cache_dtype", None),
            getattr(server_args, "kv_cache_dtype", None),
        )
        if resolved_dtype is None:
            logger.warning(
                "[FlexKV] Cannot bind FULL-only DSv4 cache_format_namespace: "
                "unresolved kv_cache_dtype (kvcache=%r, model_config=%r, server_args=%r)",
                getattr(kvcache, "dtype", None),
                getattr(sgl_model_config, "kv_cache_dtype", None),
                getattr(server_args, "kv_cache_dtype", None),
            )
            return
        try:
            full_groups = build_dsv4_full_groups(
                kvcache,
                page_size=self.page_size,
                allow_request_window=True,
            )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning(
                "[FlexKV] Failed to bind FULL-only DSv4 cache_format_namespace "
                "(dtype=%s): %s",
                resolved_dtype,
                exc,
            )
            return
        _, self.cache_format_namespace = full_cache_identity(
            full_groups, resolved_dtype, server_args, target=kvcache, page_size=self.page_size
        )
        logger.info(
            "[FlexKV] FULL-only DSv4 cache format=%s (dtype=%s groups=%d)",
            self.cache_format_namespace,
            resolved_dtype,
            sum(1 for g in full_groups if g is not None),
        )

    def _log_fail_open_warning(self, op: str, exc: Any) -> None:
        now = time.monotonic()
        last_map = self.__dict__.setdefault("_fail_open_log_ts", {})
        suppressed_map = self.__dict__.setdefault("_fail_open_log_suppressed", {})
        last = last_map.get(op, 0.0)
        if now - last >= _FAIL_OPEN_LOG_INTERVAL_S:
            suppressed = suppressed_map.pop(op, 0)
            last_map[op] = now
            if suppressed:
                logger.warning(
                    "[FlexKV] fail-open on %s error (%d suppressed): %s",
                    op,
                    suppressed,
                    exc,
                )
            else:
                logger.warning("[FlexKV] fail-open on %s error: %s", op, exc)
        else:
            suppressed_map[op] = suppressed_map.get(op, 0) + 1

    def _is_store_in_cooldown(self) -> bool:
        until = getattr(self, "_store_cooldown_until", 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() < until:
            return True
        self._store_cooldown_until = 0.0
        self._store_cooldown_reason = None
        return False

    def _enter_store_cooldown(self, reason: str) -> None:
        cooldown_s = _store_error_cooldown_s()
        if cooldown_s <= 0.0:
            return
        self._store_cooldown_until = time.monotonic() + cooldown_s
        self._store_cooldown_reason = reason
        self._log_fail_open_warning(
            "store_cooldown", f"{reason} (cooldown={cooldown_s:.1f}s)"
        )

    def _clear_store_cooldown(self) -> None:
        self._store_cooldown_until = 0.0
        self._store_cooldown_reason = None

    def _new_op_context(
        self,
        operation: str,
        tracking_key: Optional[str],
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        task_id: int = -1,
    ) -> _CacheOpContext:
        if sglang_req_id is _SGLANG_REQ_ID_UNSET:
            sglang_req_id = tracking_key
        return _CacheOpContext(
            operation=operation,
            sglang_req_id=sglang_req_id,
            start_ns=time.perf_counter_ns(),
            task_id=task_id,
        )

    def _pop_context(
        self,
        attr: str,
        key: Any,
        operation: str,
        task_id: int,
    ) -> _CacheOpContext:
        context = getattr(self, attr, {}).pop(key, None)
        if context is None:
            context = self._new_op_context(operation, str(key), task_id=task_id)
        context.operation = operation
        context.task_id = task_id
        return context

    def _log_cache_op(
        self,
        context: _CacheOpContext,
        action: str,
        status: str,
        *,
        task_id: Optional[int] = None,
        start_ns: Optional[int] = None,
        **fields: Any,
    ) -> None:
        if not self._sync_ctx.is_sync_leader:
            return
        if status in _WARNING_STATUSES:
            level = logging.WARNING
        elif action == "launch" or status in _INFO_STATUSES:
            level = logging.INFO
        else:
            level = logging.DEBUG
        if not logger.isEnabledFor(level):
            return

        if start_ns is None and action == "complete":
            start_ns = context.start_ns
        elapsed_s = (
            (time.perf_counter_ns() - start_ns) / 1e9 if start_ns is not None else None
        )

        values = [
            ("operation", context.operation),
            ("act", action),
            ("status", status),
        ]
        for name in ("direction", "blocks", "op_id", "graph_id"):
            if name in fields:
                values.append((name, fields.pop(name)))
        values.extend(
            [
                ("sglang_req_id", context.sglang_req_id),
                (
                    "flexkv_task_id",
                    context.task_id if task_id is None else task_id,
                ),
            ]
        )
        for name in (
            "child_task_ids",
            "flexkv_batch_task_id",
            "flexkv_batch_task_ids",
            "flexkv_task_ids",
        ):
            if name in fields:
                values.append((name, fields.pop(name)))
        if "transfer_mode" in fields:
            values.append(("mode", fields.pop("transfer_mode")))
        error = fields.pop("error", None)
        values.extend((name, value) for name, value in fields.items())
        if elapsed_s is not None:
            values.append((f"{context.operation}_time", elapsed_s))
        if error is not None:
            values.append(("error", error))

        formatted = []
        for name, value in values:
            if value is None:
                continue
            if name in {"sglang_req_id", "error"}:
                value = json.dumps(str(value), ensure_ascii=True)
            elif isinstance(value, bool):
                value = str(value).lower()
            elif name.endswith("_time"):
                value = f"{value:.4f}s"
            elif isinstance(value, float):
                value = f"{value:.3f}"
            elif isinstance(value, (list, tuple)):
                value = ",".join(str(item) for item in value) or "-"
            formatted.append(f"{name}={value}")

        logger.log(
            level,
            "[%s][FlexKV-SGLang] %s",
            logging.getLevelName(level),
            " ".join(formatted),
        )

    # ------------------------------------------------------------------
    # Public API — lookup / load
    # ------------------------------------------------------------------

    def pending_probe_plan(self, observed_times, interval: float = 0.5):
        """Agree on a rate-limited observation plan before any TP collective.

        Wall-clock decisions must come from the sync leader; independent rank
        timers could make only some ranks enter a lookup scatter and deadlock.
        """
        # scatter validates local placeholders on followers before receiving
        # the leader's object. LOOKUP requires dict on every rank.
        payload = {"observed_at": 0.0, "indices": []}
        if self._sync_ctx.is_sync_leader or not self._sync_ctx.needs_sync:
            now = time.time()
            payload = {"observed_at": now, "indices": [i for i, t in enumerate(observed_times) if now - t >= interval]}
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.LOOKUP)
        return payload

    def peek_cpu_prefix_tokens(self, token_ids, token_mask, namespace=None):
        """CPU-only metadata probe with no retained restore/prefetch ownership.

        Uses the existing local get_match protocol and releases its temporary
        task/pins. No L3 read, GPU allocation, H2D, or request-rid lookup entry
        is created. It deliberately bypasses per-request operation logging.
        None means unavailable, not an idle request with zero compute cost.
        """
        payload = {"hit": None, "error": "No local sync-leader metadata"}
        if self._sync_ctx.is_sync_leader:
            count, error = None, None
            task = -1
            try:
                if self.kv_manager is None:
                    raise RuntimeError("FlexKV manager unavailable for pending probe")
                task, mask = self.kv_manager.get_match(
                    token_ids=np.asarray(token_ids, dtype=np.int64),
                    token_mask=self._as_numpy_mask(token_mask),
                    cpu_only=True,
                    namespace=namespace,
                    swa_aware=self._swa_kv_pool is not None,
                )
                count = int(mask.sum()) if mask is not None else 0
            except Exception as exc:
                error = str(exc)
            finally:
                # A successful nonempty match pins its CPU prefix even though
                # no transfer was launched. Release that temporary ownership
                # on both the normal and result-decoding error paths. Empty
                # graphs already completed in get_match need no cancellation.
                if task >= 0 and (count is None or count > 0):
                    try:
                        self.kv_manager.cancel([task])
                    except Exception as exc:
                        error = str(exc)
            if error is not None:
                logger.warning("FlexKV pending metadata probe unavailable: %s", error)
            elif count is not None:
                count = count // self.page_size * self.page_size
            payload = {"hit": count, "error": error}
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.LOOKUP)
        # A non-leader with collective sync explicitly disabled has no local
        # manager. Report unavailable rather than inventing a zero load.
        return payload["hit"] if payload is not None and payload["error"] is None else None

    def lookup_kv(
        self,
        token_ids: Sequence[int],
        token_mask: torch.Tensor,
        rid: Optional[str] = None,
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
        *,
        cpu_only: bool = False,
        release_prefetch_result: bool = True,
        mamba_draft_only: bool = False,
    ) -> Tuple[int, int]:
        """Page-aligned prefix lookup against FlexKV.

        Args:
          token_ids: full token id sequence we'd like to check.
          token_mask: 1-D bool tensor or array, True for "this token is
            *not* already on GPU and is a candidate for load-back".
          rid: if set and hit > 0, the held FlexKV task id is stashed
            under this key so a later ``retrieve_kv(rid, slots)`` call
            can resolve it. If not set, the held task is cancelled when
            hit > 0 and the caller didn't ask to track it.
          sglang_req_id: business request ID used only for logs. This can be
            ``None`` when ``rid`` is an internal tracking key.
          cpu_only: restrict this lookup to local CPU cache even when chunked
            prefetch is disabled. With ``rid=None``, the temporary lookup task
            is released before returning; no restore ownership is retained.
          release_prefetch_result: release the speculative result lease after
            lookup. Candidate admission can defer release until it accepts the GET.

        Returns:
          ``(fkv_task_id, hit_count)``. ``hit_count`` is page-aligned
          and may be smaller than the raw FlexKV match if the page
          floor truncated it.
        """
        context = self._new_op_context("lookup", rid, sglang_req_id)
        context.mamba_draft_only = mamba_draft_only
        fkv_task_id = -1
        hit_length = 0
        lookup_error: Optional[Exception] = None

        # Only the leader evaluates its clock. Its ordinary miss is shared by
        # the same lookup exchange as a successful GET.
        if (
            self._sync_ctx.is_sync_leader
            and self._restore_retry_at
            and time.monotonic() >= self._restore_retry_at
        ):
            self._restore_retry_at = 0.0
        if (
            self._sync_ctx.is_sync_leader
            and self.kv_manager is not None
            and not self._restore_retry_at
        ):
            tids_np = np.asarray(token_ids, dtype=np.int64)
            mask_np = self._as_numpy_mask(token_mask)
            try:
                # A DSv4 prefix is reusable only when the same host node also
                # owns its SWA window and compress-state sidecars.
                prepared = self._prepared_prefix_for(rid)
                count_only = getattr(self, "_lookup_count_only", None)
                if count_only is None:
                    count_only = os.getenv("FLEXKV_LOOKUP_COUNT_ONLY", "1") != "0"
                    self._lookup_count_only = count_only
                res = self.kv_manager.get_match(
                    token_ids=tids_np,
                    token_mask=mask_np,
                    cpu_only=mamba_draft_only or cpu_only or getattr(self, "_chunked_prefetch", False),
                    **({"mamba_draft_only": True} if mamba_draft_only else {}),
                    swa_aware=self._swa_kv_pool is not None,
                    namespace=namespace,
                    count_only=count_only,
                    **({"mamba_aware": True} if self.has_mamba else {}),
                    **({"prepared_prefix": prepared} if prepared is not None else {}),
                )
            except Exception as exc:  # noqa: BLE001
                lookup_error = exc
                res = None
            if res is None:
                fkv_task_id = -1
                hit_length = 0
            else:
                fkv_task_id, matched_mask = res
                hit_length = (
                    matched_mask
                    if type(matched_mask) is int
                    else (int(_l2_mask_count(matched_mask)) if matched_mask is not None else 0)
                )

        if self._uses_pp_stage_mapping():
            mask = self._as_numpy_mask(token_mask)
            device_prefix = len(mask) - int(np.count_nonzero(mask))
            payload = self._sync_ctx.scatter(
                {"task_id": fkv_task_id, "hit": hit_length, "prefix": device_prefix},
                channel=FlexKVScatterChannel.LOOKUP,
            )
            if device_prefix != payload["prefix"]:
                raise RuntimeError(f"PP stage prefix differs from lookup owner for rid={rid}")
            fkv_task_id, hit_length = payload["task_id"], payload["hit"]
        elif self._sync_ctx.needs_sync:
            local_lookup = getattr(self._sync_ctx, "local_lookup", None)
            if local_lookup is not None:
                from flexkv.integration.sglang.local_lookup import LocalLookupFallbackError

                n_tok = len(token_ids)
                check_tag = (
                    (n_tok << 32)
                    ^ (((int(token_ids[0]) & 0xFFFF) << 16) if n_tok > 0 else 0)
                    ^ ((int(token_ids[n_tok - 1]) & 0xFFFF) if n_tok > 0 else 0)
                )
                try:
                    fkv_task_id, hit_length = local_lookup.share(
                        fkv_task_id, hit_length, check_tag=check_tag
                    )
                except LocalLookupFallbackError as exc:
                    disable_fn = getattr(self._sync_ctx, "disable_local_lookup", None)
                    if disable_fn is not None:
                        disable_fn(failed_seq=local_lookup.seq, reason=str(exc))
                    else:
                        self._sync_ctx.local_lookup = None
                        local_lookup.close()
                    payload = self._sync_ctx.scatter(
                        torch.tensor([fkv_task_id, hit_length], dtype=torch.int64, device="cpu"),
                        channel=FlexKVScatterChannel.LOOKUP_RESULT,
                    )
                    fkv_task_id, hit_length = payload.tolist()
            else:
                payload = self._sync_ctx.scatter(
                    torch.tensor([fkv_task_id, hit_length], dtype=torch.int64, device="cpu"),
                    channel=FlexKVScatterChannel.LOOKUP_RESULT,
                )
                fkv_task_id, hit_length = payload.tolist()

        # Page-align: FlexKV transfers whole pages.
        if hit_length > 0 and self.page_size > 1:
            aligned = (hit_length // self.page_size) * self.page_size
            if aligned < hit_length:
                logger.debug(
                    "[FlexKV] lookup_kv: page-aligning hit %d -> %d (page=%d)",
                    hit_length,
                    aligned,
                    self.page_size,
                )
            hit_length = aligned

        context.task_id = fkv_task_id
        held = fkv_task_id >= 0 and (mamba_draft_only or hit_length > 0)
        lookup_status = (
            "failed"
            if lookup_error is not None
            else ("hit" if held else "miss")
        )
        self._log_cache_op(
            context,
            "complete",
            lookup_status,
            tokens=len(token_ids),
            hit_tokens=hit_length,
            hit_blocks=hit_length // self.page_size,
            error=str(lookup_error) if lookup_error is not None else None,
        )

        # A draft-only match holds a task even with zero Target hits. Keep a
        # held task for retrieve_kv if it has a rid; otherwise cancel it.
        # An ordinary zero-hit graph has no work and must not be cancelled.
        if held and rid is not None:
            # SGLang can call match_prefix more than once for the same request
            # before init_load_back consumes the held lookup.  Replacing the
            # rid entry without cancelling the old FlexKV task loses its only
            # handle while that task still pins its matched CPU radix leaf.
            # Under remote-hit pressure this leaked one leaf lock per duplicate
            # lookup until every historical leaf became unevictable.
            replaced_task_id = self._pending_lookups.pop(rid, -1)
            replaced_context = self._pending_lookup_contexts.pop(rid, None)
            if (
                replaced_task_id >= 0
                and replaced_task_id != fkv_task_id
                and self._sync_ctx.is_sync_leader
            ):
                assert self.kv_manager is not None
                self.kv_manager.cancel([replaced_task_id])
            if replaced_context is not None:
                replaced_context.operation = "load"
                self._log_cache_op(
                    replaced_context,
                    "complete",
                    "cancelled",
                    reason="lookup_replaced",
                    replacement_task_id=fkv_task_id,
                )
            self._pending_lookups[rid] = fkv_task_id
            self._pending_lookup_contexts[rid] = context
        elif held and self._sync_ctx.is_sync_leader:
            assert self.kv_manager is not None
            self.kv_manager.cancel([fkv_task_id])

        if rid is not None and (release_prefetch_result or hit_length <= 0):
            self._release_prefetch_result(rid)
        return fkv_task_id, hit_length

    def drain_profile_work(self) -> None:
        waited = self._sync_ctx.drain_profile_work()
        logger.info(
            "FlexKV profiler boundary rank=%d waited_gloo_sends=%d",
            self._sync_ctx.world_rank,
            waited,
        )

    # The shared PP1 manifest verifies FULL and SWA physical destinations
    # before the leader can submit any rank's layerwise copy.
    validates_batched_restore_destinations = True

    def agree_device_prefix_length(self, local_length: int, *, rid: str) -> int:
        """Use L1 only when every cache rank can reuse the same SWA boundary.

        The leader's GET mask is broadcast to every rank. A longer local L1
        prefix must not be concatenated with a GET planned for another rank's
        shorter prefix. Falling back to a full L2 lookup also avoids inventing
        an SWA snapshot at an arbitrary truncated FULL edge.
        """
        if not self._sync_ctx.needs_sync:
            return local_length
        low, high = self._sync_ctx.all_reduce_minmax(local_length)
        return self._common_device_prefix_length(local_length, low, high, rid)

    def agree_store_checkpoint(self, local_length: int, duplicate: bool, *, rid: str) -> tuple[int, bool]:
        """Agree on the exact SWA boundary and unanimous checkpoint reuse."""
        if not self._sync_ctx.needs_sync:
            return local_length, bool(local_length and duplicate)
        # Lengths are model token counts. When all lengths agree, the minimum
        # low bit is one only if every rank already owns this exact checkpoint.
        low, high = self._sync_ctx.all_reduce_minmax((local_length << 1) | int(duplicate))
        length = self._common_device_prefix_length(local_length, low >> 1, high >> 1, rid)
        return length, bool(length and (low & 1))

    def agree_device_prefix_match(
        self, local_length: int, swa_branch: Optional[int], full_length: int, *, rid: str
    ) -> tuple[int, Optional[int], int]:
        """Vote on the usable prefix and its SWA repair boundary together."""
        if self._uses_pp_stage_mapping():
            if not self._sync_ctx.needs_sync_without_pp:
                return local_length, swa_branch, full_length
            lows, highs = self._sync_ctx.all_reduce_minmax_values(
                (local_length, swa_branch or 0, full_length), skip_pp=True)
            if lows[0] != highs[0]:
                return self._common_device_prefix_length(local_length, lows[0], highs[0], rid), None, 0
            return local_length, lows[1] if lows[1] == highs[1] > local_length else None, lows[2]
        if not self._sync_ctx.needs_sync:
            return local_length, swa_branch, full_length
        (min_l1, min_branch, min_full), (max_l1, max_branch, _) = self._sync_ctx.all_reduce_minmax_values(
            (local_length, swa_branch or 0, full_length)
        )
        length = self._common_device_prefix_length(local_length, min_l1, max_l1, rid)
        if min_l1 != max_l1:
            return length, None, 0
        return length, min_branch if min_branch == max_branch > length else None, min_full

    def _common_device_prefix_length(self, local_length: int, low: int, high: int, rid: str) -> int:
        if low == high:
            return local_length
        self._device_prefix_mismatch_count = getattr(self, "_device_prefix_mismatch_count", 0) + 1
        logger.warning(
            "FlexKV GPU prefix disagreement: rid=%s local=%d min=%d max=%d; retrying from a common L2 boundary",
            rid, local_length, low, high,
        )
        return 0

    def sync_load_ready(self, local_ready: bool) -> bool:
        """Agree on GPU allocation before any rank enters a restore launch."""
        if self._uses_pp_stage_mapping():
            return (bool(self._sync_ctx.all_reduce_min(int(local_ready), skip_pp=True))
                    if self._sync_ctx.needs_sync_without_pp else bool(local_ready))
        if self._sync_ctx.needs_sync:
            return bool(self._sync_ctx.all_reduce_min(int(local_ready)))
        return bool(local_ready)

    def _cancel_unlaunched_task(self, task_id: int) -> None:
        if self._server_client_mode:
            self.kv_manager.cancel([task_id], best_effort=True)
        else:
            self.kv_manager.cancel([task_id])

    def release_pending(self, rid: str) -> None:
        """Cancel the task held by an earlier ``lookup_kv(rid=...)`` that
        won't be followed by a ``retrieve_kv`` (e.g. allocation failed).

        Remote cancellation is best-effort so abort/cleanup paths never fail
        with a secondary IPC exception; unlaunched tasks expire via server TTL.
        """
        self._assert_retrieve_release_safe(rid)
        prepared = getattr(self, "_prepared_layerwise_loads", {}).get(rid)
        if prepared is not None:
            if getattr(self, "_layerwise_batch_launch_error", None):
                raise RuntimeError("Cannot cancel a layerwise batch with unknown launch status")
            if (
                self._sync_ctx.is_sync_leader
                and prepared.task_id >= 0
                and self.kv_manager is not None
            ):
                try:
                    self._cancel_unlaunched_task(prepared.task_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[FlexKV] best-effort cancel failed for prepared task %s (rid=%s): %s",
                        prepared.task_id,
                        rid,
                        exc,
                    )
            if self._sync_ctx.should_send_slot_mapping_to_remote:
                try:
                    self._clear_remote_slot_mapping(prepared.task_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[FlexKV] best-effort remote slot mapping clear failed for task %s (rid=%s): %s",
                        prepared.task_id,
                        rid,
                        exc,
                    )
            if prepared.producer_id >= 0:
                self.layer_done_counter.rollback_prepared_transfer(
                    prepared.task_id, prepared.producer_id, transfer_added=True
                )
            del self._prepared_layerwise_loads[rid]
            self._release_prefetch_result(rid)
            self._log_cache_op(prepared.context, "complete", "cancelled",
                               reason="prepared_layerwise_cancel")
        fkv_task_id = self._pending_lookups.pop(rid, -1)
        context = getattr(self, "_pending_lookup_contexts", {}).pop(rid, None)
        if fkv_task_id >= 0 and self._uses_pp_stage_mapping():
            if self._sync_ctx.is_pp_stage_leader:
                self._cancel_pp_stage_load(fkv_task_id, reason=f"release_pending:{rid}")
        elif fkv_task_id >= 0 and self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                self._cancel_unlaunched_task(fkv_task_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[FlexKV] best-effort cancel failed for pending lookup task %s (rid=%s): %s",
                    fkv_task_id,
                    rid,
                    exc,
                )
        if context is not None:
            context.operation = "load"
            self._log_cache_op(
                context,
                "complete",
                "cancelled",
                reason="lookup_released",
            )

    def retrieve_kv_launch(self, rid: str, slot_mapping: torch.Tensor,
                           state_slot: Optional[int] = None, *,
                           mamba_draft_gpu_blocks: Optional[np.ndarray] = None) -> bool:
        """Submit the H2D without waiting for it when the deferral is on.

        Returns whether a completion is outstanding for this rid. With
        ``defer_retrieve_wait`` set the completion is held in
        ``_pending_retrieves`` and collected at the batch seal instead, so the
        copy runs underneath the forward that is already in flight rather than
        in front of the scheduler.
        """
        if not self.defer_retrieve_wait:
            context = getattr(self, "_pending_lookup_contexts", {}).get(rid)
            loaded = self.retrieve_kv(
                rid, slot_mapping, state_slot=state_slot,
                **({"mamba_draft_gpu_blocks": mamba_draft_gpu_blocks}
                   if mamba_draft_gpu_blocks is not None else {}),
            )
            return loaded > 0 or getattr(context, "mamba_draft_only", False) is True
        entry = self._post_retrieve(
            rid, slot_mapping, state_slot,
            **({"mamba_draft_gpu_blocks": mamba_draft_gpu_blocks}
               if mamba_draft_gpu_blocks is not None else {}),
        )
        return entry is not None

    def _assert_retrieve_release_safe(self, rid: Optional[str] = None) -> None:
        if getattr(self, "_retrieve_launch_error", None):
            raise RuntimeError("Non-layerwise restore has unknown launch status")
        if rid is not None and any(
            entry.rid == rid for entry in getattr(self, "_pending_retrieves", ())
        ):
            raise RuntimeError("Non-layerwise restore has not been completely drained")

    def _snapshot_mamba_draft_pages(self, pages, *, checkpoint_tokens=None):
        from flexkv.kvtask import validate_mamba_draft_gpu_blocks

        ring_tail = self.has_mamba_draft_tail and getattr(self.cache_config.mamba, "draft_ring", False)
        if not ring_tail:
            if pages is not None:
                raise ValueError("Only the ring-owning PP stage can use explicit Mamba draft GPU pages")
            return None
        expected = (min(checkpoint_tokens // self.page_size, self._mamba_draft_tail_pages)
                    if checkpoint_tokens is not None else None)
        validate_mamba_draft_gpu_blocks(pages, expected)
        return pages.copy()

    @staticmethod
    def _draft_page_digest(pages):
        return hashlib.sha256(pages.tobytes()).digest()

    def _full_page_digest(self, slots: torch.Tensor) -> bytes:
        # The PP relay sends only the stage leader's physical page IDs.
        pages = slots.numpy()[::self.page_size] // self.page_size
        return hashlib.sha256(pages.tobytes()).digest()

    def _post_retrieve(
        self, rid: str, slot_mapping: torch.Tensor, state_slot: Optional[int] = None, *,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> Optional[_PendingRetrieve]:
        """Retain destinations before issuing a confirmed, unmerged launch."""
        self._assert_retrieve_release_safe(rid)
        fkv_task_id = self._pending_lookups.get(rid, -1)
        if fkv_task_id < 0:
            return None
        self._release_prefetch_result(rid)
        entry = _PendingRetrieve(
            rid=rid, task_id=fkv_task_id,
            context=self._pop_context("_pending_lookup_contexts", rid, "load", fkv_task_id),
            start_ns=time.perf_counter_ns(), slots=int(slot_mapping.numel()),
            swa_slots=0, transfer_mode="no-layerwise", mapping_source=slot_mapping,
        )
        self._pending_retrieves.append(entry)
        self._pending_lookups.pop(rid)
        self._retrieve_launch_error = "Non-layerwise restore launch is unresolved"
        sync = self._sync_ctx
        error = None
        try:
            draft_only = getattr(entry.context, "mamba_draft_only", False) is True
            if draft_only and (state_slot is not None or entry.slots):
                raise ValueError("Draft-only restore cannot write Full or KDA destinations")
            entry.mamba_slot_mapping = self._mamba_slot_mapping(state_slot, required=not draft_only)
            entry.mamba_draft_gpu_blocks = self._snapshot_mamba_draft_pages(mamba_draft_gpu_blocks)
            entry.slot_mapping, entry.swa_slot_mapping = self._restore_slot_mappings(slot_mapping)
            entry.slots = int(entry.slot_mapping.numel())
            entry.swa_slots = (0 if entry.swa_slot_mapping is None
                               else int(entry.swa_slot_mapping.numel()))
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        ready = int(error is None)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            ready = sync.all_reduce_min(ready, skip_pp=True)
        if not ready:
            raise RuntimeError(error or "Another rank rejected non-layerwise restore mappings")
        if self.has_mamba and getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            values = [int(entry.mamba_slot_mapping[0]) if entry.mamba_slot_mapping is not None else -1]
            if self.model_config.cp_size > 1:
                values += np.frombuffer(self._full_page_digest(entry.slot_mapping), dtype="<u4").tolist()
            if entry.mamba_draft_gpu_blocks is not None:
                values += np.frombuffer(self._draft_page_digest(entry.mamba_draft_gpu_blocks), dtype="<u4").tolist()
            minimum, maximum = sync.all_reduce_minmax_values(values, skip_pp=True)
            if minimum != maximum:
                raise RuntimeError("Mamba restore state_slot, Full pages or draft pages differ across stage ranks")
        result = {"rid": rid, "task_id": fkv_task_id, "slots": entry.slots,
                  "swa_slots": entry.swa_slots, "task_ids": [], "error": None}
        try:
            if self._uses_pp_stage_mapping():
                if sync.is_pp_stage_leader:
                    stage_tid = self._launch_pp_stage_load(
                        fkv_task_id, entry.slot_mapping, entry.mamba_slot_mapping,
                        **({"mamba_draft_gpu_blocks": entry.mamba_draft_gpu_blocks}
                           if entry.mamba_draft_gpu_blocks is not None else {}),
                    )
                    result["task_ids"] = [stage_tid]
            else:
                if sync.should_send_slot_mapping_to_remote:
                    self._send_slot_mapping_to_remote(
                        fkv_task_id, entry.slot_mapping, entry.swa_slot_mapping
                    )
                if sync.is_sync_leader:
                    if self.kv_manager is None:
                        raise RuntimeError("Non-layerwise restore has no launch owner")
                    result["task_ids"] = self.kv_manager.launch(
                        task_ids=[fkv_task_id], slot_mappings=[entry.slot_mapping],
                        swa_slot_mappings=[entry.swa_slot_mapping], as_batch=False,
                        layerwise_transfer=False, wait_for_dispatch=True,
                        **({"mamba_slot_mappings": [entry.mamba_slot_mapping]} if self.has_mamba else {}),
                    )
        except Exception as exc:  # noqa: BLE001
            error = result["error"] = str(exc)
        if self._uses_pp_stage_mapping():
            if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False, skip_pp=True)
            ack = result.get("task_ids")
            valid = (error is None and not result.get("error")
                     and result.get("rid") == rid and result.get("task_id") == fkv_task_id
                     and result.get("slots") == entry.slots
                     and isinstance(ack, list) and len(ack) == 1
                     and type(ack[0]) is int and ack[0] >= 0)
            if valid:
                entry.stage_task_id = ack[0]
        else:
            if sync.needs_sync:
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False)
            ack = result.get("task_ids")
            valid = (error is None and not result.get("error")
                     and result.get("rid") == rid and result.get("task_id") == fkv_task_id
                     and result.get("slots") == entry.slots
                     and result.get("swa_slots") == entry.swa_slots
                     and isinstance(ack, list) and len(ack) == 1
                     and type(ack[0]) is int and ack[0] == fkv_task_id)
        acknowledged = int(valid)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
        if not acknowledged:
            self._retrieve_launch_error = error or result.get("error") or "Invalid non-layerwise launch ACK"
            raise RuntimeError(self._retrieve_launch_error)
        entry.launch_confirmed = True
        self._retrieve_launch_error = None
        self._log_cache_op(
            entry.context, "launch", "running", direction="H2D",
            transfer_mode=entry.transfer_mode, slots=entry.slots, swa_slots=entry.swa_slots,
        )
        return entry

    def flush_pending_retrieves(self) -> int:
        """Settle every deferred restore in one RPC and release the batch.

        Returns the number of requests that could not be restored; the caller
        must treat a non-zero return as fatal, because admission already
        counted these slots as cached. One ``wait`` for the whole batch also
        keeps the per-request cost down to a single launch RPC.

        Skipping when empty is rank-symmetric: a restore is admitted, and so
        posted to ``_pending_retrieves``, on every rank or on none (the hit
        length and the task id both arrive through ``lookup_kv``'s scatter).
        That keeps share=0 batches -- which restore nothing -- free of any
        extra collective.
        """
        if not getattr(self, "_pending_retrieves", None):
            return 0
        entries = list(self._pending_retrieves)
        results = self._settle_retrieves(entries)
        return sum(
            1 for loaded, entry in zip(results, entries, strict=True)
            if loaded < entry.slots or (entry.context.mamba_draft_only and entry.drain_status != "success")
        )

    def _settle_retrieves(self, entries: List[_PendingRetrieve]) -> List[int]:
        """Wait on a group of non-layerwise restores and report each result.

        Only the leader talks to FlexKV; followers mirror the leader's verdict
        through the same collective the sync path used, so every rank agrees on
        what was loaded before the forward reads those slots.
        """
        self._assert_retrieve_release_safe()
        sync = self._sync_ctx
        members = [(entry.rid, entry.task_id) for entry in entries]
        result = {"members": members, "statuses": [], "error": None}
        if self._uses_pp_stage_mapping():
            if sync.is_pp_stage_leader:
                try:
                    pending = [
                        getattr(entry, "stage_task_id", entry.task_id)
                        for entry in entries if entry.drain_status is None
                    ]
                    responses = (
                        self._wait_pp_stage_load(pending, timeout=30.0) if pending else {}
                    )
                    for entry in entries:
                        if entry.drain_status is None:
                            stid = getattr(entry, "stage_task_id", entry.task_id)
                            status = _status_value(responses.get(stid))
                            if status in {"success", "failed", "cancelled"}:
                                entry.drain_status = status
                        result["statuses"].append(entry.drain_status)
                except Exception as exc:  # noqa: BLE001
                    result["error"] = str(exc)
            if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False, skip_pp=True)
        else:
            if sync.is_sync_leader:
                try:
                    if self.kv_manager is None:
                        raise RuntimeError("Non-layerwise restore has no drain owner")
                    pending = [entry.task_id for entry in entries if entry.drain_status is None]
                    responses = (self.kv_manager.wait(pending, timeout=30.0, completely=True) or {}
                                 if pending else {})
                    for entry in entries:
                        if entry.drain_status is None:
                            status = _status_value(responses.get(entry.task_id))
                            if status in {"success", "failed", "cancelled"}:
                                entry.drain_status = status
                        result["statuses"].append(entry.drain_status)
                except Exception as exc:  # noqa: BLE001
                    result["error"] = str(exc)
            if sync.needs_sync:
                result = sync.scatter(result, channel=FlexKVScatterChannel.RESET, blocking=False)
        statuses = result.get("statuses")
        drained = (not result.get("error") and result.get("members") == members
                   and isinstance(statuses, list) and len(statuses) == len(entries)
                   and all(status in {"success", "failed", "cancelled"} for status in statuses)
                   and all(entry.launch_confirmed for entry in entries))
        acknowledged = int(drained)
        if getattr(sync, "needs_sync_without_pp", sync.needs_sync):
            acknowledged = sync.all_reduce_min(acknowledged, skip_pp=True)
        if not acknowledged:
            raise RuntimeError(result.get("error") or "Non-layerwise restores were not completely drained")
        loaded = []
        for entry, status in zip(entries, statuses, strict=True):
            entry.drain_status = status
            loaded.append(entry.slots if status == "success" else 0)
            self._log_cache_op(
                entry.context, "complete", status, start_ns=entry.start_ns,
                direction="H2D", transfer_mode=entry.transfer_mode,
                slots=entry.slots, swa_slots=entry.swa_slots,
                waited=(time.perf_counter_ns() - entry.start_ns) / 1e6,
            )
        settled = {id(entry) for entry in entries}
        self._pending_retrieves = [entry for entry in self._pending_retrieves if id(entry) not in settled]
        return loaded

    def _restore_slot_mappings(
        self, slot_mapping: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Host copies of the full and SWA slot mappings with one host wait.

        Two independent ``.cpu()`` calls meant two *pageable* D2H copies, and
        each of those ends in ``cudaStreamSynchronize``. On the restore path
        that runs on the scheduler thread with a forward in flight, so the
        wait is not the 600KB -- it is whatever the schedule stream still has
        queued, twice over. Here both copies are issued non-blocking into the
        caching pinned allocator and a single stream synchronise retires them,
        which is also the only form the copy engine can run at full rate.

        The buffers are allocated per mapping rather than carved out of one
        block: these tensors are pickled onto the FlexKV control socket, and
        a view would serialise its whole base storage.
        """
        if not slot_mapping.is_cuda:
            return (
                self._to_cpu_int64(slot_mapping),
                self._build_swa_slot_mapping(slot_mapping),
            )

        full_device = slot_mapping.to(torch.int64)
        swa_device = None
        if self._swa_kv_pool is not None:
            translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
            if translate is not None:
                swa_device = translate(slot_mapping).to(torch.int64)

        slot_mapping_cpu = torch.empty(
            full_device.numel(), dtype=torch.int64, pin_memory=True
        )
        slot_mapping_cpu.copy_(full_device, non_blocking=True)
        swa_cpu = None
        if swa_device is not None:
            swa_cpu = torch.empty(
                swa_device.numel(), dtype=torch.int64, pin_memory=True
            )
            swa_cpu.copy_(swa_device, non_blocking=True)
        torch.cuda.current_stream(slot_mapping.device).synchronize()

        if swa_cpu is None:
            return slot_mapping_cpu, None
        swa_tail = self._trim_swa_slot_mapping(swa_cpu)
        # The tail is a short suffix of a long buffer; detach it so the
        # control frame carries the page, not the whole translation.
        return slot_mapping_cpu, None if swa_tail is None else swa_tail.clone()

    @staticmethod
    def _trim_swa_slot_mapping(
        swa_indices: torch.Tensor | np.ndarray,
    ) -> Optional[torch.Tensor | np.ndarray]:
        """Keep the mapped CPU suffix without dispatching Torch operations."""
        unmapped = np.flatnonzero(np.asarray(swa_indices) <= 0)
        if unmapped.size:
            swa_indices = swa_indices[int(unmapped[unmapped.size - 1]) + 1 :]
        return swa_indices if len(swa_indices) else None

    def retrieve_kv(
        self,
        rid: str,
        slot_mapping: torch.Tensor,
        state_slot: Optional[int] = None,
        *,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> int:
        """Synchronous load: ``launch`` + ``wait``.

        Returns the number of slots actually loaded. The caller is
        responsible for having allocated ``slot_mapping`` of length
        equal to ``hit_length`` from a prior ``lookup_kv``.
        """
        if self.has_mamba or state_slot is not None:
            entry = self._post_retrieve(
                rid, slot_mapping, state_slot,
                **({"mamba_draft_gpu_blocks": mamba_draft_gpu_blocks}
                   if mamba_draft_gpu_blocks is not None else {}),
            )
            if entry is None:
                if (not slot_mapping.numel()
                        and getattr(getattr(getattr(self, "cache_config", None), "mamba", None), "draft_ring", False)):
                    raise RuntimeError(f"No pending FlexKV draft restore for rid={rid}")
                return 0
            loaded = self._settle_retrieves([entry])[0]
            if getattr(entry.context, "mamba_draft_only", False) is True and entry.drain_status != "success":
                raise RuntimeError(f"FlexKV draft-only restore failed for rid={rid}: {entry.drain_status}")
            return loaded

        if getattr(self, "_sync_load_error", None):
            raise RuntimeError(self._sync_load_error)
        fkv_task_id = self._pending_lookups.pop(rid, -1)
        if fkv_task_id < 0:
            return 0
        context = self._pop_context(
            "_pending_lookup_contexts", rid, "load", fkv_task_id
        )
        load_start_ns = time.perf_counter_ns()

        preflight_error = ""
        swa_slot_mapping = None
        n = slot_mapping.numel()
        leader = self._sync_ctx.is_sync_leader
        remote = self._sync_ctx.should_send_slot_mapping_to_remote
        cross_node_pp = remote or getattr(self._sync_ctx, "is_cross_node_pp", False)
        try:
            self._release_prefetch_result(rid)
            if leader and self.kv_manager is None:
                raise RuntimeError("FlexKV task owner is unavailable")
            if leader or remote:
                slot_mapping_cpu = self._to_cpu_int64(slot_mapping)
                swa_slot_mapping = self._build_swa_slot_mapping(slot_mapping)
        except Exception as exc:
            if not (leader or cross_node_pp):
                raise
            preflight_error = str(exc) or repr(exc)

        if cross_node_pp:
            # SGLang already voted on allocation. Only cross-node PP has
            # preparation on multiple nodes that must finish before dispatch.
            all_prepared = self.sync_load_ready(not preflight_error)
            if all_prepared and remote:
                try:
                    self._send_slot_mapping_to_remote(fkv_task_id, slot_mapping_cpu, swa_slot_mapping)
                except Exception as exc:
                    preflight_error = str(exc) or repr(exc)
            if not all_prepared or not self.sync_load_ready(not preflight_error):
                if remote:
                    self._clear_remote_slot_mapping(fkv_task_id)
                if leader and self.kv_manager is not None:
                    with suppress(Exception):
                        self.kv_manager.cancel([fkv_task_id])
                error = preflight_error or "restore preparation failed on another rank"
                self._log_cache_op(
                    context, "complete", "failed", start_ns=load_start_ns,
                    direction="H2D", transfer_mode="no-layerwise",
                    stage="preflight", error=error,
                )
                if self.sync_load_ready(_fail_open_on_cache_error()):
                    self._log_fail_open_warning("retrieve_kv.preflight", error)
                    return 0
                raise RuntimeError(f"[FlexKV] load preflight failed: {error}")

        outcome = {"ok": False, "error": "", "dma_unknown": False}
        if leader:
            swa_slots = 0 if swa_slot_mapping is None else swa_slot_mapping.numel()
            stage = "preflight"
            try:
                if preflight_error:
                    raise KVLaunchPreDispatchError(preflight_error)
                stage = "launch"
                self.kv_manager.launch(
                    task_ids=[fkv_task_id],
                    slot_mappings=[slot_mapping_cpu],
                    swa_slot_mappings=[swa_slot_mapping],
                    as_batch=True,
                    layerwise_transfer=False,
                )
                stage = "wait"
                self._log_cache_op(
                    context, "launch", "running", direction="H2D",
                    transfer_mode="no-layerwise", slots=n, swa_slots=swa_slots,
                )
                responses = self.kv_manager.wait(
                    [fkv_task_id], timeout=30.0, completely=True
                ) or {}
                status = _status_value(responses.get(fkv_task_id))
                if not _is_terminal_status(status):
                    raise RuntimeError(f"restore returned {status} without confirming H2D drain")
                outcome["ok"] = status == KVResponseStatus.SUCCESS.value
                self._log_cache_op(
                    context, "complete", status, start_ns=load_start_ns,
                    direction="H2D", transfer_mode="no-layerwise",
                    slots=n, swa_slots=swa_slots,
                )
            except Exception as exc:
                error = str(exc) or repr(exc)
                pre_dispatch = stage in ("preflight", "launch") and isinstance(exc, KVLaunchPreDispatchError)
                if pre_dispatch:
                    with suppress(Exception):
                        self.kv_manager.cancel([fkv_task_id])
                    if _fail_open_on_cache_error():
                        self._log_fail_open_warning("retrieve_kv.launch", error)
                    else:
                        outcome["error"] = error
                else:
                    outcome["dma_unknown"] = True
                    outcome["error"] = (
                        f"Task owner failed; destination buffers retained "
                        f"(task {fkv_task_id}, {stage}): {error}"
                    )
                    self._sync_load_error = outcome["error"]
                self._log_cache_op(
                    context, "complete", "failed", start_ns=load_start_ns,
                    direction="H2D", transfer_mode="no-layerwise",
                    stage=stage, error=error,
                )
        if self._sync_ctx.needs_sync:
            outcome = self._sync_ctx.scatter(
                outcome, channel=FlexKVScatterChannel.LOAD_COMPLETION
            )
        if remote and not outcome["ok"] and not outcome["dma_unknown"]:
            self._clear_remote_slot_mapping(fkv_task_id)
        if outcome["dma_unknown"]:
            self._sync_load_error = outcome["error"]
        if outcome["error"]:
            raise RuntimeError(f"[FlexKV] load failed: {outcome['error']}")
        return n if outcome["ok"] else 0

    def start_load_kv_layerwise(
        self,
        rid: str,
        slot_mapping: torch.Tensor,
        state_slot: Optional[int] = None,
        *,
        defer_launch: bool = False,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> Tuple[int, int]:
        """Layerwise load. Fires ``launch(layerwise_transfer=True)`` and
        returns ``(n_slots, producer_id)`` after registering the producer
        with the layer hook so the KV pool blocks on the right eventfds.

        With deferred batched mapping snapshots, return ``(n_slots, -1)``;
        ``flush_layerwise_loads`` selects and registers the producer before
        submitting any DMA.
        """
        if self.has_mamba or state_slot is not None:
            return self._start_mamba_layerwise(rid, slot_mapping, state_slot, defer_launch, mamba_draft_gpu_blocks)
        assert self.enable_layerwise and self.layer_done_counter is not None, (
            "start_load_kv_layerwise called but layerwise transfer is "
            "disabled. Set FLEXKV_ENABLE_LAYERWISE_TRANSFER=1."
        )
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")
        if defer_launch and self._server_client_mode:
            raise ValueError(self._deferred_restore_mode_error)
        if rid in getattr(self, "_prepared_layerwise_loads", {}):
            raise RuntimeError(f"Duplicate prepared layerwise load: rid={rid}")
        receipt = getattr(slot_mapping, "_l2_cpu_slot_receipt", None)
        if (
            receipt is not None
            and defer_launch
            and getattr(self, "_batch_mapping_snapshots", False)
            and not self._sync_ctx.should_send_slot_mapping_to_remote
        ):
            from .allocation_receipts import tensor_version

            owner, version, full, swa = receipt
            if (
                owner() is slot_mapping
                and version is not None
                and version == tensor_version(slot_mapping)
            ):
                if (
                    full.device.type != "cpu"
                    or swa.device.type != "cpu"
                    or full.dtype != torch.int64
                    or swa.dtype != torch.int64
                    or full.numel() != slot_mapping.numel()
                    or swa.numel() > full.numel()
                ):
                    raise RuntimeError("Invalid CPU allocation receipt")
                if any(
                    m.producer_id >= 0 for m in self._prepared_layerwise_loads.values()
                ):
                    raise RuntimeError("Cannot mix registered and deferred mappings")
                task_id = self._pending_lookups.pop(rid, -1)
                context = self._pop_context(
                    "_pending_lookup_contexts", rid, "load", task_id
                )
                prepared = _PreparedLayerwiseLoad(
                    task_id,
                    -1,
                    full,
                    swa if self._swa_kv_pool is not None else None,
                    context,
                    time.perf_counter_ns(),
                    rid=rid,
                )
                prepared._l2_gpu_receipt_source = (slot_mapping, version)
                self._prepared_layerwise_loads[rid] = prepared
                self._l2_cpu_slot_restores = (
                    getattr(self, "_l2_cpu_slot_restores", 0) + 1
                )
                return int(slot_mapping.numel()), -1
        if defer_launch and getattr(self, "_batch_mapping_snapshots", False):
            if self._sync_ctx.should_send_slot_mapping_to_remote:
                raise RuntimeError("Batched mapping snapshots require PP1")
            if any(m.producer_id >= 0 for m in self._prepared_layerwise_loads.values()):
                raise RuntimeError("Cannot mix registered and deferred mappings")
            translate = getattr(
                getattr(self, "_kvcache", None), "translate_loc_from_full_to_swa", None
            )
            swa = (
                translate(slot_mapping)
                if self._swa_kv_pool is not None and translate is not None
                else None
            )
            fkv_task_id = self._pending_lookups.pop(rid, -1)
            context = self._pop_context(
                "_pending_lookup_contexts", rid, "load", fkv_task_id
            )
            self._prepared_layerwise_loads[rid] = _PreparedLayerwiseLoad(
                fkv_task_id, -1, slot_mapping, swa, context, time.perf_counter_ns(), rid=rid
            )
            return int(slot_mapping.numel()), -1
        if any(
            m.producer_id < 0
            for m in getattr(self, "_prepared_layerwise_loads", {}).values()
        ):
            raise RuntimeError("Cannot mix registered and deferred mappings")
        fkv_task_id = self._pending_lookups.pop(rid, -1)
        context = self._pop_context(
            "_pending_lookup_contexts", rid, "load", fkv_task_id
        )
        load_start_ns = time.perf_counter_ns()

        slot_mapping_cpu = self._to_cpu_int64(slot_mapping)
        swa_slot_mapping = self._build_swa_slot_mapping(slot_mapping)
        swa_slots = 0 if swa_slot_mapping is None else int(swa_slot_mapping.numel())
        n = slot_mapping_cpu.numel()

        # Counter selection must be a single global decision.  Choosing from
        # local timing state lets CP ranks cross a batch boundary at different
        # moments under overlap scheduling, so they can wait on eventfds that
        # the leader's FlexKV launch will never signal.
        generation = getattr(self, "_layerwise_generation", 0)
        producer_id = -1
        expected_signal_count = -1
        selected_new_counter = False
        selection_error = None
        if self._sync_ctx.is_sync_leader:
            try:
                if fkv_task_id < 0:
                    raise RuntimeError(f"No pending FlexKV lookup for rid={rid}")
                producer_id = self.layer_done_counter.update_producer()
                selected_new_counter = (
                    self.layer_done_counter.consumer_index != producer_id
                )
                expected_signal_count = self.layer_done_counter.expected_transfer_count(
                    producer_id,
                    allow_unclaimed_active=selected_new_counter,
                )
            except Exception as exc:  # noqa: BLE001
                selection_error = str(exc)

        manifest = {
            "cmd": CMD_LAYERWISE,
            "task_id": fkv_task_id,
            "producer_id": producer_id,
            "generation": generation,
            "slot_count": n,
            "expected_signal_count": expected_signal_count,
            "error": selection_error,
        }
        if self._sync_ctx.needs_sync:
            manifest = self._sync_ctx.scatter(
                manifest,
                channel=FlexKVScatterChannel.LAYERWISE_MANIFEST,
            )

        local_ok = 1
        local_error = None
        registered = False
        transfer_added = False
        try:
            if not isinstance(manifest, dict) or manifest.get("cmd") != CMD_LAYERWISE:
                raise RuntimeError("Invalid FlexKV layerwise manifest")
            if manifest.get("error"):
                raise RuntimeError(str(manifest["error"]))
            if int(manifest["generation"]) != generation:
                raise RuntimeError(
                    "FlexKV layerwise generation mismatch: "
                    f"local={generation}, leader={manifest.get('generation')}"
                )
            if int(manifest["task_id"]) != fkv_task_id or fkv_task_id < 0:
                raise RuntimeError(
                    "FlexKV layerwise task mismatch: "
                    f"local={fkv_task_id}, leader={manifest.get('task_id')}"
                )
            if int(manifest["slot_count"]) != n:
                raise RuntimeError(
                    "FlexKV layerwise slot-count mismatch: "
                    f"local={n}, leader={manifest.get('slot_count')}"
                )
            producer_id = int(manifest["producer_id"])
            expected_signal_count = int(manifest["expected_signal_count"])
            if not 0 <= producer_id < self.layer_done_counter.num_counters:
                raise RuntimeError(f"Invalid FlexKV producer_id={producer_id}")
            if expected_signal_count <= 0:
                raise RuntimeError(
                    f"Invalid FlexKV expected signal count {expected_signal_count}"
                )
            if not self._sync_ctx.is_sync_leader:
                local_expected = self.layer_done_counter.expected_transfer_count(
                    producer_id
                )
                if local_expected != expected_signal_count:
                    raise RuntimeError(
                        "FlexKV layerwise batch boundary differs across ranks: "
                        f"local_expected={local_expected}, "
                        f"leader_expected={expected_signal_count}"
                    )
        except Exception as exc:  # noqa: BLE001
            local_ok = 0
            local_error = str(exc)

        # Include remote slot metadata and local counter registration in the
        # same all-rank preflight. Nothing reaches KVManager.launch until every
        # rank reports that it is ready to consume the leader's counter.
        if local_ok and self._sync_ctx.should_send_slot_mapping_to_remote:
            try:
                self._send_slot_mapping_to_remote(fkv_task_id, slot_mapping_cpu, swa_slot_mapping)
            except Exception as exc:  # noqa: BLE001
                local_ok = 0
                local_error = f"remote slot metadata failed: {exc}"

        if local_ok:
            try:
                if self._sync_ctx.is_sync_leader:
                    self.layer_done_counter.register_task(fkv_task_id, producer_id)
                else:
                    self.layer_done_counter.register_task_with_explicit_counter_id(
                        fkv_task_id, producer_id
                    )
                registered = True
                self.layer_done_counter.set_consumer(fkv_task_id)
                transfer_added = True
                local_signal_count = self.layer_done_counter.events[
                    producer_id
                ].pending_transfers()
                if local_signal_count != expected_signal_count:
                    raise RuntimeError(
                        "FlexKV layerwise signal-count changed during registration: "
                        f"local={local_signal_count}, leader={expected_signal_count}"
                    )
            except Exception as exc:  # noqa: BLE001
                local_ok = 0
                local_error = f"counter registration failed: {exc}"

        self._layerwise_generation = generation + 1
        all_ranks_ok = (
            self._sync_ctx.all_reduce_min(local_ok)
            if self._sync_ctx.needs_sync
            else local_ok
        )
        if all_ranks_ok == 0:
            if self._sync_ctx.should_send_slot_mapping_to_remote:
                self._clear_remote_slot_mapping(fkv_task_id)
            cleanup_ok = 1
            cleanup_error = None
            try:
                if registered or transfer_added:
                    self.layer_done_counter.rollback_prepared_transfer(
                        fkv_task_id,
                        producer_id,
                        transfer_added=transfer_added,
                    )
                elif self._sync_ctx.is_sync_leader and selected_new_counter:
                    self.layer_done_counter.abort_unregistered_selection(producer_id)
            except Exception as exc:  # noqa: BLE001
                cleanup_ok = 0
                cleanup_error = str(exc)
            all_cleanup_ok = (
                self._sync_ctx.all_reduce_min(cleanup_ok)
                if self._sync_ctx.needs_sync
                else cleanup_ok
            )
            if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
                try:
                    if fkv_task_id >= 0:
                        self.kv_manager.cancel([fkv_task_id])
                except Exception as exc:  # noqa: BLE001
                    self._log_cache_op(
                        context,
                        "cleanup",
                        "failed",
                        start_ns=load_start_ns,
                        direction="H2D",
                        transfer_mode="layerwise",
                        stage="prelaunch_cancel",
                        error=str(exc),
                    )
            if all_cleanup_ok == 0:
                raise RuntimeError(
                    "FlexKV layerwise counter rollback failed on at least one rank: "
                    f"{cleanup_error or 'remote rank failure'}"
                )
            self._log_cache_op(
                context,
                "complete",
                "failed",
                start_ns=load_start_ns,
                direction="H2D",
                transfer_mode="layerwise",
                stage="preflight",
                rank=self._sync_ctx.world_rank,
                generation=generation,
                producer_id=producer_id,
                error=local_error or "another rank rejected the pre-launch state",
            )
            self._release_prefetch_result(rid)
            return 0, -1

        self._log_cache_op(
            context,
            "register",
            "ready",
            direction="H2D",
            transfer_mode="layerwise",
            rank=self._sync_ctx.world_rank,
            generation=generation,
            producer_id=producer_id,
            expected_signal_count=expected_signal_count,
        )

        if defer_launch:
            if not hasattr(self, "_prepared_layerwise_loads"):
                self._prepared_layerwise_loads = {}
            self._prepared_layerwise_loads[rid] = _PreparedLayerwiseLoad(
                fkv_task_id, producer_id, slot_mapping_cpu, swa_slot_mapping,
                context, load_start_ns, rid=rid,
            )
            return n, producer_id

        # From this point, failure may mean the server accepted the launch.
        # Retain destination/counter ownership and refuse reset unless launch
        # is acknowledged or confirmed pre-dispatch with clean rollback.
        self._layerwise_batch_launch_error = "Layerwise load launch is unresolved"
        outcome = {"ok": False, "pre_dispatch": False, "error": ""}
        if self._sync_ctx.is_sync_leader:
            try:
                if self.kv_manager is None:
                    raise KVLaunchPreDispatchError("FlexKV task owner is unavailable")
                launched_task_ids = self.kv_manager.launch(
                    task_ids=[fkv_task_id],
                    slot_mappings=[slot_mapping_cpu],
                    swa_slot_mappings=[swa_slot_mapping],
                    as_batch=True,
                    layerwise_transfer=True,
                    counter_id=producer_id,
                    wait_for_dispatch=True,
                )
                if len(launched_task_ids) != 1 or launched_task_ids[0] < 0:
                    raise RuntimeError("Layerwise launch did not return one batch task")
                # A layerwise launch is always merged into a batch task. Track the
                # IDs returned by launch(), not the lookup task ID that the merge
                # removes from FlexKV's task table.
                self._launched_load_tids.extend(launched_task_ids)
                for launched_task_id in launched_task_ids:
                    self._launched_load_contexts[launched_task_id] = replace(
                        context,
                        task_id=launched_task_id,
                        start_ns=load_start_ns,
                    )
                self._log_cache_op(
                    context,
                    "launch",
                    "running",
                    direction="H2D",
                    flexkv_batch_task_ids=launched_task_ids,
                    transfer_mode="layerwise",
                    slots=n,
                    swa_slots=swa_slots,
                    producer_id=producer_id,
                )
                outcome["ok"] = True
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or repr(exc)
                pre_dispatch = isinstance(exc, KVLaunchPreDispatchError)
                if pre_dispatch:
                    if self.kv_manager is not None:
                        with suppress(Exception):
                            self.kv_manager.cancel([fkv_task_id])
                    outcome["pre_dispatch"] = True
                    if _fail_open_on_cache_error():
                        self._log_fail_open_warning(
                            "start_load_kv_layerwise.launch", error
                        )
                    else:
                        outcome["error"] = error
                else:
                    outcome["error"] = (
                        f"Task owner failed; destination buffers retained "
                        f"(task {fkv_task_id}, launch): {error}"
                    )
                self._log_cache_op(
                    context,
                    "complete",
                    "failed",
                    start_ns=load_start_ns,
                    direction="H2D",
                    transfer_mode="layerwise",
                    stage="launch",
                    error=error,
                )
        if self._sync_ctx.needs_sync:
            receipt_error = None
            try:
                outcome = self._sync_ctx.scatter(
                    outcome,
                    channel=FlexKVScatterChannel.LOAD_COMPLETION,
                    blocking=True,
                )
            except Exception as exc:  # noqa: BLE001
                receipt_error = exc
            # A stage leader can finish its send before a downstream rank
            # receives the outcome. Keep all destinations owned until every
            # rank confirms receipt, including ranks that fail to receive it.
            try:
                all_received = self._sync_ctx.all_reduce_min(int(receipt_error is None))
            except Exception as exc:  # noqa: BLE001
                receipt_error = receipt_error or exc
                all_received = 0
            if not all_received:
                self._layerwise_batch_launch_error = "Layerwise launch outcome could not be confirmed"
                raise RuntimeError(self._layerwise_batch_launch_error) from receipt_error
        if not outcome["ok"]:
            if outcome.get("pre_dispatch"):
                if self._sync_ctx.should_send_slot_mapping_to_remote:
                    self._clear_remote_slot_mapping(fkv_task_id)
                cleanup_ok = 1
                cleanup_error = None
                try:
                    self.layer_done_counter.rollback_prepared_transfer(
                        fkv_task_id,
                        producer_id,
                        transfer_added=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    cleanup_ok = 0
                    cleanup_error = str(exc) or repr(exc)
                all_cleanup_ok = (
                    self._sync_ctx.all_reduce_min(cleanup_ok)
                    if self._sync_ctx.needs_sync
                    else cleanup_ok
                )
                if all_cleanup_ok == 0:
                    self._layerwise_batch_launch_error = (
                        "Layerwise counter rollback failed after pre-dispatch launch error: "
                        f"{cleanup_error or 'remote rank failure'}"
                    )
                    raise RuntimeError(self._layerwise_batch_launch_error)
                self._layerwise_batch_launch_error = None
                self._release_prefetch_result(rid)
                if outcome["error"]:
                    raise RuntimeError(
                        f"[FlexKV] layerwise load launch failed: {outcome['error']}"
                    )
                return 0, -1
            self._layerwise_batch_launch_error = (
                outcome["error"]
                or "Layerwise load launch failed with unknown DMA status"
            )
            raise RuntimeError(
                f"[FlexKV] layerwise load launch failed: "
                f"{self._layerwise_batch_launch_error}"
            )
        self._layerwise_batch_launch_error = None
        self._release_prefetch_result(rid)

        return n, producer_id

    def flush_layerwise_loads_for_admission(
        self, request_ids: List[str]
    ) -> Tuple[str, ...]:
        """Return the requests that must be readmitted without a host prefix."""
        try:
            self.flush_layerwise_loads(request_ids)
        except LayerwiseLoadRolledBack as exc:
            return exc.request_ids
        return ()

    def flush_layerwise_loads(self, request_ids: List[str]) -> None:
        """Submit the admitted compute batch through the existing graph merger.

        Preparation retains each request's destinations but submits no DMA.
        With batched snapshots, counter negotiation and CPU readback also wait
        for this call. The scheduler invokes it before forward submission.
        """
        if getattr(self, "_batch_mapping_snapshots", False):
            from flexkv.integration.sglang.batch_restore import flush_batched_mappings

            return flush_batched_mappings(self, request_ids)
        prepared = getattr(self, "_prepared_layerwise_loads", {})
        if not prepared:
            return
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")
        members = [prepared[rid] for rid in request_ids if rid in prepared]
        task_ids = [m.task_id for m in members]
        producer_id = members[0].producer_id if members else -1
        entries = [
            (rid, prepared[rid].task_id, prepared[rid].producer_id,
             int(prepared[rid].slot_mapping.numel()),
             0 if prepared[rid].swa_slot_mapping is None else
             int(prepared[rid].swa_slot_mapping.numel()))
            for rid in request_ids if rid in prepared
        ]
        manifest = {"entries": entries}
        if self._sync_ctx.needs_sync:
            manifest = self._sync_ctx.scatter(
                manifest, channel=FlexKVScatterChannel.LAYERWISE_BATCH
            )
        local_error = None
        try:
            if manifest != {"entries": entries}:
                raise RuntimeError("Layerwise batch members differ across ranks")
            if len(set(request_ids)) != len(request_ids):
                raise RuntimeError("Duplicate request in admitted layerwise batch")
            if set(prepared) - set(request_ids):
                raise RuntimeError("Prepared restore was not admitted to this batch")
            if any(m.producer_id != producer_id for m in members):
                raise RuntimeError("Layerwise batch spans multiple producer counters")
            self.layer_done_counter.validate_prepared_batch(task_ids, producer_id)
        except Exception as exc:
            local_error = str(exc)
        ready = int(local_error is None)
        if self._sync_ctx.needs_sync:
            ready = self._sync_ctx.all_reduce_min(ready)
        if not ready:
            # Nothing was submitted. Retain prepared records for cancellation
            # or reset; never let the model consume an incomplete batch.
            raise RuntimeError(local_error or "Another rank rejected the layerwise batch")

        self._launch_prepared_layerwise_batch(members, task_ids, producer_id)

    def _launch_prepared_layerwise_batch(
        self, members: List[_PreparedLayerwiseLoad], task_ids: List[int], producer_id: int
    ) -> None:
        """Submit only after all-rank preflight, retaining ambiguous ownership."""
        self.layer_done_counter.coalesce_prepared_batch(task_ids, producer_id)
        result = {"error": None, "pre_dispatch": False, "task_ids": []}
        # From this point, failure may mean the server accepted the launch.
        # Retain mappings and refuse reset unless launch was acknowledged or
        # confirmed pre-dispatch with clean all-rank counter rollback.
        self._layerwise_batch_launch_error = "Layerwise batch launch is unresolved"
        if self._sync_ctx.is_sync_leader:
            launch_returned = False
            try:
                if self.kv_manager is None:
                    raise KVLaunchPreDispatchError("FlexKV task owner is unavailable")
                result["task_ids"] = self.kv_manager.launch(
                    task_ids=task_ids,
                    slot_mappings=[m.slot_mapping for m in members],
                    swa_slot_mappings=[m.swa_slot_mapping for m in members],
                    as_batch=True,
                    layerwise_transfer=True,
                    counter_id=producer_id,
                )
                launch_returned = True
                if len(result["task_ids"]) != 1 or result["task_ids"][0] < 0:
                    raise RuntimeError("Layerwise merge did not return one batch task")
                self._launched_load_tids.extend(result["task_ids"])
                for tid in result["task_ids"]:
                    self._launched_load_contexts[tid] = replace(
                        members[0].context, task_id=tid,
                        start_ns=min(m.start_ns for m in members),
                    )
            except Exception as exc:
                result["error"] = str(exc) or repr(exc)
                if not launch_returned and isinstance(exc, KVLaunchPreDispatchError):
                    result["pre_dispatch"] = True
                    result["fail_open"] = _fail_open_on_cache_error()
                    if self.kv_manager is not None:
                        with suppress(Exception):
                            self.kv_manager.cancel(task_ids)
        if self._sync_ctx.needs_sync:
            try:
                result = self._sync_ctx.scatter(
                    result, channel=FlexKVScatterChannel.LAYERWISE_BATCH, blocking=True
                )
            except Exception as exc:
                # Peers may already have a successful dispatch receipt. A rank
                # without an outcome cannot choose a collective on their behalf.
                self._layerwise_batch_launch_error = (
                    "Layerwise batch launch outcome could not be confirmed"
                )
                raise RuntimeError(self._layerwise_batch_launch_error) from exc
        if result["error"]:
            if result.get("pre_dispatch"):
                # Only ranks with the leader's pre-dispatch receipt enter this
                # rendezvous. If a peer lost the receipt, teardown or the group
                # timeout fails the vote before anyone touches the counters.
                rolled_back = tuple(m.rid for m in members if m.rid is not None)
                local_ready = not result["fail_open"] or len(rolled_back) == len(members)
                try:
                    ready_to_rollback = self.sync_load_ready(local_ready)
                except Exception as exc:
                    self._layerwise_batch_launch_error = (
                        "Layerwise batch rollback agreement could not be confirmed"
                    )
                    raise RuntimeError(self._layerwise_batch_launch_error) from exc
                if not ready_to_rollback:
                    self._layerwise_batch_launch_error = (
                        "Missing request identity for rolled-back restore on at least one rank"
                    )
                    raise RuntimeError(self._layerwise_batch_launch_error)
                if self._sync_ctx.should_send_slot_mapping_to_remote:
                    for tid in task_ids:
                        with suppress(Exception):
                            self._clear_remote_slot_mapping(tid)
                cleanup_error = None
                try:
                    self.layer_done_counter.rollback_coalesced_batch(task_ids, producer_id)
                    for member in members:
                        if member.rid is not None:
                            self._release_prefetch_result(member.rid)
                except Exception as exc:
                    cleanup_error = exc
                if not self.sync_load_ready(cleanup_error is None):
                    self._layerwise_batch_launch_error = (
                        "Layerwise batch rollback failed after pre-dispatch launch error: "
                        f"{cleanup_error or 'remote rank failure'}"
                    )
                    raise RuntimeError(self._layerwise_batch_launch_error) from cleanup_error
                self._prepared_layerwise_loads.clear()
                self._layerwise_batch_launch_error = None
                message = f"Layerwise batch launch failed: {result['error']}"
                if result["fail_open"]:
                    if self._sync_ctx.is_sync_leader:
                        self._restore_retry_at = time.monotonic() + 5.0
                    self._log_fail_open_warning("flush_layerwise_loads", message)
                    raise LayerwiseLoadRolledBack(message, rolled_back)
                raise RuntimeError(message)
            self._layerwise_batch_launch_error = result["error"]
            raise RuntimeError(f"Layerwise batch launch failed: {result['error']}")
        self._layerwise_batch_launch_error = None
        self._prepared_layerwise_loads.clear()
        for m in members:
            if m.rid is not None:
                self._release_prefetch_result(m.rid)
            self._log_cache_op(
                m.context, "launch", "running", direction="H2D",
                flexkv_batch_task_ids=result["task_ids"], transfer_mode="layerwise",
                slots=int(m.slot_mapping.numel()), producer_id=producer_id,
                merged_requests=len(members), expected_signal_count=1,
            )

    def drain_launched_loads(self, threshold: int = 1) -> None:
        """Periodic non-blocking sweep on long-lived launched tasks so the
        FlexKV pipe doesn't accumulate. No-op on non-leader ranks."""
        if not self._sync_ctx.is_sync_leader or self.kv_manager is None:
            return
        # Drive detached/cancelled prefetch completion even when no requests
        # or stores remain. Otherwise the final graph can keep CPU blocks pinned
        # until the next request happens to poll the engine.
        if not self._launched_load_tids:
            def _idle_try_wait() -> None:
                retry_at = getattr(self, "_idle_poll_retry_at", 0.0)
                if retry_at and time.monotonic() < retry_at:
                    return
                try:
                    self.kv_manager.try_wait(task_ids=[])
                    if retry_at:
                        self._idle_poll_retry_at = self._idle_poll_backoff_s = 0.0
                except Exception as exc:  # noqa: BLE001
                    delay = getattr(self, "_idle_poll_backoff_s", 0.0)
                    self._idle_poll_backoff_s = min(30.0, max(1.0, delay * 5))
                    self._idle_poll_retry_at = time.monotonic() + self._idle_poll_backoff_s
                    logger.warning(
                        "[FlexKV] drain_launched_loads idle try_wait failed: %s",
                        exc,
                    )
                    log_op = getattr(self, "_log_cache_op", None)
                    new_ctx = getattr(self, "_new_op_context", None)
                    if callable(log_op) and callable(new_ctx):
                        log_op(
                            new_ctx("load", "-"),
                            "poll",
                            "failed",
                            task_id=-1,
                            direction="H2D",
                            flexkv_batch_task_ids=[],
                            transfer_mode="layerwise",
                            error=str(exc),
                        )

            runtime = getattr(
                getattr(self.kv_manager, "kv_task_engine", None), "_runtime", None
            )
            if runtime is not None and hasattr(runtime, "try_call"):

                def progress():
                    engine = self.kv_manager.kv_task_engine
                    if (
                        not engine.graph_to_task
                        and not engine._prefetch_queue
                        and not hasattr(engine, "_prefetch")
                    ):
                        now = time.monotonic()
                        last = getattr(self, "_l2_last_idle_owner_poll", None)
                        if last is not None and now - last < 1:
                            return
                        self._l2_last_idle_owner_poll = now
                    _idle_try_wait()

                runtime.try_call(progress)
                return
            if runtime is not None and getattr(runtime, "background_polling", True):
                if runtime.error or runtime.stopping:
                    raise RuntimeError(
                        "Task owner failed; source buffers retained"
                    ) from runtime.error
                return
            if self.__dict__.get("_l2_features", {}).get("FLEXKV_L2_IDLE_STORE", False):
                engine = getattr(self.kv_manager, "kv_task_engine", None)
                if (
                    engine is not None
                    and not getattr(engine, "graph_to_task", None)
                    and not getattr(engine, "_prefetch_queue", ())
                    and not hasattr(engine, "_prefetch")
                ):
                    now = time.monotonic()
                    previous = getattr(self, "_l2_last_idle_graph_poll", None)
                    if previous is not None and now - previous < 1:
                        return
                    self._l2_last_idle_graph_poll = now
            _idle_try_wait()
            return
        if len(self._launched_load_tids) < threshold:
            return
        task_ids = list(dict.fromkeys(self._launched_load_tids))
        contexts = getattr(self, "_launched_load_contexts", {})
        try:
            responses = (
                self.kv_manager.wait(task_ids, timeout=0.0, completely=True) or {}
            )
        except Exception as exc:  # noqa: BLE001
            context = next(
                (contexts[task_id] for task_id in task_ids if task_id in contexts),
                None,
            )
            context = context or self._new_op_context("load", "-")
            self._log_cache_op(
                context,
                "poll",
                "failed",
                task_id=-1,
                direction="H2D",
                flexkv_batch_task_ids=task_ids,
                transfer_mode="layerwise",
                error=str(exc),
            )
            return
        for task_id, response in responses.items():
            status = _status_value(response)
            if not _is_terminal_status(status):
                continue
            context = self._pop_context(
                "_launched_load_contexts", task_id, "load", task_id
            )
            self._log_cache_op(
                context,
                "complete",
                status,
                direction="H2D",
                transfer_mode="layerwise",
            )
        self._launched_load_tids = [
            task_id
            for task_id in task_ids
            if task_id not in responses
            or not _is_terminal_status(_status_value(responses[task_id]))
        ]

    # ------------------------------------------------------------------
    # Public API — store
    # ------------------------------------------------------------------

    @property
    def is_store_sync_leader(self) -> bool:
        """Whether this rank owns the authoritative FlexKV store decision."""
        return bool(self._sync_ctx.is_sync_leader)

    @property
    def supports_async_store_slot_mapping(self) -> bool:
        """Whether a leader-only pinned slot copy is valid for this topology.

        PP stages need their own stage-local mapping, and SWA needs a GPU-side
        full-to-SWA translation. Keep those paths on the synchronous
        implementation until they have an explicit sideband.
        """
        # TODO: add stage-local mapping sidebands for PP and carry
        # the GPU full-to-SWA translation in the asynchronous store protocol.
        return not bool(getattr(self._sync_ctx, "is_pp_active", False)) and (
            self._swa_kv_pool is None
        )

    @property
    def supports_async_swa_store_slot_mapping(self) -> bool:
        """Accept a checkpoint-time FULL/SWA mapping snapshot without PP."""
        return not bool(getattr(self._sync_ctx, "is_pp_active", False)) and (
            self._swa_kv_pool is None
            or callable(getattr(self._kvcache, "translate_loc_from_full_to_swa", None))
        )

    @property
    def skip_empty_store_polls(self) -> bool:
        """Legacy combined idle capability, safe only without rank sync.

        SGLang also consults this capability before STORE_READY. Preparations
        precede STORE_START and can arrive on different local ticks; skipping
        their readiness protocol on just one CP/TP rank can leave another rank
        in its readiness all-reduce while peers enter the scheduler broadcast.
        Retain collective participation for distributed or unknown contexts.
        """
        return self.skip_empty_store_completion_polls and (
            getattr(self._sync_ctx, "needs_sync", True) is False
        )

    @property
    def skip_empty_store_completion_polls(self) -> bool:
        """Skip only the replicated non-PP completion ledger when empty.

        STORE_START adds an owner on every rank and STORE_COMPLETION removes
        it on every rank. Active ledgers still consume their completion frames.
        This capability does not apply to local, pre-START preparations.
        """
        default = "1" if os.getenv("FLEXKV_L2_PROFILE") == "dsv41" else "0"
        return os.getenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", default) == "1" and (
            getattr(self._sync_ctx, "is_pp_active", True) is False
        )

    def poll_store_events(self, ready_rids: List[str]) -> Tuple[List[str], List[str]]:
        """Poll ordinary store completions and readiness in one fan-out."""
        if self._async_store_ledger is not None:
            raise RuntimeError("Async store ledger requires its own completion protocol")
        self._drain_store_tails()
        if not self._inflight_stores and self.skip_empty_store_completion_polls:
            return [], self.sync_ready_store_rids(ready_rids, require_all_ranks=True)
        completed, responses = self._collect_completed_stores()
        ready = list(ready_rids) if self._sync_ctx.is_sync_leader else []
        if self._sync_ctx.needs_sync:
            frame = self._sync_ctx.scatter(
                {"completed_rids": completed, "ready_rids": ready},
                channel=FlexKVScatterChannel.STORE_EVENTS,
            )
            completed = frame["completed_rids"]
            ready = frame["ready_rids"]
        self._apply_completed_stores(completed, responses)
        ready = self._agree_ready_store_rids(ready, ready_rids, require_all_ranks=True)
        return completed, ready

    def sync_ready_store_rids(
        self, ready_rids: List[str], *, require_all_ranks: bool = False
    ) -> List[str]:
        """Fan out the leader's ready pinned-copy set to every cache rank."""
        payload = list(ready_rids) if self._sync_ctx.is_sync_leader else []
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload,
                channel=FlexKVScatterChannel.STORE_READY,
            )
        if self.has_mamba and getattr(self._sync_ctx, "is_pp_active", False):
            # Upstream stages enter STORE_START once per scattered item. Followers
            # fence their own snapshots before submitting the stage mapping.
            return list(payload)
        return self._agree_ready_store_rids(
            payload, ready_rids, require_all_ranks=require_all_ranks
        )

    def _agree_ready_store_rids(
        self, payload: List[str], ready_rids: List[str], *, require_all_ranks: bool
    ) -> List[str]:
        if require_all_ranks and payload and self._sync_ctx.needs_sync:
            ready = set(ready_rids)
            count = 0
            for rid in payload:
                if rid not in ready:
                    break
                count += 1
            # Every rank fences its own producer stream. The leader's pinned
            # mapping completion alone does not fence other GPUs' KV writes.
            count = self._sync_ctx.all_reduce_min(count)
            payload = payload[:count]
        return list(payload)

    @property
    def forward_pause_owner(self):
        if not self.is_store_sync_leader:
            return None
        return getattr(self.kv_manager, "forward_pause_owner", None)

    def submit_store_kv_batch(self, stores: Sequence[dict]) -> _StoreAdmission:
        """Queue CPU reservation and launch without blocking on their RPCs.

        All ranks call submit/poll in the same order on the scheduler thread.
        The owner only processes retained CPU token and slot snapshots, never
        reads GPU storage or enters a distributed collective. Callers retain
        source locks through native transfer completion or successful reset.
        ``ValueError`` means every rank rejected the batch before any
        reservation, so callers may release its sources immediately.
        """
        batch = self._prepare_store_batch(stores)
        self._pending_store_batch = batch
        self._match_store_batch(batch, asynchronous=True)
        return batch

    def poll_store_kv_batch(self, batch: _StoreAdmission) -> Optional[List[int]]:
        """Return None while reservation is pending; otherwise finalize once."""
        if batch.reset:
            raise RuntimeError("[FlexKV] store admission was reset")
        if batch.result is not None:
            return batch.result
        if batch is not getattr(self, "_pending_store_batch", None):
            raise ValueError("store admission does not belong to this connector")
        ready = (
            int(batch.future.done()) if self._sync_ctx.is_sync_leader else 1
        )
        if self._sync_ctx.pp_size > 1:
            ready = int(self._sync_ctx.scatter_pp(ready))
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            ready = self._sync_ctx.all_reduce_min(ready, skip_pp=True)
        if not ready:
            return None
        return self._complete_store_batch(batch)

    def _prepare_store_batch(self, stores: Sequence[dict]) -> _StoreAdmission:
        if getattr(self, "_pending_store_batch", None) is not None:
            raise ValueError("a store admission is already pending")
        contexts = []
        prepared = []
        snapshots = []
        local_error = ""
        try:
            seen = set()
            for store in stores:
                if store.get("validation_error"):
                    raise ValueError(store["validation_error"])
                rid = store["rid"]
                if rid in seen or rid in self._inflight_stores:
                    raise ValueError(f"duplicate inflight store rid: {rid!r}")
                seen.add(rid)
                tokens, slots = store["token_ids"], store["kv_indices"]
                swa = store.get("swa_indices")
                mamba_mapping = self._mamba_slot_mapping(store.get("state_slot"))
                if mamba_mapping is not None and len(tokens) % self.page_size:
                    raise ValueError("Mamba checkpoint must end exactly on a page boundary")
                if len(tokens) != len(slots):
                    raise ValueError("store token and slot lengths differ")
                for mapping in (slots, swa):
                    if mapping is not None and (
                        mapping.device.type != "cpu" or mapping.dtype != torch.int64
                        or mapping.ndim != 1 or len(mapping) != len(slots)
                    ):
                        raise ValueError("store sidebands must be equal-length CPU int64 vectors")
                n = len(tokens) // self.page_size * self.page_size
                owned = store.get("owned_cpu_snapshot", False)
                cpu_slots = slots[:n] if owned else slots[:n].clone()
                cpu_swa = (
                    None if swa is None else swa[:n] if owned else swa[:n].clone()
                )
                prepared.append((cpu_slots, cpu_swa, n))
                from flexkv.common.block import as_immutable_int64_tokens
                snapshots.append(dict(store, token_ids=as_immutable_int64_tokens(tokens)[:n],
                                      kv_indices=cpu_slots, swa_indices=cpu_swa,
                                      mamba_slot_mapping=mamba_mapping,
                                      mamba_draft_gpu_blocks=self._snapshot_mamba_draft_pages(
                                          store.get("mamba_draft_gpu_blocks"), checkpoint_tokens=n),
                                      namespace=None if store.get("namespace") is None else list(store["namespace"])))
                contexts.append(self._new_op_context(
                    "store", rid, store.get("sglang_req_id", _SGLANG_REQ_ID_UNSET),
                ))
        except Exception as exc:
            local_error = str(exc)
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            valid = self._sync_ctx.all_reduce_min(int(not local_error), skip_pp=True)
        else:
            valid = int(not local_error)
        stage_error = ""
        if not valid:
            stage_error = local_error or "another rank rejected the store batch"
        elif self.has_mamba and getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            local_slots = [int(s["mamba_slot_mapping"][0]) if s["mamba_slot_mapping"] is not None else -1
                           for s in snapshots]
            if getattr(getattr(self, "model_config", None), "cp_size", 1) > 1:
                for s in snapshots:
                    digest = self._full_page_digest(s["kv_indices"])
                    local_slots.extend(np.frombuffer(digest, dtype="<u4").tolist())
            for s in snapshots:
                pages = s["mamba_draft_gpu_blocks"]
                if pages is not None:
                    local_slots.extend(np.frombuffer(self._draft_page_digest(pages), dtype="<u4").tolist())
            minimum, maximum = self._sync_ctx.all_reduce_minmax_values(local_slots, skip_pp=True)
            if minimum != maximum:
                stage_error = "Mamba store state_slot differs or Full pages differ across stage ranks"
        if stage_error:
            if not self._uses_pp_stage_mapping():
                raise ValueError(stage_error)
            # Under PP independent-slot mapping, raising here would skip
            # scatter(STORE_START) and strand peer PP stages. Keep the batch
            # aligned through STORE_START: if this is the global leader, it
            # skips put_match_batch and broadcasts active=False; if a non-leader
            # stage failed, its stage leader reports failed=True for each active
            # task_id so PPStageMappingCoordinator aborts it cleanly.
            pp_rank = getattr(getattr(self, "rank_info", None), "pp_rank", -1)
            logger.warning(
                "[FlexKV-PP] store batch rejected on pp_rank=%s; deferring abort through STORE_START: %s",
                pp_rank,
                stage_error,
            )
            stub_snapshots = [dict(s) for s in stores]
            stub_prepared = [(None, None, 0) for _ in stores]
            stub_contexts = [
                self._new_op_context("store", s["rid"], s.get("sglang_req_id", _SGLANG_REQ_ID_UNSET))
                for s in stores
            ]
            return _StoreAdmission(
                stub_snapshots, stub_prepared, stub_contexts, [], [],
                local_error=stage_error,
            )
        return _StoreAdmission(
            snapshots, prepared, contexts,
            [i for i, p in enumerate(prepared) if p[2]], [],
        )

    def _validate_store_snapshots(self, batch):
        page = self.page_size
        offsets = np.arange(page, dtype=np.int64)
        for slots, swa, n in batch.prepared:
            for mapping in (slots, None if swa is None else self._trim_swa_slot_mapping(swa.numpy())):
                if mapping is None:
                    continue
                values = np.asarray(mapping)
                if values.size == 0:
                    continue
                if values.size % page or np.any(values < 0):
                    raise ValueError("invalid GPU page mapping length or negative slot")
                pages = values.reshape(-1, page)
                reps = pages[:, 0]
                if (np.any(reps % page) or np.unique(reps).size != reps.size
                        or np.any(pages != reps[:, None] + offsets)):
                    raise ValueError("invalid GPU page mapping alignment, duplicates or contiguity")

    def _match_store_batch(self, batch: _StoreAdmission, *, asynchronous: bool) -> None:
        if not self._sync_ctx.is_sync_leader:
            return
        batch.future = Future()
        batch.asynchronous = asynchronous
        batch.starts = [
            dict(rid=s["rid"], task_id=-1, active=False, slot_count=p[2],
                 unmatched_count=0, unmatched_mask=[])
            for s, p in zip(batch.stores, batch.prepared, strict=False)
        ]
        try:
            batch.requests = [
                dict(
                    token_ids=np.ascontiguousarray(
                        batch.stores[i]["token_ids"], dtype=np.int64,
                    )[:batch.prepared[i][2]],
                    token_mask=None, namespace=batch.stores[i].get("namespace"),
                    compact_result=os.getenv("FLEXKV_COMPACT_PUT", "1") != "0",
                    **({"mamba_aware": batch.stores[i].get("mamba_slot_mapping") is not None}
                       if self.has_mamba else {}),
                )
                for i in batch.positions
            ]
            if not batch.requests or self.kv_manager is None:
                batch.future.set_result([])
            elif asynchronous:
                reservation = self.kv_manager.put_match_batch_async(
                    batch.requests, validate_slots=lambda: self._validate_store_snapshots(batch))
                reservation.add_done_callback(
                    lambda done: self._continue_store_batch(batch, done)
                )
            else:
                batch.future.set_result(self.kv_manager.put_match_batch(
                    batch.requests, validate_slots=lambda: self._validate_store_snapshots(batch)))
        except Exception as exc:
            batch.future.set_exception(exc)

    def _prepare_store_launch(self, batch: _StoreAdmission):
        if len(batch.matches) != len(batch.positions):
            raise RuntimeError("store batch match response length mismatch")
        task_ids, mappings, swa_mappings, active_positions, skipped = [], [], [], [], []
        for i, (task_id, mask, needs_transfer) in zip(batch.positions, batch.matches, strict=False):
            slots, swa, n = batch.prepared[i]
            compact = isinstance(mask, PutTokenRange)
            if compact:
                if mask.size != n:
                    raise ValueError("store match range length mismatch")
                count = mask.stop - mask.start
                selection = slice(mask.start, mask.stop)
            else:
                mask = np.asarray(mask, dtype=np.bool_)
                if mask.ndim != 1 or len(mask) != n:
                    raise ValueError("store match mask length mismatch")
                count = int(np.count_nonzero(mask))
                selection = mask
            if not needs_transfer:
                skipped.append(int(task_id))
                continue
            mappings.append(slots.numpy()[selection])
            swa_mappings.append(
                None if swa is None else self._trim_swa_slot_mapping(
                    swa.numpy()[selection] if count else swa.numpy()
                )
            )
            need_mask = (
                getattr(self._sync_ctx, "is_cross_node_pp", False)
                or self._uses_pp_stage_mapping()
            )
            if compact and need_mask:
                mask = mask.to_mask()
            # An empty Full mask can still own L2->L3 work and a SWA snapshot.
            task_ids.append(int(task_id))
            active_positions.append(i)
            batch.starts[i].update(
                task_id=int(task_id), unmatched_count=count,
                unmatched_mask=mask if need_mask else [],
            )
        return task_ids, mappings, swa_mappings, active_positions, skipped

    def _continue_store_batch(self, batch: _StoreAdmission, reservation: Future) -> None:
        # Owner callbacks only touch this batch's retained CPU snapshots. No
        # distributed operation or scheduler-owned bookkeeping runs here.
        try:
            batch.matches = reservation.result()
            if batch.resetting:
                batch.future.set_result(batch.matches)
                return
            task_ids, mappings, swa_mappings, active_positions, skipped = (
                self._prepare_store_launch(batch)
            )

            def launched(done):
                try:
                    done.result()
                    for i in active_positions:
                        batch.starts[i]["active"] = True
                    batch.future.set_result(batch.matches)
                except Exception as exc:
                    batch.future.set_exception(exc)

            def launch():
                try:
                    if batch.resetting or not task_ids:
                        batch.future.set_result(batch.matches)
                        return
                    batch.launch_started = True
                    if self._uses_pp_stage_mapping():
                        for i in active_positions:
                            batch.starts[i]["active"] = True
                        batch.future.set_result(batch.matches)
                    else:
                        self.kv_manager.launch_async(
                            task_ids=task_ids, slot_mappings=mappings,
                            swa_slot_mappings=swa_mappings,
                            layerwise_transfer=False,
                            **({"mamba_slot_mappings":
                                [batch.stores[i]["mamba_slot_mapping"] for i in active_positions]}
                               if self.has_mamba else {}),
                        ).add_done_callback(launched)
                except Exception as exc:
                    batch.future.set_exception(exc)

            def retired(done):
                try:
                    done.result()
                    launch()
                except Exception as exc:
                    batch.future.set_exception(exc)

            if skipped:
                self.kv_manager.cancel_async(skipped).add_done_callback(retired)
            else:
                launch()
        except Exception as exc:
            batch.future.set_exception(exc)

    def _complete_store_batch(self, batch: _StoreAdmission) -> List[int]:
        if batch.error:
            raise RuntimeError(f"[FlexKV] store batch failed: {batch.error}")
        try:
            result = self._finalize_store_batch(batch)
        except Exception as exc:
            if not batch.error:
                # Failure after launch/publication cannot be retried as a
                # second launch. Keep the snapshots until reset proves drain.
                batch.error = str(exc)
                batch.retain_slots = True
            raise
        batch.result = result
        self._pending_store_batch = None
        return result

    def _finalize_store_batch(self, batch: _StoreAdmission) -> List[int]:
        stores, prepared, contexts = batch.stores, batch.prepared, batch.contexts

        starts = batch.starts if batch.starts is not None else [
            dict(rid=s["rid"], task_id=-1, active=False, slot_count=p[2],
                 unmatched_count=0, unmatched_mask=[])
            for s, p in zip(stores, prepared, strict=False)
        ]
        payload = {"stores": starts, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                batch.matches = batch.future.result()
                if not batch.asynchronous:
                    task_ids, mappings, swa_mappings, active_positions, skipped = (
                        self._prepare_store_launch(batch)
                    )
                    if skipped:
                        self.kv_manager.cancel(skipped)
                    if task_ids:
                        if self._uses_pp_stage_mapping():
                            for tid, sm, i in zip(task_ids, mappings, active_positions, strict=False):
                                self._report_pp_store_mapping(tid, sm, batch.stores[i])
                        else:
                            batch.launch_started = True
                            self.kv_manager.launch(
                                task_ids=task_ids, slot_mappings=mappings,
                                swa_slot_mappings=swa_mappings, as_batch=False,
                                layerwise_transfer=False, wait_for_dispatch=True,
                                **({"mamba_slot_mappings":
                                [batch.stores[i]["mamba_slot_mapping"] for i in active_positions]}
                                   if self.has_mamba else {}),
                            )
                        for i in active_positions:
                            starts[i]["active"] = True
            except Exception as exc:
                payload["error"] = str(exc)
                allocated = [int(match[0]) for match in batch.matches or ()]
                recovery_task_ids = getattr(exc, "task_ids", None)
                if recovery_task_ids:
                    allocated = list(recovery_task_ids)
                    batch.matches = [(tid, None, None) for tid in allocated]
                if getattr(exc, "retain_slots", False):
                    payload["retain_slots"] = True
                if allocated:
                    try:
                        self.kv_manager.cancel(allocated)
                        if batch.launch_started or recovery_task_ids:
                            responses = self.kv_manager.wait(
                                allocated, timeout=30.0, completely=True,
                            ) or {}
                            if any(
                                tid not in responses
                                or not _is_terminal_status(_status_value(responses[tid]))
                                for tid in allocated
                            ):
                                raise RuntimeError("store launch drain incomplete; retain GPU slots")
                    except Exception as cleanup_error:
                        payload["error"] += f"; cleanup failed: {cleanup_error}"
                        payload["retain_slots"] = True
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.STORE_START,
            )
        if payload["error"]:
            batch.error = payload["error"]
            batch.retain_slots = bool(payload.get("retain_slots"))
            if payload.get("retain_slots"):
                for start, context in zip(payload["stores"], contexts, strict=False):
                    if start["task_id"] >= 0:
                        context.task_id = start["task_id"]
                        self._inflight_stores[start["rid"]] = start["task_id"]
                        self._inflight_store_contexts[start["rid"]] = context
            raise RuntimeError(f"[FlexKV] store batch failed: {payload['error']}")
        starts = payload["stores"]
        if len(starts) != len(stores):
            raise RuntimeError("[FlexKV] store-start batch length mismatch")
        result = []

        def _abort_remaining_pp_tasks(from_idx: int, reason: str) -> None:
            if not (
                self._uses_pp_stage_mapping()
                and self._sync_ctx.is_pp_stage_leader
                and not self._sync_ctx.is_sync_leader
            ):
                return
            for rem in starts[from_idx:]:
                rem_tid = int(rem.get("task_id", -1))
                if rem.get("active") and rem_tid >= 0:
                    self._report_pp_stage_mapping(
                        rem_tid, None, None, failed=True, error=reason
                    )

        for idx, (store, prepared_store, context, start) in enumerate(
            zip(stores, prepared, contexts, starts, strict=False)
        ):
            rid = store["rid"]
            slots, swa, n = prepared_store
            if start["rid"] != rid:
                _abort_remaining_pp_tasks(idx, f"store-start rid mismatch: leader={start['rid']!r} local={rid!r}")
                raise RuntimeError("[FlexKV] store-start rid/slot mismatch")
            if not start["active"]:
                self._log_cache_op(
                    context, "complete", "skipped", direction="D2H",
                    reason="pp_stage_rejected" if batch.local_error else ("already_cached" if n else "partial_block"),
                    tokens=0,
                )
                result.append(-1)
                continue
            task_id = int(start["task_id"])
            if task_id < 0:
                raise RuntimeError("[FlexKV] invalid store task id")
            if not batch.local_error and start["slot_count"] != n:
                _abort_remaining_pp_tasks(
                    idx,
                    f"store-start slot_count mismatch: leader={start['slot_count']} local={n}",
                )
                raise RuntimeError("[FlexKV] store-start rid/slot mismatch")
            if batch.local_error and self._uses_pp_stage_mapping():
                if self._sync_ctx.is_pp_stage_leader and not self._sync_ctx.is_sync_leader:
                    self._report_pp_stage_mapping(
                        task_id, None, None, failed=True, error=batch.local_error
                    )
                if rid in self._inflight_stores:
                    result.append(-1)
                    continue
            elif (self._uses_pp_stage_mapping() and self._sync_ctx.is_pp_stage_leader
                  and (batch.asynchronous or not self._sync_ctx.is_sync_leader)):
                mask = np.asarray(start["unmatched_mask"], dtype=np.bool_)
                if len(mask) != n:
                    _abort_remaining_pp_tasks(
                        idx,
                        f"invalid per-PP store mask length: mask={len(mask)} local={n}",
                    )
                    raise RuntimeError("[FlexKV] invalid per-PP store mask")
                mapping = slots.numpy()
                if (not self.has_mamba_draft_tail or store["mamba_slot_mapping"] is None
                        or store.get("mamba_draft_gpu_blocks") is not None):
                    mapping = mapping[mask]
                self._report_pp_store_mapping(task_id, mapping, store)
            elif self._sync_ctx.should_send_slot_mapping_to_remote:
                mask = np.asarray(start["unmatched_mask"], dtype=np.bool_)
                if len(mask) != n:
                    raise RuntimeError("[FlexKV] invalid cross-node store mask")
                swa_mapping = None if swa is None else self._trim_swa_slot_mapping(
                    swa[mask] if start["unmatched_count"] else swa
                )
                self._send_slot_mapping_to_remote(task_id, slots[mask], swa_mapping)
            context.task_id = task_id
            self._inflight_stores[rid] = task_id
            self._inflight_store_contexts[rid] = context
            self._log_cache_op(
                context, "launch", "running", direction="D2H",
                transfer_mode="no-layerwise", tokens=start["unmatched_count"],
            )
            result.append(task_id)
        return result

    def _drain_pending_store_batch(self) -> None:
        owner = self.forward_pause_owner
        if owner is not None:
            owner.resume()
        batch = getattr(self, "_pending_store_batch", None)
        if batch is None:
            return
        batch.resetting = True
        status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                try:
                    # Reservation may already have filled matches while launch
                    # is still queued. Fence the complete owner pipeline first.
                    batch.matches = batch.future.result(timeout=30)
                except Exception as exc:
                    if not batch.future.done() or getattr(exc, "retain_slots", False):
                        raise
                    if batch.matches is None:
                        batch.matches = [
                            (tid, None, None) for tid in getattr(exc, "task_ids", ())
                        ]
                task_ids = [int(match[0]) for match in batch.matches]
                if task_ids:
                    self.kv_manager.cancel(task_ids)
                    responses = self.kv_manager.wait(
                        task_ids, timeout=30.0, completely=True,
                    ) or {}
                    if any(
                        tid not in responses
                        or not _is_terminal_status(_status_value(responses[tid]))
                        for tid in task_ids
                    ):
                        raise RuntimeError("store reservation drain incomplete; retain GPU slots")
            except Exception as exc:
                status = {"ok": False, "error": str(exc)}
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            status = self._sync_ctx.scatter(
                status,
                channel=FlexKVScatterChannel.STORE_RESET,
                blocking=True,
                skip_pp=True,
            )
        if not status["ok"]:
            raise RuntimeError("[FlexKV] store admission reset failed: " + status["error"])
        batch.reset = True
        self._pending_store_batch = None

    def store_kv(
        self,
        rid: str,
        token_ids: Sequence[int],
        kv_indices: torch.Tensor,
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
        *,
        owned_cpu_snapshot: bool = False,
        swa_indices: Optional[torch.Tensor] = None,
        prepared_remote_match: Optional[StoreMatch] = None,
    ) -> int:
        """Schedule a write back from GPU into FlexKV.

        The sync leader runs ``put_match`` and ``launch``. Its result is
        fanned out to every PP/CP/TP rank so every rank retains ownership
        of the source GPU slots until the store completes. A remote PP
        stage leader also forwards its local slot mapping.

        Returns the FlexKV task id of the in-flight store, or -1 if
        nothing needed to be written.
        """
        if getattr(self, "_store_batch_error", None):
            raise RuntimeError(self._store_batch_error)
        member = StoreKVRequest(rid, token_ids, kv_indices, sglang_req_id, namespace, swa_indices)
        launches = []
        context, indices, start = self._prepare_store_start(
            member, launches, prepared_remote_match=prepared_remote_match,
            owned_cpu_snapshot=owned_cpu_snapshot,
        )
        if start is None:
            return -1
        sync = self._sync_ctx
        remote_task_id = -1
        if getattr(sync, "is_cross_node_pp", False):
            # Share the plan and vote on stage-local mappings before D2H can
            # read from any rank's source pages.
            start["active"] = bool(launches)
            start = sync.scatter(start, channel=FlexKVScatterChannel.STORE_START)
            remote_task_id = self._validate_store_start(rid, indices, start)
            if remote_task_id < 0:
                return -1
            error = ""
            if sync.should_send_slot_mapping_to_remote:
                try:
                    self._send_remote_store_slots(remote_task_id, indices, swa_indices, start["unmatched_mask"])
                except Exception as exc:
                    error = str(exc) or repr(exc)
            if not sync.all_reduce_min(int(not error)):
                if sync.should_send_slot_mapping_to_remote:
                    self._clear_remote_slot_mapping(remote_task_id)
                if sync.is_sync_leader:
                    self.kv_manager.cancel([remote_task_id])
                error = error or "another rank rejected its remote slot mapping"
                if sync.all_reduce_min(int(_fail_open_on_cache_error())):
                    self._log_fail_open_warning("store_kv.preflight", error)
                    return -1
                raise RuntimeError(f"[FlexKV] store preflight failed: {error}")

        self._launch_store_tasks(launches, allow_fail_open=True)
        if self._sync_ctx.needs_sync:
            with self._store_profile_scope("flexkv.connector.store.scatter_start"):
                start = self._sync_ctx.scatter(start, channel=FlexKVScatterChannel.STORE_START)
        if remote_task_id >= 0 and sync.should_send_slot_mapping_to_remote and not start.get("active"):
            self._clear_remote_slot_mapping(remote_task_id)
        task_id = self._validate_store_start(rid, indices, start)
        return self._accept_store_start(rid, context, task_id)

    def store_kv_many(self, members: Iterable[StoreKVRequest]) -> List[int]:
        """Launch the ordered STORE_READY prefix and replicate a single start frame.

        All participating ranks enter even on a local preparation error. No rank
        releases source pages until the full frame passes the ownership vote.
        """
        if getattr(self, "_store_batch_error", None):
            raise RuntimeError(self._store_batch_error)
        entries = []
        launches = []
        starts = []
        task_ids = []
        seen = set()
        error = ""
        sync = self._sync_ctx
        if getattr(sync, "is_cross_node_pp", False):
            # A remote PP stage supplies its own physical mapping per launch.
            return [
                self.store_kv(
                    member.rid,
                    member.token_ids,
                    member.kv_indices,
                    sglang_req_id=member.sglang_req_id,
                    namespace=member.namespace,
                    swa_indices=member.swa_indices,
                )
                for member in members
            ]
        # A transport error or a partially submitted graph has unknown ownership.
        # A retry/reset must not recycle the caller's source pages in that state.
        self._store_batch_error = "FlexKV store batch ownership unresolved"
        try:
            for member in members:
                if member.rid in seen:
                    raise ValueError(f"duplicate store rid {member.rid!r}")
                seen.add(member.rid)
                context, indices, start = self._prepare_store_start(member, launches)
                entries.append((member.rid, indices, context))
                starts.append(
                    start
                    if start is not None
                    else {
                        "rid": member.rid,
                        "slot_count": 0,
                        "active": False,
                        "task_id": -1,
                    }
                )
            self._launch_store_tasks(launches)
        except Exception as exc:
            error = repr(exc)
        frame = {"kind": "store_batch_v1", "starts": starts, "error": error}
        if sync.needs_sync:
            with self._store_profile_scope("flexkv.connector.store.scatter_start"):
                frame = sync.scatter(frame, channel=FlexKVScatterChannel.STORE_START)
        try:
            if frame["kind"] != "store_batch_v1" or frame["error"]:
                raise RuntimeError(frame.get("error") or "unrecognized store batch")
            starts = frame["starts"]
            if len(starts) != len(entries):
                raise ValueError("store batch size mismatch")
            for (rid, indices, _), start in zip(entries, starts, strict=False):
                if type(start.get("active")) is not bool:
                    raise ValueError(f"invalid store batch status for {rid!r}")
                if type(start.get("slot_count")) is not int or start["slot_count"] != len(indices):
                    raise ValueError(f"store batch slot count mismatch for {rid!r}")
                task_ids.append(self._validate_store_start(rid, indices, start))
            active = [tid for tid in task_ids if tid >= 0]
            if len(set(active)) != len(active):
                raise ValueError("duplicate active store task id")
        except Exception as exc:
            error = error or repr(exc)
        accepted = not error
        if sync.needs_sync:
            accepted = bool(sync.all_reduce_min(int(accepted)))
        if not accepted:
            self._store_batch_error += ": " + (error or "rejected on another rank")
            raise RuntimeError(self._store_batch_error)
        for (rid, _, context), task_id in zip(entries, task_ids, strict=True):
            self._accept_store_start(rid, context, task_id)
        self._store_batch_error = None
        return task_ids

    def _prepare_store_start(
        self, member: StoreKVRequest, launches: List[_StoreLaunch], *,
        owned_cpu_snapshot: bool = False,
        prepared_remote_match: Optional[StoreMatch] = None,
    ):
        rid, token_ids, kv_indices = member.rid, member.token_ids, member.kv_indices
        swa_indices, namespace, sglang_req_id = member.swa_indices, member.namespace, member.sglang_req_id
        if rid in self._inflight_stores:
            raise RuntimeError(f"[FlexKV] store still owns source slots for rid={rid!r}")
        context = self._new_op_context("store", rid, sglang_req_id)
        n = len(token_ids)
        if n != len(kv_indices):
            raise ValueError(
                f"store_kv: token_ids has {n} entries but kv_indices "
                f"has {len(kv_indices)} entries"
            )
        if swa_indices is not None and (
            swa_indices.device.type != "cpu" or swa_indices.dtype != torch.int64
            or swa_indices.ndim != 1 or len(swa_indices) != n
        ):
            raise ValueError("store_kv: swa_indices must be an aligned CPU int64 FULL-length snapshot")

        # Page-align inputs *before* put_match so the FlexKV allocator
        # only reserves slots that line up with the slot_mapping we send.
        if self.page_size > 1:
            aligned_len = (n // self.page_size) * self.page_size
            if aligned_len == 0:
                self._log_cache_op(
                    context,
                    "complete",
                    "skipped",
                    direction="D2H",
                    reason="partial_block",
                    tokens=0,
                )
                return context, kv_indices[:0], None
            if aligned_len < n:
                token_ids = token_ids[:aligned_len]
                kv_indices = kv_indices[:aligned_len]
                if swa_indices is not None:
                    swa_indices = swa_indices[:aligned_len]
                n = aligned_len

        store_start = {
            "rid": rid,
            "task_id": -1,
            "active": False,
            "slot_count": n,
            "unmatched_count": 0,
            "unmatched_mask": [],
            "error": "",
        }
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            if self._is_store_in_cooldown() and _fail_open_on_cache_error():
                self._log_cache_op(
                    context,
                    "complete",
                    "skipped",
                    direction="D2H",
                    reason="store_cooldown",
                    tokens=0,
                )
                return context, kv_indices, store_start
            with self._store_profile_scope("flexkv.connector.store.tokens_to_numpy"):
                if isinstance(prepared_remote_match, PreparedStoreMatch):
                    token_ids_np = prepared_remote_match.sequence.token_ids
                    if len(token_ids_np) != n:
                        raise ValueError("Prepared PUT token count differs from the aligned slot count")
                else:
                    token_ids_np = np.asarray(token_ids, dtype=np.int64)
            match_error: Optional[Exception] = None
            try:
                with self._store_profile_scope("flexkv.connector.store.put_match"):
                    lookup = (
                        {} if prepared_remote_match is None
                        else {"prepared_remote_match": prepared_remote_match}
                    )
                    # A slice aliases its input. Only the asynchronous ledger
                    # owns CPU snapshots for the entire transfer lifetime.
                    if owned_cpu_snapshot and not self._sync_ctx.is_cross_node_pp:
                        lookup["compact_result"] = True
                    res = self.kv_manager.put_match(
                        token_ids=token_ids_np, token_mask=None, namespace=namespace,
                        skip_empty=True, **lookup
                    )
            except Exception as exc:  # noqa: BLE001
                match_error = exc
                res = None
            if res is None:
                if match_error is not None and _fail_open_on_cache_error():
                    self._enter_store_cooldown(str(match_error) or repr(match_error))
                self._log_cache_op(
                    context,
                    "complete",
                    "failed",
                    direction="D2H",
                    stage="put_match",
                    reason="no_response" if match_error is None else None,
                    error=str(match_error) if match_error is not None else None,
                )
            else:
                fkv_task_id, unmatched_mask = res
                # TP/CP followers only need the task id to retain their local
                # radix-node ownership.  Broadcasting one Python bool per
                # prompt token made the common TP-only write-through path
                # serialize/deserialise tens of thousands of objects per
                # request.  Only cross-node PP receivers need the mask to
                # construct their stage-local slot mapping.
                needs_remote_mask = bool(
                    getattr(self._sync_ctx, "is_cross_node_pp", False)
                )
                if isinstance(unmatched_mask, PutTokenRange):
                    slot_selection = slice(unmatched_mask.start, unmatched_mask.stop)
                    unmatched_count = unmatched_mask.stop - unmatched_mask.start
                else:
                    slot_selection = unmatched_mask
                    unmatched_count = int(np.count_nonzero(unmatched_mask))
                mask_list = (
                    unmatched_mask.tolist()
                    if needs_remote_mask and hasattr(unmatched_mask, "tolist")
                    else list(unmatched_mask)
                    if needs_remote_mask
                    else []
                )
                store_start.update(
                    task_id=int(fkv_task_id),
                    unmatched_count=unmatched_count,
                    unmatched_mask=mask_list,
                )
                context.task_id = int(fkv_task_id)
                if fkv_task_id >= 0:
                    try:
                        with self._store_profile_scope(
                            "flexkv.connector.store.filter_slot_mapping"
                        ):
                            filtered = (kv_indices[slot_selection].contiguous()
                                        if unmatched_count else kv_indices[:0])
                        with self._store_profile_scope(
                            "flexkv.connector.store.slot_mapping_to_cpu"
                        ):
                            slot_mapping_cpu = self._to_cpu_int64(filtered)
                            swa_slot_mapping = None
                            if swa_indices is not None:
                                swa_slot_mapping = self._mapped_swa_tail(swa_indices)
                            elif getattr(getattr(self, "cache_config", None), "enable_swa_transfer", True) is not False:
                                swa_slot_mapping = self._build_swa_slot_mapping(kv_indices[-self.page_size:])
                    except Exception as exc:
                        self.kv_manager.cancel([fkv_task_id])
                        store_start["error"] = str(exc) or repr(exc)
                    else:
                        launches.append(_StoreLaunch(
                            store_start, context, slot_mapping_cpu, swa_slot_mapping
                        ))
                else:
                    self._log_cache_op(
                        context,
                        "complete",
                        "skipped",
                        direction="D2H",
                        reason="already_cached",
                        tokens=0,
                    )

        return context, kv_indices, store_start

    def _launch_store_tasks(
        self, launches: List[_StoreLaunch], *, allow_fail_open: bool = False
    ) -> None:
        if not launches:
            return
        try:
            with self._store_profile_scope("flexkv.connector.store.kvmanager_launch"):
                # The SDK submits these graphs together. Keeping the child task IDs
                # preserves individual D2H completion, tail polling and source locks.
                self.kv_manager.launch(
                    task_ids=[plan.start["task_id"] for plan in launches],
                    slot_mappings=[plan.slots for plan in launches],
                    swa_slot_mappings=[plan.swa_slots for plan in launches],
                    as_batch=False,
                    layerwise_transfer=False,
                )
        except Exception as exc:
            err_msg = str(exc) or repr(exc)
            fail_open = (
                allow_fail_open
                and len(launches) == 1
                and isinstance(exc, KVLaunchPreDispatchError)
                and _fail_open_on_cache_error()
            )
            if fail_open:
                self._log_fail_open_warning("store_kv.launch", err_msg)
                self._enter_store_cooldown(err_msg)
            for plan in launches:
                if isinstance(exc, KVLaunchPreDispatchError):
                    plan.start["active"] = False
                if fail_open:
                    task_id = int(plan.start.get("task_id", -1))
                    if task_id >= 0:
                        with suppress(Exception):
                            self.kv_manager.cancel([task_id])
                    plan.start["task_id"] = -1
                    plan.start["error"] = ""
                else:
                    plan.start["error"] = err_msg
                self._log_cache_op(
                    plan.context,
                    "complete",
                    "failed",
                    direction="D2H",
                    transfer_mode="no-layerwise",
                    stage="launch",
                    error=err_msg,
                )
            return
        for plan in launches:
            plan.start["active"] = True
            self._log_cache_op(
                plan.context,
                "launch",
                "running",
                direction="D2H",
                transfer_mode="no-layerwise",
                tokens=plan.start["unmatched_count"],
                slots=int(plan.slots.numel()),
                swa_slots=0 if plan.swa_slots is None else int(plan.swa_slots.numel()),
            )

    @staticmethod
    def _validate_store_start(rid, kv_indices, store_start) -> int:
        if store_start.get("rid") != rid:
            raise RuntimeError(
                "[FlexKV] store-start rid mismatch: "
                f"local={rid!r}, leader={store_start.get('rid')!r}"
            )
        if store_start.get("error"):
            raise RuntimeError(
                f"[FlexKV] store launch failed: {store_start['error']}"
            )
        if not store_start.get("active"):
            return -1

        fkv_task_id = int(store_start["task_id"])
        slot_count = int(store_start.get("slot_count", -1))
        if fkv_task_id < 0 or slot_count != len(kv_indices):
            raise RuntimeError(
                "[FlexKV] invalid store-start payload: "
                f"task_id={fkv_task_id}, slot_count={slot_count}, "
                f"slot_len={len(kv_indices)}"
            )

        return fkv_task_id

    def _send_remote_store_slots(self, task_id, kv_indices, swa_indices, unmatched_mask):
        if len(unmatched_mask) != len(kv_indices):
            raise RuntimeError(
                "[FlexKV] invalid cross-node store mask: "
                f"mask_len={len(unmatched_mask)}, slot_len={len(kv_indices)}"
            )
        mask = torch.as_tensor(unmatched_mask, dtype=torch.bool, device=kv_indices.device)
        if swa_indices is not None:
            swa = self._mapped_swa_tail(swa_indices[:len(kv_indices)])
        elif getattr(getattr(self, "cache_config", None), "enable_swa_transfer", True) is not False:
            swa = self._build_swa_slot_mapping(kv_indices[len(kv_indices) - self.page_size:])
        else:
            swa = None
        self._send_slot_mapping_to_remote(task_id, self._to_cpu_int64(kv_indices[mask]), swa)

    def _accept_store_start(self, rid, context, fkv_task_id):
        if fkv_task_id < 0:
            return fkv_task_id
        # This is deliberately done on every rank. SGLang uses the returned
        # positive task id to keep radix-node locks (and GPU slots) alive.
        context.task_id = fkv_task_id
        self._inflight_stores[rid] = fkv_task_id
        self._inflight_store_contexts[rid] = context
        return fkv_task_id

    def async_store_ledger(self):
        from .async_store import StoreLedger

        if self._async_store_ledger is None:
            lookup = None
            if self._sync_ctx.is_sync_leader and self._l2_features["FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP"]:
                lookup = self.kv_manager.kv_task_engine.submit_store_lookup
            self._async_store_ledger = StoreLedger(
                self, type(self).store_kv, type(self)._check_completed_stores, lookup=lookup
            )
        return self._async_store_ledger

    def has_pending_store_operations(self) -> bool:
        return getattr(self, "_pending_store_batch", None) is not None or bool(self._inflight_stores)

    def check_completed_stores(self) -> List[str]:
        ledger = getattr(self, "_async_store_ledger", None)
        extra = ledger.poll() if ledger is not None else []
        return extra + self._check_completed_stores()

    def _track_store_tail(self, task_id: int, context: _CacheOpContext) -> None:
        config = getattr(self, "cache_config", None)
        if config is not None and not (config.enable_ssd or config.enable_remote):
            return
        if not hasattr(self, "_store_tail_tasks"):
            self._store_tail_tasks = {}
        self._store_tail_tasks[task_id] = context

    def _retire_store_tails(self, responses: Dict[int, Any]) -> None:
        tails = getattr(self, "_store_tail_tasks", {})
        for task_id, response in responses.items():
            status = _status_value(response)
            if not _is_terminal_status(status):
                continue
            context = tails.pop(task_id, None)
            if context is None:
                continue
            # An early wait consumes the response, but the engine retains the
            # graph and host-buffer ownership until it drains. It may then
            # retire the task before this sweep observes it (NOTFOUND).
            if status in {"failed", "cancelled"}:
                self._log_cache_op(
                    context, "complete", status, direction="H2STORAGE",
                    source="store_tail",
                )

    def _drain_store_tails(self) -> None:
        if not self._sync_ctx.is_sync_leader or self.kv_manager is None:
            return
        tails = getattr(self, "_store_tail_tasks", {})
        if not tails:
            return
        try:
            responses = self.kv_manager.wait(
                list(tails), timeout=0.0, completely=True
            ) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("[FlexKV] store tail poll failed; tasks retained: %s", exc)
            return
        self._retire_store_tails(responses)

    def _check_completed_stores(self) -> List[str]:
        """Return rids whose GPU source slots are safe to release.

        PUT task-end covers every Full/SWA D2H lane on all transfer handles;
        H2DISK/H2REMOTE remain owned and drained separately.
        """
        self._drain_store_tails()
        if not self._inflight_stores and self.skip_empty_store_completion_polls:
            return []
        completed_rids, completed_by_rid = self._collect_completed_stores()
        if self._sync_ctx.needs_sync:
            completed_rids = self._sync_ctx.scatter(
                completed_rids,
                channel=FlexKVScatterChannel.STORE_COMPLETION,
            )
        self._apply_completed_stores(completed_rids, completed_by_rid)
        return completed_rids

    def _collect_completed_stores(self) -> Tuple[List[str], Dict[str, Any]]:
        completed_rids: List[str] = []
        completed_by_rid: Dict[str, Any] = {}

        if (
            self._sync_ctx.is_sync_leader
            and self.kv_manager is not None
            and self._inflight_stores
        ):
            fk_to_rid = {v: k for k, v in self._inflight_stores.items()}
            try:
                completed_dict = (
                    self.kv_manager.wait(list(fk_to_rid), timeout=0.0, completely=False)
                    or {}
                )
            except Exception as exc:  # noqa: BLE001
                rid = next(iter(self._inflight_stores))
                context = getattr(self, "_inflight_store_contexts", {}).get(rid)
                context = context or self._new_op_context(
                    "store", rid, task_id=self._inflight_stores[rid]
                )
                self._log_cache_op(
                    context,
                    "poll",
                    "failed",
                    task_id=-1,
                    flexkv_task_ids=list(fk_to_rid),
                    error=str(exc),
                )
                if _fail_open_on_cache_error():
                    self._log_fail_open_warning("collect_completed_stores", exc)
                    self._enter_store_cooldown(str(exc) or repr(exc))
                # A wait error establishes no D2H completion. Retain the
                # tasks and let a later poll or reset confirm that they drained.
                return completed_rids, completed_by_rid
            for fk_tid, response in completed_dict.items():
                status = _status_value(response)
                if not _is_terminal_status(status):
                    continue
                rid = fk_to_rid[fk_tid]
                completed_rids.append(rid)
                completed_by_rid[rid] = response
        return completed_rids, completed_by_rid

    def _apply_completed_stores(
        self, completed_rids: List[str], completed_by_rid: Dict[str, Any]
    ) -> None:
        for rid in completed_rids:
            fk_tid = self._inflight_stores.pop(rid, None)
            if fk_tid is None:
                continue
            if self._sync_ctx.is_sync_leader:
                context = self._pop_context(
                    "_inflight_store_contexts", rid, "store", fk_tid
                )
                response = completed_by_rid.get(rid)
                if _status_value(response) == "success":
                    self._track_store_tail(fk_tid, context)
                self._log_cache_op(
                    context,
                    "complete",
                    _status_value(response),
                    direction="D2H",
                    transfer_mode="no-layerwise",
                )
            else:
                getattr(self, "_inflight_store_contexts", {}).pop(rid, None)

    def wait_store(self, rid: str, timeout: float = 30.0) -> bool:
        """Wait for GPU source safety; the collective sweep releases ownership.

        A local wait never retires another rank's source-node lock. Storage
        tails are tracked by task id, so public request ids may be reused.
        """
        fkv_task_id = self._inflight_stores.get(rid, -1)
        if fkv_task_id < 0:
            return True
        context = getattr(self, "_inflight_store_contexts", {}).get(rid)
        context = context or self._new_op_context("store", rid, task_id=fkv_task_id)
        if not self._sync_ctx.is_sync_leader or self.kv_manager is None:
            return False
        try:
            responses = self.kv_manager.wait(
                [fkv_task_id], timeout=timeout, completely=False
            ) or {}
        except Exception as exc:  # noqa: BLE001
            self._log_cache_op(
                context, "poll", "failed", direction="D2H", error=str(exc)
            )
            return False
        status = _status_value(responses.get(fkv_task_id))
        if status == "success":
            self._track_store_tail(fkv_task_id, context)
        return status == "success"

    # ------------------------------------------------------------------
    # Public API — prefetch
    # ------------------------------------------------------------------

    def enable_queued_prefetch(self):
        """Enable the coordinated async control path for Flash P, PP=1."""
        error = None
        self._queued_prefetch = None
        if self._sync_ctx.is_sync_leader:
            try:
                if (
                    not self._chunked_prefetch
                    or not self._prefetch_enabled
                    or self._sync_ctx.pp_size != 1
                    or self._chunked_prefetch_options.policy not in ("timeout", "dynamic_etc")
                ):
                    raise ValueError(
                        "queued prefetch requires chunked timeout or dynamic_etc prefetch and PP=1"
                    )
                self._queued_prefetch = self.kv_manager.enable_queued_prefetch()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        self._queued_prefetch_enabled = True
        self._queued_prefetch_futures = []
        self._inflight_queued_prefetch_job_ids = frozenset()
        self._queued_prefetch_cmd_lock = Lock()
        self._queued_prefetch_releases = set()
        self._queued_prefetch_epoch = None
        self._queued_prefetch_pending = {}
        self._queued_prefetch_ready = {}
        self._queued_prefetch_wait_ms = 0
        self._queued_prefetch_waiting = frozenset()
        self._queued_prefetch_wait_deadlines = {}
        self._queued_prefetch_seals = set()
        self._queued_prefetch_fallback_jobs = {}
        self._queued_prefetch_l3_targets = {}
        self._next_queued_prefetch_job_id = 0
        if (
            self._sync_ctx.is_sync_leader and error is None
            and self._chunked_prefetch_options.policy == "dynamic_etc"
            and getattr(self, "_recs_advisor", None) is None
        ):
            self.configure_recs_prefetch()
        self.sync_queued_prefetch(error=error)

    @property
    def is_queued_prefetch_leader(self):
        return self._sync_ctx.is_sync_leader

    def make_queued_prefetch(
        self, rid, token_ids, candidate_start_token, namespace=None, *, min_load_tokens=0
    ):
        from flexkv.prefetch.queued import QueuedPrefetchRequest

        tokens = as_immutable_int64_tokens(token_ids)
        self._next_queued_prefetch_job_id += 1
        return QueuedPrefetchRequest(
            self._next_queued_prefetch_job_id,
            rid,
            tokens,
            replace(
                self._chunked_prefetch_options,
                candidate_start_token=candidate_start_token,
                swa_aware=self._swa_kv_pool is not None,
                min_load_tokens=min_load_tokens,
            ),
            tuple(namespace) if namespace else None,
            prepared_prefix=self._prepared_prefix_for(rid),
        )

    def prepare_tokenizer_prefix(self, tokens, namespace):
        """Create an unregistered key. An orphan hint cannot replace a live RID."""
        import threading
        from flexkv.common.block import PreparedPrefix

        prefix = PreparedPrefix(tokens, self.page_size, namespace, cache_remote=True)
        if threading.current_thread() is not threading.main_thread():
            prefix.sequence()
        return prefix

    def bind_tokenizer_prefix(self, rid, prefix):
        with getattr(self, "_prepared_prefix_lock", None) or nullcontext():
            if not hasattr(self, "_bootstrap_prefixes"):
                self._bootstrap_prefixes = WeakValueDictionary()
            self._bootstrap_prefixes[rid] = prefix
            tracked = getattr(self, "_prepared_cpu_prefixes", {})
            old = tracked.get(rid)
            if old is not None and prefix.covers(old.tokens, self.page_size, old.namespace):
                tracked.pop(rid, None)

    def probe_tokenizer_prefixes(self, prefixes):
        """Batched read-only owner submission, sharing early L3 hash chains."""
        assert self.kv_manager is not None
        return self.kv_manager.submit_cpu_prefix_probe(
            prefixes, swa_aware=self._swa_kv_pool is not None
        )

    def probe_tokenizer_prefix(self, prefix):
        """One read-only owner submission, sharing the early L3 hash chain."""
        return self.probe_tokenizer_prefixes([prefix])

    @property
    def tokenizer_prefetch_state(self):
        # Reading the immutable snapshot must not consume the scheduler's ack.
        try:
            return self._queued_prefetch.state
        except (RuntimeError, OSError) as exc:
            if not _fail_open_on_cache_error():
                raise
            self._log_fail_open_warning("tokenizer_prefetch_state", exc)
            return _UNAVAILABLE_QUEUED_PREFETCH

    def prepare_bootstrap_prefetch(self, job, prefix_tokens, *, prepared_prefix=None):
        """Attach a nonblocking metadata receipt to an already budgeted L3 job."""
        from flexkv.common.block import PreparedPrefix
        from flexkv.prefetch.queued import BootstrapQuery

        prefix = prepared_prefix if prepared_prefix is not None else job.prepared_prefix
        if prefix is None:
            # L2 can be busy with a previous batch. Hold the canonical full key
            # for its later lookup only as long as this request owns a reference.
            prefix = PreparedPrefix(prefix_tokens, self.page_size, job.namespace)
            self.bind_tokenizer_prefix(job.rid, prefix)
        budget = job.options.budget(len(job.token_ids) - job.options.candidate_start_token)
        return replace(job, prepared_prefix=prefix, bootstrap_query=BootstrapQuery(budget))

    def _prepared_prefix_for(self, rid):
        with getattr(self, "_prepared_prefix_lock", None) or nullcontext():
            return (getattr(self, "_prepared_cpu_prefixes", {}).get(rid)
                    or getattr(self, "_bootstrap_prefixes", {}).get(rid))

    _MAX_INFLIGHT_QUEUED_PREFETCH_CMDS = 4

    @staticmethod
    def _unpack_queued_prefetch_cmd(item):
        if isinstance(item, tuple):
            return item
        return item, frozenset()

    @property
    def _queued_prefetch_future(self):
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            futures = getattr(self, "_queued_prefetch_futures", ())
            return self._unpack_queued_prefetch_cmd(futures[0])[0] if futures else None

    @_queued_prefetch_future.setter
    def _queued_prefetch_future(self, value):
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            self._queued_prefetch_futures = (
                [] if value is None else [(value, frozenset())]
            )
            self._inflight_queued_prefetch_job_ids = frozenset()

    @property
    def inflight_queued_prefetch_job_ids(self) -> frozenset[int]:
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            return getattr(self, "_inflight_queued_prefetch_job_ids", frozenset())

    def observe_queued_prefetch(self):
        completed_sets = []
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            futures = getattr(self, "_queued_prefetch_futures", [])
            completed = []
            try:
                for index, item in enumerate(futures):
                    fut, _ = self._unpack_queued_prefetch_cmd(item)
                    if fut.done():
                        try:
                            completed_sets.append(fut.result())
                        except Exception as exc:
                            if _fail_open_on_cache_error():
                                self._log_fail_open_warning("observe_queued_prefetch", exc)
                                completed.append(fut)
                                continue
                            # Leave successful acknowledgements available to the next poll.
                            del futures[index]
                            raise
                        except BaseException:
                            del futures[index]
                            raise
                        completed.append(fut)
                self._queued_prefetch_futures = [
                    item for item in futures
                    if self._unpack_queued_prefetch_cmd(item)[0] not in completed
                ]
            finally:
                self._inflight_queued_prefetch_job_ids = frozenset().union(*(
                    self._unpack_queued_prefetch_cmd(item)[1]
                    for item in getattr(self, "_queued_prefetch_futures", ())
                ))
            can_submit = len(self._queued_prefetch_futures) < self._MAX_INFLIGHT_QUEUED_PREFETCH_CMDS
        considered = frozenset().union(*completed_sets) if completed_sets else None
        state = self.tokenizer_prefetch_state
        if state is _UNAVAILABLE_QUEUED_PREFETCH:
            return state, considered, False, 0
        batch_limit = self._queued_prefetch.batch_limit
        return (
            state,
            considered,
            can_submit,
            batch_limit,
        )

    def submit_queued_prefetch(self, candidates, releases):
        sent_job_ids = frozenset(
            job_id
            for c in candidates
            if isinstance((job_id := getattr(c, "job_id", None)), int)
        )
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            self._queued_prefetch_releases.update(releases)
            seals = getattr(self, "_queued_prefetch_seals", set())
            caps = self.__dict__.setdefault("_queued_prefetch_caps", {})
            futures = self.__dict__.setdefault("_queued_prefetch_futures", [])
            if len(futures) >= self._MAX_INFLIGHT_QUEUED_PREFETCH_CMDS:
                return False
            if not candidates and not self._queued_prefetch_releases and not seals and not caps:
                return False
            released = frozenset(self._queued_prefetch_releases)
            seal_jobs = frozenset(seals)
            cap_targets = tuple((job, cap) for job, cap in caps.items() if job not in released and job not in seal_jobs)
            kwargs = {}
            if seal_jobs:
                kwargs["seal_jobs"] = seal_jobs
            if cap_targets:
                kwargs["cap_targets"] = cap_targets
            try:
                future = self._queued_prefetch.submit(candidates, released, **kwargs)
            except Exception as exc:
                if _fail_open_on_cache_error():
                    self._log_fail_open_warning("submit_queued_prefetch", exc)
                    return False
                raise
            if future is None:
                return False
            futures.append((future, sent_job_ids))
            self._inflight_queued_prefetch_job_ids = (
                getattr(self, "_inflight_queued_prefetch_job_ids", frozenset())
                | sent_job_ids
            )
            self._queued_prefetch_releases.difference_update(released)
            seals.difference_update(seal_jobs | released)
            applied = self.__dict__.setdefault("_queued_prefetch_applied_caps", {})
            for job, cap in cap_targets:
                applied[job] = cap
                caps.pop(job, None)
            for job in seal_jobs | released:
                applied.pop(job, None)
                caps.pop(job, None)
            return True

    @property
    def has_queued_prefetch_commands(self):
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            return any(
                not self._unpack_queued_prefetch_cmd(item)[0].done()
                for item in getattr(self, "_queued_prefetch_futures", ())
            )

    @property
    def can_submit_tokenizer_prefetch(self):
        # Keep legacy serialization unless RECS is active. Control-only commands
        # consume a slot but do not represent outstanding tokenizer candidates.
        if getattr(getattr(self, "_chunked_prefetch_options", None), "policy", None) != "dynamic_etc":
            return not self.has_queued_prefetch_commands
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            futures = getattr(self, "_queued_prefetch_futures", ())
            return (len(futures) < self._MAX_INFLIGHT_QUEUED_PREFETCH_CMDS - 1
                    and not any(ids for _, ids in map(self._unpack_queued_prefetch_cmd, futures)))

    def configure_queued_prefetch_wait(self, wait_ms, throughput):
        if wait_ms < 0 or throughput <= 0:
            raise ValueError("Invalid FlexKV prefetch admission wait budget")
        self._queued_prefetch_wait_ms = wait_ms
        self._queued_prefetch_throughput = throughput

    def should_wait_for_queued_prefetch(self, rid):
        return rid in self._queued_prefetch_waiting

    def queued_prefetch_query_p90(self):
        return self.tokenizer_prefetch_state.query_p90_s

    supports_recs_pd_stall = True

    @property
    def supports_recs_request_context(self):
        return getattr(self, "_recs_advisor", None) is not None

    def configure_recs_prefetch(self, **signals):
        """Enable the leader's RECS advisor with a scheduler-provided cost model or defaults."""
        if self._sync_ctx.is_sync_leader:
            self._recs_advisor = RECSPrefetchAdvisor(**signals)
            self._recs_last_state_obj = None
            self._recs_trace_path = os.getenv("FLEXKV_RECS_TRACE_FILE", "").strip()

    def update_recs_signals(self, **signals):
        advisor = getattr(self, "_recs_advisor", None)
        if advisor is not None and self._sync_ctx.is_sync_leader:
            advisor.update_signals(**signals)

    def update_recs_runtime_signals(self, *, gpu_queue_wait_s, pd_inflight_bytes, pd_bw_bps, pd_stall_s=0.0):
        advisor = getattr(self, "_recs_advisor", None)
        if advisor is not None and self._sync_ctx.is_sync_leader:
            advisor.update_runtime_signals(
                gpu_queue_wait_s=gpu_queue_wait_s, pd_inflight_bytes=pd_inflight_bytes,
                pd_bw_bps=pd_bw_bps, pd_stall_s=pd_stall_s,
            )

    def observed_l3_prefix_end(self, rid: str) -> int:
        targets = getattr(self, "_queued_prefetch_l3_targets", None)
        return targets.get(rid, 0) if targets is not None else 0

    def get_recs_metrics(self) -> dict:
        return dict(getattr(self, "_queued_prefetch_recs_metrics", {}))

    def _recs_prefetch_delta(self, state, pending, ready, now, request_context):
        previous = getattr(self, "_queued_prefetch_fallback_jobs", {})
        if state.epoch != self._queued_prefetch_epoch:
            previous = {}
            self.__dict__.setdefault("_queued_prefetch_seals", set()).clear()
            self.__dict__.setdefault("_queued_prefetch_caps", {}).clear()
            self.__dict__.setdefault("_queued_prefetch_applied_caps", {}).clear()
        fallbacks = {rid: job_id for rid, job_id in pending.items() if previous.get(rid) == job_id}
        waiting, targets, candidates = set(), {}, {}
        next_eval = now + 0.010 if pending else math.inf
        metrics = state.storage_metrics
        for rid, job_id in pending.items():
            progress = state.jobs_progress.get(job_id)
            if progress is None:
                if rid not in fallbacks:
                    waiting.add(rid)
                continue
            committed = progress.committed
            if committed > progress.start:
                targets[rid] = committed
            if progress.stopping:
                fallbacks[rid] = job_id
            if rid in fallbacks:
                continue
            local_ready = max(committed, progress.candidate_start)
            total, arrival = request_context.get(rid, (progress.total_tokens, None))
            candidates[rid] = RECSPrefetchCandidate(
                total, local_ready, max(0, (progress.target or 0) - local_ready),
                progress.remaining_bytes, progress.read_started_at is not None, progress.query_pending,
                progress.inflight_bytes, max(0.0, now - progress.created_at),
                max(0.0, now - progress.inflight_started_at)
                if progress.inflight_started_at is not None else (
                    max(0.0, now - progress.stalled_since) if progress.stalled_since is not None else 0.0
                ),
                progress.local_h2d_bytes, progress.stalled_since is not None, progress.inflight_chunk_bytes,
                checkpoints=progress.checkpoints, block_size=progress.block_size,
                min_load_tokens=max(0, progress.start + progress.min_load_tokens - local_ready),
                request_age_s=max(0.0, now - (arrival or progress.created_at)), cursor_tokens=progress.cursor_tokens,
                query_end_tokens=progress.total_tokens,
                swa_aware=progress.swa_aware,
                ahead_inflight_bytes=progress.ahead_inflight_bytes,
            )
        seals = self.__dict__.setdefault("_queued_prefetch_seals", set())
        seals.intersection_update(state.pending)
        decisions = self._recs_advisor.evaluate_batch(candidates.values(), metrics, now=now)
        applied = getattr(self, "_queued_prefetch_applied_caps", None)
        caps = getattr(self, "_queued_prefetch_caps", None)
        for rid, decision in zip(candidates, decisions, strict=True):
            job_id = pending[rid]
            if decision.should_wait:
                cap = decision.cap_end_tokens
                existing_cap = caps.get(job_id) if caps else None
                if existing_cap is None and applied:
                    existing_cap = applied.get(job_id)
                if cap is not None and (existing_cap is None or cap < existing_cap):
                    if caps is None:
                        caps = self._queued_prefetch_caps = {}
                    caps[job_id] = existing_cap = cap
                waiting.add(rid)
                next_eval = min(next_eval, decision.dynamic_deadline_s)
                progress = state.jobs_progress[job_id]
                if progress.inflight_started_at is not None:
                    bandwidth = metrics.bw_eff_bps or self._recs_advisor.signals.initial_storage_bw_bps
                    knee = (progress.inflight_started_at + progress.inflight_chunk_bytes / bandwidth
                            + max(0.08, 1.5 * metrics.tail_excess_s))
                    if knee > now:
                        next_eval = min(next_eval, knee + 1e-9)
                if candidates[rid].remaining_l3_tokens:
                    planned_end = decision.effective_cached_tokens
                    if existing_cap is not None and planned_end > existing_cap:
                        planned_end = max(progress.committed, existing_cap)
                    targets[rid] = planned_end
            elif decision.should_seal_fallback:
                if decision.effective_cached_tokens:
                    targets[rid] = decision.effective_cached_tokens
                fallbacks[rid] = job_id
                seals.add(job_id)
        for rid, job_id in fallbacks.items():
            progress = state.jobs_progress.get(job_id)
            if rid not in ready and progress is not None and progress.committed > progress.start:
                ready[rid] = (job_id, QueuedPrefetchResult(
                    progress.total_tokens, 0, ((progress.start, progress.committed),)
                ))
        for rid, (_, result) in ready.items():
            targets[rid] = max(end for _, end in result.l3_loaded_spans) if result.l3_loaded_spans else 0
        delta = {}
        waiting = frozenset(waiting)
        if waiting != getattr(self, "_queued_prefetch_waiting", frozenset()):
            delta["waiting"] = waiting
        if targets != getattr(self, "_queued_prefetch_l3_targets", {}):
            delta["l3_target_tokens"] = targets
        if fallbacks != getattr(self, "_queued_prefetch_fallback_jobs", {}):
            delta["fallback_jobs"] = fallbacks
        if delta and getattr(self, "_recs_trace_path", "") and self._sync_ctx.is_sync_leader:
            records = getattr(self, "_recs_trace_queue", None)
            if records is None:
                records = self._recs_trace_queue = queue.SimpleQueue()
                self._recs_trace_status = [True]
                Thread(target=_recs_trace_writer, args=(self._recs_trace_path, records, self._recs_trace_status),
                       name="flexkv-recs-trace", daemon=True).start()
            signals = self._recs_advisor.signals
            if self._recs_trace_status[0]:
                # The advisor's bps values are bytes/s; trace Mbps is megabits/s.
                records.put((time.time(), now, metrics.bw_eff_bps * 8 / 1e6, metrics.reserved_bytes / 1e6,
                         metrics.tail_excess_s * 1000, metrics.stall_ewma, metrics.stalled_chunks,
                         signals.gpu_queue_wait_s * 1000, signals.pd_inflight_bytes / 1e6,
                         signals.pd_stall_s * 1000,
                         tuple((rid, candidate.total_tokens, candidate.local_ready_tokens,
                                candidate.remaining_l3_tokens, decision.should_wait, decision.should_seal_fallback,
                                decision.effective_cached_tokens, decision.cap_end_tokens,
                                decision.etc_fetch_s * 1000, decision.etc_recompute_s * 1000)
                               for (rid, candidate), decision in zip(candidates.items(), decisions, strict=True))))
        if state is not getattr(self, "_recs_last_metrics_state_obj", None):
            self._recs_last_metrics_values = {field.name: getattr(metrics, field.name) for field in fields(metrics)}
            self._recs_last_metrics_values.update(
                wasted_fetch_ratio=metrics.wasted_fetch_ratio,
                scheduler_visible_bw_bps=metrics.scheduler_visible_bw_bps,
            )
            self._recs_last_metrics_state_obj = state
        values = self._recs_last_metrics_values
        if values != getattr(self, "_queued_prefetch_recs_metrics", {}):
            delta["recs_metrics"] = values
        self._recs_next_eval_ts = next_eval
        return delta

    def recs_refresh_due(self, state, visible_jobs, submitted, now=None):
        """Read-only bootstrap vote; defer seals/caps until current link pressure is known."""
        if state is _UNAVAILABLE_QUEUED_PREFETCH:
            # Even with no pending jobs, the scheduler needs the bypass receipt.
            return True
        try:
            return not (
                state is getattr(self, "_recs_last_state_obj", None)
                and self._recs_advisor._signals_version == self._recs_last_signals_ver
                and visible_jobs == self._recs_last_visible
                and submitted == self._recs_last_submitted
                and (time.monotonic() if now is None else now) < self._recs_next_eval_ts
            )
        except Exception as exc:
            if _fail_open_on_cache_error():
                self._log_fail_open_warning("recs_refresh_due", exc)
                return True
            raise

    def _queued_prefetch_bypass_delta(self):
        delta: dict[str, Any] = {"bypassed": True}
        if self._queued_prefetch_pending:
            delta["pending"] = {}
        if self._queued_prefetch_ready:
            delta["retired"] = tuple(self._queued_prefetch_ready)
        for field, value in (
            ("waiting", frozenset()),
            ("fallback_jobs", {}),
            ("l3_target_tokens", {}),
        ):
            attr = "_queued_prefetch_l3_targets" if field == "l3_target_tokens" else f"_queued_prefetch_{field}"
            if getattr(self, attr, None):
                delta[field] = value
        return delta

    def queued_prefetch_delta(self, state, visible_jobs, submitted):
        if state is _UNAVAILABLE_QUEUED_PREFETCH:
            return self._queued_prefetch_bypass_delta()
        try:
            advisor = getattr(self, "_recs_advisor", None)
            recs_enabled = advisor is not None and self._sync_ctx.is_sync_leader
            if recs_enabled:
                now = time.monotonic()
                if not self.recs_refresh_due(state, visible_jobs, submitted, now):
                    return _EMPTY_RECS_DELTA
            # Only publish attempts whose original request is still waiting.
            pending, ready, request_context = {}, {}, {}
            for job in visible_jobs:
                job_id, rid = job[:2]
                if job_id in state.pending or (job_id in submitted and job_id not in state.ready):
                    pending[rid] = job_id
                    if len(job) == 4:
                        request_context[rid] = job[2:]
                if job_id in state.ready:
                    ready[rid] = (job_id, state.ready[job_id])
            previous = self._queued_prefetch_ready
            delta = {}
            if recs_enabled:
                delta.update(self._recs_prefetch_delta(state, pending, ready, now, request_context))
            else:
                fallbacks = {
                    rid: job_id for rid, job_id in pending.items()
                    if (progress := state.jobs_progress.get(job_id)) is not None and progress.fallback
                }
                if fallbacks != getattr(self, "_queued_prefetch_fallback_jobs", {}):
                    delta["fallback_jobs"] = fallbacks
            if not recs_enabled and getattr(self, "_queued_prefetch_wait_ms", 0):
                now = time.monotonic()
                deadlines = self._queued_prefetch_wait_deadlines
                for rid in deadlines.keys() - pending.keys():
                    del deadlines[rid]
                waiting = set()
                for rid, job_id in pending.items():
                    reading = state.reading.get(job_id)
                    if reading is None:
                        continue
                    ready_at, benefit_tokens = reading
                    budget = min(
                        self._queued_prefetch_wait_ms / 1000,
                        benefit_tokens / self._queued_prefetch_throughput,
                    )
                    deadline = deadlines.setdefault(rid, now + budget)
                    if now <= ready_at <= deadline:
                        waiting.add(rid)
                waiting = frozenset(waiting)
                if waiting != self._queued_prefetch_waiting:
                    delta["waiting"] = waiting
            if state.epoch != self._queued_prefetch_epoch:
                delta.update(
                    epoch=state.epoch, pending=pending, ready=ready, retired=tuple(previous)
                )
                return delta
            if pending != self._queued_prefetch_pending:
                delta["pending"] = pending
            changed = {
                rid: record for rid, record in ready.items() if previous.get(rid) != record
            }
            if changed:
                delta["ready"] = changed
            retired = previous.keys() - ready.keys()
            if retired:
                delta["retired"] = retired
            # Only memoize an empty delta: callers may probe before actually applying it.
            if recs_enabled and not delta:
                self._recs_last_state_obj = state
                self._recs_last_signals_ver = advisor._signals_version
                # The scheduler currently supplies a fresh list; snapshot it without
                # converting on every poll, and preserve tuple inputs as tuples.
                self._recs_last_visible = (
                    visible_jobs[:] if isinstance(visible_jobs, (list, tuple)) else tuple(visible_jobs)
                )
                self._recs_last_submitted = frozenset(submitted)
            elif recs_enabled:
                self._recs_last_state_obj = None
            return delta
        except (RuntimeError, OSError) as exc:
            if not _fail_open_on_cache_error():
                raise
            self._log_fail_open_warning("queued_prefetch_delta", exc)
            return self._queued_prefetch_bypass_delta()

    def sync_queued_prefetch(
        self,
        state=None,
        visible_jobs=(),
        *,
        submitted=(),
        error=None,
        allow_fail_open: bool = False,
    ) -> bool:
        """Apply one group update and report whether it bypassed a prefetch failure."""
        # SGLang calls this from its exception handler. Unless the caller
        # explicitly opts into symmetric degradation via allow_fail_open=True,
        # any explicit error must reach every rank before the caller exits.
        if (
            error is not None
            and allow_fail_open
            and self._sync_ctx.is_sync_leader
            and _fail_open_on_cache_error()
        ):
            self._log_fail_open_warning("sync_queued_prefetch", error)
            payload = {"error": None, **self._queued_prefetch_bypass_delta()}
        else:
            payload = {"error": error}
        if state is not None and self._sync_ctx.is_sync_leader and error is None:
            try:
                payload.update(self.queued_prefetch_delta(state, visible_jobs, submitted))
                if not payload.get("bypassed") and (
                    getattr(self, "_queued_prefetch_seals", None)
                    or getattr(self, "_queued_prefetch_caps", None)
                ):
                    self.submit_queued_prefetch((), ())
            except Exception as exc:
                if _fail_open_on_cache_error():
                    self._log_fail_open_warning("sync_queued_prefetch", exc)
                    payload = {"error": None, **self._queued_prefetch_bypass_delta()}
                else:
                    payload["error"] = f"{type(exc).__name__}: {exc}"
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.PREFETCH_BATCH
            )
        if payload["error"] is not None:
            raise RuntimeError("FlexKV queued prefetch failed: " + payload["error"])
        if "epoch" in payload:
            self._queued_prefetch_epoch = payload["epoch"]
            if self._sync_ctx.is_sync_leader:
                self.__dict__.setdefault("_queued_prefetch_retained_jobs", OrderedDict()).clear()
                self.__dict__.setdefault("_queued_prefetch_known_jobs", OrderedDict()).clear()
        if "pending" in payload:
            self._queued_prefetch_pending = payload["pending"]
        if "waiting" in payload:
            self._queued_prefetch_waiting = payload["waiting"]
        if "l3_target_tokens" in payload:
            self._queued_prefetch_l3_targets = payload["l3_target_tokens"]
        if "fallback_jobs" in payload:
            self._queued_prefetch_fallback_jobs = payload["fallback_jobs"]
        if "recs_metrics" in payload:
            self._queued_prefetch_recs_metrics = payload["recs_metrics"]
        job_updates: list[tuple[str, int, bool]] = []
        for rid in payload.get("retired", ()):
            old_ready = self._queued_prefetch_ready.pop(rid, None)
            if old_ready is not None and self._sync_ctx.is_sync_leader:
                job_updates.append((rid, old_ready[0], True))
            self._prefetch_loaded_tokens.pop(rid, None)
            self._prefetch_loaded_spans.pop(rid, None)
        for rid, record in payload.get("ready", {}).items():
            self._queued_prefetch_ready[rid] = record
            spans = record[1].l3_loaded_spans
            self._prefetch_loaded_tokens[rid] = sum(end - start for start, end in spans)
            self._prefetch_loaded_spans[rid] = spans
            if self._sync_ctx.is_sync_leader:
                job_updates.append((rid, record[0], True))
        if self._sync_ctx.is_sync_leader:
            if "fallback_jobs" in payload:
                for rid, job_id in payload["fallback_jobs"].items():
                    job_updates.append((rid, job_id, True))
            if "pending" in payload:
                for rid, job_id in payload["pending"].items():
                    job_updates.append((rid, job_id, False))
            if job_updates:
                self._remember_queued_prefetch_jobs(job_updates)
        return payload.get("bypassed", False)

    def _remember_queued_prefetch_job(self, rid: str, job_id: int, *, retained: bool) -> None:
        self._remember_queued_prefetch_jobs(((rid, job_id, retained),))

    def _remember_queued_prefetch_jobs(self, updates) -> None:
        max_sessions = int(
            getattr(
                getattr(getattr(self, "_queued_prefetch", None), "_coordinator", None),
                "max_sessions",
                256,
            )
            or 256
        )
        cap = max(2048, max_sessions * 4)
        with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
            known = self.__dict__.setdefault("_queued_prefetch_known_jobs", OrderedDict())
            retained_map = self.__dict__.setdefault("_queued_prefetch_retained_jobs", OrderedDict())
            for rid, job_id, retained in updates:
                known[rid] = job_id
                known.move_to_end(rid)
                if retained:
                    old_job = retained_map.get(rid)
                    if old_job is not None and old_job != job_id:
                        self._queued_prefetch_releases.add(old_job)
                    retained_map[rid] = job_id
                    retained_map.move_to_end(rid)
            while len(known) > cap:
                known.popitem(last=False)
            while len(retained_map) > cap:
                evicted_rid, evicted_job = retained_map.popitem(last=False)
                self._queued_prefetch_releases.add(evicted_job)
                self._queued_prefetch_evicted_leases = (
                    getattr(self, "_queued_prefetch_evicted_leases", 0) + 1
                )
                logger.warning(
                    "[FlexKV] queued prefetch retained-lease map overflow (cap=%d); "
                    "auto-releasing oldest rid=%s job_id=%d",
                    cap,
                    evicted_rid,
                    evicted_job,
                )

    def queued_prefetch_prefix_end(self, rid: str, query_tokens: int) -> int:
        """Return a replicated planning hint for a fully queried admission key."""
        if getattr(self, "_queued_prefetch_enabled", False):
            record = self._queued_prefetch_ready.get(rid)
            if record is not None and record[1].queried_tokens == query_tokens:
                return record[1].completed_prefix_end
        return 0

    def prefetch_async(
        self,
        rid: str,
        token_ids: List[int],
        sglang_req_id: Any = _SGLANG_REQ_ID_UNSET,
        namespace: Optional[List[str]] = None,
        *,
        candidate_start_token: int = 0,
        report_session_capacity: bool = False,
    ) -> int:
        """Return a task ID, -1 for rejection, or the opt-in session-capacity code."""
        if not self._prefetch_enabled or not rid:
            return -1
        if getattr(self, "_chunked_prefetch", False):
            task_id = self._start_chunked_prefetch(
                rid, token_ids, candidate_start_token, namespace
            )
            if (
                task_id == self.PREFETCH_SESSION_CAPACITY_EXHAUSTED
                and not report_session_capacity
            ):
                return -1
            return task_id
        context = self._new_op_context("prefetch", rid, sglang_req_id)
        task_id = -1
        planned_tokens = 0
        prefetch_error: Optional[Exception] = None
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                prefetch_result = self.kv_manager.prefetch_async(
                    token_ids=np.asarray(token_ids, dtype=np.int64),
                    namespace=namespace,
                    **({"mamba_aware": True} if self.has_mamba else {}),
                )
                # KVManager currently returns
                # ``(task_id, actual_prefetch_tokens)`` even though older
                # versions annotated this API as returning an int.  Accept
                # both shapes so the SGLang connector remains compatible
                # across FlexKV versions and never scatters a tuple as the
                # task id.
                task_id = (
                    prefetch_result[0]
                    if isinstance(prefetch_result, tuple)
                    else prefetch_result
                )
                if isinstance(prefetch_result, tuple) and len(prefetch_result) > 1:
                    planned_tokens = int(prefetch_result[1])
            except Exception as exc:  # noqa: BLE001
                prefetch_error = exc
                task_id = -1
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                {"task_id": task_id, "planned_tokens": planned_tokens},
                channel=FlexKVScatterChannel.PREFETCH_START,
            )
            task_id = payload["task_id"]
            planned_tokens = int(payload["planned_tokens"])
        if task_id >= 0:
            context.task_id = task_id
            self._ongoing_prefetches[rid] = task_id
            self._prefetch_contexts[rid] = context
            self._prefetch_planned_tokens[rid] = planned_tokens
            self._log_cache_op(
                context,
                "launch",
                "running",
                tokens=len(token_ids),
            )
        elif self._sync_ctx.is_sync_leader:
            self._log_cache_op(
                context,
                "complete",
                "failed",
                reason="task_not_created" if prefetch_error is None else None,
                error=str(prefetch_error) if prefetch_error is not None else None,
            )
        return task_id

    def check_prefetch_progress(self, rid: str) -> bool:
        if getattr(self, "_queued_prefetch_enabled", False):
            return (
                rid not in self._queued_prefetch_pending
                or getattr(self, "_queued_prefetch_fallback_jobs", {}).get(rid) == self._queued_prefetch_pending[rid]
            )
        if getattr(self, "_chunked_prefetch", False):
            return self._check_chunked_prefetch(rid)
        if not self._prefetch_enabled:
            return True
        task_id = self._ongoing_prefetches.get(rid, -1)
        if task_id < 0:
            return True
        done = False
        status = "running"
        loaded_tokens = 0
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                completed = self.kv_manager.try_wait(task_ids=[task_id]) or {}
            except Exception as exc:  # noqa: BLE001
                context = getattr(self, "_prefetch_contexts", {}).get(rid)
                context = context or self._new_op_context(
                    "prefetch", rid, task_id=task_id
                )
                self._log_cache_op(
                    context,
                    "poll",
                    "failed",
                    error=str(exc),
                )
                completed = {}
            if task_id in completed:
                response = completed[task_id]
                status = _status_value(response)
                done = _is_terminal_status(status)
                if done and status == KVResponseStatus.SUCCESS.value:
                    # Current FlexKV finalizes the authoritative reusable L3
                    # prefix in KVResponse.return_mask after REMOTE2H commits
                    # into the CPU tree.  Launch-time prefetch_async returns
                    # only a task id, so using that result for accounting
                    # silently reports real storage hits as host hits.
                    return_mask = getattr(response, "return_mask", None)
                    if return_mask is None:
                        # Compatibility with older managers that returned the
                        # planned token count at launch and no completion mask.
                        loaded_tokens = self._prefetch_planned_tokens.get(rid, 0)
                    elif isinstance(return_mask, list):
                        loaded_tokens = sum(
                            int(np.count_nonzero(mask)) for mask in return_mask
                        )
                    else:
                        loaded_tokens = int(np.count_nonzero(return_mask))
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                {
                    "done": done,
                    "status": status,
                    "loaded_tokens": loaded_tokens,
                },
                channel=FlexKVScatterChannel.PREFETCH_PROGRESS,
            )
            done = payload["done"]
            status = payload["status"]
            loaded_tokens = int(payload["loaded_tokens"])
        if done:
            self._ongoing_prefetches.pop(rid, None)
            self._prefetch_planned_tokens.pop(rid, None)
            self._prefetch_loaded_tokens[rid] = loaded_tokens
            context = self._pop_context("_prefetch_contexts", rid, "prefetch", task_id)
            self._log_cache_op(
                context,
                "complete",
                status,
            )
        return done

    def _start_chunked_prefetch(
        self, rid, token_ids, candidate_start_token=0, namespace=None
    ):
        if rid in self._prefetch_sessions:
            return self._prefetch_sessions[rid].session_id
        getattr(self, "_prefetch_admissions", {}).pop(rid, None)
        self._release_prefetch_result(rid)
        payload = {"handle": None, "error": None}
        if self._sync_ctx.is_sync_leader:
            try:
                payload["handle"] = self.kv_manager.start_prefetch(
                    np.asarray(token_ids, dtype=np.int64),
                    replace(
                        self._chunked_prefetch_options,
                        candidate_start_token=candidate_start_token,
                        swa_aware=self._swa_kv_pool is not None,
                        **({"mamba_aware": True} if self.has_mamba else {}),
                    ),
                    namespace=namespace,
                )
            except Exception as exc:
                payload["error"] = str(exc)
                # The local RPC server prefixes the coordinator error with its type.
                if isinstance(exc, RuntimeError) and payload["error"] in (
                    "prefetch session capacity exhausted",
                    "RuntimeError: prefetch session capacity exhausted",
                ):
                    payload["session_capacity_exhausted"] = True
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.PREFETCH_START
            )
        if payload.get("session_capacity_exhausted"):
            return self.PREFETCH_SESSION_CAPACITY_EXHAUSTED
        if payload["error"]:
            logger.warning("[FlexKV] prefetch admission failed: %s", payload["error"])
            return -1
        handle = payload["handle"]
        self._prefetch_sessions[rid] = handle
        self.__dict__.setdefault("_prefetch_admissions", {})[rid] = PrefetchTicketAdmission(
            handle.session_id, "admitted")
        return handle.session_id

    def observe_ready_prefetch_prefixes(self, request_ids: Sequence[str]) -> dict[str, int]:
        """Return ordering hints without demanding, consuming or releasing prefetches."""
        if not self._chunked_prefetch or self._chunked_prefetch_options.policy not in ("timeout", "dynamic_etc"):
            return {}

        if getattr(self, "_queued_prefetch_enabled", False):
            # PREFETCH_BATCH already replicated additions and retirements on every rank.
            ready = {}
            for rid in request_ids:
                record = self._queued_prefetch_ready.get(rid)
                if record is not None and record[1].completed_prefix_end > 0:
                    ready[rid] = record[1].completed_prefix_end
            return ready

        ready = {}
        if self._sync_ctx.is_sync_leader:
            handles = {}
            for rid in request_ids:
                handle = self._prefetch_sessions.get(rid)
                if handle is None:
                    handle = self._prefetch_result_sessions.get(rid)
                if handle is not None:
                    handles[rid] = handle
            if handles:
                try:
                    snapshots = self.kv_manager.progress_prefetch(list(handles.values()))
                except KeyError:
                    # A retained result can expire between observation and polling.
                    snapshots = {}
                except Exception as exc:
                    logger.warning("Skipping FlexKV prefetch ordering hints: %s", exc)
                    snapshots = {}
                for rid, handle in handles.items():
                    result = snapshots.get(handle)
                    if (
                        result is not None
                        and result.terminal
                        and result.lease_valid
                        and result.reusable_prefix_end_token > 0
                    ):
                        ready[rid] = result.reusable_prefix_end_token
        if self._sync_ctx.needs_sync:
            ready = self._sync_ctx.scatter(ready, channel=FlexKVScatterChannel.PREFETCH_PROGRESS)
        return ready

    def _check_chunked_prefetch(self, rid):
        handle = self._prefetch_sessions.get(rid)
        if handle is None:
            return True
        payload = {"snapshot": None, "error": None, "failed": False}
        if self._sync_ctx.is_sync_leader:
            try:
                payload["snapshot"] = self.kv_manager.progress_prefetch(
                    [handle], demand_handles=[handle]
                )[handle]
            except Exception as exc:
                if _fail_open_on_cache_error():
                    self._log_fail_open_warning("progress_prefetch", exc)
                    with suppress(Exception):
                        self.kv_manager.release_prefetch(handle)
                    payload["failed"] = True
                else:
                    payload["error"] = str(exc)
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=FlexKVScatterChannel.PREFETCH_PROGRESS
            )
        if payload.get("failed"):
            self._prefetch_sessions.pop(rid, None)
            self._prefetch_loaded_tokens[rid] = 0
            self._prefetch_loaded_spans[rid] = ()
            return True
        if payload["error"]:
            # Do not let any rank compute with a stale/incomplete prefix.
            raise RuntimeError("FlexKV prefetch progress failed: " + payload["error"])
        snapshot = payload["snapshot"]
        if not (snapshot.terminal or snapshot.fallback):
            return False
        self._prefetch_sessions.pop(rid)
        self._prefetch_result_sessions[rid] = handle
        self._prefetch_loaded_tokens[rid] = snapshot.loaded_tokens if snapshot.lease_valid else 0
        self._prefetch_loaded_spans[rid] = snapshot.l3_loaded_spans if snapshot.lease_valid else ()
        return True

    def _release_prefetch_result(self, rid):
        if getattr(self, "_queued_prefetch_enabled", False):
            if self._sync_ctx.is_sync_leader:
                with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
                    job_id = None
                    ready = self._queued_prefetch_ready.get(rid)
                    if ready is not None:
                        job_id = ready[0]
                    else:
                        job_id = getattr(self, "_queued_prefetch_fallback_jobs", {}).get(rid)
                    retained = getattr(self, "_queued_prefetch_retained_jobs", None)
                    if retained is not None:
                        retained_id = retained.pop(rid, None)
                        if job_id is None:
                            job_id = retained_id
                    if job_id is not None:
                        self._queued_prefetch_releases.add(job_id)
                        known = getattr(self, "_queued_prefetch_known_jobs", None)
                        if known is not None and known.get(rid) == job_id:
                            known.pop(rid, None)
            return
        handle = getattr(self, "_prefetch_result_sessions", {}).pop(rid, None)
        if handle is not None and self._sync_ctx.is_sync_leader:
            try:
                self.kv_manager.release_prefetch(handle)
            except Exception as exc:
                logger.warning(
                    "[FlexKV] release_prefetch failed for rid=%s handle=%s: %s",
                    rid,
                    handle,
                    exc,
                )

    @property
    def is_prefetch_leader(self):
        return bool(self._sync_ctx.is_sync_leader)

    def observe_prefetch_admissions(self, rids):
        """Return admission for the same ticket that start_prefetch acknowledged."""
        admissions = getattr(self, "_prefetch_admissions", {})
        return {rid: admissions[rid] for rid in rids if rid in admissions}

    def peek_prefetch_loaded_span(self, rid):
        spans = getattr(self, "_prefetch_loaded_spans", {}).get(rid, ())
        tokens = int(getattr(self, "_prefetch_loaded_tokens", {}).get(rid, 0))
        return tokens, spans[0][0] if spans else None

    def pop_prefetch_loaded_span(self, rid):
        spans = getattr(self, "_prefetch_loaded_spans", {}).pop(rid, ())
        tokens = self.pop_prefetch_loaded_tokens(rid)
        return tokens, spans[0][0] if spans else None

    def pop_prefetch_loaded_tokens(self, rid: str) -> int:
        """Return the successfully materialized REMOTE2H prefix once."""
        return int(self._prefetch_loaded_tokens.pop(rid, 0))

    def cancel_prefetch(self, rid: str, *, ticket: Optional[int] = None) -> None:
        admissions = getattr(self, "_prefetch_admissions", {})
        if ticket is not None and getattr(admissions.get(rid), "ticket", None) != ticket:
            return
        admissions.pop(rid, None)
        if getattr(self, "_chunked_prefetch", False):
            if getattr(self, "_queued_prefetch_enabled", False) and self._sync_ctx.is_sync_leader:
                with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
                    job_id = self._queued_prefetch_pending.get(rid)
                    known = getattr(self, "_queued_prefetch_known_jobs", None)
                    if known is not None:
                        known_id = known.pop(rid, None)
                        if job_id is None:
                            job_id = known_id
                    if job_id is not None:
                        self._queued_prefetch_releases.add(job_id)
            handle = self._prefetch_sessions.pop(rid, None)
            if handle is not None and self._sync_ctx.is_sync_leader:
                # release seals the session, whose resource ledger survives
                # this request-facing tracking entry until every graph drains.
                self.kv_manager.release_prefetch(handle)
            self._release_prefetch_result(rid)
            self._prefetch_loaded_spans.pop(rid, None)
            self._prefetch_loaded_tokens.pop(rid, None)
            self.release_pending(rid)
            return
        lookup_task = self._pending_lookups.pop(rid, None)
        if lookup_task is not None and self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            self.kv_manager.cancel([lookup_task])
        lookup_context = getattr(self, "_pending_lookup_contexts", {}).pop(rid, None)
        if lookup_context is not None:
            lookup_context.operation = "load"
            self._log_cache_op(
                lookup_context,
                "complete",
                "cancelled",
                reason="caller_cancelled",
            )
        task_id = self._ongoing_prefetches.pop(rid, -1)
        if task_id >= 0 and self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            self.kv_manager.cancel([task_id])
        self._prefetch_planned_tokens.pop(rid, None)
        self._prefetch_loaded_tokens.pop(rid, None)
        context = getattr(self, "_prefetch_contexts", {}).pop(rid, None)
        if context is not None:
            self._log_cache_op(
                context,
                "complete",
                "cancelled",
                task_id=task_id,
                reason="caller_cancelled",
            )

    # ------------------------------------------------------------------
    # Layerwise transfer hooks
    # ------------------------------------------------------------------

    def _start_mamba_layerwise(self, rid, slot_mapping, state_slot, defer_launch, draft_pages=None):
        """Launch FULL and checkpoint transfers with one fence per local layer."""
        if not self.enable_layerwise or self.layer_done_counter is None:
            raise RuntimeError("Layerwise transfer has no eventfd counter")
        if defer_launch:
            raise ValueError("Stateful layerwise restores use a stage-local launch per request")
        if self._layerwise_batch_launch_error:
            raise RuntimeError(self._layerwise_batch_launch_error)
        sync = self._sync_ctx
        pp = self._uses_pp_stage_mapping()
        owner = sync.is_pp_stage_leader if pp else sync.is_sync_leader
        vote = sync.needs_sync_without_pp if pp else sync.needs_sync
        task_id = self._pending_lookups.get(rid, -1)
        counter = self.layer_done_counter
        frame = {"rid": rid, "task_id": task_id, "counter": -1, "error": ""}
        mapping = state_mapping = None
        try:
            if task_id < 0:
                raise ValueError(f"No pending FlexKV lookup for {rid}")
            state_mapping = self._mamba_slot_mapping(state_slot, required=True)
            draft_pages = self._snapshot_mamba_draft_pages(draft_pages)
            mapping = self._to_cpu_int64(slot_mapping)
        except Exception as exc:
            frame["error"] = str(exc)
        ready = int(not frame["error"])
        if vote:
            ready = sync.all_reduce_min(ready, skip_pp=pp)
        if not ready:
            raise RuntimeError(frame["error"] or "Another rank rejected the restore mapping")
        if vote and state_mapping is not None:
            values = [int(state_mapping[0])]
            if getattr(self.model_config, "cp_size", 1) > 1:
                values.extend(np.frombuffer(self._full_page_digest(mapping), dtype="<u4").tolist())
            if draft_pages is not None:
                values.extend(np.frombuffer(self._draft_page_digest(draft_pages), dtype="<u4").tolist())
            lows, highs = sync.all_reduce_minmax_values(values, skip_pp=pp)
            if lows != highs:
                raise ValueError("Restore state slot differs across TP ranks")
        if owner:
            try:
                frame["counter"] = counter.update_producer()
            except Exception as exc:
                frame["error"] = str(exc)
        if vote:
            frame = sync.scatter(frame, channel=FlexKVScatterChannel.LAYERWISE_MANIFEST, skip_pp=pp)
        producer = frame["counter"]
        prepared = False
        error = frame["error"]
        try:
            if error or frame["task_id"] != task_id or frame["rid"] != rid:
                raise RuntimeError(error or "Layerwise restore differs across ranks")
            if owner:
                counter.register_task(task_id, producer)
            else:
                counter.register_task_with_explicit_counter_id(task_id, producer)
            counter.set_consumer(task_id)
            prepared = True
        except Exception as exc:
            error = str(exc)
        ready = int(prepared)
        if vote:
            ready = sync.all_reduce_min(ready, skip_pp=pp)
        if not ready:
            if prepared:
                counter.rollback_prepared_transfer(task_id, producer, transfer_added=True)
            elif owner and producer >= 0 and counter.consumer_index != producer:
                counter.abort_unregistered_selection(producer)
            raise RuntimeError(error or "Another rank rejected the layerwise producer")
        result = {"task_id": -1, "error": ""}
        if owner:
            try:
                if pp:
                    result["task_id"] = self._launch_pp_stage_load(
                        task_id, mapping, state_mapping, layerwise_transfer=True, counter_id=producer,
                        **({"mamba_draft_gpu_blocks": draft_pages} if draft_pages is not None else {}))
                else:
                    launched = self.kv_manager.launch(
                        task_ids=[task_id], slot_mappings=[mapping],
                        mamba_slot_mappings=[state_mapping], as_batch=False,
                        layerwise_transfer=True, counter_id=producer, wait_for_dispatch=True)
                    if launched != [task_id]:
                        raise RuntimeError(f"Unexpected launch response {launched!r}")
                    result["task_id"] = task_id
            except Exception as exc:
                result["error"] = str(exc)
        if vote:
            result = sync.scatter(result, channel=FlexKVScatterChannel.LAYERWISE_BATCH, skip_pp=pp)
        if result["error"] or result["task_id"] < 0:
            self._layerwise_batch_launch_error = result["error"] or "Layerwise launch is unresolved"
            raise RuntimeError(self._layerwise_batch_launch_error)
        self._pending_lookups.pop(rid)
        context = self._pop_context("_pending_lookup_contexts", rid, "load", task_id)
        local_id = result["task_id"]
        self._layerwise_load_tasks[rid] = local_id
        if owner:
            self._launched_load_contexts[local_id] = context
        self._release_prefetch_result(rid)
        return mapping.numel(), producer

    @property
    def layerwise_pipelined(self) -> bool:
        return self.layer_done_counter is not None

    def seal_layerwise_batch(self) -> int:
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot seal a batch with unknown launch status")
        if getattr(self, "_prepared_layerwise_loads", {}):
            raise RuntimeError("Deferred layerwise loads must be flushed before sealing")
        if self.layer_done_counter is None:
            return -1
        counter_id = self.layer_done_counter.seal_producer()
        if counter_id >= 0 and self.has_mamba:
            # The GLM adapter wires its FULL pool's layer hook here. Its distinct
            # request/state pool may read checkpoints during prepare_for_extend,
            # before the FULL forward receives the consumer id.
            state_layers = {layer - self.rank_info.pp_start_layer
                            for group in self._mamba_state_groups for layer in group["layer_ids"]}
            for layer in sorted(state_layers):
                self.layer_done_counter.wait_sealed_layer(counter_id, layer)
        return counter_id

    def activate_layerwise_consumer(self, counter_id: int) -> None:
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Cannot activate a batch with unknown launch status")
        if self.layer_done_counter is not None:
            self.layer_done_counter.activate_consumer(counter_id)

    def wait_layerwise_load(self, rid: str, timeout: float = 30.0) -> None:
        """Confirm a Mamba restore lease is safe to release after its seal.

        All TP/CP ranks in this stage must call with the same rid in order.
        This waits only on the existing merged task or PP stage child, never
        on a held PP parent or a downstream stage's admission. Failed/unknown
        completions retain the lease and fail closed.
        """
        pp_stage = getattr(self, "has_mamba", False) and self._uses_pp_stage_mapping()
        sync = self._sync_ctx
        owner = sync.is_pp_stage_leader if pp_stage else sync.is_sync_leader
        tasks = self.__dict__.setdefault("_layerwise_load_tasks", {})
        statuses = self.__dict__.setdefault("_layerwise_load_status", {})
        result = {"rid": rid, "status": None, "error": None}
        if owner:
            try:
                if getattr(self, "_layerwise_batch_launch_error", None):
                    raise RuntimeError("Layerwise launch status is unresolved; retain restore lease")
                task_id = tasks.get(rid)
                if task_id is None:
                    raise RuntimeError(f"No launched layerwise restore for rid={rid}")
                if task_id not in statuses:
                    responses = (
                        self._wait_pp_stage_load([task_id], timeout=timeout) if pp_stage
                        else self.kv_manager.wait([task_id], timeout=timeout, completely=True)
                    ) or {}
                    status = _status_value(responses.get(task_id))
                    if _is_terminal_status(status):
                        statuses[task_id] = status
                        self._launched_load_tids = [tid for tid in self._launched_load_tids if tid != task_id]
                        context = self._pop_context("_launched_load_contexts", task_id, "load", task_id)
                        self._log_cache_op(context, "complete", status, direction="H2D",
                                           transfer_mode="layerwise", source="lease_release")
                result["status"] = statuses.get(task_id)
                if result["status"] != "success":
                    raise RuntimeError(
                        f"Layerwise restore is not successfully drained: rid={rid}, status={result['status']}"
                    )
            except Exception as exc:
                result["error"] = str(exc)
        needs_sync = getattr(sync, "needs_sync_without_pp", sync.needs_sync)
        if needs_sync:
            result = sync.scatter(result, channel=FlexKVScatterChannel.LAYERWISE_BATCH,
                                  blocking=False, skip_pp=True)
        valid = int(result.get("rid") == rid and result.get("status") == "success" and not result.get("error"))
        if needs_sync:
            valid = sync.all_reduce_min(valid, skip_pp=True)
        if not valid:
            raise RuntimeError(result.get("error") or "Layerwise restore drain agreement failed")
        task_id = tasks.pop(rid, None)
        if task_id is not None and task_id not in tasks.values():
            statuses.pop(task_id, None)

    def register_layer_transfer_counter(self, kvcache: Any, state_pool: Any = None) -> None:
        """Register the FlexKVLayerDoneCounter onto sglang's KV pool so
        each forward layer blocks on its eventfd. No-op when layerwise
        is disabled.

        ``state_pool`` is the request pool that serves Mamba state reads
        (``HybridReqToTokenPool``); its layers are milestones of the same
        counter, so it must wait on them as the attention layers do.
        """
        if (
            self.layer_done_counter is None
            or kvcache is None
            or not hasattr(kvcache, "register_layer_transfer_counter")
        ):
            return
        plan = getattr(self, "_draft_cache_plan", None)
        if plan is None and state_pool is None:
            kvcache.register_layer_transfer_counter(self.layer_done_counter)
            return
        from flexkv.integration.sglang.draft_cache import (
            DraftTransferCounter, StageLayerCounter,
        )
        num_layers = int(self.layer_done_counter.num_layers)
        model_layers = (int(getattr(plan, "draft_layer_start", -1)) if plan is not None else num_layers)
        if model_layers < 0:
            model_layers = plan.target_layers
        stage = StageLayerCounter(self.layer_done_counter, model_layers - 1, num_layers)
        kvcache.register_layer_transfer_counter(stage)
        if state_pool is not None:
            state_pool.register_layer_transfer_counter(stage)
        if plan is not None:
            for pool in self._draft_kv_pools:
                pool.register_layer_transfer_counter(DraftTransferCounter(
                    self.layer_done_counter, num_layers))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        for rid in list(getattr(self, "_layerwise_load_tasks", {})):
            self.wait_layerwise_load(rid)
        getattr(self, "_prefetch_admissions", {}).clear()
        self._drain_pending_store_batch()
        self._assert_retrieve_release_safe()
        if self.flush_pending_retrieves():
            raise RuntimeError("Non-layerwise restore failed during reset")
        if getattr(self, "_sync_load_error", None):
            raise RuntimeError(self._sync_load_error)
        if getattr(self, "_store_batch_error", None):
            raise RuntimeError(self._store_batch_error)
        self._clear_store_cooldown()
        ledger = getattr(self, "_async_store_ledger", None)
        if ledger is not None:
            ledger.fence()
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError(
                "Cannot reset after an unacknowledged layerwise batch launch: "
                + self._layerwise_batch_launch_error
            )
        self._restore_retry_at = self._idle_poll_retry_at = self._idle_poll_backoff_s = 0.0
        for rid in list(getattr(self, "_prepared_layerwise_loads", {})):
            self.release_pending(rid)
        if getattr(self, "_chunked_prefetch", False):
            for rid in list(self._prefetch_sessions):
                self.cancel_prefetch(rid)
            for rid in list(self._prefetch_result_sessions):
                self._release_prefetch_result(rid)
            self._prefetch_loaded_spans.clear()
        # Layerwise launch merges the lookup task into a new batch task. Wait
        # for those returned batch task IDs before the scheduler clears GPU
        # slot ownership or the eventfd producer ring is reused. ``completely``
        # is required: an early task-end response is not sufficient to prove
        # that the worker has stopped writing layer completion eventfds.
        load_reset_status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            if getattr(self, "_queued_prefetch_enabled", False):
                with getattr(self, "_queued_prefetch_cmd_lock", None) or nullcontext():
                    try:
                        self._queued_prefetch.reset()
                    except Exception as exc:
                        load_reset_status = {
                            "ok": False, "error": f"{type(exc).__name__}: {exc}"
                        }
                    self._queued_prefetch_futures = []
                    self._inflight_queued_prefetch_job_ids = frozenset()
                    self._queued_prefetch_releases.clear()
                    getattr(self, "_queued_prefetch_retained_jobs", OrderedDict()).clear()
                    getattr(self, "_queued_prefetch_known_jobs", OrderedDict()).clear()
                    getattr(self, "_queued_prefetch_seals", set()).clear()
                    getattr(self, "_queued_prefetch_caps", {}).clear()
                    getattr(self, "_queued_prefetch_applied_caps", {}).clear()
            launched = list(dict.fromkeys(self._launched_load_tids))
            if launched:
                try:
                    responses = self.kv_manager.wait(
                        launched, timeout=30.0, completely=True
                    )
                    responses = responses or {}
                    for task_id, response in responses.items():
                        status = _status_value(response)
                        context = self._pop_context(
                            "_launched_load_contexts", task_id, "load", task_id
                        )
                        self._log_cache_op(
                            context,
                            "complete",
                            status,
                            direction="H2D",
                            transfer_mode="layerwise",
                            source="reset",
                        )
                    failed = [
                        task_id
                        for task_id in launched
                        if task_id not in responses
                        or responses[task_id].status != KVResponseStatus.SUCCESS
                    ]
                    if failed:
                        load_reset_status = {
                            "ok": False,
                            "error": (
                                "layerwise load tasks did not finish during reset: "
                                f"{failed}"
                            ),
                        }
                except Exception as exc:  # noqa: BLE001
                    load_reset_status = {
                        "ok": False,
                        "error": f"waiting for layerwise loads during reset failed: {exc}",
                    }
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            load_reset_status = self._sync_ctx.scatter(
                load_reset_status,
                channel=FlexKVScatterChannel.RESET,
                blocking=True,
                skip_pp=True,
            )
        if not load_reset_status["ok"]:
            raise RuntimeError(f"[FlexKV] {load_reset_status['error']}")
        if getattr(self, "_queued_prefetch_enabled", False):
            self._queued_prefetch_pending.clear()
            self._queued_prefetch_ready.clear()
            self._queued_prefetch_epoch = None
            self._queued_prefetch_waiting = frozenset()
            self._queued_prefetch_l3_targets = {}
            self._queued_prefetch_fallback_jobs = {}
            self._queued_prefetch_recs_metrics = {}
            self._queued_prefetch_caps = {}
            self._queued_prefetch_applied_caps = {}
            self._recs_last_state_obj = None
            self._recs_last_metrics_state_obj = None

        # Drop pending lookups (cancel their held tasks on the leader).
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            pending = [tid for tid in self._pending_lookups.values() if tid >= 0]
            if pending:
                try:
                    self.kv_manager.cancel(pending)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("[FlexKV] reset cancel: %s", exc)
        for context in self._pending_lookup_contexts.values():
            context.operation = "load"
            self._log_cache_op(
                context, "complete", "cancelled", reason="connector_reset"
            )
        self._pending_lookup_contexts.clear()
        self._pending_lookups.clear()
        for context in self._prefetch_contexts.values():
            self._log_cache_op(
                context, "complete", "cancelled", reason="connector_reset"
            )
        self._prefetch_contexts.clear()
        self._ongoing_prefetches.clear()
        getattr(self, "_prefetch_planned_tokens", {}).clear()
        getattr(self, "_prefetch_loaded_tokens", {}).clear()
        self._inflight_loads.clear()
        self._completed_layerwise.clear()
        self._launched_load_tids.clear()
        getattr(self, "_launched_load_contexts", {}).clear()
        # Reset fences both GPU sources and released-source storage tails.
        # Host buffers may still be read after SGLang has reclaimed GPU slots.
        # Every rank waits for the leader's full drain before resetting pools.
        store_reset_status = {"ok": True, "error": ""}
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            inflight = list(self._inflight_stores.items())
            tails = getattr(self, "_store_tail_tasks", {})
            task_ids = list(dict.fromkeys(
                [fk_tid for _, fk_tid in inflight if fk_tid >= 0] + list(tails)
            ))
            store_responses: Dict[int, Any] = {}
            wait_error = ""
            if task_ids:
                try:
                    store_responses = self.kv_manager.wait(
                        task_ids, timeout=30.0, completely=True
                    ) or {}
                except Exception as exc:  # noqa: BLE001
                    wait_error = str(exc)
            self._retire_store_tails(store_responses)
            unsafe = list(tails)
            for rid, fk_tid in inflight:
                if fk_tid < 0:
                    continue
                response = store_responses.get(fk_tid)
                status = _status_value(response)
                if response is None or not _is_terminal_status(status):
                    unsafe.append(fk_tid)
                context = self._pop_context(
                    "_inflight_store_contexts", rid, "store", fk_tid
                )
                self._log_cache_op(
                    context,
                    "complete",
                    status,
                    direction="D2H",
                    transfer_mode="no-layerwise",
                    source="reset",
                    error=wait_error or None,
                )
            if unsafe or wait_error:
                store_reset_status = {
                    "ok": False,
                    "error": (
                        "store tasks were not safely drained during reset: "
                        f"task_ids={unsafe}, error={wait_error or 'missing response'}"
                    ),
                }
        if getattr(self._sync_ctx, "needs_sync_without_pp", self._sync_ctx.needs_sync):
            store_reset_status = self._sync_ctx.scatter(
                store_reset_status,
                channel=FlexKVScatterChannel.STORE_RESET,
                blocking=True,
                skip_pp=True,
            )
        if not store_reset_status["ok"]:
            raise RuntimeError(f"[FlexKV] {store_reset_status['error']}")
        self._inflight_stores.clear()
        getattr(self, "_inflight_store_contexts", {}).clear()
        if self.layer_done_counter is not None:
            self.layer_done_counter.reset()

    def shutdown(self) -> None:
        """Idempotent: unpin FlexKV CPU host buffers via kv_manager.shutdown()."""
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        for attr in ("_pp_stage_report_zmq", "_pp_stage_reply_zmq"):
            sock = getattr(self, attr, None)
            if sock is not None:
                sock.close(linger=0)
        reply_addr = getattr(self, "_pp_stage_reply_addr", None)
        if reply_addr is not None:
            with suppress(FileNotFoundError):
                os.unlink(reply_addr.removeprefix("ipc://"))
        relay = getattr(self, "_pp_relay", None)
        if relay is not None:
            relay.close()
        # print+flush: survives abrupt exit better than logger buffering into | tee.
        logger.info("[FlexKV] connector shutdown begin %s", self._label)
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            logger.info(
                f"[FLEXKV] kv_manager.shutdown begin {self._label}",
            )
            ledger = getattr(self, "_async_store_ledger", None)
            if ledger is not None:
                try:
                    ledger.drain_tails()
                except Exception as exc:
                    logger.warning("[FlexKV] async store shutdown drain: %s", exc)
            try:
                self.kv_manager.shutdown()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FlexKV] kv_manager.shutdown: %s", exc)
            self.kv_manager = None
        else:
            logger.info(
                f"[FLEXKV] connector shutdown skip kv_manager "
                f"(leader={self._sync_ctx.is_sync_leader}) {self._label}",
            )
        self._decode_l3_store_owner = None
        if self._remote_process is not None:
            try:
                self._remote_process.terminate()
                self._remote_process.join(timeout=5.0)
                if self._remote_process.is_alive():
                    self._remote_process.kill()
                    self._remote_process.join()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FlexKV] remote process shutdown: %s", exc)
            self._remote_process = None
        local_lookup = getattr(self._sync_ctx, "local_lookup", None)
        if local_lookup is not None:
            local_lookup.close()
        close_reaper = getattr(self._sync_ctx, "shutdown_reaper", None)
        if close_reaper is not None:
            close_reaper()
        logger.info("[FlexKV] connector shutdown done %s", self._label)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _alias_empty_indexer_buffers(
        indexer_buffers: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Replace skip-topk zero-row placeholders with their source layer.

        SGLang intentionally allocates a ``(0, page_stride)`` tensor for a
        skip-topk layer because that layer reuses the preceding layer's
        indexer cache.  FlexKV keeps one physical indexer slot per model layer
        (matching HiCache sizing), so its pointer table must alias the same
        preceding buffer instead of exporting a null ``data_ptr()``.
        """
        resolved: List[torch.Tensor] = []
        previous: Optional[torch.Tensor] = None
        alias_count = 0
        for layer_idx, buffer in enumerate(indexer_buffers):
            if buffer.ndim != 2:
                raise RuntimeError(
                    f"FlexKV indexer layer {layer_idx} expects a 2D buffer, "
                    f"got shape={tuple(buffer.shape)}"
                )
            if buffer.shape[0] == 0:
                if previous is None:
                    raise RuntimeError(
                        "FlexKV cannot alias a leading skip-topk indexer layer: "
                        f"layer={layer_idx} has shape={tuple(buffer.shape)}"
                    )
                if buffer.shape[1] != previous.shape[1]:
                    raise RuntimeError(
                        "FlexKV skip-topk indexer placeholder width mismatch: "
                        f"layer={layer_idx} width={buffer.shape[1]} "
                        f"source_width={previous.shape[1]}"
                    )
                resolved.append(previous)
                alias_count += 1
                continue
            if previous is not None and buffer.shape != previous.shape:
                raise RuntimeError(
                    "FlexKV active indexer buffers must share one shape: "
                    f"layer={layer_idx} shape={tuple(buffer.shape)} "
                    f"previous={tuple(previous.shape)}"
                )
            previous = buffer
            resolved.append(buffer)
        if alias_count:
            logger.info(
                "[FlexKV] aliased %d skip-topk indexer placeholders to the "
                "preceding active layer",
                alias_count,
            )
        return resolved

    @staticmethod
    def _compact_indexer_buffers(
        indexer_buffers: Sequence[torch.Tensor],
        skip_topk_layers: Sequence[bool],
        *,
        layer_shard_enabled: bool,
    ) -> _IndexerBufferGroup:
        """Drop static ``skip_topk`` aliases from the FlexKV indexer group.

        This first implementation supports ordinary TP/CP, where every cache
        rank exposes the same physical Index-K buffers.  DSA cache layer split
        also represents non-owned *active* layers as zero-row tensors; those
        require an owner-aware registration protocol and must not be inferred
        from tensor shape here.
        """
        buffers = list(indexer_buffers)
        skip_mask = [bool(value) for value in skip_topk_layers]
        if layer_shard_enabled:
            raise RuntimeError(
                "FLEXKV_DEDUP_INDEXER_GROUP does not yet support "
                "CP DSA cache layer split; disable "
                "--enable-dsa-cache-layer-split or disable indexer dedup"
            )
        if len(skip_mask) != len(buffers):
            raise RuntimeError(
                "FlexKV indexer skip-topk metadata length mismatch: "
                f"mask={len(skip_mask)} buffers={len(buffers)}"
            )

        active_buffers: List[torch.Tensor] = []
        active_layer_indices: List[int] = []
        sample: Optional[torch.Tensor] = None
        for layer_idx, (buffer, skip_topk) in enumerate(zip(buffers, skip_mask, strict=False)):
            if buffer.ndim != 2:
                raise RuntimeError(
                    f"FlexKV indexer layer {layer_idx} expects a 2D buffer, "
                    f"got shape={tuple(buffer.shape)}"
                )
            if skip_topk:
                continue
            if buffer.shape[0] == 0:
                raise RuntimeError(
                    "FlexKV active indexer layer has no physical buffer: "
                    f"layer={layer_idx} shape={tuple(buffer.shape)}"
                )
            if sample is None:
                sample = buffer
            elif (
                buffer.shape != sample.shape
                or buffer.dtype != sample.dtype
                or buffer.device != sample.device
            ):
                raise RuntimeError(
                    "FlexKV active indexer buffers must share shape, dtype, "
                    f"and device: layer={layer_idx} shape={tuple(buffer.shape)} "
                    f"dtype={buffer.dtype} device={buffer.device}; "
                    f"expected_shape={tuple(sample.shape)} "
                    f"expected_dtype={sample.dtype} expected_device={sample.device}"
                )
            active_buffers.append(buffer)
            active_layer_indices.append(layer_idx)

        if not active_buffers:
            raise RuntimeError("FlexKV indexer dedup found no active Index-K layers")
        active_ptrs = [buffer.data_ptr() for buffer in active_buffers]
        if len(set(active_ptrs)) != len(active_ptrs):
            raise RuntimeError(
                "FlexKV active indexer buffers unexpectedly alias each other"
            )
        return _IndexerBufferGroup(
            buffers=tuple(active_buffers),
            layer_indices=tuple(active_layer_indices),
            logical_layer_count=len(buffers),
        )

    def _resolve_dsv4_swa_geometry(self) -> None:
        """Discover physical SWA stride before constructing any host pool."""
        if not self._is_dsv4:
            return
        config = self.cache_config.swa
        if self._swa_kv_pool is None or config is None:
            # Encoder replay has no paged SWA pool. Explicit FULL-only
            # configurations also disable SWA before registering sidecars.
            self._swa_kv_pool = None
            self.cache_config.swa = None
            self.cache_config.enable_swa_transfer = False
            return
        buffers = list(self._swa_kv_pool.kv_buffer)
        page = int(self._swa_kv_pool.page_size)
        if page != self.page_size or not buffers:
            raise RuntimeError("DSv4 SWA pool must use the full FlexKV page size")
        sample = buffers[0]
        if sample.ndim != 2 or not sample.is_contiguous() or sample.shape[1] % page:
            raise RuntimeError("DSv4 SWA pool has an invalid physical page stride")
        if any(b.shape != sample.shape or b.dtype != sample.dtype for b in buffers):
            raise RuntimeError("DSv4 SWA pool has inconsistent per-layer geometry")
        width = sample.shape[1] * sample.element_size() // page
        config.num_swa_layers = len(buffers)
        config.bytes_per_token_per_layer = width
        config.tokens_per_block = page
        logger.info("[FlexKV-DSv4] physical SWA geometry: layers=%d page=%d bytes/token=%d",
                    len(buffers), page, width)

    def _resolve_kv_buffers(
        self, kvcache: Any
    ) -> Tuple[List[torch.Tensor], Optional[_IndexerBufferGroup]]:
        """Resolve the GPU buffers and describe heterogeneous DSv4 pools."""
        if getattr(self, "_layer_split_registration", None) is not None:
            return list(kvcache.kv_buffer), None
        indexer_buffers = getattr(kvcache, "index_k_with_scale_buffer", None)
        if indexer_buffers:
            if self.has_mamba or self._deduplicate_indexer_group:
                indexer_group = self._compact_indexer_buffers(
                    indexer_buffers,
                    getattr(kvcache, "skip_topk_layers", ()),
                    layer_shard_enabled=bool(
                        getattr(kvcache, "layer_shard_enabled", False)
                    ),
                )
                logger.info(
                    "[FlexKV] compacted indexer group: logical_layers=%d "
                    "physical_layers=%d skipped_layers=%d layer_indices=%s",
                    indexer_group.logical_layer_count,
                    len(indexer_group.buffers),
                    indexer_group.logical_layer_count - len(indexer_group.buffers),
                    list(indexer_group.layer_indices),
                )
            else:
                aliased = self._alias_empty_indexer_buffers(list(indexer_buffers))
                indexer_group = _IndexerBufferGroup(
                    buffers=tuple(aliased),
                    layer_indices=tuple(range(len(aliased))),
                    logical_layer_count=len(aliased),
                )
        else:
            indexer_group = None
        if not self._is_dsv4:
            if hasattr(kvcache, "kv_buffer"):
                return list(kvcache.kv_buffer), indexer_group
            if hasattr(kvcache, "k_buffer"):
                return (
                    list(kvcache.k_buffer) + list(kvcache.v_buffer),
                    indexer_group,
                )
            raise AttributeError(
                f"Unsupported KV cache type {type(kvcache).__name__}: "
                "expected kv_buffer, k_buffer/v_buffer, or DSv4 multi-pools."
            )

        if getattr(kvcache, "_unified_kv", False):
            raise NotImplementedError(
                "FlexKV DSv4 integration currently requires the split "
                "c4/c128/SWA GPU layout; unified_kv is not supported yet."
            )

        compression_ratios = list(kvcache.compression_ratios)
        stage_start = int(getattr(kvcache, "_stage_start", 0))
        stage_end = int(getattr(kvcache, "_stage_end", len(compression_ratios)))
        sources_by_ratio = getattr(kvcache, "sources_by_ratio", None) or {}
        # FlexKV's transfer workers and layerwise eventfds use PP-stage-local
        # layer coordinates. Keep the global ids only for indexing SGLang's
        # full-model state-pool arrays.

        def stage_global_layer_ids(ratio: int) -> List[int]:
            if ratio in sources_by_ratio:
                return [
                    i
                    for i in sources_by_ratio[ratio]
                    if stage_start <= i < stage_end
                ]
            return [
                i
                for i in range(stage_start, stage_end)
                if compression_ratios[i] == ratio
            ]

        def stage_local_layer_ids(ratio: int) -> List[int]:
            return [i - stage_start for i in stage_global_layer_ids(ratio)]

        def add_kv_group(
            name: str,
            ratio: int,
            layer_ids: List[int],
            buffers: List[torch.Tensor],
            sub_page_size: int,
            bytes_per_token: int,
        ) -> None:
            if buffers:
                self._dsv4_layer_groups.append(
                    {
                        "name": name,
                        "ratio": ratio,
                        "layer_ids": layer_ids,
                        "buffers": list(buffers),
                        "sub_page_size": int(sub_page_size),
                        "bytes_per_token": int(bytes_per_token),
                        "dtype": buffers[0].dtype,
                    }
                )

        kv_pools = getattr(kvcache, "kv_pools", None)
        if not isinstance(kv_pools, dict):
            kv_pools = {}
        else:
            kv_pools = dict(kv_pools)
        for ratio, attr in ((4, "c4_kv_pool"), (128, "c128_kv_pool")):
            if kv_pools.get(ratio) is None:
                pool = getattr(kvcache, attr, None)
                if pool is not None:
                    kv_pools[ratio] = pool

        for ratio in (4, 128, 1, 2):
            pool = kv_pools.get(ratio)
            if pool is None:
                continue
            layer_ids = stage_local_layer_ids(ratio)
            buffers = list(getattr(pool, "kv_buffer", None) or [])
            if not buffers or not layer_ids:
                continue
            if len(buffers) != len(layer_ids):
                raise RuntimeError(
                    f"FlexKV DSv4 group c{ratio}: {len(buffers)} GPU buffers "
                    f"vs {len(layer_ids)} source layers"
                )
            add_kv_group(
                f"c{ratio}",
                ratio,
                layer_ids,
                buffers,
                pool.page_size,
                pool.get_bytes_per_token(),
            )

        index_pools = getattr(kvcache, "index_pools", None)
        if not isinstance(index_pools, dict):
            index_pools = {}
        else:
            index_pools = dict(index_pools)
        if index_pools.get(4) is None:
            c4_indexer = getattr(kvcache, "c4_indexer_kv_pool", None)
            if c4_indexer is not None:
                index_pools[4] = c4_indexer

        for ratio in (4, 1, 2):
            indexer_pool = index_pools.get(ratio)
            if indexer_pool is None:
                continue
            layer_ids = stage_local_layer_ids(ratio)
            if not layer_ids:
                continue
            row_getter = getattr(indexer_pool, "contiguous_page_row_buffers", None)
            rows = list(row_getter()) if row_getter is not None else list(
                getattr(indexer_pool, "index_k_with_scale_buffer", None) or []
            )
            if not rows:
                continue
            if len(rows) == len(layer_ids):
                components = [("", rows)]
            elif len(rows) == 2 * len(layer_ids) and bool(
                getattr(indexer_pool, "uses_aiter_fp4_layout", False)
            ):
                # ROCm FP4 stores payload then scale as independent tensors.
                components = [("_payload", rows[:len(layer_ids)]),
                              ("_scale", rows[len(layer_ids):])]
            else:
                raise RuntimeError(
                    f"FlexKV DSv4 c{ratio} indexer: {len(rows)} buffers "
                    f"vs {len(layer_ids)} source layers"
                )
            for suffix, raw_buffers in components:
                packed, logical_page = _pack_dsv4_indexer_full_pages(
                    raw_buffers, full_page_size=self.page_size,
                    compress_ratio=ratio,
                    physical_page_size=int(indexer_pool.page_size),
                )
                sample = packed[0]
                if sample.shape[1] % logical_page:
                    raise RuntimeError(
                        f"FlexKV DSv4 c{ratio} indexer{suffix} stride "
                        f"{sample.shape[1]} is not divisible by {logical_page}"
                    )
                add_kv_group(f"c{ratio}_indexer{suffix}", ratio, list(layer_ids),
                             packed, logical_page, sample.shape[1] // logical_page)

        # Compress states share the SWA physical-page mapping. Only paged
        # (non-request-scoped) pools tile a SWA page: classic DSv4 ratio-4
        # attention/indexer state. DSv4.1 ratio-2 pair state and ratio-128
        # online state are request-scoped rings and must not ride this path.
        # The FlexKV user option is tri-state: omitted/None enables the
        # correctness-preserving default; explicit false keeps SWA-only I/O.
        swa_multi_group = getattr(
            getattr(self.flexkv_config, "user_config", None),
            "swa_multi_group",
            None,
        )
        if getattr(self, "_swa_kv_pool", None) is None:
            logger.info(
                "[FlexKV-DSv4] no paged SWA pool; skipping SWA and "
                "compress-state sidecars"
            )
        elif swa_multi_group in (None, 2):
            attn_state_pools = getattr(kvcache, "compress_state_pools", None) or []
            indexer_state_pools = (
                getattr(kvcache, "indexer_compress_state_pools", None) or []
            )
            for ratio in (4, 128, 1, 2):
                global_ids = stage_global_layer_ids(ratio)
                local_ids = stage_local_layer_ids(ratio)
                self._append_dsv4_state_group(
                    f"c{ratio}_attention_state",
                    local_ids,
                    [attn_state_pools[i] for i in global_ids]
                    if global_ids
                    else [],
                )
                self._append_dsv4_state_group(
                    f"c{ratio}_indexer_state",
                    local_ids,
                    [indexer_state_pools[i] for i in global_ids]
                    if global_ids
                    else [],
                )
        else:
            logger.info(
                "[FlexKV-DSv4] swa_multi_group=1; registering SWA without "
                "compress-state sidecars"
            )

        if self._dsv4_state_groups:
            if self.cache_config.swa is None:
                raise RuntimeError(
                    "FlexKV DSv4 state sidecars require an SWA cache config"
                )
            self.cache_config.swa.multi_group = True

        if not self._dsv4_layer_groups:
            raise RuntimeError("DSv4 KV cache has no buffers on this PP stage")
        flat_buffers = [
            buffer for group in self._dsv4_layer_groups for buffer in group["buffers"]
        ]
        logger.info(
            "[FlexKV-DSv4] resolved groups=%s state_groups=%s",
            [group["name"] for group in self._dsv4_layer_groups],
            [group["name"] for group in self._dsv4_state_groups],
        )
        return flat_buffers, None

    def _append_dsv4_state_group(
        self,
        name: str,
        layer_ids: List[int],
        pools: List[Any],
    ) -> None:
        if not pools:
            return
        if any(pool is None for pool in pools):
            if all(pool is None for pool in pools):
                return
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has a mix of missing and "
                f"present compress-state pools for layers {layer_ids}"
            )
        if any(bool(getattr(pool, "request_scoped", False)) for pool in pools):
            logger.info(
                "[FlexKV-DSv4] skipping request-scoped state group %s "
                "(not SWA-page mapped)",
                name,
            )
            return
        if len(pools) != len(layer_ids):
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r}: {len(pools)} pools vs "
                f"{len(layer_ids)} layers"
            )
        ring_sizes = {int(pool.ring_size) for pool in pools}
        if len(ring_sizes) != 1:
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has mixed ring sizes: "
                f"{sorted(ring_sizes)}"
            )
        ring_size = ring_sizes.pop()
        swa_page_size = int(getattr(self._kvcache, "swa_page_size", self.page_size))
        if swa_page_size != self.page_size or swa_page_size % ring_size != 0:
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has incompatible "
                f"page_size={swa_page_size}, ring_size={ring_size}"
            )
        buffers = [pool.kv_score_buffer.kv_score for pool in pools]
        sample = buffers[0]
        if sample.ndim != 2 or not sample.is_contiguous():
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} expects contiguous 2D "
                f"buffers, got shape={tuple(sample.shape)}"
            )
        if any(
            buf.shape != sample.shape or buf.dtype != sample.dtype for buf in buffers
        ):
            raise RuntimeError(
                f"FlexKV DSv4 state group {name!r} has inconsistent buffers"
            )
        self._dsv4_state_groups.append(
            {
                "name": name,
                "layer_ids": list(layer_ids),
                "buffers": buffers,
                "ratio": swa_page_size // ring_size,
                "sub_page_size": ring_size,
                "head_size": int(sample.shape[1]),
                "dtype": sample.dtype,
            }
        )

    def _build_dsv4_layer_group_specs(self) -> List[LayerGroupSpec]:
        return _dsv4_layer_group_specs(self._dsv4_layer_groups)

    def _share_full_dsa_tp_replicas(self) -> bool:
        if not self.has_mamba or not self._uses_pp_stage_layout():
            return False
        model = self.model_config
        return (
            model.kv_dim == model.num_kv_heads == 1
            and model.effective_tp_size > 1 and not model.enable_dp_attention
            and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "sharded"
        )

    def _build_indexer_layer_group_specs(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: _IndexerBufferGroup,
        *,
        attention_layer_ids: Optional[List[int]] = None,
    ) -> List[LayerGroupSpec]:
        _, num_kv_heads, head_size = kv_caches[0].shape
        if attention_layer_ids is None:
            attention_layer_ids = list(range(self.rank_info.num_layers_per_pp_stage))
        indexer_buffers = indexer_group.buffers
        indexer_indices = indexer_group.layer_indices
        if indexer_group.logical_layer_count != len(attention_layer_ids):
            raise RuntimeError(
                "FlexKV indexer logical layer count mismatch: "
                f"indexer={indexer_group.logical_layer_count} "
                f"attention_layers={len(attention_layer_ids)}"
            )
        if (not indexer_buffers or len(indexer_buffers) != len(indexer_indices)
                or any(i < 0 or i >= len(attention_layer_ids) for i in indexer_indices)):
            raise ValueError("FlexKV indexer buffers must map to valid attention layer IDs")
        tp_replicated = self._share_full_dsa_tp_replicas()
        return [
            LayerGroupSpec(
                num_layers=len(attention_layer_ids),
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                layer_indices=list(attention_layer_ids),
                compress_ratio=1,
                dtype=kv_caches[0].dtype,
                tp_replicated=tp_replicated,
            ),
            LayerGroupSpec(
                num_layers=len(indexer_buffers),
                num_kv_heads=1,
                # Each row already packs index keys and scales for one entire
                # Full KV page, regardless of the DSA pooling factor.
                head_size=indexer_buffers[0].shape[1],
                layer_indices=[attention_layer_ids[i] for i in indexer_indices],
                compress_ratio=self.page_size,
                dtype=indexer_buffers[0].dtype,
                tp_replicated=tp_replicated,
            ),
        ]

    def _uses_pp_stage_layout(self) -> bool:
        """Several PP stages of this replica share one node's FlexKV."""
        if not self.has_mamba and getattr(self, "_attention_layer_ids", None) is None:
            return False
        return (
            int(self.model_config.pp_size) > 1
            and int(self.model_config.nnodes) == 1
        )

    def _uses_pp_stage_mapping(self) -> bool:
        """Single-node PP + Mamba: each PP stage reports its own GPU mappings (both embedded and server-client)."""
        return (
            self.has_mamba
            and self._uses_pp_stage_layout()
            and bool(getattr(self.flexkv_config, "server_recv_port", None))
        )

    def _supports_mamba_draft_tail(self, *, ring: bool = False) -> bool:
        model = self.model_config
        return (
            getattr(self, "_pp_mamba_draft_cache", False)
            and self._uses_pp_stage_layout()
            and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "sharded"
            and (
                (self._share_full_dsa_tp_replicas() and (model.cp_size == 1 or model.tp_size == 1))
                if ring else (model.pp_size == 4 and model.effective_tp_size == 2)
            )
        )

    def _build_local_draft_cache_plan(self, server_args, indexer_group):
        from flexkv.integration.sglang.draft_cache import (
            build_draft_cache_plan, standard_target_groups,
        )

        pp_draft = self._pp_mamba_draft_cache
        if self.model_config.kv_dim != 1 or (self.model_config.pp_size != 1 and not pp_draft):
            raise NotImplementedError("FlexKV draft caches require PP1 or the PP Mamba draft path")
        attention_ids = self._attention_layer_ids if self.has_mamba else None
        target_pool = self._kvcache
        draft_layer_start = None
        if self.has_mamba:
            if not attention_ids or indexer_group is None or self._is_dsv4:
                raise NotImplementedError("FlexKV Mamba draft requires a hybrid DSA target")
            target_pool = target_pool.full_kv_pool
            draft_layer_start = self.model_config.num_layers
            if pp_draft:
                offset = self.rank_info.pp_start_layer
                attention_ids = [i - offset for i in attention_ids]
                draft_layer_start = self.rank_info.num_layers_per_pp_stage
                if any(not 0 <= i < draft_layer_start for i in attention_ids):
                    raise ValueError("Target layers must belong to the draft-owning PP stage")
        target_layers = len(attention_ids) if attention_ids else self.rank_info.num_layers_per_pp_stage
        target_groups = (self._dsv4_layer_groups if self._is_dsv4 else
                         standard_target_groups(target_pool, self.page_size, target_layers,
                                                indexer_group, target_layer_ids=attention_ids))
        if pp_draft and self._share_full_dsa_tp_replicas():
            for group in target_groups:
                if group is not None:
                    group["tp_replicated"] = True
        window = 0
        if (os.getenv("FLEXKV_MAMBA_DRAFT_TAIL", "1") == "1"
                and self.page_size == self.cache_config.tokens_per_block
                and len(self._draft_kv_pools) == 1):
            pool = self._draft_kv_pools[0]
            if self._supports_mamba_draft_tail(ring=bool(getattr(pool, "dflash2_ring_format", None))):
                window = getattr(pool, "flexkv_draft_window_tokens",
                                 getattr(getattr(pool, "draft_ring_meta", None), "window_size", 0))
        return build_draft_cache_plan(
            target_pool=target_pool, draft_pools=self._draft_kv_pools,
            target_layers=target_layers, page_size=self.page_size,
            target_groups=target_groups, is_dsv4=self._is_dsv4,
            draft_layer_start=draft_layer_start,
            mamba_draft_window=window,
            share_tp_replicas=pp_draft and self._share_full_dsa_tp_replicas(),
            identity={
                **{key: getattr(server_args, key, None) for key in (
                    "model_path", "revision", "speculative_algorithm",
                    "speculative_draft_model_path", "speculative_draft_model_revision",
                    "kv_cache_dtype", "speculative_draft_kv_cache_dtype",
                    "tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size",
                    "dcp_size", "nnodes", "enable_dp_attention", "speculative_draft_tp_size")},
                **((getattr(self, "mamba_identity_settings", None) or {}) if pp_draft and window else {}),
            },
        )

    def _validate_pp_mamba_draft_cache(self) -> None:
        """Structural preconditions shared by Full and Mamba draft layouts."""
        if not self._uses_pp_stage_layout() or self._sync_ctx.pp_cpu_group is None:
            raise ValueError("PP Mamba draft requires a single-node PP group")
        if not self._sync_ctx.needs_sync:
            raise ValueError("PP Mamba draft requires FlexKV collective synchronization")
        if not self.flexkv_config.server_recv_port:
            raise ValueError("PP Mamba draft requires an independent stage mapping relay")
        is_tail = self.rank_info.pp_rank == self.model_config.pp_size - 1
        local_ok = (
            self.model_config.kv_dim == 1 and bool(self._mamba_state_groups)
            and not self._is_dsv4 and bool(self._draft_kv_pools) == is_tail
        )
        if not self._sync_ctx.all_reduce_min(int(local_ok)):
            raise ValueError("PP Mamba draft requires hybrid MLA stages and draft pools only on the tail stage")

    def _init_pp_stage_control(self):
        from .pp_stage_relay import EmbeddedStageRelay

        sync = self._sync_ctx
        identity = {}
        if sync.is_sync_leader:
            try:
                if self._server_client_mode:
                    generation, instance = self.kv_manager.dp_client.registration_identity
                    endpoint = self.flexkv_config.server_recv_port
                else:
                    self._pp_relay = EmbeddedStageRelay(
                        self.kv_manager.kv_task_engine, self.rank_info.dp_client_id,
                        self.model_config.pp_size)
                    generation, instance = 0, self._pp_relay.instance
                    endpoint = self._pp_relay.endpoint
                identity = dict(endpoint=endpoint, client_generation=generation, server_instance_id=instance)
            except Exception as exc:
                identity = {"error": str(exc)}
        self._pp_identity = sync.scatter(identity, channel=FlexKVScatterChannel.RESET)
        if self._pp_identity.get("error"):
            raise RuntimeError(f"PP control startup failed: {self._pp_identity['error']}")

    def _pp_stage_relay_endpoint(self):
        return self._pp_identity["endpoint"]

    def _pp_request_identity(self):
        return dict(dp_client_id=self.rank_info.dp_client_id,
                    client_generation=self._pp_identity["client_generation"],
                    server_instance_id=self._pp_identity["server_instance_id"])

    def _report_pp_store_mapping(self, task_id, mapping, store):
        pages = store.get("mamba_draft_gpu_blocks")
        self._report_pp_stage_mapping(
            task_id, mapping, store["mamba_slot_mapping"],
            **({"mamba_draft_gpu_blocks": pages} if pages is not None else {}),
        )

    def _report_pp_stage_mapping(
        self,
        task_id: int,
        slot_mapping: Optional[Any],
        mamba_slot_mapping: Optional[Any] = None,
        *,
        failed: bool = False,
        error: Optional[str] = None,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> None:
        import zmq
        from flexkv.server.request import ReportPPStageMappingRequest

        sock = getattr(self, "_pp_stage_report_zmq", None)
        if sock is None:
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.PUSH)
            sock.sndtimeo = 1000
            sock.connect(self._pp_stage_relay_endpoint())
            self._pp_stage_report_zmq = sock
        sm_np = (
            slot_mapping.numpy() if isinstance(slot_mapping, torch.Tensor)
            else (None if slot_mapping is None else np.asarray(slot_mapping))
        )
        msm_np = (
            mamba_slot_mapping.numpy() if isinstance(mamba_slot_mapping, torch.Tensor)
            else (None if mamba_slot_mapping is None else np.asarray(mamba_slot_mapping))
        )
        req = ReportPPStageMappingRequest(
            **self._pp_request_identity(),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            slot_mapping=sm_np,
            mamba_slot_mapping=msm_np,
            failed=failed,
            error=error,
            mamba_draft_gpu_blocks=mamba_draft_gpu_blocks,
        )
        sock.send_pyobj(req)

    def _get_pp_stage_rpc_sockets(self):
        import zmq

        push = getattr(self, "_pp_stage_report_zmq", None)
        if push is None:
            ctx = zmq.Context.instance()
            push = ctx.socket(zmq.PUSH)
            push.sndtimeo = 1000
            push.connect(self._pp_stage_relay_endpoint())
            self._pp_stage_report_zmq = push
        pull = getattr(self, "_pp_stage_reply_zmq", None)
        reply_addr = getattr(self, "_pp_stage_reply_addr", None)
        if pull is None:
            ctx = zmq.Context.instance()
            seq = next(_PP_REPLY_SEQUENCE)
            reply_addr = f"ipc:///tmp/flexkv_pp_reply_{os.getpid()}_{self.rank_info.pp_rank}_{seq}"
            with suppress(FileNotFoundError):
                os.unlink(reply_addr.removeprefix("ipc://"))
            pull = ctx.socket(zmq.PULL)
            pull.bind(reply_addr)
            self._pp_stage_reply_zmq = pull
            self._pp_stage_reply_addr = reply_addr
        return push, pull, reply_addr

    def _recv_pp_stage_reply(self, pull: Any, timeout_s: float, op_name: str) -> Any:
        timeout_ms = max(1, int(float(timeout_s) * 1000))
        if pull.poll(timeout_ms) == 0:
            old_addr = getattr(self, "_pp_stage_reply_addr", None)
            with suppress(Exception):
                pull.close(linger=0)
            if old_addr and old_addr.startswith("ipc://"):
                with suppress(FileNotFoundError):
                    os.unlink(old_addr.removeprefix("ipc://"))
            self._pp_stage_reply_zmq = None
            self._pp_stage_reply_addr = None
            raise TimeoutError(
                f"PP stage RPC '{op_name}' timed out after {timeout_s:.1f}s "
                f"(pp_rank={self.rank_info.pp_rank})"
            )
        return pull.recv_pyobj()

    def _launch_pp_stage_load(
        self,
        task_id: int,
        slot_mapping: Any,
        mamba_slot_mapping: Optional[Any] = None,
        timeout: float = 30.0,
        *,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> int:
        from flexkv.server.request import LaunchPPStageLoadRequest

        push, pull, reply_addr = self._get_pp_stage_rpc_sockets()
        sm_np = slot_mapping.numpy() if isinstance(slot_mapping, torch.Tensor) else np.asarray(slot_mapping)
        msm_np = (
            mamba_slot_mapping.numpy() if isinstance(mamba_slot_mapping, torch.Tensor)
            else (None if mamba_slot_mapping is None else np.asarray(mamba_slot_mapping))
        )
        push.send_pyobj(LaunchPPStageLoadRequest(
            **self._pp_request_identity(),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            slot_mapping=sm_np,
            mamba_slot_mapping=msm_np,
            reply_addr=reply_addr,
            layerwise_transfer=layerwise_transfer,
            counter_id=counter_id,
            mamba_draft_gpu_blocks=mamba_draft_gpu_blocks,
        ))
        resp = self._recv_pp_stage_reply(pull, timeout, "launch_pp_stage_load")
        if resp.error_msg:
            raise RuntimeError(f"PP stage load launch failed: {resp.error_msg}")
        return int(resp.task_id)

    def _wait_pp_stage_load(self, stage_task_ids: List[int], timeout: float = 30.0) -> dict:
        from flexkv.server.request import WaitPPStageLoadRequest

        total_timeout = max(0.1, float(timeout))
        deadline = time.monotonic() + total_timeout
        pending = [int(t) for t in stage_task_ids]
        collected: dict = {}
        terminal_statuses = {"success", "failed", "cancelled", "not_found"}
        attempt = 0

        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"PP stage load wait exhausted {total_timeout:.1f}s budget for "
                    f"stage_task_ids={pending} (pp_rank={self.rank_info.pp_rank})"
                )
            attempt += 1
            # Segment the wait so a lost/delayed reply can be re-queried on a
            # fresh reply socket within the total timeout budget.
            attempt_wait = min(remaining, max(5.0, total_timeout / 2.0))
            rpc_timeout = min(remaining + 2.0, attempt_wait + 2.0)
            push, pull, reply_addr = self._get_pp_stage_rpc_sockets()
            push.send_pyobj(WaitPPStageLoadRequest(
                **self._pp_request_identity(),
                wait_task_ids=list(pending),
                wait_timeout=float(attempt_wait),
                completely=True,
                reply_addr=reply_addr,
            ))
            try:
                resp = self._recv_pp_stage_reply(pull, rpc_timeout, "wait_pp_stage_load")
            except TimeoutError:
                if deadline - time.monotonic() > 0.2:
                    logger.warning(
                        "[FlexKV-PP] wait_pp_stage_load attempt=%d timed out for %s "
                        "(pp_rank=%s), re-querying terminal status within remaining %.1fs budget",
                        attempt, pending, self.rank_info.pp_rank,
                        max(0.0, deadline - time.monotonic()),
                    )
                    continue
                raise
            if resp.error_msg:
                raise RuntimeError(f"PP stage load wait failed: {resp.error_msg}")
            statuses = resp.status or {}
            next_pending = []
            for tid in pending:
                st = statuses.get(tid)
                st_val = _status_value(st)
                if st_val in terminal_statuses:
                    collected[tid] = st
                else:
                    next_pending.append(tid)
            pending = next_pending
            if pending and deadline - time.monotonic() <= 0.0:
                raise TimeoutError(
                    f"PP stage load still non-terminal after {total_timeout:.1f}s for "
                    f"stage_task_ids={pending} (pp_rank={self.rank_info.pp_rank})"
                )
        return collected

    def _cancel_pp_stage_load(self, task_id: int, reason: str = "") -> None:
        from flexkv.server.request import CancelPPStageLoadRequest

        push, _, _ = self._get_pp_stage_rpc_sockets()
        push.send_pyobj(CancelPPStageLoadRequest(
            **self._pp_request_identity(),
            task_id=int(task_id),
            pp_rank=int(self.rank_info.pp_rank),
            reason=reason,
        ))

    def _configure_mamba_registration(self, kv_caches, indexer_group) -> None:
        if (self._is_dsv4 or getattr(self._kvcache, "swa_kv_pool", None) is not None
                or self._swa_kv_pool is not None):
            raise ValueError("Mamba currently supports plain FULL/DSA + MAMBA without SWA")
        draft_plan = getattr(self, "_draft_cache_plan", None)
        if os.getenv("FLEXKV_SERVER_LAUNCH_MODE", "embedded").lower() == "external":
            raise ValueError("Mamba external server registration requires layout negotiation (not supported)")
        if self.model_config.tp_size > 1 and not self._sync_ctx.needs_sync:
            raise ValueError("Mamba TP registration requires collective slot agreement")
        ids = self._attention_layer_ids
        if (not ids or len(set(ids)) != len(ids)
                or len(kv_caches) != len(ids) * self.model_config.kv_dim
                or any(i < 0 or i >= self.model_config.num_layers for i in ids)):
            raise ValueError("Mamba requires exact attention_layer_ids matching the Full KV buffers")
        if self._uses_pp_stage_layout():
            lo, hi = self.rank_info.pp_start_layer, self.rank_info.pp_end_layer
            if any(i < lo or i >= hi for i in ids):
                raise ValueError("Attention layer ids must belong to their PP stage")
        if getattr(self._kvcache, "use_dsa", False) and indexer_group is None:
            raise ValueError("Mamba DSA registration requires live Index-K buffers")
        full_dtypes = (torch.float32, torch.float16, torch.bfloat16)
        if indexer_group is not None:
            full_dtypes += (torch.float8_e4m3fn, torch.uint8)
        sample = kv_caches[0]
        if (self.model_config.kv_dim not in (1, 2) or sample.ndim != 3
                or any(dim <= 0 for dim in sample.shape)
                or sample.dtype not in full_dtypes
                or any(b.shape != sample.shape or b.dtype != sample.dtype or b.device != sample.device
                       or not b[0].is_contiguous() or b.stride(0) != b[0].numel()
                       for b in kv_caches)):
            raise ValueError("Mamba Full KV buffers require uniform contiguous 3D rows")
        if ((self.page_size * sample[0].numel() * sample.element_size()) % 8
                or any(b.data_ptr() % 8 for b in kv_caches)):
            raise ValueError("Mamba Full KV blocks must be 8-byte aligned for native transfer")
        global_heads = self.model_config.num_kv_heads
        tp_size = self.model_config.tp_size
        if ((global_heads == 1 and sample.shape[1] != 1)
                or (global_heads != 1 and (global_heads % tp_size != 0
                    or sample.shape[1] != global_heads // tp_size))):
            raise ValueError("Mamba Full KV heads must be shared MLA/MQA or exact TP shards")
        # GQA uses [K_layer0, K_layer1, ..., V_layer0, V_layer1, ...].
        # num_layers remains L, while its layout has kv_dim=2 and 2L handles;
        # the native SGLANG backend indexes kv_idx * num_layers + layer_idx.
        stage_offset = self.rank_info.pp_start_layer if self._uses_pp_stage_layout() else 0
        stage_ids = [i - stage_offset for i in ids]
        if indexer_group is None:
            full_specs = [LayerGroupSpec(
                num_layers=len(ids), num_kv_heads=int(sample.shape[1]), head_size=int(sample.shape[2]),
                layer_indices=stage_ids, dtype=sample.dtype,
            )]
        else:
            full_pool = getattr(self._kvcache, "full_kv_pool", self._kvcache)
            kpool = int(getattr(full_pool, "index_kpool", 1))
            # A cached prefix ends on a page boundary, so it cannot need
            # request-private entries from an unfinished Index-K pool.
            if (self.model_config.kv_dim != 1 or global_heads != 1
                    or sample.shape[0] < self.page_size
                    or getattr(full_pool, "dcp_replicated", False)
                    or getattr(full_pool, "page_size", self.page_size) != self.page_size
                    or kpool <= 0 or self.page_size % kpool):
                raise ValueError("Mamba + DSA requires replicated combined KV and whole Index-K pages")
            buffers = indexer_group.buffers
            if (not buffers or any(
                    b.ndim != 2 or b.shape != buffers[0].shape
                    or b.shape[0] < sample.shape[0] // self.page_size
                    or b.shape[1] <= 0 or b.shape[1] % 8 or b.data_ptr() % 8
                    or b.dtype != torch.uint8 or b.device != sample.device
                    or not b.is_contiguous() for b in buffers)):
                raise ValueError("Mamba + DSA requires contiguous, 8-byte aligned uint8 Index-K page rows")
            transfer_ranks = self.model_config.effective_tp_size
            if (transfer_ranks > 1 and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "sharded"
                    and any(nbytes % (8 * transfer_ranks) for nbytes in (
                        self.page_size * sample[0].numel() * sample.element_size(), buffers[0].shape[1],
                    ))):
                raise ValueError("Mamba + DSA sharded TP requires 8-byte aligned shards; use rank0_only")
            full_specs = self._build_indexer_layer_group_specs(
                kv_caches, indexer_group, attention_layer_ids=stage_ids,
            )
        state_excluded_ids = set(stage_ids)
        tail_groups = []
        tail_pages = 0
        require_tail = self.model_config.cp_size > 1 or os.getenv("FLEXKV_MAMBA_DRAFT_TAIL") == "1"
        if require_tail and not getattr(self, "_pp_mamba_draft_cache", False):
            raise ValueError("Mamba draft tail requires single-node PP draft registration")
        if draft_plan is not None:
            tail_pages = draft_plan.mamba_draft_tail_pages
            if tail_pages:
                tail_groups = [g for g in draft_plan.full_groups
                               if min(g["layer_ids"]) >= draft_plan.draft_layer_start]
            full_specs = _dsv4_layer_group_specs(draft_plan.full_groups)
            sharded = GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "sharded"
            for group in draft_plan.full_groups:
                # Rank-shared rows are split across ranks; rank-private rows move whole.
                divisor = self.model_config.effective_tp_size if sharded and not group.get("rank_private") else 1
                for buffer in group["buffers"]:
                    if buffer.data_ptr() % 8 or buffer.shape[1] * buffer.element_size() % (8 * divisor):
                        raise ValueError("Mamba draft KV requires 8-byte aligned page rows and TP shards")
            state_excluded_ids.update(i for spec in full_specs for i in spec.layer_indices)
            if tail_pages > 0:
                target = [(group, spec) for group, spec in zip(draft_plan.full_groups, full_specs, strict=True)
                          if min(group["layer_ids"]) < draft_plan.draft_layer_start]
                self._dsv4_layer_groups = [group for group, _ in target]
                full_specs = [spec for _, spec in target]
        specs, layouts, handles = [], [], []
        state_slots = None
        names = set()
        full_device = sample.device
        from flexkv.integration.sglang.draft_cache import mamba_group_name, page_format

        for group in self._mamba_state_groups:
            buffers, layer_ids = list(group["buffers"]), list(group["layer_ids"])
            name = mamba_group_name(group) if "component" in group else group["name"]
            if not buffers or len(buffers) != len(layer_ids) or name in names:
                raise ValueError("Mamba groups need unique names and one buffer per layer")
            names.add(name)
            start = stage_offset
            stop = start + self.rank_info.num_layers_per_pp_stage
            if len(set(layer_ids)) != len(layer_ids) or any(i < start or i >= stop for i in layer_ids):
                raise ValueError("Mamba group layer ids must be unique within this PP stage")
            local_layer_ids = [i - stage_offset for i in layer_ids]
            if state_excluded_ids.intersection(local_layer_ids):
                raise ValueError("Mamba and Full attention layer ids must be disjoint")
            sample = buffers[0]
            if (sample.ndim < 2 or sample.shape[0] <= 0
                    or sample.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
                raise ValueError("Mamba state must use non-empty, full-precision slot rows")
            if any(b.shape != sample.shape or b.dtype != sample.dtype or b.device != full_device
                   or not b[0].is_contiguous() or b.stride(0) != b[0].numel() for b in buffers):
                raise ValueError("Mamba state group requires identical shapes/dtypes and contiguous rows")
            if any(b.data_ptr() % 8 for b in buffers):
                raise ValueError("Mamba state buffers must be 8-byte aligned for native transfer")
            if state_slots is not None and state_slots != sample.shape[0]:
                raise ValueError("Every Mamba tensor group must share the same slot id space")
            state_slots = int(sample.shape[0])
            width = int(sample[0].numel())
            if width * sample.element_size() % 8:
                raise ValueError("Mamba state slot rows must be 8-byte aligned")
            specs.append(LayerGroupSpec(num_layers=len(buffers), num_kv_heads=1,
                                       head_size=width,
                                       layer_indices=local_layer_ids,
                                       dtype=sample.dtype))
            layouts.append(KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
                                         num_layer=len(buffers), num_block=state_slots,
                                         tokens_per_block=1, num_head=1, head_size=width,
                                         kv_dim=1, num_kv_heads=max(2, self.model_config.tp_size)))
            # Views only: no copy of a live checkpoint during registration.
            handles.append([b.view(state_slots, 1, width) for b in buffers])
        for _ in range(tail_pages):
            for group in tail_groups:
                buffers, ids = group["buffers"], group["layer_ids"]
                pages, width = buffers[0].shape
                specs.append(LayerGroupSpec(num_layers=len(ids), num_kv_heads=1,
                                            head_size=width, layer_indices=list(ids),
                                            dtype=buffers[0].dtype, tp_replicated=True))
                layouts.append(KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
                                             num_layer=len(ids), num_block=pages,
                                             tokens_per_block=1, num_head=1, head_size=width,
                                             kv_dim=1, num_kv_heads=1))
                handles.append([b.view(pages, 1, width) for b in buffers])
        if self._uses_pp_stage_layout():
            stage_layers = int(self.rank_info.num_layers_per_pp_stage)
            pp_draft = getattr(self, "_pp_mamba_draft_cache", False)
            local = (full_specs, specs, stage_layers)
            if pp_draft:
                # Only metadata missing from the flattened specs travels with the
                # existing PP collective. Never retain the gathered plans/buffers.
                full_formats = []
                if indexer_group is not None:
                    full_formats = [("kv", page_format(full_pool, kv_caches[0]), 0),
                                    ("indexer", page_format(full_pool, indexer_group.buffers[0]), 0)]
                state_formats = []
                for group in self._mamba_state_groups:
                    if "component" in group:
                        state_formats.append((mamba_group_name(group), group["page_format"], 0))
                    else:
                        # Plain PP draft callers do not supply GLM binding metadata.
                        buf = group["buffers"][0]
                        state_formats.append((group["name"], dict(shape=list(buf.shape[1:]), dtype=str(buf.dtype)), 0))
                state_formats.extend((mamba_group_name(group), group["page_format"], page + 1)
                                     for page in range(tail_pages) for group in tail_groups)
                # Draft layers extend the tail stage's layer-id range.
                local = PPStageRegistration(
                    full_specs=full_specs, state_specs=specs, stage_layers=stage_layers,
                    fingerprint=draft_plan.fingerprint if draft_plan is not None else None,
                    draft_layers=draft_plan.transfer_layers - stage_layers if draft_plan is not None else 0,
                    tail_pages=tail_pages, draft_ring=bool(draft_plan and draft_plan.mamba_draft_ring),
                    weight_digests=draft_plan.weight_digests if draft_plan is not None else None,
                    full_formats=tuple(full_formats), state_formats=tuple(state_formats),
                )
            gathered = self._sync_ctx.all_gather_pp(local)
            if not pp_draft:
                gathered = [PPStageRegistration(*stage) for stage in gathered]
            all_full_specs = [g for stage in gathered for g in stage.full_specs]
            full_pp_counts = tuple(len(stage.full_specs) for stage in gathered)
            full_pp_layers = tuple(stage.stage_layers for stage in gathered)
            all_mamba_specs = [g for stage in gathered for g in stage.state_specs]
            mamba_pp_counts = tuple(len(stage.state_specs) for stage in gathered)
            model_layers = self.model_config.num_layers
            if pp_draft:
                tail = gathered[-1]
                tail_fingerprint = tail.fingerprint
                tail_draft_layers = tail.draft_layers
                if (not tail_fingerprint or tail_draft_layers <= 0
                        or any(stage.fingerprint or stage.draft_layers for stage in gathered[:-1])
                        or (draft_plan is not None and draft_plan.fingerprint != tail_fingerprint)):
                    raise RuntimeError("PP Mamba draft layout must agree with the tail stage")
                full_pp_layers = (*full_pp_layers[:-1], full_pp_layers[-1] + tail_draft_layers)
                model_layers += tail_draft_layers
                agreed_tail_pages = tail.tail_pages
                if require_tail and not self._supports_mamba_draft_tail(ring=tail.draft_ring):
                    raise ValueError("Mamba draft tail requires PP4 and two ranks with sharded draft replicas, "
                                     "or a compatible replicated DFlash2 Ring layout")
                if any(stage.tail_pages for stage in gathered[:-1]) or (require_tail and not agreed_tail_pages):
                    raise ValueError("Mamba draft tail requires page-aligned sliding DFlash2 TP replicas")
                if agreed_tail_pages:
                    mamba = self.cache_config.mamba or MambaPoolConfig()
                    mamba.draft_tail_pages = agreed_tail_pages
                    mamba.draft_tail_fingerprint = tail_fingerprint
                    mamba.draft_ring = tail.draft_ring
                    self.cache_config.mamba = mamba
            model_config = replace(
                self.model_config,
                num_layers=model_layers,
                layer_groups=all_full_specs,
                pp_stage_group_counts=full_pp_counts,
                pp_stage_num_layers=full_pp_layers,
            )
            model_config.freeze()
            self.model_config = model_config
            self.flexkv_config.model_config = model_config
            if pp_draft:
                transfer_layers = full_pp_layers[self.rank_info.pp_rank]
                self.rank_info = replace(self.rank_info, model_config=model_config,
                    pp_end_layer=self.rank_info.pp_start_layer + transfer_layers)
                self.cache_config._num_layers_per_pp_stage = transfer_layers
            else:
                self.rank_info = replace(self.rank_info, model_config=model_config)
            configure_mamba_pool(
                model_config,
                self.cache_config,
                all_mamba_specs,
                pp_stage_group_counts=mamba_pp_counts,
            )
            if pp_draft:
                from flexkv.external.mooncake_store_keys import build_layout_fingerprint

                layout = build_layout_fingerprint(model_config, self.cache_config)
                self.cache_format_namespace = f"sglang-pp-draft-cache-v1:{layout}:{tail_fingerprint}"
                self.weight_digests = tail.weight_digests
                self._pp_full_formats = [stage.full_formats for stage in gathered]
                self._pp_state_formats = [stage.state_formats for stage in gathered]
        else:
            model_config = replace(self.model_config, layer_groups=full_specs)
            model_config.freeze()
            self.model_config = model_config
            self.flexkv_config.model_config = model_config
            self.rank_info = replace(self.rank_info, model_config=model_config)
            configure_mamba_pool(model_config, self.cache_config, specs)
        self._mamba_num_gpu_slots = state_slots or 0
        self._mamba_draft_tail_pages = tail_pages
        self._mamba_registration = dict(mamba_layer_groups=specs, mamba_gpu_layouts=layouts,
                                        mamba_handles_per_group=handles)

    def registered_mamba_layout(self):
        """Ordered byte regions of the registered PP FULL and joint snapshot objects."""
        model, cache = self.model_config, self.cache_config
        if (not self._pp_mamba_draft_cache or not cache.mamba.draft_tail_pages
                or GLOBAL_CONFIG_FROM_ENV.cpu_layout_type != KVCacheLayoutType.BLOCKFIRST):
            raise ValueError("Expected a BLOCKFIRST PP Mamba registration with a draft tail")

        def regions(config, tokens, stage_formats):
            layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=model.num_layers,
                                   num_block=1, tokens_per_block=tokens, num_head=1, head_size=1,
                                   kv_dim=1, layer_groups=config.layer_groups, tp_size=model.effective_tp_size)
            groups = []
            offset = base = 0
            for stage, formats in enumerate(stage_formats):
                for spec, (name, fmt, row) in zip(config.pp_stage_layer_groups(stage), formats, strict=True):
                    stride, span = layout.group_region(spec)
                    width = (stride or span) // spec.num_layers
                    groups.append(dict(name=name, layers=[base + i for i in spec.layer_indices],
                                       format=fmt, row=row, offset=offset, width=width, rank_stride=stride))
                    offset += span
                base += model.pp_stage_num_layers_of(stage)
            if offset != layout.get_block_stride():
                raise ValueError("Expected compact PP group regions")
            return groups, offset

        full, size = regions(model, cache.tokens_per_block, self._pp_full_formats)
        state, snapshot = regions(cache.mamba, 1, self._pp_state_formats)
        if snapshot != cache.mamba.snapshot_bytes:
            raise ValueError("Inconsistent Mamba snapshot size")
        return full, size, state, snapshot

    def _mamba_slot_mapping(self, state_slot, *, required=False):
        if state_slot is None:
            if self.has_mamba and required and bool(self._mamba_state_groups):
                raise ValueError("Mamba restore requires a private state_slot")
            return None
        if not self.has_mamba:
            raise ValueError("state_slot supplied without a registered Mamba pool")
        if isinstance(state_slot, bool) or not isinstance(state_slot, (int, np.integer)):
            raise ValueError("state_slot must be a physical integer slot id")
        if state_slot < 0 or state_slot >= self._mamba_num_gpu_slots:
            raise ValueError("Mamba state_slot is outside the registered GPU pool")
        return np.array([state_slot], dtype=np.int64)

    def _apply_layer_groups_for_cache_sizing(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup],
    ) -> None:
        if self.cache_config._block_counts_finalized:
            return
        if self.model_config.layer_groups is None:
            layer_groups = None
            if getattr(self, "_layer_split_registration", None) is not None:
                layer_groups = self._layer_split_registration.groups
            elif self._is_dsv4 or getattr(self, "_draft_cache_plan", None) is not None:
                layer_groups = self._build_dsv4_layer_group_specs()
            elif indexer_group is not None:
                layer_groups = self._build_indexer_layer_group_specs(
                    kv_caches, indexer_group
                )

            if layer_groups is not None:
                # FlexKV freezes ModelConfig at the end of its SGLang adapter.
                # Preserve that immutability contract by replacing the config
                # rather than mutating the frozen instance in place.
                model_config = replace(self.model_config, layer_groups=layer_groups)
                model_config.freeze()
                self.model_config = model_config
                self.flexkv_config.model_config = model_config
                self.rank_info = replace(self.rank_info, model_config=model_config)

        old_cpu_blocks = self.cache_config.num_cpu_blocks
        swa = self.cache_config.swa
        reserve_cpu_swa = (
            self._is_dsv4 and self.cache_config.enable_cpu
            and self.cache_config.enable_swa_transfer
            and swa is not None and swa.enabled
        )
        changed = recompute_cache_block_counts(
            self.model_config, self.cache_config, reserve_cpu_swa=reserve_cpu_swa
        )
        if changed or reserve_cpu_swa:
            logger.info(
                "[FlexKV] recomputed cache capacity for %d groups: %s -> %s CPU blocks",
                len(self.model_config.layer_groups or ()),
                old_cpu_blocks,
                self.cache_config.num_cpu_blocks,
            )
        if self._sync_ctx.needs_sync:
            # An unconfigured pool does not constrain configured stages, but
            # every rank must still enter its collective in the same order.
            unconfigured = (1 << 63) - 1
            for attr in ("num_cpu_blocks", "num_ssd_blocks", "num_remote_blocks"):
                value = getattr(self.cache_config, attr, None)
                configured = value is not None and value > 0
                minimum = self._sync_ctx.all_reduce_min(int(value) if configured else unconfigured)
                if configured:
                    setattr(self.cache_config, attr, minimum)
            swa_slots = swa.num_slots if reserve_cpu_swa and swa is not None else unconfigured
            minimum = self._sync_ctx.all_reduce_min(swa_slots)
            if reserve_cpu_swa and swa is not None:
                swa.num_slots = minimum
        self.cache_config._block_counts_finalized = True

    def _build_swa_slot_mapping(
        self, full_indices: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Translate full-pool indices and keep only the mapped SWA tail."""
        if self._swa_kv_pool is None:
            return None
        translate = getattr(self._kvcache, "translate_loc_from_full_to_swa", None)
        if translate is None:
            return None
        swa_indices = translate(full_indices).to(device="cpu", dtype=torch.int64)
        return self._mapped_swa_tail(swa_indices)

    def _mapped_swa_tail(self, swa_indices: torch.Tensor) -> torch.Tensor:
        """Return the live SWA window at the end of the requested prefix."""
        if not swa_indices.numel() or swa_indices.numel() % self.page_size:
            raise ValueError("SWA slot mapping must contain whole, non-empty pages")
        tail = swa_indices[-self.page_size:]
        if not bool((tail > 0).all()):
            raise ValueError("SWA slot mapping has an unmapped slot in its trailing page")
        return tail

    @staticmethod
    def _as_numpy_mask(mask) -> np.ndarray:
        if type(mask) is np.ndarray:
            return mask
        if mask is None:
            return None
        if isinstance(mask, torch.Tensor):
            return mask.numpy() if not mask.is_cuda else mask.detach().cpu().numpy()
        return np.asarray(mask)

    @staticmethod
    def _to_cpu_int64(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_cuda:
            tensor = tensor.cpu()
        return tensor.to(torch.int64)

    def _store_profile_scope(self, name: str):
        if not getattr(self, "_profile_store_stages", False):
            return nullcontext()
        return torch.profiler.record_function(name)

    def _wait_kv_manager_ready(self, poll_interval: float = 10.0) -> None:
        assert self.kv_manager is not None
        wait_count = 0
        started_waiting = time.monotonic()
        deadline = started_waiting + float(os.environ.get("FLEXKV_READY_TIMEOUT_S", "360"))
        while not self.kv_manager.is_ready():
            if time.monotonic() >= deadline:
                raise TimeoutError("FlexKV initialization exceeded FLEXKV_READY_TIMEOUT_S")
            time.sleep(min(poll_interval, 1.0))
            wait_count += 1
            logger.info(
                "[FlexKV] Waiting for FlexKV ready %s (waited %.0fs)",
                self._label,
                time.monotonic() - started_waiting,
            )
        logger.info("[FlexKV] FlexKV is ready %s", self._label)

    def _register_with_retry(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
        max_retries: int = 360,
    ) -> None:
        """Retry GPU registration. On node_rank>0, the
        TransferManagerOnRemote may not be ready immediately; retry up
        to ~6 minutes."""
        for attempt in range(max_retries):
            if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
                self.kv_manager.is_ready()  # propagates subprocess death
            try:
                self._register_to_server(kv_caches, indexer_group)
                return
            except Exception as exc:  # noqa: BLE001
                if attempt == max_retries - 1:
                    raise
                if attempt % 30 == 0:
                    logger.info(
                        "[FlexKV] GPU register retry %s attempt=%d/%d error=%s",
                        self._label,
                        attempt + 1,
                        max_retries,
                        exc,
                    )
                time.sleep(1.0)

    def _register_to_server(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
    ) -> None:
        assert len(kv_caches) > 0
        if getattr(self, "_layer_split_registration", None) is not None:
            self._layer_split_registration.register(self.tp_client)
        elif self._is_dsv4 or getattr(self, "_draft_cache_plan", None) is not None:
            self._register_dsv4_to_server(kv_caches)
        else:
            self._register_standard_to_server(kv_caches, indexer_group)

    def _register_standard_to_server(
        self,
        kv_caches: List[torch.Tensor],
        indexer_group: Optional[_IndexerBufferGroup] = None,
    ) -> None:
        if getattr(self, "_layer_split_registration", None) is not None:
            self._layer_split_registration.register(self.tp_client)
            return
        assert (
            kv_caches[0].ndim == 3
        ), f"Expected 3D KV cache tensor, got shape={kv_caches[0].shape}"

        kv_dim = self.model_config.kv_dim
        num_blocks, physical_num_kv_heads, head_size = kv_caches[0].shape
        global_num_kv_heads = self.model_config.num_kv_heads if self.has_mamba else physical_num_kv_heads
        # FlexKV uses num_kv_heads == 1 for KV shared across all TP ranks.
        # TODO: represent partial KV-head replication when 1 < global heads < TP.

        has_mamba = self.has_mamba
        gpu_layout = KVCacheLayout(
            type=KVCacheLayoutType.LAYERFIRST,
            num_layer=self.rank_info.num_layers_per_pp_stage,
            num_block=num_blocks // self.page_size,
            tokens_per_block=self.page_size,
            num_head=physical_num_kv_heads,
            head_size=head_size,
            kv_dim=kv_dim,
            num_kv_heads=global_num_kv_heads if self.has_mamba else physical_num_kv_heads,
        )

        indexer_layout = None
        if indexer_group is not None:
            indexer_buffers = indexer_group.buffers
            indexer_tensor = indexer_buffers[0]
            assert indexer_tensor.ndim == 2, (
                f"Expected 2D indexer tensor (num_pages, page_stride_size), "
                f"got shape={indexer_tensor.shape}"
            )
            indexer_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(indexer_buffers),
                num_block=indexer_tensor.shape[0],
                tokens_per_block=1,
                num_head=1,
                head_size=indexer_tensor.shape[1],
                # Indexer: single-region single-head sidecar (kv_dim=1, num_kv_heads=1).
                kv_dim=1,
                num_kv_heads=1,
            )

        registration = {}
        if has_mamba or indexer_layout is not None:
            if has_mamba:
                full_layout = replace(gpu_layout, num_layer=len(self._attention_layer_ids))
                layer_groups = (
                    self.model_config.pp_stage_layer_groups(self.rank_info.pp_rank)
                    if self.model_config.has_pp_stage_layout
                    else self.model_config.layer_groups
                )
            else:
                full_layout = gpu_layout
                layer_groups = self._build_indexer_layer_group_specs(kv_caches, indexer_group)
            layouts = [full_layout]
            handles = [list(kv_caches)]
            if indexer_layout is not None:
                layouts.append(indexer_layout)
                handles.append(list(indexer_buffers))
                kv_caches = handles[0] + handles[1]
            registration = dict(
                layer_groups=layer_groups,
                gpu_layouts=layouts,
                handles_per_group=handles,
            )
            if has_mamba:
                registration.update(self._mamba_registration)
        self.tp_client.register_to_server(
            kv_caches=kv_caches,
            kv_layout=gpu_layout,
            **registration,
        )
        logger.info("[FlexKV] Registered KV caches to server %s", self._label)

    def _build_draft_swa_registration(self):
        """Native groups for one atomic target/draft SWA snapshot."""
        if getattr(self, "_draft_cache_plan", None) is not None and self._draft_cache_plan.swa_groups:
            groups = list(self._draft_cache_plan.swa_groups)
            for state in self._dsv4_state_groups:
                groups.append(dict(state, sub_page_size=state["sub_page_size"]))
            layouts, specs, handles = [], [], []
            for group in groups:
                sample = group["buffers"][0]
                page = int(group["sub_page_size"])
                # Paged state groups store one ring row per token; their raw
                # tensors have not yet been viewed as page rows.
                is_state = "head_size" in group
                width = int(group["head_size"]) if is_state else sample.shape[1] // page
                pages = sample.shape[0] // page if is_state else sample.shape[0]
                layouts.append(KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
                    num_layer=len(group["buffers"]), num_block=pages,
                    tokens_per_block=page, num_head=1, head_size=width,
                    kv_dim=1, num_kv_heads=1))
                specs.append(LayerGroupSpec(num_layers=len(group["layer_ids"]),
                    num_kv_heads=1, head_size=width, layer_indices=list(group["layer_ids"]),
                    compress_ratio=int(group["ratio"]), dtype=sample.dtype))
                handles.append(list(group["buffers"]))
            first = layouts[0]
            primary = KVCacheLayout(type=first.type, num_layer=self._draft_cache_plan.transfer_layers,
                num_block=first.num_block, tokens_per_block=first.tokens_per_block,
                num_head=first.num_head, head_size=first.head_size, kv_dim=1, num_kv_heads=1)
            return ([b for group in handles for b in group], primary, specs, layouts, handles)

    def _register_dsv4_to_server(self, kv_caches: List[torch.Tensor]) -> None:
        """Register DSv4 main KV groups plus SWA/state sidecars."""
        layer_groups: List[LayerGroupSpec] = []
        gpu_layouts: List[KVCacheLayout] = []
        handles_per_group: List[List[torch.Tensor]] = []
        all_buffers: List[torch.Tensor] = []

        for group in self._dsv4_layer_groups:
            buffers = group["buffers"]
            sample = buffers[0]
            if sample.ndim != 2:
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} expects 2D page "
                    f"buffers, got shape={tuple(sample.shape)}"
                )
            if any(buf.shape != sample.shape for buf in buffers):
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} has mixed shapes"
                )
            sub_page_size = int(group["sub_page_size"])
            if self.page_size % int(group["ratio"]) != 0:
                raise RuntimeError(
                    f"FlexKV page_size={self.page_size} is not divisible by "
                    f"DSv4 ratio={group['ratio']}"
                )
            if sample.shape[1] % sub_page_size != 0:
                raise RuntimeError(
                    f"FlexKV DSv4 group {group['name']!r} page stride "
                    f"{sample.shape[1]} is not divisible by {sub_page_size}"
                )
            head_size = sample.shape[1] // sub_page_size
            layer_groups.append(
                LayerGroupSpec(
                    num_layers=len(group["layer_ids"]),
                    num_kv_heads=1,
                    head_size=head_size,
                    layer_indices=list(group["layer_ids"]),
                    compress_ratio=int(group["ratio"]),
                    dtype=group["dtype"],
                    tp_replicated=group.get("tp_replicated", False),
                )
            )
            gpu_layouts.append(
                KVCacheLayout(
                    type=KVCacheLayoutType.LAYERFIRST,
                    num_layer=len(group["layer_ids"]),
                    num_block=sample.shape[0],
                    tokens_per_block=sub_page_size,
                    num_head=1,
                    head_size=head_size,
                    kv_dim=self.model_config.kv_dim,
                    # Addressing mode, not the actual head count.
                    num_kv_heads=(
                        1 if group.get("tp_replicated")
                        else max(2, self.model_config.tp_size) if group.get("rank_private")
                        else self.model_config.num_kv_heads
                    ),
                )
            )
            handles_per_group.append(list(buffers))
            all_buffers.extend(buffers)

        if len(all_buffers) != len(kv_caches):
            raise RuntimeError(
                f"FlexKV DSv4 flattened {len(all_buffers)} buffers, expected "
                f"{len(kv_caches)}"
            )

        # The primary layout owns the full PP-stage layer-id namespace. Group
        # layouts remain local because several groups cover disjoint layer sets.
        first_layout = gpu_layouts[0]
        primary_layout = KVCacheLayout(
            type=first_layout.type,
            num_layer=self.rank_info.num_layers_per_pp_stage,
            num_block=first_layout.num_block,
            tokens_per_block=first_layout.tokens_per_block,
            num_head=first_layout.num_head,
            head_size=first_layout.head_size,
            kv_dim=first_layout.kv_dim,
            num_kv_heads=first_layout.num_kv_heads,
        )

        swa_caches = None
        swa_layout = None
        swa_layer_groups = None
        swa_gpu_layouts = None
        swa_handles_per_group = None
        swa_pool = self._swa_kv_pool
        swa_buffers = list(getattr(swa_pool, "kv_buffer", []))
        if swa_buffers:
            sample = swa_buffers[0]
            sub_page_size = int(swa_pool.page_size)
            if sample.ndim != 2 or sample.shape[1] % sub_page_size != 0:
                raise RuntimeError(
                    "FlexKV DSv4 SWA buffers must be 2D with a page-aligned stride"
                )
            head_size = sample.shape[1] // sub_page_size
            swa_layout = KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(swa_buffers),
                num_block=sample.shape[0],
                tokens_per_block=sub_page_size,
                num_head=1,
                head_size=head_size,
                # SWA: single-region single-head sidecar (kv_dim=1, num_kv_heads=1).
                kv_dim=1,
                num_kv_heads=1,
            )
            swa_caches = list(swa_buffers)

            if self._dsv4_state_groups:
                swa_layer_ids = list(range(len(swa_buffers)))
                swa_layer_groups = [
                    LayerGroupSpec(
                        num_layers=len(swa_buffers),
                        num_kv_heads=1,
                        head_size=head_size,
                        layer_indices=swa_layer_ids,
                        compress_ratio=1,
                        dtype=sample.dtype,
                    )
                ]
                swa_gpu_layouts = [swa_layout]
                swa_handles_per_group = [list(swa_buffers)]

                for state_group in self._dsv4_state_groups:
                    state_buffers = state_group["buffers"]
                    ring_size = int(state_group["sub_page_size"])
                    state_pages = min(
                        int(buffer.shape[0]) // ring_size for buffer in state_buffers
                    )
                    if state_pages < sample.shape[0]:
                        raise RuntimeError(
                            f"FlexKV DSv4 state group {state_group['name']!r} "
                            f"has {state_pages} pages, SWA has {sample.shape[0]}"
                        )
                    state_layout = KVCacheLayout(
                        type=KVCacheLayoutType.LAYERFIRST,
                        num_layer=len(state_group["layer_ids"]),
                        num_block=state_pages,
                        tokens_per_block=ring_size,
                        num_head=1,
                        head_size=int(state_group["head_size"]),
                        # State sidecar: single-region single-head (kv_dim=1, num_kv_heads=1).
                        kv_dim=1,
                        num_kv_heads=1,
                    )
                    swa_layer_groups.append(
                        LayerGroupSpec(
                            num_layers=len(state_group["layer_ids"]),
                            num_kv_heads=1,
                            head_size=int(state_group["head_size"]),
                            layer_indices=list(state_group["layer_ids"]),
                            compress_ratio=int(state_group["ratio"]),
                            dtype=state_group["dtype"],
                        )
                    )
                    swa_gpu_layouts.append(state_layout)
                    swa_handles_per_group.append(list(state_buffers))
                    swa_caches.extend(state_buffers)

        if getattr(self, "_draft_cache_plan", None) is not None and self._draft_cache_plan.swa_groups:
            (swa_caches, swa_layout, swa_layer_groups, swa_gpu_layouts,
             swa_handles_per_group) = self._build_draft_swa_registration()

        self.tp_client.register_to_server(
            kv_caches=all_buffers,
            kv_layout=primary_layout,
            layer_groups=layer_groups,
            gpu_layouts=gpu_layouts,
            handles_per_group=handles_per_group,
            swa_caches=swa_caches,
            swa_layout=swa_layout,
            swa_layer_groups=swa_layer_groups,
            swa_gpu_layouts=swa_gpu_layouts,
            swa_handles_per_group=swa_handles_per_group,
            **(self._mamba_registration if self.has_mamba else {}),
        )
        logger.info(
            "[FlexKV] registered %d main groups, SWA=%s, state_groups=%d",
            len(layer_groups),
            bool(swa_buffers),
            len(self._dsv4_state_groups),
        )

    def _send_slot_mapping_to_remote(
        self, task_id: int, slot_mapping_cpu: torch.Tensor, swa_slot_mapping: Optional[torch.Tensor]
    ) -> None:
        self.tp_client.set_slot_mapping(
            task_id, slot_mapping_cpu.numpy(),
            None if swa_slot_mapping is None else swa_slot_mapping.numpy(),
        )

    def _clear_remote_slot_mapping(self, task_id: int) -> None:
        try:
            self.tp_client.clear_slot_mapping(task_id)
        except Exception as exc:
            self._log_fail_open_warning("retrieve_kv.clear_slot_mapping", exc)

    def _send_eventfds_to_worker(self, retry_interval: float = 1.0) -> None:
        """UDS handshake with the FlexKV layerwise transfer worker.

        Sends per-counter eventfd FDs over a unix domain socket using
        ``SCM_RIGHTS``. Retries connect (worker may not yet be up) and
        retries the whole connect+send sequence on send error.
        """
        max_retries = self._layerwise_eventfd_connect_max_retries
        max_send_retries = 3
        last_error: Optional[BaseException] = None

        assert self.layer_done_counter is not None

        for send_attempt in range(max_send_retries):
            sock: Optional[socket.socket] = None
            try:
                # Phase 1: connect (worker may not yet be up).
                for attempt in range(max_retries):
                    if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
                        self.kv_manager.is_ready()  # fail early if initialization died
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        sock.connect(self._layerwise_socket)
                        logger.info(
                            "[FlexKV] Eventfd connected %s socket=%s attempts=%d",
                            self._label,
                            self._layerwise_socket,
                            attempt + 1,
                        )
                        break
                    except (FileNotFoundError, ConnectionRefusedError) as exc:
                        sock.close()
                        sock = None
                        if attempt == max_retries - 1:
                            raise RuntimeError(
                                f"[FlexKV] Failed to connect to eventfd socket "
                                f"{self._layerwise_socket} after {max_retries} attempts"
                            ) from exc
                        time.sleep(retry_interval)
                assert sock is not None

                # Phase 2: send 16-byte metadata + per-counter FDs + read ACK.
                num_counters = self.layer_done_counter.num_counters
                metadata = struct.pack(
                    "iiii",
                    self.rank_info.effective_tp_rank,
                    self.model_config.effective_tp_size_per_node,
                    self.rank_info.num_layers_per_pp_stage,
                    num_counters,
                )
                sock.sendall(metadata)
                for counter_id in range(num_counters):
                    fds = self.layer_done_counter.events[counter_id].load_event_fds
                    send_fds(sock, fds, struct.pack("i", counter_id))
                sock.settimeout(30.0)
                try:
                    ack, fds, flags, _ = socket.recv_fds(sock, 1, 1, socket.MSG_CMSG_CLOEXEC)
                except TimeoutError as exc:
                    raise RuntimeError(
                        "Timed out waiting for ACK from FlexKV layerwise worker"
                    ) from exc
                if ack != b"\x01" or flags & socket.MSG_CTRUNC or len(fds) > 1:
                    for fd in fds:
                        os.close(fd)
                    raise RuntimeError(
                        f"FlexKV layerwise worker NACK'd eventfd transfer (ack={ack!r})"
                    )
                # Older workers ACK without passing a failure fd.
                reader = os.fdopen(fds[0], "rb", buffering=0) if fds else None
                for event in self.layer_done_counter.events:
                    event.worker_failure_reader = reader
                logger.info(
                    "[FlexKV] Eventfd handshake complete %s counters=%d layers=%d",
                    self._label,
                    num_counters,
                    self.rank_info.num_layers_per_pp_stage,
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    "[FlexKV] Eventfd handshake send_attempt=%d/%d failed: %s",
                    send_attempt + 1,
                    max_send_retries,
                    exc,
                )
            finally:
                if sock is not None:
                    sock.close()
                time.sleep(retry_interval)

        raise RuntimeError(
            f"[FlexKV] Failed to send eventfds to {self._layerwise_socket} "
            f"after {max_send_retries} attempts: {last_error}"
        )

    @property
    def supports_queued_cpu_prefix_probe(self):
        if not self._sync_ctx.is_sync_leader:
            return True
        return self.kv_manager.supports_queued_cpu_prefix_probe

    def submit_cpu_prefix_probe(self, queries):
        """Queue one leader-local probe. Results are ordered like the input batch."""
        from flexkv.common.block import PreparedPrefix

        if not self._sync_ctx.is_sync_leader or not self.supports_queued_cpu_prefix_probe:
            return None
        prepared = []
        with getattr(self, "_prepared_prefix_lock", None) or nullcontext():
            tracked = self.__dict__.setdefault("_prepared_cpu_prefixes", {})
            bootstrap = getattr(self, "_bootstrap_prefixes", {})
            for rid, tokens, namespace in queries:
                covering = bootstrap.get(rid)
                if covering is not None and covering.covers(tokens, self.page_size, namespace):
                    tracked.pop(rid, None)
                    prefix = covering
                    if len(prefix.tokens) != len(tokens):
                        prefix = covering.for_cpu_probe(len(tokens))
                else:
                    prefix = tracked.get(rid)
                    if (prefix is None or len(prefix.tokens) != len(tokens)
                            or not prefix.covers(tokens, self.page_size, namespace)):
                        prefix = PreparedPrefix(tokens, self.page_size, namespace)
                    tracked[rid] = prefix
                prepared.append(prefix)
        future = self.kv_manager.submit_cpu_prefix_probe(
            prepared, swa_aware=self._swa_kv_pool is not None
        )
        if future is None:
            with getattr(self, "_prepared_prefix_lock", None) or nullcontext():
                for (rid, _, _), prefix in zip(queries, prepared, strict=False):
                    if tracked.get(rid) is prefix:
                        tracked.pop(rid, None)
        return future

    def sync_cpu_prefix_probe(self, delta):
        if self._sync_ctx.needs_sync:
            return self._sync_ctx.scatter(
                delta, channel=FlexKVScatterChannel.CPU_PREFIX_PROBE
            )
        return delta

    def release_prepared_cpu_prefix(self, rid):
        with getattr(self, "_prepared_prefix_lock", None) or nullcontext():
            getattr(self, "_prepared_cpu_prefixes", {}).pop(rid, None)
            getattr(self, "_bootstrap_prefixes", {}).pop(rid, None)

    def _observe_cpu_prefix_batch(self, queries):
        """Read-only runtime RPC on the cache leader, without a rank collective."""
        payload = {"hits": [None] * len(queries), "errors": [None] * len(queries)}
        try:
            from flexkv.common.block import SequenceMeta
            from flexkv.server.request import CpuPrefixProbeSpec

            specs = []
            positions = []
            for i, query in enumerate(queries):
                try:
                    if len(query) >= 5:
                        tokens, begin, end, namespace, rid = query[:5]
                    else:
                        tokens, begin, end, namespace = query
                        rid = None
                    if not 0 <= begin <= end <= len(tokens) or begin % self.page_size or end % self.page_size:
                        raise ValueError("observation range must be page-aligned")
                    seq = None
                    if rid is not None:
                        prepared = self._prepared_prefix_for(rid)
                        if prepared is not None:
                            seq = prepared.match(tokens, self.page_size, namespace)
                    if seq is None:
                        seq = SequenceMeta(np.asarray(tokens, dtype=np.int64), self.page_size, namespace)
                    specs.append(
                        CpuPrefixProbeSpec(
                            np.asarray(seq.block_hashes.view(np.int64), dtype=np.int64),
                            begin // self.page_size,
                            end // self.page_size,
                            self.page_size,
                            self._swa_kv_pool is not None,
                        )
                    )
                    positions.append(i)
                except Exception as exc:
                    payload["errors"][i] = str(exc)
            if specs:
                hits, errors = self.kv_manager.peek_cpu_prefix_batch(specs)
                for i, spec, hit, error in zip(positions, specs, hits, errors, strict=False):
                    if error is None and (
                        isinstance(hit, bool)
                        or not isinstance(hit, int)
                        or not 0 <= hit <= (spec.block_end - spec.block_start) * self.page_size
                        or hit % self.page_size
                    ):
                        raise RuntimeError("CPU probe hit outside requested range")
                    payload["hits"][i] = hit if error is None else None
                    payload["errors"][i] = error
        except Exception as exc:
            payload = {"hits": [None] * len(queries), "errors": [str(exc)] * len(queries)}
        return payload

    def new_admission_probe_window(self, candidates_after):
        return _AdmissionPrefixWindow(self, candidates_after)

    def peek_cpu_prefix_batch(self, queries, *, admission_window=None, request_handle=None):
        """Observe (tokens, begin_token, end_token, namespace) in one RPC/frame."""
        if not queries:
            return []
        payload = {"hits": [None] * len(queries), "errors": [None] * len(queries)}
        if self._sync_ctx.is_sync_leader:
            if admission_window is None:
                payload = self._observe_cpu_prefix_batch(queries)
            else:
                try:
                    hit = admission_window.observe_on_leader(request_handle, queries[0])
                    payload = {"hits": [hit], "errors": [None]}
                except Exception as exc:
                    # Keep all ranks on the authoritative fallback if observation fails.
                    payload = {"hits": [None], "errors": [str(exc)]}
        if self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(payload, channel=FlexKVScatterChannel.LOOKUP)
        if len(payload["hits"]) != len(queries):
            raise RuntimeError("CPU observation manifest size mismatch")
        return payload["hits"]
