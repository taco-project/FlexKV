import logging
import os
from contextlib import suppress
from queue import Full
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import time
from types import SimpleNamespace
from typing import Dict, Optional, List, Union, Tuple, Sequence
import threading
from enum import Enum
from dataclasses import dataclass, field, replace
from typing import Any, Callable
import multiprocessing as mp
import copy
from flexkv.common.tracing import nvtx
from flexkv.common.pool import PoolId
import numpy as np

from flexkv.prefetch.types import PrefetchCapabilities, PrefetchHandle, PrefetchOptions, PrefetchSnapshot
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV
from flexkv.prefetch.runtime import TaskRuntime, on_runtime
from flexkv.common.debug import flexkv_logger
from flexkv.common.block import SequenceMeta, hash_token
from flexkv.common.type import MatchResultAccel, PutTokenRange, PreparedStoreMatch, StoreMatch
from flexkv.common.transfer import (
    CompletedOp,
    DeviceType,
    TransferOpGraph,
    TransferType,
    get_nvtx_default_color,
    invoke_op_callback,
    merge_to_batch_graph,
    remote_gpu_bindings,
)
from flexkv.common.tracer import FlexKVTracer
from flexkv.cache.cache_engine import (
    GlobalCacheEngine,
    CacheStrategy,
    DEFAULT_CACHE_STRATEGY,
    CPUONLY_CACHE_STRATEGY,
)
from flexkv.transfer_manager import TransferManagerHandle, TransferManagerOnRemote
from flexkv.common.request import KVLaunchPreDispatchError, KVResponseStatus, KVResponse
from flexkv.server.request import DP_TASK_SEQUENCE_BITS, PP_STAGE_SEQUENCE_START
from flexkv.cache.redis_meta import RedisMeta
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.integration.sglang.lookup_metadata import (
    selected_placeholder as _l2_lookup_placeholder,
    selected_count as _l2_lookup_count,
)
_ONE_BOOL_SCALAR = np.ones((), dtype=np.bool_)
_EMPTY_SLOT_PLACEHOLDER = np.zeros(0, dtype=np.int64)
from flexkv.integration.sglang.l2_config import Switch, uses_mooncake_prefetch
from flexkv.metrics.collector import get_global_collector
from flexkv.transfer_manager import TransferManagerMultiNodeHandle

def validate_mamba_draft_gpu_blocks(pages, expected=None):
    if (not isinstance(pages, np.ndarray) or pages.ndim != 1 or pages.dtype != np.int64
            or (expected is not None and pages.size != expected)
            or np.any(pages < 0) or np.unique(pages).size != pages.size):
        raise ValueError("Invalid Mamba draft GPU pages: expected distinct non-negative int64 page IDs"
                         + (f" (count={expected})" if expected is not None else ""))


class PPStageMappingCoordinator:
    """Async barrier-free collector for per-PP-stage FULL/Mamba GPU slot mappings.

    Each PP stage reports its own ``slot_mapping`` (and optional
    ``mamba_slot_mapping``) for a given ``task_id`` when its local scheduler
    reaches the operation — without blocking earlier stages from issuing the
    next microbatch. Once all ``pp_size`` stages report OK, ``on_ready`` fires
    exactly once with ``{pp_rank: slot_mapping}`` and ``{pp_rank: mamba_slots}``.
    If any stage reports ``failed=True``, ``on_abort`` fires exactly once and
    every stage (whether already reported or arriving later) observes
    ``"aborted"`` so all stages roll back consistently.
    """

    def __init__(
        self,
        pp_size: int,
        on_ready: Callable[..., None],
        on_abort: Callable[[int, str], None],
    ) -> None:
        if pp_size < 1:
            raise ValueError(f"pp_size must be >= 1, got {pp_size}")
        self._pp_size = int(pp_size)
        self._on_ready = on_ready
        self._on_abort = on_abort
        self._lock = threading.Lock()
        self._entries: Dict[int, Dict[str, Any]] = {}
        self._max_completed_entries: int = 4096

    def _prune_terminal_locked(self) -> None:
        if len(self._entries) <= self._max_completed_entries:
            return
        now = time.monotonic()
        stale = [
            tid for tid, e in self._entries.items()
            if e["status"] in ("launched", "aborted")
            and (now - e.get("done_ts", 0.0) > 300.0)
        ]
        for tid in stale:
            self._entries.pop(tid, None)
        if len(self._entries) > self._max_completed_entries:
            terminal = sorted(
                (e.get("done_ts", 0.0), tid)
                for tid, e in self._entries.items()
                if e["status"] in ("launched", "aborted")
            )
            excess = len(self._entries) - self._max_completed_entries
            for _, tid in terminal[:excess]:
                self._entries.pop(tid, None)

    def report(
        self,
        task_id: int,
        pp_rank: int,
        slot_mapping: Optional[np.ndarray] = None,
        mamba_slot_mapping: Optional[np.ndarray] = None,
        *,
        failed: bool = False,
        error: Optional[str] = None,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> str:
        if pp_rank < 0 or pp_rank >= self._pp_size:
            raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={self._pp_size}")
        if mamba_draft_gpu_blocks is not None and pp_rank != self._pp_size - 1:
            raise ValueError("Only the last PP stage can report Mamba draft GPU pages")
        fire_ready = None
        fire_abort = None
        with self._lock:
            entry = self._entries.setdefault(
                task_id,
                {
                    "status": "pending",
                    "error": None,
                    "full": {},
                    "mamba": {},
                    "draft": None,
                },
            )
            if entry["status"] == "aborted":
                return "aborted"
            if entry["status"] == "launched":
                return "launched"
            if not failed:
                mapping = np.asarray(slot_mapping)
                state = None if mamba_slot_mapping is None else np.asarray(mamba_slot_mapping)
                if mapping.ndim != 1 or mapping.dtype != np.int64 or np.any(mapping < 0):
                    failed, error = True, f"Invalid Full KV mapping on PP stage {pp_rank}"
                elif state is not None and (state.ndim != 1 or state.dtype != np.int64 or np.any(state < 0)):
                    failed, error = True, f"Invalid Mamba mapping on PP stage {pp_rank}"
                elif pp_rank in entry["full"]:
                    previous_state = entry["mamba"].get(pp_rank)
                    if (np.array_equal(entry["full"][pp_rank], mapping)
                            and np.array_equal(previous_state, state)
                            and (pp_rank != self._pp_size - 1
                                 or np.array_equal(entry["draft"], mamba_draft_gpu_blocks))):
                        return "pending"
                    failed, error = True, f"Conflicting mapping on PP stage {pp_rank}"
            if failed:
                reason = error or f"pp_rank={pp_rank} failed stage mapping allocation"
                entry["status"] = "aborted"
                entry["error"] = reason
                entry["done_ts"] = time.monotonic()
                entry["full"].clear()
                entry["mamba"].clear()
                entry["draft"] = None
                fire_abort = (task_id, reason)
                self._prune_terminal_locked()
            else:
                if mamba_draft_gpu_blocks is not None:
                    entry["draft"] = mamba_draft_gpu_blocks.copy()
                entry["full"][pp_rank] = mapping.copy()
                if state is not None:
                    entry["mamba"][pp_rank] = state.copy()
                if len(entry["full"]) == self._pp_size:
                    has_mamba = len(entry["mamba"]) > 0
                    if has_mamba and len(entry["mamba"]) != self._pp_size:
                        reason = (
                            f"Inconsistent Mamba stage reports for task {task_id}: "
                            f"got {sorted(entry['mamba'].keys())} for pp_size={self._pp_size}"
                        )
                        entry["status"] = "aborted"
                        entry["error"] = reason
                        entry["done_ts"] = time.monotonic()
                        entry["full"].clear()
                        entry["mamba"].clear()
                        entry["draft"] = None
                        fire_abort = (task_id, reason)
                        self._prune_terminal_locked()
                    else:
                        entry["status"] = "launched"
                        entry["done_ts"] = time.monotonic()
                        fire_ready = (
                            task_id,
                            dict(entry["full"]),
                            dict(entry["mamba"]) if has_mamba else None,
                        )
                        if entry["draft"] is not None:
                            fire_ready += (entry["draft"],)
                        entry["full"].clear()
                        entry["mamba"].clear()
                        entry["draft"] = None
                        self._prune_terminal_locked()
            result = entry["status"]
        if fire_abort is not None:
            self._on_abort(*fire_abort)
        elif fire_ready is not None:
            try:
                self._on_ready(*fire_ready)
            except Exception as exc:
                with self._lock:
                    self._entries[task_id].update(status="aborted", error=str(exc))
                self._on_abort(task_id, str(exc))
                raise
        return result

    def status(self, task_id: int) -> Tuple[str, Optional[str]]:
        with self._lock:
            entry = self._entries.get(task_id)
            if entry is None:
                return ("unknown", None)
            return (entry["status"], entry["error"])

    def forget_generation(self, generation: int) -> None:
        with self._lock:
            for task_id in list(self._entries):
                if task_id >> DP_TASK_SEQUENCE_BITS == generation:
                    del self._entries[task_id]

    def pop(self, task_id: int) -> None:
        with self._lock:
            self._entries.pop(task_id, None)


class TaskStatus(Enum):
    # slot mapping is not ready
    UNREADY = "unready"
    # waiting for the task to be launched
    READY = "ready"
    # in transfer
    RUNNING = "running"
    # transfer completed
    COMPLETED = "completed"
    # transfer cancelled
    CANCELLED = "cancelled"
    # transfer failed
    FAILED = "failed"


class TaskType(Enum):
    GET = "get"
    PUT = "put"
    PREFETCH = "prefetch"
    BATCH_GET = "batch_get"
    BATCH_PUT = "batch_put"


@dataclass
class KVTask:
    # task descriptor
    task_id: int
    task_type: TaskType
    task_end_op_id: int
    task_end_op_finished: bool
    status: TaskStatus

    # params
    token_ids: np.ndarray
    slot_mapping: np.ndarray
    token_mask: Optional[np.ndarray]

    # cache engine return
    graph: TransferOpGraph
    return_mask: Union[np.ndarray, list[np.ndarray], PutTokenRange]
    callback: Optional[Union[Callable, List[Callable]]]
    op_callback_dict: Dict[int, Callable]
    transfer_failed: bool = False

    # SWA GPU slot_mapping (SWA-pool token index space), bound LATE at launch —
    # the SWA counterpart to slot_mapping. None when the request has no SWA ops.
    swa_slot_mapping: Optional[np.ndarray] = None
    mamba_slot_mapping: Optional[np.ndarray] = None
    mamba_aware: bool = False
    created_ns: int = field(default_factory=time.perf_counter_ns)
    created_at: float = field(default_factory=time.monotonic)
    dp_client_id: int = 0
    allow_partial_commit_callback: bool = False
    # True after wait()/try_wait() has produced a response for this task.
    request_returned: bool = False

    # Prefetch mooncake outcomes captured from CompletedOp (not from
    # task.graph ops — transfer engines may mutate a deepcopy).
    # Finalize return_mask (A) is the Full REMOTE2H success prefix clamped by
    # deferred publish; for joint SWA prefetch it is further gated so only
    # Full+SWA both succeeding reports a non-zero mask (else 0). SWA bitmaps
    # + ``prefetch_has_swa_remote`` also feed the joint outcome METRIC —
    # SWA lives in a separate slot space and is not summed into return_mask.
    prefetch_full_block_results: Optional[Tuple[bool, ...]] = None
    prefetch_swa_block_results: Optional[Tuple[bool, ...]] = None
    prefetch_has_swa_remote: bool = False
    prefetch_namespace: Optional[List[str]] = None
    prefetch_swa_aware: bool = False
    prefetch_mamba_aware: bool = False
    cancel_requested: bool = False
    prefetch_queued: bool = False
    prefetch_dp_client_id: int = 0
    prefetch_key: Optional[int] = None

    def response_mask(self) -> Union[np.ndarray, list[np.ndarray]]:
        if isinstance(self.return_mask, PutTokenRange):
            self.return_mask = self.return_mask.to_mask()
        return self.return_mask

    def is_completed(self) -> bool:
        return self.status in [TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED]

    def shed_heavy_resources(self) -> None:
        # Keep status and return_mask so a task whose response has not been
        # returned can still be observed by wait().
        self.graph = None
        self.token_ids = None
        self.slot_mapping = None
        self.token_mask = None
        self.callback = None
        self.mamba_slot_mapping = None

TASK_STATUS_TO_RESPONSE_STATUS = {
    TaskStatus.COMPLETED: KVResponseStatus.SUCCESS,
    TaskStatus.CANCELLED: KVResponseStatus.CANCELLED,
    TaskStatus.FAILED: KVResponseStatus.FAILED,
    TaskStatus.RUNNING: KVResponseStatus.SUCCESS, # for early return: still running, but success
}


def convert_to_response_status(task_status: TaskStatus) -> KVResponseStatus:
    return TASK_STATUS_TO_RESPONSE_STATUS[task_status]


def _longest_success_prefix(block_results: Tuple[bool, ...]) -> int:
    """Longest contiguous True prefix of per-block transfer results."""
    prefix = 0
    for succeeded in block_results:
        if not succeeded:
            break
        prefix += 1
    return prefix


def _get_unlaunched_task_ttl_s() -> float:
    raw = os.environ.get("FLEXKV_UNLAUNCHED_TASK_TTL_S", "300.0")
    try:
        value = float(raw)
    except ValueError:
        flexkv_logger.warning(
            f"Invalid FLEXKV_UNLAUNCHED_TASK_TTL_S={raw!r}; defaulting to 300.0s"
        )
        return 300.0
    if value <= 0.0:
        return 0.0
    return value


class KVTaskManager:
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: Optional[str] = None,
                 redis_meta: RedisMeta = None,
                 event_collector: Optional[KVEventCollector] = None
                 ):
        if not cache_config.enable_cpu:
            raise ValueError("enable_cpu must be True")
        # Mooncake store is a remote backend that does not require local SSD.
        # Keep this aligned with CacheConfig validation in common/config.py.
        if (cache_config.enable_remote and not cache_config.enable_cpu):
            raise ValueError("enable_cpu must be True if enable_remote is True")
        if not cache_config.enable_cpu and not cache_config.enable_gds:
            raise ValueError("enable_gds must be True if enable_cpu is False")
        if cache_config.enable_gds and not cache_config.enable_ssd:
            raise ValueError("enable_ssd must be True if enable_gds is True")
        if cache_config.enable_kv_sharing and cache_config.enable_gds:
            raise ValueError("enable_kv_sharing and enable_gds cannot be used at the same time")
        if cache_config.enable_nixl and not cache_config.enable_gds:
            raise ValueError("enable_nixl requires enable_gds to be True")
        if cache_config.enable_nixl and model_config.effective_tp_size_per_node > 1:
            raise ValueError(
                "enable_nixl GPU-SSD path currently requires effective_tp_size_per_node==1 "
                "(no tpNixlTransferWorker)"
            )
        self.model_config = model_config
        self.cache_config = cache_config

        flexkv_logger.info(
            f"[KVTaskEngine] topology: {self.model_config}"
        )

        self.cache_engine = GlobalCacheEngine(cache_config, model_config, redis_meta, event_collector)

        if not self.model_config.use_trtllm_subprocess:
            self.transfer_handles = [TransferManagerHandle(
                model_config,
                cache_config,
                mode="process",
                gpu_register_port=gpu_register_port
            )]
        else:
            # When using FlexKV with TensorRT-LLM, we use remote mode to transfer data
            #  to avoid the way we launch subprocess in FlexKV
            #  conflict with TensorRT-LLM's MPI initialization.
            sub_host = self.model_config.trtllm_subprocess_host
            sub_ports = self.model_config.trtllm_subprocess_ports
            self.remote_process = TransferManagerOnRemote.create_process(
                master_host=sub_host,
                master_ports=sub_ports,
            )
            self.transfer_handles = [
                TransferManagerHandle(
                    model_config,
                    cache_config,
                    mode="remote",
                    gpu_register_port=gpu_register_port,
                    master_host=sub_host,
                    master_ports=sub_ports,
                )
            ]
            self.transfer_handles[0]._handle.send_config_to_remotes()

        if self.model_config.nnodes > 1:
            self.transfer_handles.append(TransferManagerHandle(
                model_config,
                cache_config,
                mode="remote",
                gpu_register_port=gpu_register_port,
                master_host=self.model_config.master_host,
                master_ports=self.model_config.master_ports,
            ))
            # Avoid list[-1]: release Cython builds use wraparound=False.
            self.transfer_handles[len(self.transfer_handles) - 1]._handle.send_config_to_remotes()

        # Task ownership must end through completion/drain, never TTL eviction.
        # expiring-dict 1.1.2 also treats those former constructor keywords as
        # dictionary entries, contaminating task iteration with integers.
        self.tasks: Dict[int, KVTask] = {}

        # hash(token_ids) -> task_id
        self.prefetch_tasks: Dict[int, int] = {}  # removed with the owning task
        self._gen_prefetch_key = lambda token_ids, namespace: hash_token(token_ids, namespace)

        # Opt-in conservative admission: queued requests do not reserve CPU
        # blocks. Re-plan after prior pulls publish, so shared prefixes are
        # matched in CPU instead of allocating duplicate detached staging.
        self.max_inflight_prefetches = int(os.environ.get("FLEXKV_MAX_INFLIGHT_PREFETCHES", "0"))
        if self.max_inflight_prefetches < 0:
            raise ValueError("FLEXKV_MAX_INFLIGHT_PREFETCHES must be nonnegative")
        self._prefetch_queue = deque()
        self.graph_to_task: Dict[int, int] = {}

        # (graph_id, op_id) -> completed_count; graph-keyed so a failed
        # graph's stale per-op counters can be purged.
        self.uncompleted_ops: Dict[Tuple[int, int], int] = {}
        self.uncompleted_op_results: Dict[Tuple[int, int], CompletedOp] = {}
        # graph_id -> (terminal_count, any_failed) across the N handles.
        self.uncompleted_graphs: Dict[int, Tuple[int, bool]] = {}
        self.required_completed_count: int = len(self.transfer_handles)

        self.task_id_counter = 0
        self.task_id_lock = threading.Lock()

        self.running_tasks: int = 0
        self._unlaunched_task_ttl_s: float = _get_unlaunched_task_ttl_s()
        self._unlaunched_tasks = OrderedDict()
        self._wait_results = OrderedDict()

    def start(self) -> None:
        for transfer_handle in self.transfer_handles:
            transfer_handle.start()

    def is_ready(self) -> bool:
        if not all(transfer_handle.is_ready() for transfer_handle in self.transfer_handles):
            return False
        block_ranges = getattr(self.transfer_handles[0], "cpu_numa_block_ranges", None)
        if block_ranges is not None:
            self.cache_engine.confirm_cpu_numa_block_ranges(block_ranges)
        return True

    def __del__(self) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        cache_engine = getattr(self, "cache_engine", None)
        remote_engine = getattr(cache_engine, "remote_cache_engine", None)
        if remote_engine is not None and hasattr(remote_engine, "stop"):
            try:
                remote_engine.stop()
            except Exception:
                flexkv_logger.error("Failed to stop remote_cache_engine during shutdown", exc_info=True)
        if hasattr(self, "transfer_handles") and self.transfer_handles is not None:
            for transfer_handle in self.transfer_handles:
                try:
                    transfer_handle.shutdown()
                except Exception:
                    flexkv_logger.error("Failed to shut down transfer handle", exc_info=True)
        if hasattr(self, "remote_process") and self.remote_process is not None:
            proc = self.remote_process
            self.remote_process = None
            try:
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=5)
                proc.close()
            except Exception:
                flexkv_logger.error("Failed to terminate remote_process during shutdown", exc_info=True)

    @staticmethod
    def _operation_name(task_type: TaskType) -> str:
        if task_type in (TaskType.GET, TaskType.BATCH_GET):
            return "get"
        if task_type in (TaskType.PUT, TaskType.BATCH_PUT):
            return "put"
        return "prefetch"

    def _register_graph_mapping(self, graph_id: int, task_id: int) -> None:
        """Register a graph without silently stealing another task's completion."""
        existing_task_id = self.graph_to_task.get(graph_id)
        if existing_task_id is not None and existing_task_id != task_id:
            raise RuntimeError(
                f"graph_id {graph_id} already belongs to task "
                f"{existing_task_id}; cannot register task {task_id}"
            )
        self.graph_to_task[graph_id] = task_id

    def _remove_graph_mapping(self, graph_id: int, task_id: int) -> None:
        """Remove a graph mapping only when it is still owned by this task."""
        if self.graph_to_task.get(graph_id) == task_id:
            self.graph_to_task.pop(graph_id, None)

    def _log_task_created(self, task: KVTask) -> None:
        if not flexkv_logger.is_enabled_for(logging.DEBUG):
            return
        graph_id = task.graph.graph_id if task.graph is not None else -1
        tokens = len(task.token_ids) if task.token_ids is not None else 0
        flexkv_logger.debug(
            "[FlexKV-IO] operation=%s act=create status=%s blocks=%d "
            "flexkv_task_id=%d graph_id=%d tokens=%d graph_ops=%d",
            self._operation_name(task.task_type),
            task.status.value,
            tokens // self.cache_config.tokens_per_block,
            task.task_id,
            graph_id,
            tokens,
            task.graph.num_ops if task.graph is not None else 0,
        )

    def _log_task_terminal(self, task: KVTask, status: TaskStatus) -> None:
        graph_ops = task.graph.num_ops if task.graph is not None else 0
        if status == TaskStatus.COMPLETED:
            level = logging.INFO if graph_ops else logging.DEBUG
        else:
            level = logging.WARNING
        if not flexkv_logger.is_enabled_for(level):
            return
        graph_id = task.graph.graph_id if task.graph is not None else -1
        duration_s = (time.perf_counter_ns() - task.created_ns) / 1e9
        if level == logging.INFO:
            log = flexkv_logger.info
        elif level == logging.DEBUG:
            log = flexkv_logger.debug
        else:
            log = flexkv_logger.warning
        log(
            "[FlexKV-IO] operation=%s act=complete status=%s "
            "flexkv_task_id=%d graph_id=%d task_time=%.4fs",
            self._operation_name(task.task_type),
            convert_to_response_status(status).value,
            task.task_id,
            graph_id,
            duration_s,
        )

    def create_get_task(self,
                        task_id: int,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        token_mask: Optional[np.ndarray] = None,
                        is_fake_slot_mapping: bool = False,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        namespace: Optional[List[str]] = None,
                        swa_aware: bool = False,
                        prepared_sequence: Optional[SequenceMeta] = None,
                        *,
                        unbound_gpu_slots: bool = False,
                        count_only: bool = False,
                        mamba_aware: bool = False,
                        mamba_draft_only: bool = False,
                        ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.get(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=token_mask,
            slot_mapping=slot_mapping,
            dp_client_id=dp_client_id,
            temp_cache_strategy=temp_cache_strategy,
            namespace=namespace,
            swa_aware=swa_aware,
            **({"mamba_draft_only": True} if mamba_draft_only else {}),
            **({"mamba_aware": True} if mamba_aware else {}),
            unbound_gpu_slots=unbound_gpu_slots,
            count_only=count_only,
            **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}),
        )
        if graph is None:
            return
        task_mask = token_mask
        if count_only and task_mask is not None:
            tpb = self.cache_config.tokens_per_block
            aligned_len = (token_ids.size // tpb) * tpb
            if aligned_len < token_ids.size:
                task_mask = task_mask.copy() if not task_mask.flags.writeable else task_mask
                task_mask[aligned_len:] = False
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.GET,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.UNREADY if is_fake_slot_mapping else TaskStatus.READY,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=task_mask,
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict,
            dp_client_id=dp_client_id,
            allow_partial_commit_callback=bool(
                getattr(callback, "allow_partial_commit", False)
            ),
        )

        self._register_graph_mapping(graph.graph_id, task_id)
        self._track_unlaunched_task(self.tasks[task_id])
        self._log_task_created(self.tasks[task_id])

    def create_put_task(self,
                        task_id: int,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        token_mask: Optional[np.ndarray] = None,
                        is_fake_slot_mapping: bool = False,
                        namespace: Optional[List[str]] = None,
                        prepared_remote_match: Optional[StoreMatch] = None,
                        compact_result: bool = False,
                        mamba_aware: bool = False,
                        ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        task_mask = token_mask
        if task_mask is None:
            page_size = self.cache_engine.tokens_per_block
            aligned = token_ids.size // page_size * page_size
            if compact_result and is_fake_slot_mapping and aligned == token_ids.size:
                # The batch builder consumes this read-only broadcast view of the all-valid mask.
                task_mask = np.broadcast_to(np.ones((), dtype=token_ids.dtype), token_ids.shape)
            else:
                task_mask = np.ones_like(token_ids)
                task_mask[aligned:] = False
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.put(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=token_mask,
            slot_mapping=slot_mapping,
            dp_client_id=dp_client_id,
            namespace=namespace,
            **({"mamba_aware": True} if mamba_aware else {}),
            prepared_remote_match=prepared_remote_match,
            unbound_gpu_slots=compact_result and is_fake_slot_mapping and token_mask is None,
            compact_result=compact_result)
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.PUT,
            mamba_aware=mamba_aware,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.UNREADY if is_fake_slot_mapping else TaskStatus.READY,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=task_mask,
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict,
            dp_client_id=dp_client_id,
        )
        self._register_graph_mapping(graph.graph_id, task_id)
        self._track_unlaunched_task(self.tasks[task_id])
        self._log_task_created(self.tasks[task_id])

    def create_prefetch_task(self,
                            task_id: int,
                            token_ids: np.ndarray,
                            dp_client_id: int,
                            namespace: Optional[List[str]] = None,
                            swa_aware: bool = False,
                            mamba_aware: bool = False,
                            ) -> None:
        if task_id in self.tasks:
            raise ValueError(f"Task ID {task_id} already exists")
        fake_slot_mapping = np.zeros_like(token_ids)
        fake_token_mask = np.ones_like(token_ids)
        temp_cache_strategy = copy.deepcopy(DEFAULT_CACHE_STRATEGY)
        temp_cache_strategy.ignore_gpu = True  # upload to CPU only
        temp_cache_strategy.ignore_gds = True
        graph, return_mask, callback, op_callback_dict, task_end_op_id = self.cache_engine.get(
            request_id=task_id,
            token_ids=token_ids,
            token_mask=fake_token_mask,
            slot_mapping=fake_slot_mapping,
            dp_client_id=dp_client_id,
            temp_cache_strategy=temp_cache_strategy,
            namespace=namespace,
            swa_aware=swa_aware,
            **({"mamba_aware": True} if mamba_aware else {}))
        prefetch_has_swa_remote = any(
            op.transfer_type == TransferType.REMOTE2H and getattr(op, "is_swa", False)
            for op in graph._op_map.values()
        )
        self.tasks[task_id] = KVTask(
            task_id=task_id,
            task_type=TaskType.PREFETCH,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.READY,  # gpu slots are not needed for prefetch
            token_ids=token_ids,
            slot_mapping=fake_slot_mapping,  # ignore slot_mapping for prefetch
            token_mask=fake_token_mask,  # ignore token_mask for prefetch
            graph=graph,
            return_mask=return_mask,
            callback=callback,
            op_callback_dict=op_callback_dict,
            dp_client_id=dp_client_id,
            allow_partial_commit_callback=bool(
                getattr(callback, "allow_partial_commit", False)
            ),
            prefetch_has_swa_remote=prefetch_has_swa_remote,
            prefetch_namespace=namespace,
            prefetch_swa_aware=swa_aware, prefetch_mamba_aware=mamba_aware)

        key = self._gen_prefetch_key(token_ids, namespace)
        self.tasks[task_id].prefetch_key = key
        self.prefetch_tasks[key] = task_id

        self._register_graph_mapping(graph.graph_id, task_id)
        self._track_unlaunched_task(self.tasks[task_id])
        self._log_task_created(self.tasks[task_id])

    def _cross_node_pp_handle(self) -> Optional[TransferManagerMultiNodeHandle]:
        model = getattr(self, "model_config", None)
        if getattr(model, "nnodes", 1) <= 1 or getattr(model, "pp_size", 1) <= 1:
            return None
        # Only the last handle spans machines. A TRT-LLM subprocess on the
        # leader's node can also use ZMQ but shares its page mapping.
        handle = getattr(self.transfer_handles[len(self.transfer_handles) - 1], "_handle", None)
        return handle if isinstance(handle, TransferManagerMultiNodeHandle) else None

    def _launch_task(self, task_id: int) -> None:
        transfer_graph = self.check_task_ready(task_id)
        if transfer_graph is None:
            return
        nvtx.mark(f"launch task: task_id={task_id}, graph_id={transfer_graph.graph_id}")
        if transfer_graph.num_ops > 0:
            remote = self._cross_node_pp_handle()
            task_end_op_id = self.tasks[task_id].task_end_op_id
            for handle in self.transfer_handles:
                if remote is not None and handle._handle is remote:
                    remote.submit(
                        transfer_graph, task_end_op_id,
                        slot_bindings=remote_gpu_bindings(transfer_graph, [(task_id, transfer_graph)]),
                    )
                else:
                    handle.submit(transfer_graph, task_end_op_id=task_end_op_id)

    def _update_tasks(self, timeout: float = 0.001) -> None:
        completed_ops = self._get_completed_ops(timeout)
        metrics_collector = get_global_collector()
        for completed_op in completed_ops:
            coordinator = getattr(self, "_prefetch", None)
            if coordinator is not None and coordinator.on_completion(completed_op):
                self._inline_prefetch_completed = True
                continue
            if completed_op.graph_id not in self.graph_to_task:
                continue
            task_id = self.graph_to_task[completed_op.graph_id]
            task = self.tasks[task_id]
            if completed_op.is_graph_failed():
                self._fail_task(task_id)
                continue
            # A failed pull invalidates the current request and must trigger
            # fallback. Mooncake uploads retain the existing asynchronous PUT
            # completion contract (the task-end D2H may precede H2REMOTE).
            graph_op = getattr(task.graph, "_op_map", {}).get(
                completed_op.op_id)
            is_swa_op = graph_op is not None and getattr(graph_op, "is_swa", False)
            is_remote_load = (
                completed_op.transfer_type == TransferType.REMOTE2H.value
                or (graph_op is not None
                    and graph_op.transfer_type == TransferType.REMOTE2H)
            )
            expects_block_results = (
                graph_op is not None
                and (graph_op.mooncake_store_block_hashes is not None
                     or graph_op.mooncake_store_swa_block_hashes is not None)
            ) ## only mooncake store related ops expect block results now
            missing_results = (
                completed_op.block_results is None and expects_block_results)
            failed_blocks = (
                completed_op.block_results is not None
                and not all(completed_op.block_results)
            )
            if task.task_type in (TaskType.GET, TaskType.BATCH_GET) and (
                completed_op.failed or failed_blocks
            ):
                # A compute load, including PP staging from SSD, requires every
                # selected block. Only speculative prefetch may accept a prefix.
                task.transfer_failed = True
            # REMOTE2H policy + mooncake bitmap snapshot (CompletionOp itself;
            # do not rely on TransferOp.block_results on task.graph — engines
            # may mutate a submitted deepcopy).
            if is_remote_load:
                if task.prefetch_mamba_aware:
                    # Both the Full prefix and its endpoint state must arrive.
                    # The planner finalizes the mask after publishing the pair.
                    if missing_results or failed_blocks or completed_op.failed:
                        task.transfer_failed = True
                elif is_swa_op:
                    # Joint prefetch: SWA partial/missing MUST NOT fail the task.
                    # Commit-time joint guard uses the bitmap with Full's mask.
                    if task.task_type == TaskType.PREFETCH:
                        task.prefetch_has_swa_remote = True
                        if completed_op.block_results is not None:
                            task.prefetch_swa_block_results = tuple(
                                bool(x) for x in completed_op.block_results)
                else:
                    if missing_results:
                        task.transfer_failed = True
                    elif failed_blocks:
                        # Prefetch: L==0 fails eagerly; L>0 waits for graph
                        # completion so joint SWA can still shape commit.
                        if task.task_type == TaskType.PREFETCH:
                            assert completed_op.block_results is not None
                            if _longest_success_prefix(
                                    tuple(completed_op.block_results)) == 0:
                                task.transfer_failed = True
                        else:
                            task.transfer_failed = True
                    if (task.task_type == TaskType.PREFETCH
                            and completed_op.block_results is not None):
                        task.prefetch_full_block_results = tuple(
                            bool(x) for x in completed_op.block_results)
            # Record transfer metrics for completed ops (post-completion statistics)
            # All three counters (ops_total, blocks_total, bytes_total) are updated
            # here after transfer completion, providing accurate post-transfer metrics.
            if metrics_collector is not None and completed_op.transfer_type is not None:
                if task.task_type in (TaskType.GET, TaskType.PREFETCH, TaskType.BATCH_GET):
                    operation = "get"
                elif task.task_type == TaskType.PUT:
                    operation = "put"
                else:
                    operation = "unknown"
                metrics_collector.record_transfer_completed(
                    completed_op.transfer_type,
                    completed_op.num_blocks,
                    completed_op.num_bytes,
                    operation,
                )
            if task.status == TaskStatus.CANCELLED and task.callback is None:
                # Cache was reset while this task was in flight: reset_cache()
                # cleared its callbacks and freed the radix nodes / mempool blocks
                flexkv_logger.warning(
                    f"task {task_id}: transfer op {completed_op.op_id} completed "
                    "after reset_cache(), callback no longer exists and will be skipped."
                )
                continue
            has_callback = completed_op.op_id in task.op_callback_dict
            if has_callback:
                try:
                    invoke_op_callback(
                        task.op_callback_dict[completed_op.op_id], completed_op)
                except Exception:
                    task.transfer_failed = True
                    flexkv_logger.error(
                        "Transfer op callback failed: "
                        f"graph_id={completed_op.graph_id}, "
                        f"op_id={completed_op.op_id}",
                        exc_info=True,
                    )
            if completed_op.is_graph_completed():
                # _mark_completed runs deferred commit first, then (for
                # prefetch) finalizes return_mask from the Full REMOTE2H
                # success bitmap — report "how much remote this task pulled".
                self._mark_completed(task_id)
            elif completed_op.op_id == task.task_end_op_id:
                self.tasks[task_id].task_end_op_finished = True

        self._pump_prefetch_queue()

    def _pump_prefetch_queue(self) -> None:
        if not getattr(self, "max_inflight_prefetches", 0):
            return
        while self._prefetch_queue:
            # Cython 3.0.12 can emit a raw C bool as a PyObject pointer for
            # sum(a and not b and not c for ...). Count explicitly so the
            # compiled path remains safe when another prefetch is in flight.
            active = 0
            for task in list(self.tasks.values()):
                if (task.task_type == TaskType.PREFETCH
                        and not task.is_completed() and not task.prefetch_queued):
                    active += 1
            if active >= self.max_inflight_prefetches:
                return
            task_id = self._prefetch_queue.popleft()
            pending = self.tasks.get(task_id)
            if pending is None or pending.is_completed():
                continue
            self._release_task(task_id)
            self.create_prefetch_task(task_id, pending.token_ids,
                dp_client_id=pending.prefetch_dp_client_id,
                namespace=pending.prefetch_namespace,
                swa_aware=pending.prefetch_swa_aware,
                **({"mamba_aware": True} if pending.prefetch_mamba_aware else {}))
            self.tasks[task_id].created_ns = pending.created_ns
            self._process_empty_graph(task_id)
            self._launch_task(task_id)

    def _narrow_return_mask_to_prefix_blocks(
            self, task: "KVTask", num_success_blocks: int) -> None:
        """Rewrite prefetch return_mask to the first ``num_success_blocks``.

        Prefetch builds a contiguous True span for planned REMOTE2H blocks.
        After partial mooncake success, only ``[:L]`` is published/usable.
        """
        mask = task.return_mask
        if mask is None or isinstance(mask, list):
            return
        if num_success_blocks <= 0:
            task.return_mask = np.zeros_like(mask, dtype=np.bool_)
            return
        true_idx = np.flatnonzero(mask)
        if true_idx.size == 0:
            return
        start = int(true_idx[0])
        orig_end = int(true_idx[true_idx.size - 1]) + 1
        tpb = self.cache_config.tokens_per_block
        end = min(start + num_success_blocks * tpb, orig_end, mask.shape[0])
        new_mask = np.zeros_like(mask, dtype=np.bool_)
        new_mask[start:end] = True
        task.return_mask = new_mask

    @staticmethod
    def _prefetch_published_remote_blocks(task: "KVTask") -> Optional[int]:
        """CPU deferred-publish remote block count after graph callback.

        Returns ``None`` when this task has no deferred-publish tracker
        (non-mooncake / legacy path). Returns ``0`` when commit discarded
        or failed to mount anything matchable.
        """
        callbacks = task.callback
        if callbacks is None:
            return None
        if not isinstance(callbacks, list):
            callbacks = [callbacks]
        saw_tracker = False
        published: Optional[int] = None
        for callback in callbacks:
            keywords = getattr(callback, "keywords", None) or {}
            for pending in keywords.get("deferred_inserts") or []:
                if getattr(pending, "device_type", None) != DeviceType.CPU:
                    continue
                publish_result = getattr(pending, "publish_result", None)
                if publish_result is None:
                    continue
                saw_tracker = True
                blocks = publish_result.published_remote_blocks
                if blocks is None or publish_result.failed:
                    blocks = 0
                published = (
                    int(blocks) if published is None
                    else min(published, int(blocks)))
        if not saw_tracker:
            return None
        return 0 if published is None else published

    def _finalize_prefetch_return_mask(self, task: "KVTask") -> None:
        """Report reusable Full REMOTE2H tokens for this prefetch (A).

        ``sum(return_mask)`` is the storage/L3 accounting number consumed by
        sglang as ``storage_hit_length``. It must NOT include a pre-existing
        CPU prefix (f1) or DISK2H.

        Base length is the longest success prefix of this task's Full mooncake
        REMOTE2H, clamped by CPU deferred-publish length so transfer-success /
        commit-discard cannot over-report.

        Joint Full+SWA prefetch (``prefetch_has_swa_remote``): subsequent
        ``swa_aware`` GET uses ``min(full, swa)`` and commit only mounts SWA
        when Full covers the whole planned span. Reporting therefore requires
        **both** Full transfer/publish complete (L == planned) **and** SWA
        transfer success; otherwise the mask is cleared to 0 even if Full
        alone was mounted. SWA tokens are never summed into the mask.

        Opaque backends without ``block_results`` leave the plan-time mask
        unchanged when there is no SWA remote op.
        """
        if getattr(task, "prefetch_mamba_aware", False):
            # The stateful planner confirms both the Full data and the exact
            # state slot at publication. A state-only read has no Full bitmap.
            if task.transfer_failed or task.cancel_requested:
                self._narrow_return_mask_to_prefix_blocks(task, 0)
            return
        full_results = task.prefetch_full_block_results
        if full_results is not None:
            mounted_full_len = _longest_success_prefix(full_results)
        else:
            mounted_full_len = None

        published_remote = self._prefetch_published_remote_blocks(task)
        if published_remote is not None:
            if mounted_full_len is None:
                mounted_full_len = published_remote
            else:
                mounted_full_len = min(mounted_full_len, published_remote)

        # Length reported to callers (may be zeroed by the joint SWA gate).
        report_len = mounted_full_len
        if task.prefetch_has_swa_remote:
            swa_results = task.prefetch_swa_block_results
            swa_ok = (
                swa_results is not None
                and len(swa_results) > 0
                and all(swa_results)
            )
            if full_results is None:
                # Joint path without Full bitmaps cannot prove both succeeded.
                report_len = 0
            else:
                planned_full_len = len(full_results)
                if (report_len is None
                        or report_len != planned_full_len
                        or not swa_ok):
                    report_len = 0

        if report_len is not None:
            self._narrow_return_mask_to_prefix_blocks(task, report_len)

        # Joint / full-only outcome metric (mooncake bitmaps).
        # Classified from mounted Full length + SWA bitmap — not from the
        # caller-facing report_len gate — so full_only_swa_lost remains visible.
        if full_results is None:
            return

        assert mounted_full_len is not None
        if not task.prefetch_has_swa_remote:
            outcome = "full_only"
        else:
            planned_full_len = len(full_results)
            swa_results = task.prefetch_swa_block_results
            swa_ok = (
                swa_results is not None
                and len(swa_results) > 0
                and all(swa_results)
            )
            if mounted_full_len == 0:
                outcome = "all_failed"
            elif mounted_full_len == planned_full_len and swa_ok:
                outcome = "full_and_swa"
            elif mounted_full_len == planned_full_len and not swa_ok:
                outcome = "full_only_swa_lost"
            else:
                outcome = "partial_full"
        metrics_collector = get_global_collector()
        if metrics_collector is not None:
            metrics_collector.record_joint_prefetch_outcome(outcome)

    @staticmethod
    def _abort_task_plans(task: "KVTask") -> None:
        """Run the abort path of every plan handle the task carries (a batch
        task carries one per merged sub-task). Handles predating the abort API
        are skipped."""
        callbacks = task.callback if isinstance(task.callback, list) \
            else [task.callback]
        for callback in callbacks:
            abort = getattr(callback, "abort", None)
            if abort is not None:
                abort()

    def _fail_task(self, task_id: int) -> None:
        """A transfer op of this task's graph failed and the graph has fully
        drained. Roll the plan back instead of completing it: ops that did
        finish already ran their callbacks (their nodes are ready and their
        data is valid, so abort keeps them), while nodes whose transfer never
        ran are still unready and get removed with their blocks recycled.
        The task terminates as FAILED so wait() reports the failure instead
        of a misleading TIMEOUT."""
        if task_id not in self.tasks:
            return
        task = self.tasks[task_id]
        if task.is_completed():
            return
        flexkv_logger.error(f"[KVTaskEngine] task {task_id} FAILED: a transfer "
                            f"op of graph {task.graph.graph_id} failed")
        self._abort_task_plans(task)
        task.status = TaskStatus.CANCELLED if task.cancel_requested else TaskStatus.FAILED
        task.task_end_op_finished = True
        self.graph_to_task.pop(task.graph.graph_id, None)
        task.shed_heavy_resources()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks[task_id] = time.monotonic()
        if task.request_returned:
            self._release_task(task_id)

    def _cancel_task(self, task_id: int) -> None:
        self._forget_unlaunched_task(task_id)
        task = self.tasks.get(task_id)
        if task is None:
            return
        if task.status == TaskStatus.RUNNING:
            # Submitted DMA cannot be cancelled by deleting bookkeeping.
            # Keep graph ownership and allocations until all handles drain.
            task.request_returned = True
            task.cancel_requested = True
            return
        if not task.is_completed():
            self._abort_task_plans(task)
            task.status = TaskStatus.CANCELLED
            self._log_task_terminal(task, TaskStatus.CANCELLED)
        self._release_task(task_id)

    def check_completed(self, task_id: int, completely: bool = False) -> bool:
        task = self.tasks[task_id]
        self._process_empty_graph(task_id)
        # Prefetch must wait for the graph terminal only. Joint Full+SWA graphs
        # may mark an early task_end (e.g. SWA REMOTE2H) while Full is still
        # in flight; SUCCESS before _finalize_prefetch_return_mask /
        # deferred commit would advertise a planned mask that is not yet ready.
        if task.task_type == TaskType.PREFETCH:
            completely = True
        if completely:
            return task.is_completed()
        # A partial-capable backend may finish the data-path sink after already
        # reporting failed blocks. Wait for graph completion so cleanup runs and
        # the caller observes FAILED instead of an early RUNNING-as-success result.
        if task.transfer_failed or task.cancel_requested:
            return task.is_completed()
        # For tasks with callback (e.g., PUT tasks that need to call insert_and_publish),
        # we must wait until _mark_completed is called (i.e., is_completed() returns True)
        # to ensure the callback is executed before returning success.
        #if task.callback is not None:
        #    return task.is_completed()
        return task.is_completed() or task.task_end_op_finished

    def set_slot_mappings(self,
                          task_ids: List[int],
                          slot_mappings: List[np.ndarray],
                          swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                          mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                          pp_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                          pp_mamba_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                          mamba_draft_gpu_blocks: Optional[List[Optional[np.ndarray]]] = None) -> None:
        if swa_slot_mappings is None:
            swa_slot_mappings = [None] * len(task_ids)
        if mamba_slot_mappings is None:
            mamba_slot_mappings = [None] * len(task_ids)
        if pp_slot_mappings is None:
            pp_slot_mappings = [None] * len(task_ids)
        if pp_mamba_slot_mappings is None:
            pp_mamba_slot_mappings = [None] * len(task_ids)
        if mamba_draft_gpu_blocks is None:
            mamba_draft_gpu_blocks = [None] * len(task_ids)
        if not (len(task_ids) == len(slot_mappings) == len(swa_slot_mappings)
                == len(mamba_slot_mappings) == len(pp_slot_mappings) == len(pp_mamba_slot_mappings)
                == len(mamba_draft_gpu_blocks)):
            raise ValueError("Task and pool slot mapping counts must match")
        for task_id, slot_mapping, swa_slot_mapping, mamba_slot_mapping, pp_sm, pp_msm, draft in zip(
            task_ids, slot_mappings, swa_slot_mappings, mamba_slot_mappings,
            pp_slot_mappings, pp_mamba_slot_mappings, mamba_draft_gpu_blocks, strict=True,
        ):
            self._set_slot_mapping_impl(
                task_id, slot_mapping, swa_slot_mapping, mamba_slot_mapping,
                pp_slot_mapping=pp_sm, pp_mamba_slot_mapping=pp_msm,
                **({"mamba_draft_gpu_blocks": draft} if draft is not None else {}))

    def _set_slot_mapping_impl(self,
                               task_id: int,
                               slot_mapping: np.ndarray,
                               swa_slot_mapping: Optional[np.ndarray] = None,
                               mamba_slot_mapping: Optional[np.ndarray] = None,
                               pp_slot_mapping: Optional[Dict[int, np.ndarray]] = None,
                               pp_mamba_slot_mapping: Optional[Dict[int, np.ndarray]] = None,
                               mamba_draft_gpu_blocks: Optional[np.ndarray] = None) -> None:
        task = self.tasks[task_id]
        if task.status != TaskStatus.UNREADY:
            return
        graph_ids = self.cache_engine.slot_mapping_to_block_ids(slot_mapping,
                                                                self.cache_config.tokens_per_block)
        pp_graph_ids = None
        if pp_slot_mapping is not None:
            pp_graph_ids = {
                int(pp_rank): self.cache_engine.slot_mapping_to_block_ids(
                    stage_sm, self.cache_config.tokens_per_block
                )
                for pp_rank, stage_sm in pp_slot_mapping.items()
            }
        draft_kwargs = {}
        mamba_config = getattr(self.cache_config, "mamba", None)
        if getattr(mamba_config, "draft_ring", False):
            expected = next((op.mamba_draft_range[2] for op in task.graph._op_map.values()
                             if op.mamba_draft_range is not None), 0)
            if expected:
                validate_mamba_draft_gpu_blocks(mamba_draft_gpu_blocks, expected)
            draft_kwargs["mamba_draft_gpu_blocks"] = mamba_draft_gpu_blocks
        elif getattr(mamba_config, "draft_tail_pages", 0) and pp_graph_ids is not None:
            tail_rank = self.model_config.pp_size - 1
            tail_blocks = pp_graph_ids.get(tail_rank)
            if task.task_type == TaskType.PUT and task.mamba_aware:
                if tail_blocks is None:
                    raise ValueError("Mamba draft PUT requires the complete tail-stage Full page table")
                # Other stages report only the Full D2H misses. The last stage
                # reports the whole checkpoint even if all Full pages hit or
                # the existing joint slot is reused (no GPU state writer).
                full_miss = sum(op.src_block_ids.size for op in task.graph._op_map.values()
                                if op.pool_id == PoolId.FULL_KV
                                and op.transfer_type == TransferType.D2H)
                if tail_blocks.size < full_miss:
                    raise ValueError("Incomplete tail-stage Full page table for Mamba draft PUT")
                pp_graph_ids[tail_rank] = tail_blocks[tail_blocks.size - full_miss:]
            draft_kwargs["mamba_draft_gpu_blocks"] = tail_blocks
        # Late-bind the GPU-side SWA slots via the unified set_gpu_blocks(gpu,
        # swa_gpu) path (PR#191). SWA is page-granular, so the mapping folds by
        # the SWA-specific stride: unified_kv_triton uses SWAPoolConfig.
        # tokens_per_block (= swa_ring_size), while standalone DSv4/gemma fall
        # back to the model-wide cache_config.tokens_per_block.
        swa_sm = swa_slot_mapping if swa_slot_mapping is not None else task.swa_slot_mapping
        swa_graph_ids = None
        if swa_sm is not None and task.graph.has_swa_gpu_ops:
            swa_cfg = getattr(self.cache_config, "swa", None)
            swa_stride = self.cache_config.tokens_per_block
            if swa_cfg is not None and swa_cfg.tokens_per_block is not None:
                swa_stride = swa_cfg.tokens_per_block
            swa_graph_ids = self.cache_engine.slot_mapping_to_block_ids(
                swa_sm, swa_stride)
        mamba_sm = (mamba_slot_mapping if mamba_slot_mapping is not None
                    else getattr(task, "mamba_slot_mapping", None))
        pp_mamba_slots = None
        if pp_mamba_slot_mapping is not None:
            pp_mamba_slots = {}
            for pp_rank, stage_msm in pp_mamba_slot_mapping.items():
                arr = np.asarray(stage_msm)
                if (arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer)
                        or np.any(arr < 0)):
                    raise ValueError(f"Invalid Mamba slot mapping for pp_rank={pp_rank}")
                pp_mamba_slots[int(pp_rank)] = arr.astype(np.int64, copy=False)
        if mamba_sm is not None:
            mamba_sm = np.asarray(mamba_sm)
            if (mamba_sm.ndim != 1 or not np.issubdtype(mamba_sm.dtype, np.integer)
                    or np.any(mamba_sm < 0)):
                raise ValueError("Mamba slot mapping must contain non-negative integer slot ids")
            task.graph.set_gpu_blocks(
                graph_ids, swa_graph_ids,
                mamba_gpu_slots=mamba_sm.astype(np.int64, copy=False),
                pp_gpu_blocks=pp_graph_ids,
                pp_mamba_gpu_slots=pp_mamba_slots,
                **draft_kwargs,
            )
        else:
            task.graph.set_gpu_blocks(
                graph_ids, swa_graph_ids, **draft_kwargs,
                **({"pp_gpu_blocks": pp_graph_ids} if pp_graph_ids is not None else {}),
            )
        task.mamba_slot_mapping = mamba_sm
        task.slot_mapping = slot_mapping
        task.status = TaskStatus.READY

    def _gen_task_id(self) -> int:
        with self.task_id_lock:
            if self.task_id_counter >= PP_STAGE_SEQUENCE_START:
                raise OverflowError("FlexKV task sequence exhausted")
            old_value = self.task_id_counter
            self.task_id_counter += 1
            return old_value

    def check_task_ready(self, task_id: int) -> TransferOpGraph:
        task = self.tasks[task_id]
        if task.is_completed():
            return None
        if task.status != TaskStatus.READY:
            raise ValueError(f"Task {task_id} status is {task.status}, cannot launch")
        task.status = TaskStatus.RUNNING
        self._forget_unlaunched_task(task_id)
        if flexkv_logger.is_enabled_for(logging.DEBUG):
            flexkv_logger.debug(
                "[FlexKV-IO] operation=%s act=launch status=running "
                "flexkv_task_id=%d graph_id=%d",
                self._operation_name(task.task_type),
                task.task_id,
                task.graph.graph_id,
            )
        return task.graph

    def _release_task(self, task_id: int) -> None:
        self._forget_unlaunched_task(task_id)
        if task_id not in self.tasks:
            return
        task = self.tasks[task_id]
        if task.request_returned and task.is_completed():
            # An early wait may have returned while this graph was still running.
            self._remember_wait_result(KVResponse(
                convert_to_response_status(task.status), task_id, task.response_mask(),
            ))
        if task.graph is not None:
            self._remove_graph_mapping(task.graph.graph_id, task_id)
        if task.prefetch_key is not None and self.prefetch_tasks.get(task.prefetch_key) == task_id:
            self.prefetch_tasks.pop(task.prefetch_key, None)
        self.tasks.pop(task_id, None)
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks.pop(task_id, None)

    def _track_unlaunched_task(self, task: KVTask) -> None:
        if getattr(self, "_unlaunched_task_ttl_s", 0) > 0:
            queue = getattr(self, "_unlaunched_tasks", None)
            if queue is None:
                queue = self._unlaunched_tasks = OrderedDict()
            first = not queue
            queue[task.task_id] = task.created_at
            runtime = getattr(self, "_runtime", None)
            if first and isinstance(runtime, TaskRuntime):
                # Inline GET can install the first deadline while the owner sleeps.
                runtime.notify()

    def _forget_unlaunched_task(self, task_id: int) -> None:
        queue = getattr(self, "_unlaunched_tasks", None)
        if queue:
            queue.pop(task_id, None)

    # RPC task IDs embed the server-wide client generation, so a separate
    # namespace field in the key is unnecessary within this task engine.
    _WAIT_RESULT_TTL_S = 60.0
    _WAIT_RESULT_MAX_ENTRIES = 4096

    def _prune_wait_results(self, now: float) -> None:
        results = getattr(self, "_wait_results", None)
        while results:
            _, expires_at = next(iter(results.values()))
            if expires_at > now and len(results) <= self._WAIT_RESULT_MAX_ENTRIES:
                break
            results.popitem(last=False)

    def _remember_wait_result(self, response: KVResponse) -> None:
        results = getattr(self, "_wait_results", None)
        if results is None:
            results = self._wait_results = OrderedDict()
        now = time.monotonic()
        results[response.task_id] = (response, now + self._WAIT_RESULT_TTL_S)
        results.move_to_end(response.task_id)
        self._prune_wait_results(now)

    def _reap_completed_tasks(self):
        terminal = getattr(self, "_terminal_tasks", {})
        now = time.monotonic()
        if getattr(self, "_wait_results", None):
            self._prune_wait_results(now)
        while terminal:
            task_id, completed_at = next(iter(terminal.items()))
            if len(terminal) <= 100000 and now - completed_at < 1800:
                break
            self._release_task(task_id)
        self._reap_unlaunched_tasks(now)

    def _next_unlaunched_expiry(self) -> Optional[float]:
        queue = getattr(self, "_unlaunched_tasks", None)
        if not queue or self._unlaunched_task_ttl_s <= 0:
            return None
        return next(iter(queue.values())) + self._unlaunched_task_ttl_s

    def _reap_unlaunched_tasks(self, now: Optional[float] = None) -> None:
        expires_at = self._next_unlaunched_expiry()
        if expires_at is None:
            return
        if now is None:
            now = time.monotonic()
        if now < expires_at:
            return
        queue = getattr(self, "_unlaunched_tasks", None)
        while queue:
            task_id, created_at = next(iter(queue.items()))
            if now < created_at + self._unlaunched_task_ttl_s:
                break
            task = self.tasks.get(task_id)
            if (task is None or task.created_at != created_at
                    or task.status not in (TaskStatus.UNREADY, TaskStatus.READY)):
                queue.popitem(last=False)
                continue
            age = now - created_at
            flexkv_logger.warning(
                f"[KVTaskEngine] reaping abandoned unlaunched task "
                f"task_id={task_id} status={task.status.value} "
                f"dp_client_id={task.dp_client_id} age_s={age:.2f}"
            )
            self._cancel_task(task_id)

    def _mark_completed(self, task_id: int) -> None:
        task = self.tasks[task_id]
        if task.is_completed():
            return
        if task.cancel_requested:
            self._abort_task_plans(task)
        elif task.transfer_failed:
            if task.callback:
                callbacks = (
                    task.callback if isinstance(task.callback, list)
                    else [task.callback]
                )
                task_allow_partial = bool(
                    getattr(task, "allow_partial_commit_callback", False)
                )
                for callback in callbacks:
                    if callback is None:
                        continue
                    allow_partial = task_allow_partial or bool(
                        getattr(callback, "allow_partial_commit", False)
                    )
                    if allow_partial:
                        try:
                            callback()
                        except Exception:
                            task.transfer_failed = True
                            flexkv_logger.error(
                                f"Transfer graph callback failed for task_id={task_id}",
                                exc_info=True,
                            )
                    else:
                        abort = getattr(callback, "abort", None)
                        if abort is not None:
                            try:
                                abort()
                            except Exception:
                                flexkv_logger.error(
                                    f"Transfer plan abort failed for task_id={task_id}",
                                    exc_info=True,
                                )
                        else:
                            flexkv_logger.warning(
                                f"Skipping non-deferred completion callback on failed "
                                f"task_id={task_id}"
                            )
        elif task.callback:
            callbacks = (
                task.callback if isinstance(task.callback, list)
                else [task.callback]
            )
            for callback in callbacks:
                if callback is None:
                    continue
                try:
                    callback()
                except Exception:
                    task.transfer_failed = True
                    flexkv_logger.error(
                        f"Transfer graph callback failed for task_id={task_id}",
                        exc_info=True,
                    )
        # Deferred commit (tree mount) has just run. Finalize return_mask from
        # the Full REMOTE2H success bitmap (how much remote this task pulled).
        # On fail we still finalize so outcome metrics (e.g. all_failed) land.
        if task.task_type == TaskType.PREFETCH:
            self._finalize_prefetch_return_mask(task)
        task.status = (TaskStatus.CANCELLED if task.cancel_requested else
            TaskStatus.FAILED if task.transfer_failed else TaskStatus.COMPLETED)
        self._forget_unlaunched_task(task_id)
        task.task_end_op_finished = True
        self._log_task_terminal(task, task.status)
        self._remove_graph_mapping(task.graph.graph_id, task_id)
        task.shed_heavy_resources()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks[task_id] = time.monotonic()
        if task.request_returned:
            self._release_task(task_id)

    def _process_empty_graph(self, task_id: int) -> None:
        task = self.tasks.get(task_id)
        if task is None or task.graph is None:
            return
        if task.graph.num_ops == 0:
            self._mark_completed(task_id)

    def _get_completed_ops(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        results = []
        # Keep lightweight test/fallback managers created with ``__new__``
        # compatible with the pre-bitmap state shape.
        if not hasattr(self, "uncompleted_op_results"):
            self.uncompleted_op_results = {}
        for transfer_handle in self.transfer_handles:
            completed_ops = transfer_handle.wait(timeout)
            for completed_op in completed_ops:
                if completed_op.op_id == -1:
                    # Graph-level terminal message, completed OR failed. Every
                    # handle received the same graph, so the task terminates
                    # only after all of them have reported a terminal state --
                    # aborting on the first failure would recycle plan blocks
                    # a sibling engine is still writing into. Any failure
                    # among the N outcomes fails the graph.
                    graph_id = completed_op.graph_id
                    count, failed = self.uncompleted_graphs.get(graph_id, (0, False))
                    count += 1
                    failed = failed or completed_op.is_graph_failed()
                    if count == self.required_completed_count:
                        self.uncompleted_graphs.pop(graph_id, None)
                        if failed:
                            # A failed handle never finalizes some of the
                            # graph's ops, so their N-way per-op counters can
                            # never complete: purge them rather than leak.
                            # Safe because each handle's terminal message
                            # follows all its per-op messages (per-handle
                            # FIFO), so nothing can arrive for this graph
                            # after the Nth terminal and resurrect a counter.
                            stale = [key for key in self.uncompleted_ops
                                     if key[0] == graph_id]
                            for key in stale:
                                self.uncompleted_ops.pop(key, None)
                                self.uncompleted_op_results.pop(key, None)
                            results.append(CompletedOp.failed_graph(graph_id))
                        else:
                            results.append(completed_op)
                    else:
                        self.uncompleted_graphs[graph_id] = (count, failed)
                else:
                    op_key = (completed_op.graph_id, completed_op.op_id)
                    completed_count = self.uncompleted_ops.get(op_key, 0) + 1
                    aggregate = self._merge_completed_op(
                        self.uncompleted_op_results.get(op_key),
                        completed_op,
                    )
                    if completed_count == self.required_completed_count:
                        results.append(aggregate)
                        self.uncompleted_ops.pop(op_key, None)
                        self.uncompleted_op_results.pop(op_key, None)
                    else:
                        self.uncompleted_ops[op_key] = completed_count
                        self.uncompleted_op_results[op_key] = aggregate
        return results

    @staticmethod
    def _merge_completed_op(
        current: Optional[CompletedOp],
        incoming: CompletedOp,
    ) -> CompletedOp:
        """Combine multi-handle outcomes; a block succeeds only everywhere."""
        if current is None:
            if incoming.block_results is None:
                return incoming
            expected_blocks = incoming.num_blocks or len(incoming.block_results)
            block_results = (
                tuple(bool(result) for result in incoming.block_results)
                if len(incoming.block_results) == expected_blocks
                else (False,) * expected_blocks
            )
            return replace(
                incoming,
                num_blocks=expected_blocks,
                block_results=block_results,
            )

        block_results = None
        if (current.block_results is not None
                or incoming.block_results is not None):
            # Once one handle reports a bitmap, every handle must report the
            # same width. Missing or malformed data is a fail-closed result.
            expected_blocks = max(
                current.num_blocks,
                incoming.num_blocks,
                len(current.block_results or ()),
                len(incoming.block_results or ()),
            )

            def normalize(results: Optional[Tuple[bool, ...]]) -> Tuple[bool, ...]:
                if results is None or len(results) != expected_blocks:
                    return (False,) * expected_blocks
                return tuple(bool(result) for result in results)

            left = normalize(current.block_results)
            right = normalize(incoming.block_results)
            block_results = tuple(a and b for a, b in zip(left, right))
        return replace(
            current,
            transfer_type=current.transfer_type or incoming.transfer_type,
            num_blocks=max(
                current.num_blocks,
                incoming.num_blocks,
                len(block_results or ()),
            ),
            num_bytes=max(current.num_bytes, incoming.num_bytes),
            block_results=block_results,
        )


class KVTaskEngine(KVTaskManager):
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: Optional[str] = None,
                 redis_meta: Optional[RedisMeta] = None,
                 event_collector: Optional[KVEventCollector] = None
                 ):
        if cache_config.enable_chunked_prefetch:
            if (not cache_config.use_mooncake_store_backend or cache_config.enable_ssd
                    or cache_config.enable_kv_sharing or model_config.nnodes > 1
                    or model_config.use_trtllm_subprocess):
                raise ValueError(
                    "chunked prefetch v1 requires node-local Mooncake + CPU, "
                    "without SSD/P2P or TRT remote mode")
            from flexkv.prefetch.types import PrefetchOptions
            from flexkv.prefetch.coordinator import PrefetchCoordinator
            from flexkv.prefetch.planner import MooncakeChunkPlanner
            self._prefetch_options = PrefetchOptions(**(cache_config.prefetch_options or {}))
            self._prefetch_options.validate()
            for name in ("prefetch_max_sessions", "prefetch_max_reserved_bytes", "prefetch_max_pinned_bytes"):
                value = getattr(cache_config, name)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError("prefetch runtime limits must be integers")
            import math
            for limit in (cache_config.prefetch_max_sessions, cache_config.prefetch_max_reserved_bytes,
                          cache_config.prefetch_max_pinned_bytes, cache_config.prefetch_result_ttl_s):
                if not math.isfinite(limit) or limit <= 0:
                    raise ValueError("prefetch runtime limits must be finite and positive")
        super().__init__(model_config, cache_config, gpu_register_port, redis_meta, event_collector)
        self.tracer = FlexKVTracer()
        self.tracer.trace_config(model_config, cache_config, gpu_layout=None)

        self._runtime = None
        self._bg_pause_cond = threading.Condition()
        self._bg_pause_until = 0.0
        self._store_lookup_closing = False
        self._store_lookup_executor: Optional[ThreadPoolExecutor] = None
        self._store_lookup_client = None
        self._store_lookup_rpc_lane = SimpleNamespace()
        if cache_config.enable_chunked_prefetch:
            self._prefetch_backend = MooncakeChunkPlanner(self)
            self._prefetch = PrefetchCoordinator(
                self._prefetch_backend,
                max_sessions=cache_config.prefetch_max_sessions,
                max_reserved_bytes=cache_config.prefetch_max_reserved_bytes,
                result_ttl_s=cache_config.prefetch_result_ttl_s,
                max_data_sessions=int(os.environ.get("FLEXKV_PREFETCH_DATA_CONCURRENCY", "0")),
            )
            # Active graph/callback ownership must never be evicted by TTL.
            self.tasks = {}
            self._terminal_tasks = OrderedDict()

    def start(self) -> None:
        async_mooncake = Switch("FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP", False).exists()
        if async_mooncake and not (
            self.cache_config.enable_remote
            and self.cache_config.use_mooncake_store_backend
            and self.cache_engine.index_accel
            and not self.cache_engine.enable_kv_sharing
        ):
            raise ValueError(
                "Async store lookup requires a local Mooncake index with remote storage enabled"
            )
        async_l2 = (
            Switch("FLEXKV_L2_ASYNC_RUNTIME").exists()
            and not async_mooncake
            and not uses_mooncake_prefetch(self.cache_config)
        )
        if async_l2 and any(
            getattr(self.cache_config, name, False)
            for name in ("enable_remote", "enable_ssd", "use_mooncake_store_backend")
        ):
            raise RuntimeError("Flash async task ownership requires CPU-only L2")
        super().start()
        if async_l2 and self._runtime is None and not hasattr(self, "_prefetch"):
            from flexkv.prefetch.handoff import HandoffRuntime
            from flexkv.prefetch.runtime import QueuedTransferHandle

            if Switch("FLEXKV_L2_ASYNC_HANDOFF").exists():
                self._runtime = HandoffRuntime(self)
            else:
                self.transfer_handles = [
                    QueuedTransferHandle(h) for h in self.transfer_handles
                ]
                self._runtime = TaskRuntime(self)
            self._runtime.start()
        # PP peers can report new slots while the scheduler prepares another batch.
        # One runtime owns reservations and graph completion on both paths.
        mamba = getattr(self.cache_config, "mamba", None)
        if (async_mooncake or hasattr(self, "_prefetch") or (mamba and mamba.enabled)) and self._runtime is None:
            from flexkv.prefetch.runtime import QueuedTransferHandle
            self.transfer_handles = [QueuedTransferHandle(h) for h in self.transfer_handles]
            self._runtime = TaskRuntime(self)
            self._runtime.start()
        if async_mooncake:
            self._store_lookup_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="flexkv-store-lookup"
            )

    def submit_store_lookup(
        self, token_ids: Sequence[int], namespace: Optional[List[str]],
        *, validate_slots: Optional[Callable[[], None]] = None,
    ) -> Future:
        """Query remote metadata without waiting on the scheduler or task owner."""
        executor = self._store_lookup_executor
        if executor is None:
            raise RuntimeError("Async Mooncake store lookup is disabled")
        return executor.submit(self._lookup_store_prefix, token_ids, namespace, validate_slots=validate_slots)

    def on_runtime_pause(self, until: float) -> None:
        with self._bg_pause_cond:
            self._bg_pause_until = until

    def on_runtime_resume(self) -> None:
        with self._bg_pause_cond:
            self._bg_pause_until = 0.0
            self._bg_pause_cond.notify_all()

    def _wait_for_store_lookup_window(self) -> None:
        with self._bg_pause_cond:
            while not self._store_lookup_closing:
                remaining = self._bg_pause_until - time.monotonic()
                if remaining <= 0:
                    return
                self._bg_pause_cond.wait(remaining)
            raise RuntimeError("FlexKV store lookup is shutting down")

    def _lookup_store_prefix(
        self, token_ids: Sequence[int], namespace: Optional[List[str]],
        *, validate_slots: Optional[Callable[[], None]] = None,
    ) -> StoreMatch:
        self._wait_for_store_lookup_window()
        from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine

        remote = self.cache_engine.remote_cache_engine
        if not isinstance(remote, MooncakeStoreCacheEngine):
            raise RuntimeError("Expected a Mooncake store for the background PUT lookup")
        block_size = self.cache_config.tokens_per_block
        length = (len(token_ids) // block_size) * block_size
        aligned = token_ids if length == len(token_ids) else token_ids[:length]
        sequence = SequenceMeta(np.asarray(aligned, dtype=np.int64), block_size, namespace)
        can_admit = getattr(self.cache_engine, "_can_admit_mooncake_remote_put", None)
        if callable(can_admit) and not can_admit(sequence.num_blocks):
            from flexkv.common.type import MatchResultAccel

            match = MatchResultAccel(
                matched_pos=getattr(remote, "MATCHED_POS", "global"),
                remote_unavailable=True,
            )
            if validate_slots is None:
                return match
            validate_slots()
            return PreparedStoreMatch(sequence, match)
        client = self._store_lookup_client
        if client is None:
            client = remote.mooncake_store_client
        match = remote.match(sequence, query_client=client, rpc_lane_owner=self._store_lookup_rpc_lane)
        self._wait_for_store_lookup_window()
        if validate_slots is None:
            return match
        validate_slots()
        return PreparedStoreMatch(sequence, match)

    def _next_runtime_wakeup(self, poll_s):
        # Held GET plans have no submitted I/O. Only RUNNING graphs require
        # completion polling, including async PUT tails after request return.
        coordinator = getattr(self, "_prefetch", None)
        if any(self.tasks[tid].status == TaskStatus.RUNNING
               for tid in self.graph_to_task.values()):
            delay = poll_s
        else:
            delay = coordinator.next_wakeup(poll_s) if coordinator is not None else 1.0
        now = time.monotonic()
        unlaunched_expiry = self._next_unlaunched_expiry()
        if unlaunched_expiry is not None:
            expiry = max(0, unlaunched_expiry - now)
            delay = expiry if delay is None else min(delay, expiry)
        terminal = getattr(self, "_terminal_tasks", {})
        if terminal:
            completed_at = next(iter(terminal.values()))
            expiry = max(0, completed_at + 1800 - now)
            delay = expiry if delay is None else min(delay, expiry)
        results = getattr(self, "_wait_results", None)
        if results:
            _, expires_at = next(iter(results.values()))
            expiry = max(0, expires_at - now)
            delay = expiry if delay is None else min(delay, expiry)
        return delay

    @on_runtime
    def prefetch_capabilities(self) -> PrefetchCapabilities:
        if not hasattr(self, "_prefetch"):
            raise RuntimeError("chunked prefetch is not enabled")
        return PrefetchCapabilities(partial_swa_checkpoints=True, partial_mamba_checkpoints=True)

    @on_runtime
    def start_prefetch(
        self, token_ids: np.ndarray, options: Optional[PrefetchOptions] = None,
        namespace: Optional[List[str]] = None, dp_client_id: int = 0,
    ) -> PrefetchHandle:
        self.prefetch_capabilities()
        if self._runtime is None:
            raise RuntimeError("start the task engine before submitting prefetch")
        return self._prefetch.start(token_ids, options or self._prefetch_options, namespace, dp_client_id)

    @on_runtime
    def enable_queued_prefetch(self):
        from flexkv.prefetch.queued import QueuedPrefetch

        self.prefetch_capabilities()
        queued = getattr(self, "_queued_prefetch", None)
        if queued is None:
            self._runtime.watch_transfer_completions()
            queued = QueuedPrefetch(self._runtime, self._prefetch)
            self._queued_prefetch = queued
        return queued

    @on_runtime
    def progress_prefetch(
        self, handles: Sequence[PrefetchHandle], demand_handles: Sequence[PrefetchHandle] = (),
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        self.prefetch_capabilities()
        self._prefetch.demand(demand_handles)
        return {h: self._prefetch.snapshot(h) for h in handles}

    @on_runtime
    def stop_prefetch(self, handle: PrefetchHandle, reason: str = "request_abort") -> PrefetchSnapshot:
        return self._prefetch.stop(handle, reason)

    @on_runtime
    def release_prefetch(self, handle: PrefetchHandle) -> None:
        self._prefetch.release(handle)

    def _runtime_wait(self, task_ids, timeout, completely=False):
        deadline = time.monotonic() + max(0, timeout)
        responses = {}
        pending = list(task_ids)
        while pending:
            current = self._runtime.call(
                self._wait_impl, pending, timeout=0,
                completely=completely, only_return_finished=True)
            responses.update(current)
            pending = [tid for tid in pending if tid not in current]
            if not pending:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                responses.update({tid: KVResponse(KVResponseStatus.TIMEOUT, tid, None) for tid in pending})
                break
            with self._runtime.changed:
                self._runtime.changed.wait(min(remaining, 0.01))
        return responses

    def shutdown(self) -> None:
        try:
            executor = getattr(self, "_store_lookup_executor", None)
            if executor is not None:
                with self._bg_pause_cond:
                    self._store_lookup_closing = True
                    self._bg_pause_cond.notify_all()
            if hasattr(self, "_store_lookup_rpc_lane"):
                from flexkv.external.mooncake_store_utils import close_client_bounded_metadata_rpc

                close_client_bounded_metadata_rpc(self._store_lookup_rpc_lane)
            remote = getattr(getattr(self, "cache_engine", None), "remote_cache_engine", None)
            if remote is not None:
                from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine

                if isinstance(remote, MooncakeStoreCacheEngine):
                    # The runtime owner may itself be waiting inside remote.match().
                    remote.close_foreground_metadata_lane()
            if executor is not None:
                # Finish lookup callbacks before fencing the PUT commands they
                # could already have submitted to the runtime.
                executor.shutdown(wait=True, cancel_futures=True)
                self._store_lookup_executor = None
                self._store_lookup_client = None
            runtime = getattr(self, "_runtime", None)
            if runtime is not None:
                coordinator = getattr(self, "_prefetch", None)
                try:
                    if runtime.error:
                        raise RuntimeError(
                            "runtime failed: registered buffers retained"
                        ) from runtime.error
                    if coordinator is not None:
                        runtime.call(coordinator.stop_all, "shutdown")
                    if hasattr(runtime, "flush"):
                        runtime.flush(timeout=30)
                    deadline = time.monotonic() + 30

                    def drained():
                        return (coordinator is None or coordinator.drained) and all(
                            t.status != TaskStatus.RUNNING for t in self.tasks.values()
                        )

                    while not runtime.call(drained):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "shutdown drain timed out; inflight buffers retained"
                            )
                        if coordinator is None:
                            runtime.call(self._update_tasks, timeout=0)
                        with runtime.changed:
                            runtime.changed.wait(0.01)
                    runtime.call(lambda: [self._cancel_task(tid) for tid in list(self.tasks)])
                    if coordinator is not None:
                        runtime.call(
                            lambda: [coordinator.release(h) for h in list(coordinator.sessions)]
                        )
                finally:
                    with suppress(Exception):
                        runtime.stop()
                    self._runtime = None
                    if coordinator is not None:
                        prefetch_backend = getattr(self, "_prefetch_backend", None)
                        if prefetch_backend is not None:
                            with suppress(Exception):
                                prefetch_backend.shutdown()
        finally:
            super().shutdown()

    @on_runtime
    def get_async(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None) -> Tuple[int, np.ndarray]:
        # self._sync_prefetch(token_ids, namespace)
        task_id, return_mask = self._get_match_impl(token_ids,
                                                    slot_mapping,
                                                    is_fake_slot_mapping=False,
                                                    token_mask=token_mask,
                                                    dp_client_id=dp_client_id,
                                                    task_id=task_id,
                                                    namespace=namespace)
        # trace get request
        self.tracer.trace_request(
            request_type="GET",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id, return_mask

    @on_runtime
    def put_async(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None) -> Tuple[int, np.ndarray]:
        task_id, return_mask = self._put_match_impl(token_ids,
                                                    slot_mapping,
                                                    is_fake_slot_mapping=False,
                                                    token_mask=token_mask,
                                                    dp_client_id=dp_client_id,
                                                    task_id=task_id,
                                                    namespace=namespace)
        # trace put request
        self.tracer.trace_request(
            request_type="PUT",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id, return_mask

    def _wait_impl(self,
                   task_ids: List[int],
                   timeout: float = 20.0,
                   completely: bool = False,
                   only_return_finished: bool = False,
                   ) -> Dict[int, KVResponse]:
        return_responses = {}
        start_time = time.time()
        is_timeout = timeout == 0.0

        if getattr(self, "_runtime", None) is None:
            self._reap_unlaunched_tasks()
        self._update_tasks(timeout=0)

        for task_id in task_ids:
            nvtx_range = nvtx.start_range(message=f"KVTask.wait[{task_id}]", color="red")
            while True:
                if task_id not in self.tasks:
                    cached = getattr(self, "_wait_results", {}).get(task_id)
                    if cached is not None and cached[1] > time.monotonic():
                        return_responses[task_id] = cached[0]
                    else:
                        flexkv_logger.debug(f"task_id {task_id} is no longer active")
                        return_responses[task_id] = KVResponse(
                            KVResponseStatus.NOTFOUND, task_id, None,
                        )
                    break
                elif self.tasks[task_id].status == TaskStatus.UNREADY:
                    flexkv_logger.warning(f"task_id {task_id} is unready")
                    return_responses[task_id] = KVResponse(
                        status=KVResponseStatus.UNREADY,
                        task_id=task_id,
                        return_mask=None
                    )
                    break
                elif self.check_completed(task_id, completely=completely):
                    task = self.tasks[task_id]
                    resp_status = convert_to_response_status(task.status)
                    response = KVResponse(
                        status=resp_status,
                        task_id=task_id,
                        return_mask=task.response_mask()
                    )
                    return_responses[task_id] = response
                    task.request_returned = True
                    if task.is_completed():
                        self._release_task(task_id)
                    break
                elif only_return_finished:
                    break
                elif time.time() - start_time > timeout:
                    is_timeout = True
                if is_timeout:
                    return_responses[task_id] = KVResponse(
                        status=KVResponseStatus.TIMEOUT,
                        task_id=task_id,
                        return_mask=None
                    )
                    break
                self._update_tasks(timeout=0.001)
            nvtx.end_range(nvtx_range)
        return return_responses

    @on_runtime
    def try_wait(self, task_ids: Union[int, List[int]]) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        nvtx.mark(f"try_wait task_ids: {task_ids}")
        # trace try_wait request
        self.tracer.trace_wait_request(
            wait_type="try_wait",
            task_ids=task_ids,
            timeout=None,  # try_wait doesn't have explicit timeout
            completely=False
        )
        return_responses = self._wait_impl(task_ids,
                                           completely=False,
                                           only_return_finished=True)
        return return_responses

    def wait(self,
             task_ids: Union[int, List[int]],
             timeout: float = 20.0,
             completely: bool = False) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and not runtime.is_owner:
            return self._runtime_wait(task_ids, timeout, completely)
        nvtx.push_range(f"wait task_ids: {task_ids}", color=get_nvtx_default_color())
        # trace wait request
        self.tracer.trace_wait_request(
            wait_type="wait",
            task_ids=task_ids,
            timeout=timeout,
            completely=completely
        )
        return_responses = self._wait_impl(task_ids, timeout, completely=completely)
        nvtx.pop_range()
        return return_responses

    def _sync_prefetch(self, token_ids: np.ndarray, namespace: Optional[List[str]] = None) -> None:
        prefetch_task_id = self.prefetch_tasks.get(self._gen_prefetch_key(token_ids, namespace), None)
        if prefetch_task_id is not None:
            start_time = time.time()
            self.wait([prefetch_task_id], completely=True)
            end_time = time.time()
            flexkv_logger.debug(f"sync prefetch task {prefetch_task_id} cost {(end_time - start_time) * 1000} ms")

    @on_runtime(inline=True)
    def get_match(self,
                  token_ids: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  cpu_only: bool = False,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False,
                  prepared_prefix=None,
                  *,
                  count_only: bool = False,
                  mamba_aware: bool = False,
                  mamba_draft_only: bool = False,
                  prepared_sequence: Optional[SequenceMeta] = None) -> Tuple[int, Union[np.ndarray, int]]:
        """Match a prefix and build the load graph; return (task_id, return_mask).

        With ``swa_aware=True`` the Full-KV transfer is clamped to the reusable
        SWA window (``usable = min(full_hit, swa_hit)``) from the same single radix
        match: past that window the Full-KV bytes would feed stale KV to the
        SWA-layer attention. The SWA window is the trailing block of the returned
        mask (page-granular), which the caller reads directly — there is no
        separate SWA mask. ``swa_aware=False`` (default) is the plain path,
        untouched.
        """
        nvtx.push_range(f"get match: task_id={task_id}", color=get_nvtx_default_color())
        # self._sync_prefetch(token_ids, namespace)
        # Flush pending D2H completions so set_ready callbacks run before
        # we check the radix tree.  Without this, blocks offloaded between
        # scheduler steps remain "not ready" until the next try_wait call,
        # which comes too late (after get_match).
        self._update_tasks(timeout=0)
        if token_mask is None:
            token_mask = (
                np.broadcast_to(_ONE_BOOL_SCALAR, token_ids.shape)
                if count_only
                else np.ones_like(token_ids, dtype=bool)
            )
        fake_slot_mapping = (
            _EMPTY_SLOT_PLACEHOLDER
            if count_only
            else _l2_lookup_placeholder(self, token_ids, token_mask)
        )
        result_task_id, return_mask = self._get_match_impl(token_ids,
                                                           fake_slot_mapping,
                                                           is_fake_slot_mapping=True,
                                                           token_mask=token_mask,
                                                           dp_client_id=dp_client_id,
                                                           cpu_only=cpu_only,
                                                           task_id=task_id,
                                                           namespace=namespace,
                                                           swa_aware=swa_aware,
                                                           prepared_prefix=prepared_prefix,
                                                           count_only=count_only,
                                                           prepared_sequence=prepared_sequence,
                                                           **({"mamba_draft_only": True} if mamba_draft_only else {}),
                                                           **({"mamba_aware": True} if mamba_aware else {}))
        # trace get match request
        self.tracer.trace_request(
            request_type="GET_MATCH",
            request_id=result_task_id,
            token_ids=token_ids,
            slot_mapping=fake_slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        nvtx.pop_range()
        return result_task_id, return_mask

    def _get_match_impl(self,
                  token_ids: np.ndarray,
                  slot_mapping: np.ndarray,
                  dp_client_id: int,
                  is_fake_slot_mapping: bool = False,
                  token_mask: Optional[np.ndarray] = None,
                  cpu_only: bool = False,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False,
                  prepared_prefix=None,
                  *,
                  count_only: bool = False,
                  mamba_aware: bool = False,
                  mamba_draft_only: bool = False,
                  prepared_sequence: Optional[SequenceMeta] = None) -> Tuple[int, Union[np.ndarray, int]]:
        if token_mask is None:
            token_mask = np.ones_like(token_ids)
        if task_id == -1:
            task_id = self._gen_task_id()
        prepared_sequence = (
            prepared_sequence
            if prepared_sequence is not None
            else (
                prepared_prefix.match(token_ids, self.cache_config.tokens_per_block, namespace)
                if prepared_prefix is not None else None
            )
        )
        temp_cache_strategy = DEFAULT_CACHE_STRATEGY
        if cpu_only:
            temp_cache_strategy = CPUONLY_CACHE_STRATEGY
        nvtx.push_range(f"get match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_get_task(task_id=task_id,
                             token_ids=token_ids,
                             slot_mapping=slot_mapping,
                             dp_client_id=dp_client_id,
                             token_mask=token_mask,
                             is_fake_slot_mapping=is_fake_slot_mapping,
                             temp_cache_strategy=temp_cache_strategy,
                             namespace=namespace,
                             swa_aware=swa_aware,
                             **({"mamba_draft_only": True} if mamba_draft_only else {}),
                             **({"mamba_aware": True} if mamba_aware else {}),
                             unbound_gpu_slots=count_only and is_fake_slot_mapping,
                             count_only=count_only,
                             **({"prepared_sequence": prepared_sequence} if prepared_sequence is not None else {}))
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        if mamba_draft_only:
            return (task_id if task_id in self.tasks else -1), 0
        if count_only:
            task = self.tasks.get(task_id)
            if task is None:
                return task_id, 0
            mask = task.return_mask
            if isinstance(mask, PutTokenRange):
                return task_id, mask.stop - mask.start
            return task_id, int(_l2_lookup_count(mask)) if mask is not None else 0
        return task_id, self.tasks[task_id].return_mask

    @on_runtime
    def put_match(self,
                  token_ids: np.ndarray,
                  dp_client_id: int = 0,
                  token_mask: Optional[np.ndarray] = None,
                  task_id: int = -1,
                  namespace: Optional[List[str]] = None,
                  *,
                  compact_result: bool = False,
                  skip_empty: bool = False,
                  mamba_aware: bool = False,
                  prepared_remote_match: Optional[StoreMatch] = None) -> Tuple[int, Union[np.ndarray, PutTokenRange]]:
        self._update_tasks(timeout=0)
        if mamba_aware and token_mask is not None:
            selected = int(np.count_nonzero(token_mask))
            fake_slot_mapping = np.broadcast_to(np.int64(0), (selected,))
        elif compact_result and token_mask is None:
            # This broadcast placeholder is read-only. Real GPU slots are bound at launch.
            fake_slot_mapping = np.broadcast_to(np.zeros((), dtype=token_ids.dtype), token_ids.shape)
        else:
            fake_slot_mapping = np.zeros_like(token_ids)
        result_task_id, return_mask = self._put_match_impl(token_ids,
                                                           fake_slot_mapping,
                                                           is_fake_slot_mapping=True,
                                                           token_mask=token_mask,
                                                           dp_client_id=dp_client_id,
                                                           task_id=task_id,
                                                           namespace=namespace,
                                                           compact_result=compact_result,
                                                           prepared_remote_match=prepared_remote_match,
                                                           **({"mamba_aware": True} if mamba_aware else {}))
        # trace put match request
        self.tracer.trace_request(
            request_type="PUT_MATCH",
            request_id=result_task_id,
            token_ids=token_ids,
            slot_mapping=fake_slot_mapping,
            token_mask=token_mask,
            dp_client_id=dp_client_id
        )
        if skip_empty and self.tasks[result_task_id].is_completed():
            self._release_task(result_task_id)
            return -1, return_mask
        return result_task_id, return_mask

    @on_runtime
    def put_match_batch(self, requests, dp_client_id=0):
        """Reserve every member on the cache owner before any transfer starts."""
        allocated = []
        results = []
        try:
            for request in requests:
                task_id = request.get("task_id", -1)
                if task_id == -1:
                    task_id = self._gen_task_id()
                if task_id in self.tasks or task_id in allocated:
                    raise ValueError(f"Task ID {task_id} already exists")
                allocated.append(task_id)
                _, mask = self.put_match(
                    token_ids=request["token_ids"], token_mask=request.get("token_mask"),
                    namespace=request.get("namespace"), task_id=task_id, dp_client_id=dp_client_id,
                    compact_result=request.get("compact_result", False),
                    mamba_aware=request.get("mamba_aware", False),
                )
                graph = self.tasks[task_id].graph
                results.append((task_id, mask, graph is not None and graph.num_ops > 0))
        except BaseException:
            for task_id in allocated:
                self._cancel_task(task_id)
            raise
        return results

    def _put_match_impl(self,
                        token_ids: np.ndarray,
                        slot_mapping: np.ndarray,
                        dp_client_id: int,
                        is_fake_slot_mapping: bool = False,
                        token_mask: Optional[np.ndarray] = None,
                        task_id: int = -1,
                        namespace: Optional[List[str]] = None,
                        *,
                        compact_result: bool = False,
                        mamba_aware: bool = False,
                        prepared_remote_match: Optional[StoreMatch] = None) -> Tuple[int, Union[np.ndarray, PutTokenRange]]:
        if task_id == -1:
            task_id = self._gen_task_id()
        nvtx.push_range(f"put match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_put_task(task_id=task_id,
                             token_ids=token_ids,
                             slot_mapping=slot_mapping,
                             dp_client_id=dp_client_id,
                             token_mask=token_mask,
                             is_fake_slot_mapping=is_fake_slot_mapping,
                             namespace=namespace,
                             compact_result=compact_result,
                             **({"mamba_aware": True} if mamba_aware else {}),
                             prepared_remote_match=prepared_remote_match)
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        return task_id, self.tasks[task_id].return_mask

    @on_runtime
    def prefetch_async(self,
                       token_ids: np.ndarray,
                       dp_client_id: int = 0,
                       task_id: int = -1,
                       namespace: Optional[List[str]] = None,
                       swa_aware: bool = False,
                       mamba_aware: bool = False) -> int:
        """Launch a prefetch task; return its task_id.

        The launch call is fire-and-forget: it publishes the plan and hands the
        graph to the transfer engine. Progress and usable-token accounting are
        polled later via ``try_wait``/``wait`` — ``KVResponse.return_mask`` is
        rewritten in ``_finalize_prefetch_return_mask`` to the reusable Full
        REMOTE2H length (clamped by deferred publish; for joint SWA only when
        Full+SWA both succeed, else 0). Callers that want that count should
        read ``sum(return_mask)`` on the response, not any launch-time value.
        Compute H2D length still comes from a subsequent local ``get_match``
        against the CPU tree.
        """
        if task_id == -1:
            task_id = self._gen_task_id()
        if getattr(self, "max_inflight_prefetches", 0):
            if task_id in self.tasks:
                raise ValueError(f"Task ID {task_id} already exists")
            self.tasks[task_id] = KVTask(
                task_id=task_id, task_type=TaskType.PREFETCH,
                task_end_op_id=-1, task_end_op_finished=False,
                status=TaskStatus.READY, token_ids=token_ids.copy(),
                slot_mapping=None, token_mask=None, graph=None,
                return_mask=np.zeros_like(token_ids, dtype=np.bool_),
                callback=None, op_callback_dict={}, dp_client_id=dp_client_id,
                prefetch_queued=True,
                prefetch_namespace=copy.deepcopy(namespace),
                prefetch_swa_aware=swa_aware, prefetch_mamba_aware=mamba_aware,
                prefetch_dp_client_id=dp_client_id)
            self._prefetch_queue.append(task_id)
            self._pump_prefetch_queue()
            return task_id
        nvtx.push_range(f"prefetch match: task_id={task_id}", color=get_nvtx_default_color())
        self.create_prefetch_task(
            task_id, token_ids, dp_client_id=dp_client_id, namespace=namespace,
            swa_aware=swa_aware, **({"mamba_aware": True} if mamba_aware else {}),
        )
        self._process_empty_graph(task_id)
        nvtx.pop_range()
        # trace prefetch async request
        self.tracer.trace_request(
            request_type="PREFETCH_ASYNC",
            request_id=task_id,
            token_ids=token_ids,
            slot_mapping=np.zeros_like(token_ids),
            token_mask=np.ones_like(token_ids),
            dp_client_id=dp_client_id
        )
        self._launch_task(task_id)
        return task_id

    def merge_to_batch_kvtask(self,
                              batch_id: int,
                              task_ids: List[int],
                              batch_task_type: TaskType,
                              layerwise_transfer: bool = False,
                              counter_id: int = 0) -> TransferOpGraph:
        op_callback_dict = {}
        task_end_op_ids = []
        callbacks = []
        transfer_graphs = []
        return_masks = []
        expected_type = TaskType.GET if batch_task_type == TaskType.BATCH_GET else TaskType.PUT
        for task_id in task_ids:
            assert self.tasks[task_id].task_type == expected_type, \
                f"only {expected_type.value} task can be launched as {batch_task_type.value}"
            transfer_graph = self.check_task_ready(task_id)
            if transfer_graph is not None and transfer_graph.num_ops > 0:
                transfer_graphs.append(transfer_graph)
                op_callback_dict.update(self.tasks[task_id].op_callback_dict)
                task_end_op_ids.append(self.tasks[task_id].task_end_op_id)
                callbacks.append(self.tasks[task_id].callback)
                return_masks.append(self.tasks[task_id].response_mask())
        # When layerwise is on, SWA (+ optional C4 state sidecars) always folds
        # into the fused LAYERWISE op via launch_swa_h2d_layer_ /
        # launch_swa_mg_h2d_layer_.
        batch_task_graph, task_end_op_id, op_callback_dict = merge_to_batch_graph(
            batch_id,
            transfer_graphs,
            task_end_op_ids,
            op_callback_dict,
            layerwise_transfer,
            counter_id,
        )
        batch_dp_client_id = self.tasks[task_ids[0]].dp_client_id if task_ids else 0
        self.tasks[batch_id] = KVTask(
            task_id=batch_id,
            token_ids=np.concatenate([self.tasks[task_id].token_ids for task_id in task_ids]),
            slot_mapping=np.concatenate([self.tasks[task_id].slot_mapping for task_id in task_ids]),
            token_mask=np.concatenate([self.tasks[task_id].token_mask for task_id in task_ids]),
            task_type=batch_task_type,
            task_end_op_id=task_end_op_id,
            task_end_op_finished=False,
            status=TaskStatus.READY,
            graph=batch_task_graph,
            return_mask=return_masks,
            callback=callbacks,
            op_callback_dict=op_callback_dict,
            dp_client_id=batch_dp_client_id,
        )
        # A batch graph has its own globally unique graph id. Register it before
        # dropping the children so an unexpected collision fails without
        # destroying any existing mappings.
        self._register_graph_mapping(batch_task_graph.graph_id, batch_id)
        for task_id in task_ids:
            self._release_task(task_id)
        if flexkv_logger.is_enabled_for(logging.INFO):
            operation = self._operation_name(batch_task_type)
            flexkv_logger.info(
                "[FlexKV-IO] operation=%s act=merge status=ready direction=%s "
                "child_task_ids=%s flexkv_batch_task_id=%d graph_id=%d "
                "mode=%s graph_ops=%d",
                operation,
                "H2D" if operation == "get" else "D2H",
                ",".join(str(task_id) for task_id in task_ids),
                batch_id,
                batch_task_graph.graph_id,
                "layerwise" if layerwise_transfer else "no-layerwise",
                batch_task_graph.num_ops,
            )
        return batch_task_graph

    @on_runtime
    def launch_tasks(self,
                    task_ids: List[int],
                    slot_mappings: List[np.ndarray],
                    swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                    as_batch: bool = False,
                    batch_id: int = -1,
                    layerwise_transfer: bool = False,
                    counter_id: int = 0,
                    mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
                    pp_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                    pp_mamba_slot_mappings: Optional[List[Optional[Dict[int, np.ndarray]]]] = None,
                    mamba_draft_gpu_blocks: Optional[List[Optional[np.ndarray]]] = None) -> List[int]:
        assert isinstance(slot_mappings[0], np.ndarray)
        # trace launch tasks
        self.tracer.trace_launch_tasks(task_ids, slot_mappings, as_batch)
        try:
            self.set_slot_mappings(
                task_ids, slot_mappings, swa_slot_mappings,
                **({"mamba_slot_mappings": mamba_slot_mappings}
                   if mamba_slot_mappings is not None else {}),
                **({"pp_slot_mappings": pp_slot_mappings}
                   if pp_slot_mappings is not None else {}),
                **({"pp_mamba_slot_mappings": pp_mamba_slot_mappings}
                   if pp_mamba_slot_mappings is not None else {}),
                **({"mamba_draft_gpu_blocks": mamba_draft_gpu_blocks}
                   if mamba_draft_gpu_blocks is not None else {}))
        except ValueError as exc:
            # No graph has been dispatched. This also releases reservations
            # for RPC launches, which have no separate launch reply.
            for task_id in task_ids:
                task = self.tasks.get(task_id)
                if task is not None and task.status in (TaskStatus.UNREADY, TaskStatus.READY):
                    self._cancel_task(task_id)
            raise KVLaunchPreDispatchError(str(exc)) from exc

        # Batch optimization: collect all transfer graphs first
        nvtx_range = nvtx.start_range(message=f"KVTaskEngine.launch_tasks batch={len(task_ids)}", color="blue")

        remote = self._cross_node_pp_handle()
        all_get = all(self.tasks[tid].task_type == TaskType.GET for tid in task_ids)
        all_put = all(self.tasks[tid].task_type == TaskType.PUT for tid in task_ids)
        if (len(task_ids) > 1 or layerwise_transfer) and as_batch and (all_get or all_put):
            if batch_id == -1:
                batch_id = self._gen_task_id()
            if layerwise_transfer:
                if not GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
                    flexkv_logger.warning("layerwise transfer is not enabled")
                    layerwise_transfer = False
                elif not all_get:
                    flexkv_logger.warning("only support layerwise get")
                    layerwise_transfer = False
            batch_task_type = TaskType.BATCH_GET if all_get else TaskType.BATCH_PUT
            child_graphs = []
            if remote is not None:
                for tid in task_ids:
                    task = self.tasks[tid]
                    if not task.is_completed() and task.graph is not None:
                        child_graphs.append((tid, task.graph))
            batch_task_graph = self.merge_to_batch_kvtask(
                batch_id, task_ids, batch_task_type, layerwise_transfer, counter_id
            )
            transfer_graphs = [batch_task_graph]
            bindings = []
            end_op_ids = []
            if remote is not None:
                bindings.append(remote_gpu_bindings(batch_task_graph, child_graphs))
                end_op_ids.append(self.tasks[batch_id].task_end_op_id)
            self.tasks[batch_id].status = TaskStatus.RUNNING
            task_ids = [batch_id]
        else:
            transfer_graphs = []
            bindings = []
            end_op_ids = []
            for task_id in task_ids:
                transfer_graph = self.check_task_ready(task_id)
                if transfer_graph is not None and transfer_graph.num_ops > 0:
                    transfer_graphs.append(transfer_graph)
                    if remote is not None:
                        bindings.append(remote_gpu_bindings(transfer_graph, [(task_id, transfer_graph)]))
                        end_op_ids.append(self.tasks[task_id].task_end_op_id)

        # Submit all graphs in batch to reduce IPC overhead
        if transfer_graphs:
            for transfer_handle in self.transfer_handles:
                if remote is not None and transfer_handle._handle is remote:
                    remote.submit_batch(transfer_graphs, slot_bindings=bindings, task_end_op_ids=end_op_ids)
                else:
                    transfer_handle.submit_batch(transfer_graphs)

        nvtx.end_range(nvtx_range)
        return task_ids

    @on_runtime
    def launch_pp_stage_load(
        self,
        parent_task_id: int,
        pp_rank: int,
        slot_mapping: np.ndarray,
        mamba_slot_mapping: Optional[np.ndarray] = None,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
        mamba_draft_gpu_blocks: Optional[np.ndarray] = None,
    ) -> int:
        """Launch a stage-local restore, optionally using the shared layerwise path.

        Each PP stage calls this AFTER allocating its own GPU FULL pages and KDA state slot.
        The parent GET task's CPU/Mamba read pins stay alive until all ``pp_size`` stages
        have completed their stage-local H2D transfers.
        """
        from flexkv.cache.cache_engine import TransferPlanHandle
        from flexkv.common.transfer import LayerwiseTransferOp, TransferOp

        parent = self.tasks.get(parent_task_id)
        if parent is None:
            raise ValueError(f"Parent GET task {parent_task_id} not found")
        if parent.task_type != TaskType.GET:
            raise ValueError(f"launch_pp_stage_load requires a GET task, got {parent.task_type}")
        pp_size = int(self.model_config.pp_size)
        if pp_rank < 0 or pp_rank >= pp_size:
            raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={pp_size}")
        if parent.graph is None:
            if getattr(parent, "_pp_stage_aborted", False):
                raise RuntimeError(f"Parent GET task {parent_task_id} aborted")
            raise ValueError(f"Parent GET task {parent_task_id} has already drained")
        if layerwise_transfer:
            if not GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
                raise ValueError("Layerwise transfer is not enabled")
            if int(getattr(self.model_config, "nnodes", 1)) != 1:
                raise ValueError("Layerwise PP restore requires a single node")
            if counter_id < 0:
                raise ValueError("Layerwise counter_id must be non-negative")
            if any(op.transfer_type == TransferType.REMOTE2H
                   for op in parent.graph._op_map.values()):
                raise ValueError("Mamba layerwise remote restore is not supported")

        # Validate and bind this stage before starting staging DMA or claiming
        # its place in the parent's drain barrier. Other stages need not exist yet.
        stage_graph = TransferOpGraph.create_empty_graph()
        last_op_id = -1
        mamba_config = getattr(self.cache_config, "mamba", None)
        has_stage_mamba = not (
            mamba_config is not None and mamba_config.has_pp_stage_layout
            and not mamba_config.pp_stage_layer_groups(pp_rank))
        for orig_op_id in parent.graph._gpu_transfer_op_id:
            orig_op = parent.graph._op_map[orig_op_id]
            if orig_op.transfer_type != TransferType.H2D:
                continue
            if orig_op.pool_id == PoolId.MAMBA and not has_stage_mamba:
                continue
            if orig_op.mamba_draft_only_slot is not None and pp_rank != pp_size - 1:
                continue
            cloned = TransferOp(
                graph_id=stage_graph.graph_id,
                transfer_type=orig_op.transfer_type,
                src_block_ids=orig_op.src_block_ids.copy(),
                dst_block_ids=orig_op.dst_block_ids.copy(),
                dp_client_id=orig_op.dp_client_id,
                pool_id=orig_op.pool_id,
                gpu_bind_offset=orig_op.gpu_bind_offset,
                target_pp_rank=int(pp_rank),
                mamba_draft_only_slot=orig_op.mamba_draft_only_slot,
                mamba_draft_range=(orig_op.mamba_draft_range
                                   if pp_rank == pp_size - 1 else None),
            )
            stage_graph.add_transfer_op(cloned)
            last_op_id = cloned.op_id
        graph_ids = self.cache_engine.slot_mapping_to_block_ids(
            np.asarray(slot_mapping), self.cache_config.tokens_per_block)
        mamba_slots = None
        if mamba_slot_mapping is not None and has_stage_mamba:
            mamba_slots = np.asarray(mamba_slot_mapping)
            if (mamba_slots.dtype != np.int64 or mamba_slots.ndim != 1
                    or np.any(mamba_slots < 0)):
                raise ValueError(f"Invalid Mamba slot mapping for pp_rank={pp_rank}")
        draft_pages = graph_ids
        if getattr(mamba_config, "draft_ring", False):
            expected = next((op.mamba_draft_range[2] for op in stage_graph._op_map.values()
                             if op.mamba_draft_range is not None), 0)
            if expected or mamba_draft_gpu_blocks is not None:
                validate_mamba_draft_gpu_blocks(mamba_draft_gpu_blocks, expected)
            draft_pages = mamba_draft_gpu_blocks
        stage_graph.set_gpu_blocks(graph_ids, mamba_gpu_slots=mamba_slots,
                                   mamba_draft_gpu_blocks=draft_pages)
        if layerwise_transfer:
            if stage_graph.num_ops:
                stage_graph, last_op_id, _ = merge_to_batch_graph(
                    parent_task_id, [stage_graph], [last_op_id], {},
                    layerwise_transfer=True, counter_id=counter_id)
            else:
                empty = np.empty(0, dtype=np.int64)
                ready = LayerwiseTransferOp(
                    graph_id=stage_graph.graph_id,
                    src_block_ids_h2d=empty, dst_block_ids_h2d=empty,
                    dp_client_id=next((op.dp_client_id for op in
                                       parent.graph._op_map.values()), 0),
                    target_pp_rank=int(pp_rank), counter_id=counter_id)
                stage_graph.add_transfer_op(ready)
                last_op_id = ready.op_id

        def _next_pp_internal_task_id() -> int:
            seq = getattr(self, "_pp_internal_task_sequence", PP_STAGE_SEQUENCE_START)
            if seq >= 1 << DP_TASK_SEQUENCE_BITS:
                raise OverflowError("FlexKV PP child task sequence exhausted")
            self._pp_internal_task_sequence = seq + 1
            return ((parent_task_id >> DP_TASK_SEQUENCE_BITS) << DP_TASK_SEQUENCE_BITS) | seq

        def submit_stage_graphs(graphs):
            for index, handle in enumerate(self.transfer_handles):
                try:
                    handle.submit_batch(graphs)
                except (KVLaunchPreDispatchError, Full) as exc:
                    if index:
                        raise RuntimeError("another transfer handle accepted this PP graph") from exc
                    raise KVLaunchPreDispatchError(str(exc)) from exc

        def _maybe_finalize_parent():
            self._finish_pp_parent(parent)

        remaining = getattr(parent, "_pp_stage_remaining", None)
        if remaining is None:
            remaining = set(range(pp_size))
            parent._pp_stage_remaining = remaining
            parent._pp_stage_launched = set()
            self._forget_unlaunched_task(parent_task_id)
            if parent.status != TaskStatus.CANCELLED:
                parent.status = TaskStatus.RUNNING
        if getattr(parent, "_pp_stage_aborted", False) or parent.status == TaskStatus.CANCELLED:
            remaining.discard(pp_rank)
            _maybe_finalize_parent()
            reason = getattr(parent, "_pp_stage_abort_reason", "cancelled")
            raise RuntimeError(f"Parent GET task {parent_task_id} aborted: {reason}")
        if pp_rank in parent._pp_stage_launched:
            raise ValueError(f"pp_rank={pp_rank} already launched for task {parent_task_id}")
        parent._pp_stage_launched.add(pp_rank)

        # If the parent GET plan pulls from L3 (REMOTE2H / DISK2H), execute those
        # staging reads once on the shared host CPU pool before dispatching any
        # per-stage H2D graph.
        staging_ops = [
            op for op in parent.graph._op_map.values()
            if op.transfer_type in (TransferType.REMOTE2H, TransferType.DISK2H)
        ]
        if staging_ops and getattr(parent, "_pp_staging_state", None) is None:
            parent._pp_staging_state = "running"
            parent._pp_waiting_stage_loads = []
            staging_graph = TransferOpGraph.create_empty_graph()
            staging_op_callbacks: Dict[int, Callable] = {}
            last_staging_op_id = -1
            staging_ids = {}
            for orig_op in staging_ops:
                cloned_staging = TransferOp(
                    graph_id=staging_graph.graph_id,
                    transfer_type=orig_op.transfer_type,
                    src_block_ids=orig_op.src_block_ids.copy(),
                    dst_block_ids=orig_op.dst_block_ids.copy(),
                    dp_client_id=orig_op.dp_client_id,
                    pool_id=orig_op.pool_id,
                    mooncake_store_block_hashes=(
                        orig_op.mooncake_store_block_hashes.copy()
                        if orig_op.mooncake_store_block_hashes is not None else None
                    ),
                    mooncake_store_swa_block_hashes=(
                        list(orig_op.mooncake_store_swa_block_hashes)
                        if orig_op.mooncake_store_swa_block_hashes is not None else None
                    ),
                )
                staging_graph.add_transfer_op(cloned_staging)
                if orig_op.op_id in parent.op_callback_dict:
                    staging_op_callbacks[cloned_staging.op_id] = parent.op_callback_dict[orig_op.op_id]
                last_staging_op_id = cloned_staging.op_id
                staging_ids[orig_op.op_id] = cloned_staging.op_id
            for op in staging_ops:
                for predecessor in op.predecessors:
                    if predecessor not in staging_ids:
                        raise ValueError("PP staging read depends on an unsupported operation")
                    staging_graph.add_dependency(staging_ids[op.op_id], staging_ids[predecessor])

            staging_task_id = _next_pp_internal_task_id()

            def _on_staging_abort() -> None:
                if getattr(parent, "_pp_staging_state", None) != "running":
                    return
                parent._pp_staging_state = "failed"
                parent._pp_stage_aborted = True
                parent._pp_stage_failed = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = "L3 staging transfer failed"
                staging_task.request_returned = True
                waiting = list(getattr(parent, "_pp_waiting_stage_loads", []))
                parent._pp_waiting_stage_loads = []
                for pending_child, pending_graph, pending_done in waiting:
                    self.graph_to_task.pop(pending_graph.graph_id, None)
                    pending_child.status = TaskStatus.FAILED
                    pending_child.transfer_failed = True
                    pending_done()
                _maybe_finalize_parent()

            def _on_staging_done() -> None:
                if getattr(parent, "_pp_staging_state", None) != "running":
                    return
                if (staging_task.transfer_failed
                        or staging_task.cancel_requested
                        or getattr(parent, "_pp_stage_aborted", False)):
                    _on_staging_abort()
                    return
                parent._pp_staging_state = "done"
                staging_task.request_returned = True
                waiting = list(getattr(parent, "_pp_waiting_stage_loads", []))
                parent._pp_waiting_stage_loads = []
                graphs_to_submit = [g for _, g, _ in waiting]
                if graphs_to_submit:
                    try:
                        submit_stage_graphs(graphs_to_submit)
                    except Exception as exc:
                        flexkv_logger.error(
                            f"[FlexKV-PP-Load] parent_task={parent_task_id} H2D submit_batch failed: {exc}",
                            exc_info=True,
                        )
                        parent._pp_staging_state = "failed"
                        parent._pp_stage_aborted = True
                        parent._pp_stage_failed = True
                        if not getattr(parent, "_pp_stage_abort_reason", None):
                            parent._pp_stage_abort_reason = f"H2D submit failed: {exc}"
                        for pending_child, pending_graph, pending_done in waiting:
                            if not isinstance(exc, KVLaunchPreDispatchError):
                                # A failed submit ACK does not prove that DMA
                                # was never issued. Keep the drain barrier.
                                pending_child.cancel_requested = True
                                pending_child.transfer_failed = True
                                continue
                            self.graph_to_task.pop(pending_graph.graph_id, None)
                            pending_child.status = TaskStatus.FAILED
                            pending_child.transfer_failed = True
                            pending_done()
                _maybe_finalize_parent()

            staging_task = KVTask(
                task_id=staging_task_id,
                dp_client_id=parent.dp_client_id,
                task_type=TaskType.GET,
                task_end_op_id=last_staging_op_id,
                task_end_op_finished=False,
                status=TaskStatus.RUNNING,
                token_ids=parent.token_ids,
                slot_mapping=parent.slot_mapping,
                token_mask=parent.token_mask,
                graph=staging_graph,
                return_mask=parent.return_mask,
                callback=TransferPlanHandle(_on_staging_done, _on_staging_abort),
                op_callback_dict=staging_op_callbacks,
            )
            self.tasks[staging_task_id] = staging_task
            self._register_graph_mapping(staging_graph.graph_id, staging_task_id)
            flexkv_logger.info(
                f"[FlexKV-PP-Load] parent_task={parent_task_id} launched L3 staging_task={staging_task_id} "
                f"ops={staging_graph.num_ops}"
            )
            try:
                submit_stage_graphs([staging_graph])
            except Exception as exc:
                if not isinstance(exc, KVLaunchPreDispatchError):
                    staging_task.cancel_requested = True
                    parent._pp_stage_aborted = parent._pp_stage_failed = True
                    parent._pp_stage_abort_reason = f"Staging launch is unconfirmed: {exc}"
                    remaining.discard(pp_rank)
                    raise
                self.graph_to_task.pop(staging_graph.graph_id, None)
                self.tasks.pop(staging_task_id, None)
                staging_task.status = TaskStatus.FAILED
                staging_task.transfer_failed = True
                staging_task.request_returned = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = f"L3 staging submit failed: {exc}"
                _on_staging_abort()
                remaining.discard(pp_rank)
                _maybe_finalize_parent()
                raise

        child_task_id = _next_pp_internal_task_id()
        if not hasattr(parent, "_pp_stage_inflight"):
            parent._pp_stage_inflight = set()
        parent._pp_stage_inflight.add(pp_rank)

        def _on_stage_abort() -> None:
            parent._pp_stage_inflight.discard(pp_rank)
            parent._pp_stage_aborted = True
            parent._pp_stage_failed = True
            if not getattr(parent, "_pp_stage_abort_reason", None):
                parent._pp_stage_abort_reason = f"pp_rank={pp_rank} H2D failed"
            rem = getattr(parent, "_pp_stage_remaining", None)
            if rem is not None:
                rem.discard(pp_rank)
                _maybe_finalize_parent()

        def _on_stage_done() -> None:
            parent._pp_stage_inflight.discard(pp_rank)
            if child_task.transfer_failed or child_task.cancel_requested:
                _on_stage_abort()
                return
            rem = getattr(parent, "_pp_stage_remaining", None)
            if rem is not None:
                rem.discard(pp_rank)
                _maybe_finalize_parent()

        child_task = KVTask(
            task_id=child_task_id,
            dp_client_id=parent.dp_client_id,
            task_type=TaskType.GET,
            task_end_op_id=last_op_id,
            task_end_op_finished=False,
            status=TaskStatus.RUNNING,
            token_ids=parent.token_ids,
            slot_mapping=np.asarray(slot_mapping),
            token_mask=parent.token_mask,
            graph=stage_graph,
            return_mask=parent.return_mask,
            callback=TransferPlanHandle(_on_stage_done, _on_stage_abort),
            op_callback_dict={},
            mamba_slot_mapping=mamba_slots,
        )
        self.tasks[child_task_id] = child_task
        self._register_graph_mapping(stage_graph.graph_id, child_task_id)

        flexkv_logger.info(
            f"[FlexKV-PP-Load] parent_task={parent_task_id} pp_rank={pp_rank} -> "
            f"stage_task={child_task_id} mamba_slot={mamba_slots.tolist() if mamba_slots is not None else None} "
            f"full_slots[:4]={np.asarray(slot_mapping)[:4].tolist()} "
            f"staging_state={getattr(parent, '_pp_staging_state', 'none')}"
        )
        if stage_graph.num_ops == 0:
            self._mark_completed(child_task_id)
        elif getattr(parent, "_pp_staging_state", "done") == "running":
            parent._pp_waiting_stage_loads.append((child_task, stage_graph, _on_stage_done))
        elif getattr(parent, "_pp_staging_state", "done") == "failed":
            self.graph_to_task.pop(stage_graph.graph_id, None)
            child_task.status = TaskStatus.FAILED
            child_task.transfer_failed = True
            _on_stage_done()
        else:
            try:
                submit_stage_graphs([stage_graph])
            except Exception as exc:
                if not isinstance(exc, KVLaunchPreDispatchError):
                    child_task.cancel_requested = True
                    parent._pp_stage_aborted = parent._pp_stage_failed = True
                    parent._pp_stage_abort_reason = f"Stage launch is unconfirmed: {exc}"
                    raise
                self.graph_to_task.pop(stage_graph.graph_id, None)
                child_task.status = TaskStatus.FAILED
                child_task.transfer_failed = True
                if not getattr(parent, "_pp_stage_abort_reason", None):
                    parent._pp_stage_abort_reason = f"pp_rank={pp_rank} H2D submit failed: {exc}"
                _on_stage_abort()
                raise
        return child_task_id

    @on_runtime
    def cancel_pp_stage_load(
        self,
        parent_task_id: int,
        pp_rank: int,
        reason: Optional[str] = None,
    ) -> None:
        """Record a PP stage's cancellation/failure and release parent CPU pins once all stages settle."""
        parent = self.tasks.get(parent_task_id)
        if parent is None:
            return
        pp_size = int(self.model_config.pp_size)
        if not 0 <= pp_rank < pp_size:
            raise ValueError(f"pp_rank={pp_rank} out of range for pp_size={pp_size}")
        remaining = getattr(parent, "_pp_stage_remaining", None)
        if remaining is None:
            remaining = set(range(pp_size))
            parent._pp_stage_remaining = remaining
            parent._pp_stage_launched = set()
        parent._pp_stage_aborted = True
        if not getattr(parent, "_pp_stage_abort_reason", None):
            parent._pp_stage_abort_reason = reason or f"pp_rank={pp_rank} cancelled"
        remaining.discard(int(pp_rank))
        self._finish_pp_parent(parent)

    def _finish_pp_parent(self, parent):
        """Release shared read pins only after all stages and staging DMA settle."""
        if (parent.is_completed() or parent._pp_stage_remaining
                or getattr(parent, "_pp_stage_inflight", set())
                or getattr(parent, "_pp_staging_state", None) == "running"):
            return
        aborted = getattr(parent, "_pp_stage_aborted", False) or parent.cancel_requested
        failed = getattr(parent, "_pp_stage_failed", False)
        callback = parent.callback
        if callback is not None:
            # GET plans can reserve a fresh L3 -> host insertion.
            if (aborted or failed) and callable(getattr(callback, "abort", None)):
                callback.abort()
            else:
                invoke_op_callback(callback)
        parent.status = TaskStatus.FAILED if failed else TaskStatus.CANCELLED if aborted else TaskStatus.COMPLETED
        parent.task_end_op_finished = True
        parent.request_returned = True
        self._forget_unlaunched_task(parent.task_id)
        if parent.graph is not None:
            self.graph_to_task.pop(parent.graph.graph_id, None)
        parent.shed_heavy_resources()
        if hasattr(self, "_terminal_tasks"):
            self._terminal_tasks[parent.task_id] = time.monotonic()

    @on_runtime
    def cancel_tasks(self, task_ids: Union[int, List[int]]) -> None:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        for task_id in task_ids:
            self._cancel_task(task_id)

    @on_runtime
    def cancel_unlaunched_tasks_for_client(self, dp_client_id: int, client_generation: int) -> int:
        """Abort unlaunched tasks owned by the departing DP client registration."""
        cancelled = 0
        for task_id, task in list(self.tasks.items()):
            if task.dp_client_id != dp_client_id or task_id >> DP_TASK_SEQUENCE_BITS != client_generation:
                continue
            if hasattr(task, "_pp_stage_remaining") and not task.is_completed():
                # The departed client cannot report its missing stages. Submitted
                # children retain their read pins until their own completions.
                for rank in tuple(task._pp_stage_remaining):
                    self.cancel_pp_stage_load(task_id, rank, "DP client disconnected")
            elif task.status in (TaskStatus.UNREADY, TaskStatus.READY):
                self._cancel_task(task_id)
                cancelled += 1
        return cancelled

    @on_runtime
    def clear_client_task_results(self, client_generation: int) -> None:
        results = getattr(self, "_wait_results", None)
        if results:
            for task_id in list(results):
                if task_id >> DP_TASK_SEQUENCE_BITS == client_generation:
                    results.pop(task_id)

    def _clear_cpu_cache(self) -> None:
        self.cache_engine.cpu_cache_engine.reset()

    @on_runtime
    def reset_cache(self) -> None:
        """Invalidate the cache across ALL tiers (CPU + SSD + remote): drop the
        whole prefix tree and return every block to the mempool.

        Used after a weight update (e.g. verl RL rollout) so that KV computed
        against stale weights is never reused.

        The caller must drain transfers first. Reject a busy reset because
        DMA may still target the old blocks; clearing callbacks cannot make
        recycling those destinations safe.
        """
        coordinator = getattr(self, "_prefetch", None)
        if coordinator is not None:
            coordinator.stop_all("reset")
            if not coordinator.drained or any(t.status == TaskStatus.RUNNING for t in self.tasks.values()):
                raise RuntimeError("cache reset is draining; retry after all inflight tasks finish")
            for handle in list(coordinator.sessions):
                coordinator.release(handle)
            for task_id in list(self.tasks):
                self._cancel_task(task_id)
            coordinator.sessions.clear()
            coordinator.expired.clear()
            import uuid
            coordinator.epoch = uuid.uuid4().hex
            coordinator.accepting = True
        ongoing = sum(1 for t in list(self.tasks.values()) if not t.is_completed())
        if ongoing:
            raise RuntimeError(f"reset_cache requires drained transfers; {ongoing} task(s) active")
        if hasattr(self, "_prefetch_queue"):
            self._prefetch_queue.clear()

        # Invalidate in-flight tasks' callbacks BEFORE dropping the cache. The
        # callback / op_callback_dict partials close over the exact radix nodes
        # and mempool blocks we are about to free; if a late transfer fired them
        # after reset they would unlock/set_ready a deleted node, or recycle a
        # block into the freshly-emptied mempool (which raises "already free").
        # Clear them here so the dispatch in _update_tasks has nothing to fire.
        # Note: reset_cache() runs on the same thread as the callback dispatch
        # (_update_tasks), so no lock is needed. We keep the graph_to_task
        # mapping so a late-completing op still resolves to its task and warns.
        for task_id, task in list(self.tasks.items()):
            if task.is_completed():
                continue  # already-fired callbacks are harmless
            task.callback = None
            task.op_callback_dict = {}
            task.status = TaskStatus.CANCELLED

        # Drop index (radix tree) + mempool on every tier. CRadixTreeIndex (C++)
        # and the pure-Python RadixTreeIndex both expose reset(); GlobalCacheEngine
        # fans out to whichever tier engines are enabled.
        self.cache_engine.reset()  # GlobalCacheEngine.reset()

    @property
    def supports_queued_cpu_prefix_probe(self):
        return bool(self._runtime is not None and self.cache_engine.index_accel
                    and not self.cache_config.enable_p2p_cpu)

    def submit_cpu_prefix_probe(self, prefixes, *, swa_aware):
        runtime = self._runtime
        if not self.supports_queued_cpu_prefix_probe:
            return None
        submit = getattr(runtime, "submit_background", runtime.submit)
        try:
            return submit(self._probe_prepared_cpu_prefixes, tuple(prefixes), swa_aware)
        except Full:
            return None

    def _probe_prepared_cpu_prefixes(self, prefixes, swa_aware):
        from flexkv.server.request import CpuPrefixProbeSpec

        specs = []
        for prefix in prefixes:
            sequence = prefix.sequence()
            specs.append(CpuPrefixProbeSpec(
                sequence.block_hashes.view(np.int64), 0, sequence.num_blocks,
                prefix.tokens_per_block, swa_aware,
            ))
        return self.peek_cpu_prefix_batch(specs)

    @on_runtime(inline=True)
    def peek_cpu_prefix_batch(self, specs):
        """Publish ready completions once, then observe without creating tasks."""
        if not specs:
            return [], []
        self._update_tasks(timeout=0)
        return self.cache_engine.peek_cpu_prefix_batch(specs)
