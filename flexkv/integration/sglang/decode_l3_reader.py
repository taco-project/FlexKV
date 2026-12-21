"""Stage byte-verified Store pages before promising a Decode prefix to Prefill."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from flexkv.common.hash_utils import gen_hashes
from flexkv.external.mooncake_store_keys import PoolKind, build_key, build_keys_batch
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

from .decode_l3_cost_model import DecodeL3CostModel
from .dsv41_decode_l3_common import PAGE, PageLayout, cache_namespace, join_namespace, namespace_hasher
from .dsv41_decode_l3_scatter import PageScatter, _HostEvent

logger = logging.getLogger(__name__)
_retained_registrations: list[tuple[MooncakeStoreClient, torch.Tensor]] = []
_undrained_readers = set()


def _unregister_arena(client, host) -> bool:
    try:
        client.unregister_buffer(host)
    except BaseException:
        # The SDK may still use the raw pointer after the reader is gone.
        _retained_registrations.append((client, host))
        logger.exception("Decode L3 reader could not unregister its host arena")
        return False
    return True


@dataclass(frozen=True)
class PullSettings:
    wave_pages: int = 16
    get_wave_pages: int | None = None
    get_concurrency: int = 4
    host_slots: int = 2
    slot_bytes: int = 384 << 20
    max_inflight: int = 1
    pod_max_inflight: int = 2
    wait_budget_s: float = 0.0
    bw_limit_mbps: float = 0.0  # Decimal MB/s, like FLEXKV_REMOTE_BW_LIMIT_MBPS.
    scatter_backend: str = "ce"
    cooldown_s: float = 30.0
    failure_threshold: int = 3
    window_size: int = 16
    error_rate: float = 0.5
    h2d_timeout_s: float = 30.0
    prefetch_timeout_s: float = 30.0
    compatible_namespaces: tuple[str | None, ...] = ()
    pod_lock_dir: str | None = None
    cost_model: bool = False
    min_pull_pages: int = 4
    min_commit_pages: int = 2
    slot_reserve_pages: int = 64
    probe_wave_pages: int = 16
    cold_hit_threshold: float = 0.20
    pd_rdma_bw_mbps: float = 5000.0
    min_net_gain_ms: float = 0.25
    max_decode_load: float = 0.90
    max_wedged_slots: int = 2
    max_wedged_workers: int | None = None

    def __post_init__(self):
        if not isinstance(self.cost_model, bool):
            raise ValueError("cost_model must be a boolean")
        if (
            not isinstance(self.max_wedged_slots, int)
            or isinstance(self.max_wedged_slots, bool)
            or self.max_wedged_slots < 0
        ):
            raise ValueError("max_wedged_slots must be a non-negative integer")
        if self.max_wedged_workers is not None and (
            not isinstance(self.max_wedged_workers, int)
            or isinstance(self.max_wedged_workers, bool)
            or self.max_wedged_workers < 0
        ):
            raise ValueError("max_wedged_workers must be None or a non-negative integer")
        for name in ("min_pull_pages", "min_commit_pages", "slot_reserve_pages", "probe_wave_pages"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (
            all(
                math.isfinite(value)
                for value in (
                    self.cold_hit_threshold,
                    self.max_decode_load,
                    self.pd_rdma_bw_mbps,
                    self.min_net_gain_ms,
                )
            )
            and 0 <= self.cold_hit_threshold <= 1
            and 0 < self.max_decode_load <= 1
            and self.pd_rdma_bw_mbps >= 1.0
            and self.min_net_gain_ms >= 0
        ):
            raise ValueError("Invalid Decode L3 cost model threshold or bandwidth")
        if (
            min(
                self.wave_pages,
                1 if self.get_wave_pages is None else self.get_wave_pages,
                self.host_slots,
                self.slot_bytes,
                self.max_inflight,
                self.pod_max_inflight,
                self.failure_threshold,
                self.window_size,
            )
            < 1
        ):
            raise ValueError("Pull capacities must be positive")
        if not 1 <= self.get_concurrency <= 8:
            raise ValueError("Pull get_concurrency must be in [1, 8]")
        if not isinstance(self.compatible_namespaces, (list, tuple)) or any(
            name is not None and (not isinstance(name, str) or not name) for name in self.compatible_namespaces
        ):
            raise ValueError("Expected a list of compatible namespace strings or null")
        if self.scatter_backend not in ("ce", "triton"):
            raise ValueError("Unknown FULL page scatter backend")
        if (
            not all(
                math.isfinite(v) and v >= 0
                for v in (
                    self.wait_budget_s,
                    self.bw_limit_mbps,
                    self.cooldown_s,
                    self.prefetch_timeout_s,
                    self.h2d_timeout_s,
                )
            )
            or not 0 < self.error_rate <= 1
        ):
            raise ValueError("Invalid pull timeout, bandwidth or failure rate")


class _Bucket:
    def __init__(self, rate, burst):
        self.rate = rate * 1e6
        self.burst = self.credit = burst
        self.last = time.monotonic()

    def delay(self, size):
        if not self.rate:
            return 0.0
        now = time.monotonic()
        self.credit = min(self.burst, self.credit + self.rate * (now - self.last))
        self.last = now
        if size > self.credit:
            return (size - self.credit) / self.rate
        self.credit -= size
        return 0.0


@dataclass
class _Attempt:
    slot: int
    start: int
    ready: int
    deadline: float
    target_end: int
    decode_load: float
    suffix_tokens: int = 0
    stop: bool = False
    retired: bool = False
    wait_started_at: float | None = None
    in_store: bool = False
    store_failed: bool = False
    get_done: bool = False
    fetched_pages: int = 0  # Includes completed Store hits after a hole or stop.
    adopted_pages: int = 0
    pod_fd: int | None = None
    submitted: bool = False
    event_recorded: bool = False
    copy_failed: bool = False
    h2d_fault_reported: bool = False
    cancel_copy: threading.Event = field(default_factory=threading.Event)
    h2d_deadline: float = 0.0
    copy_ms: float = 0.0
    copy_sample_bytes: int = 0
    copy_submitted_at: float = 0.0
    wedged: bool = False
    executor: ThreadPoolExecutor | None = None
    future: object = None


class DecodeL3Reader:
    """Own registered host slots and hand off verified FULL pages by (room, attempt).

    The scheduler remains the owner of GPU page allocation, radix locks and
    remote ACKs. Polling a failed attempt never implies DMA quiescence.
    """

    def __init__(
        self,
        layout: PageLayout,
        namespace: str,
        store_config,
        settings=PullSettings(),
        *,
        layout_version: str = "",
        client_factory=None,
    ):
        if not namespace or store_config.global_segment_size != 0:
            raise ValueError("Decode pull requires a versioned layout and zero-segment client")
        self.layout, self.namespace, self.settings = layout, namespace, settings
        self.layout_version = layout_version
        # Old unqualified/raw objects cannot establish their weight generation.
        # A compatible layout must have been published under this same suffix.
        aliases = settings.compatible_namespaces
        _, marker, generation = namespace.rpartition(":weights:")
        if marker:
            suffix = marker + generation
            aliases = tuple(name if name and name.endswith(suffix) else (name or "") + suffix for name in aliases)
        self.namespaces = (namespace, *aliases)
        self.slot_pages = settings.slot_bytes // layout.size
        if not self.slot_pages:
            raise ValueError("Host slot cannot hold a FULL page")
        self.cost_model = DecodeL3CostModel(settings, self.slot_pages)
        raw_get_wave = settings.wave_pages if settings.get_wave_pages is None else settings.get_wave_pages
        self.get_wave_pages = min(self.slot_pages, raw_get_wave)
        self.enabled = True
        self.closed = self.quarantined = self.stale = False
        self.quarantine_permanent = False
        self.quarantine_until = 0.0
        self._manual_disabled = False
        self._max_wedged_workers = (
            settings.max_wedged_slots if settings.max_wedged_workers is None else settings.max_wedged_workers
        )
        self._wedged_slots: set[int] = set()
        self._overflow_hosts: dict[int, torch.Tensor] = {}
        self._overflow_allocating = 0
        self._retained_overflow_slots = 0
        self._escaped_get_workers: list[tuple[ThreadPoolExecutor, list]] = []
        self._wedged_executors: set[ThreadPoolExecutor] = set()
        self.stats = Counter(
            dict.fromkeys(
                (
                    "prefetched_pages",
                    "prefetched_bytes",
                    "adopted_pages",
                    "adopted_bytes",
                    "prefetch_attempts",
                    "mm_prefetch_attempts",
                    "skip_cost_min_pages",
                    "skip_cost_slot_reserve",
                    "skip_cost_pod_pressure",
                    "skip_cost_rank_busy",
                    "skip_cost_tpot_pressure",
                    "skip_cost_low_roi",
                    "skip_cost_min_commit_pages",
                    "store_errors",
                    "store_transport_errors",
                    "store_timeouts",
                    "store_misses",
                    "store_partial_hits",
                    "breaker_trips",
                    "h2d_errors",
                    "h2d_timeouts",
                    "h2d_ms_sum",
                    "h2d_ms_max",
                    "quarantines",
                    "quarantined_private_pages",
                    "quarantine_recoveries",
                    "wedged_gets",
                    "escaped_get_workers",
                    "wedged_worker_cap_hits",
                    "overflow_slots_allocated",
                    "overflow_slot_errors",
                ),
                0,
            )
        )
        self.condition = threading.Condition()
        self.attempts = {}
        self.free = list(range(settings.host_slots))
        self.cooldown_until = 0.0
        self.consecutive_errors = Counter()
        self.outcomes = {lane: deque(maxlen=settings.window_size) for lane in ("store", "h2d")}
        self.get_budget = _Bucket(settings.bw_limit_mbps, max(self.get_wave_pages, settings.wave_pages) * layout.size)
        self.next_copy_at = 0.0  # Owned by the single H2D submission worker.
        self.pod_fds = set()
        root = Path(settings.pod_lock_dir or ("/dev/shm" if Path("/dev/shm").is_dir() else tempfile.gettempdir()))
        pod = hashlib.sha256(os.environ.get("HOSTNAME", os.uname().nodename).encode()).hexdigest()[:16]
        self.pod_paths = [root / f"flexkv-pull-{pod}-{i}.lock" for i in range(settings.pod_max_inflight)]
        self.device_name = store_config.device_name
        self.numa_node = None
        node_path = Path("/sys/class/infiniband") / self.device_name.split(",")[0] / "device/numa_node"
        if node_path.is_file():
            node = int(node_path.read_text())
            if node >= 0:
                self.numa_node = node
        self.scatter = PageScatter(
            layout,
            settings.scatter_backend,
            settings.wave_pages,
            settings.host_slots,
            self.slot_pages,
            time_copies=False,
        )
        self.get_workers = ThreadPoolExecutor(1, thread_name_prefix="decode-l3-get", initializer=self._bind_worker)
        self.copy_worker = ThreadPoolExecutor(1, thread_name_prefix="decode-l3-h2d", initializer=self._bind_worker)
        try:
            # First-touch on a NIC-local daemon. Python joins executor workers at
            # exit even if their caller has abandoned a wedged SDK registration.
            registration = Future()

            def register():
                try:
                    self._bind_worker()
                    registration.set_result(self._register_arena(client_factory, store_config))
                except BaseException as exc:
                    registration.set_exception(exc)

            threading.Thread(target=register, name="decode-l3-register", daemon=True).start()
            self.host, self.client = registration.result()
            try:
                # Initialize thread affinity and device context before the first admission.
                self.get_workers.submit(lambda: None).result()
                self.copy_worker.submit(lambda: None).result()
            except BaseException:
                self.client.shutdown_get_workers()
                _unregister_arena(self.client, self.host)
                raise
        except BaseException:
            self.get_workers.shutdown()
            self.copy_worker.shutdown()
            raise

    def _bind_worker(self):
        if self.numa_node is not None:
            from flexkv.common.numa import node_cpus, set_task_mempolicy

            cpus = node_cpus(self.numa_node) & os.sched_getaffinity(0)
            if cpus:
                os.sched_setaffinity(0, cpus)
            try:
                set_task_mempolicy(1, [self.numa_node])  # MPOL_PREFERRED
            except OSError as exc:
                logger.warning("NUMA memory policy unavailable on node %s: %s", self.numa_node, exc)
        if self.scatter.gpu:
            torch.cuda.set_device(self.scatter.device)

    def _register_arena(self, client_factory, store_config):
        host = torch.empty(
            (self.settings.host_slots, self.slot_pages, self.layout.size),
            dtype=torch.uint8,
            pin_memory=self.scatter.gpu,
        )

        if self.numa_node is not None:
            host.numpy().reshape(-1)[:: os.sysconf("SC_PAGE_SIZE")] = 0
        if isinstance(store_config, MooncakeStoreConfig):
            store_config = replace(
                store_config,
                get_concurrency=store_config.get_concurrency or self.settings.get_concurrency,
                get_recovery_lane=self._max_wedged_workers > 0,
            )
        elif hasattr(store_config, "get_concurrency") and not store_config.get_concurrency:
            store_config = replace(store_config, get_concurrency=self.settings.get_concurrency)
        client = (
            MooncakeStoreClient(store_config, read_only=True)
            if client_factory is None
            else client_factory(store_config)
        )
        try:
            client.register_buffer(host)
        except BaseException:
            client.shutdown_get_workers()
            if host.data_ptr() in getattr(client, "_registered_buffers", {}):
                _unregister_arena(client, host)
            raise
        return host, client

    def _slot_host(self, slot: int) -> torch.Tensor:
        if slot < self.settings.host_slots:
            return self.host[slot]
        return self._overflow_hosts[slot]

    def _maybe_recover_quarantine_locked(self, now: float) -> bool:
        if (
            not self.quarantined
            or self.quarantine_permanent
            or self.closed
            or self.stale
            or now < self.quarantine_until
        ):
            return False
        self.quarantined = False
        self.quarantine_until = 0.0
        self.stats["quarantine_recoveries"] += 1
        if not self._manual_disabled:
            self.enabled = True
        return True

    def _prune_escaped_workers_locked(self):
        if not self._escaped_get_workers:
            return
        still_active = []
        for executor, futures in self._escaped_get_workers:
            if all(f.done() for f in futures):
                self._wedged_executors.discard(executor)
            else:
                still_active.append((executor, futures))
        self._escaped_get_workers = still_active

    def _detach_current_get_worker_locked(self):
        old_executor = self.get_workers
        futures = [
            attempt.future
            for attempt in self.attempts.values()
            if attempt.executor is old_executor and attempt.future is not None
        ]
        old_executor.shutdown(wait=False)
        self._escaped_get_workers.append((old_executor, futures))
        self.stats["escaped_get_workers"] += 1
        self.get_workers = ThreadPoolExecutor(
            1, thread_name_prefix="decode-l3-get", initializer=self._bind_worker
        )

    def _handle_wedged_get_locked(self, job):
        if not job.store_failed:
            self.stats["store_timeouts"] += 1
            self._store_error(job, trip_breaker=True)
        elif job.executor is self.get_workers and time.monotonic() >= self.cooldown_until:
            # Keep admissions paused while the active GET worker is stuck.
            self._trip_breaker("store", count_trip=False)
        if job.wedged:
            self._prune_escaped_workers_locked()
            if (
                not self.closed
                and job.executor is self.get_workers
                and len(self._escaped_get_workers) < self._max_wedged_workers
            ):
                self._detach_current_get_worker_locked()
            return
        job.wedged = True
        self._wedged_slots.add(job.slot)
        self.stats["wedged_gets"] += 1
        if job.executor is not None:
            self._wedged_executors.add(job.executor)
        self._prune_escaped_workers_locked()
        if not self.closed and job.executor is self.get_workers:
            if len(self._escaped_get_workers) < self._max_wedged_workers:
                self._detach_current_get_worker_locked()
            else:
                self.stats["wedged_worker_cap_hits"] += 1
                logger.warning(
                    "Decode L3 wedged GET worker cap reached (%d/%d); deferring detachment",
                    len(self._escaped_get_workers),
                    self._max_wedged_workers,
                )

    def _reap_wedged_gets_locked(self, now: float):
        for job in list(self.attempts.values()):
            if job.in_store and now >= job.deadline:
                self._handle_wedged_get_locked(job)

    def _remaining_overflow_capacity_locked(self) -> int:
        if not self._wedged_slots or self.settings.max_wedged_slots <= 0:
            return 0
        target = min(len(self._wedged_slots), self.settings.max_wedged_slots)
        used = len(self._overflow_hosts) + self._overflow_allocating + self._retained_overflow_slots
        return max(0, target - used)

    def _current_get_worker_available_locked(self) -> bool:
        if self.get_workers not in self._wedged_executors:
            return True
        self._prune_escaped_workers_locked()
        if not self.closed and len(self._escaped_get_workers) < self._max_wedged_workers:
            self._detach_current_get_worker_locked()
            return True
        return False

    def _allocate_overflow_host_tensor(self) -> torch.Tensor:
        buf = torch.empty(
            (self.slot_pages, self.layout.size),
            dtype=torch.uint8,
            pin_memory=self.scatter.gpu,
        )
        if self.numa_node is not None:
            buf.numpy().reshape(-1)[:: os.sysconf("SC_PAGE_SIZE")] = 0
        return buf

    def _queue_overflow_slot_locked(self) -> None:
        if self.closed or self._overflow_allocating or not self._remaining_overflow_capacity_locked():
            return
        self._overflow_allocating = 1
        slot = self.settings.host_slots + len(self._overflow_hosts)
        try:
            threading.Thread(
                target=self._allocate_overflow_slot, args=(slot,), name="decode-l3-overflow", daemon=True
            ).start()
        except RuntimeError:
            self._overflow_allocating = 0
            self.stats["overflow_slot_errors"] += 1
            logger.exception("Decode L3 could not start overflow slot allocator")

    def _allocate_overflow_slot(self, slot: int) -> None:
        host = None
        registered = False
        published = False
        try:
            self._bind_worker()
            host = self._allocate_overflow_host_tensor()
            self.client.register_buffer(host)
            registered = True
            scatter = self.scatter
            event = torch.cuda.Event(enable_timing=False) if scatter.gpu else _HostEvent()
            fence = torch.cuda.Event() if scatter.gpu else None
            copy_start = torch.cuda.Event(enable_timing=True) if scatter.copy_starts else None
            new_rows = (
                torch.empty((slot + 1, self.slot_pages), dtype=torch.int64, pin_memory=scatter.gpu)
                if scatter.backend == "triton" else None
            )
            with self.condition:
                if self.closed:
                    return
                self._overflow_hosts[slot] = host
                scatter.events.append(event)
                scatter.fences.append(fence)
                if copy_start is not None:
                    scatter.copy_starts.append(copy_start)
                if new_rows is not None:
                    scatter.host_rows = new_rows
                self.free.append(slot)
                published = True
                self.stats["overflow_slots_allocated"] += 1
        except Exception:
            logger.warning("Decode L3 failed to initialize overflow host slot", exc_info=True)
            with self.condition:
                self.stats["overflow_slot_errors"] += 1
        finally:
            retained = False
            try:
                if not published and host is not None and (
                    registered or host.data_ptr() in getattr(self.client, "_registered_buffers", {})
                ):
                    retained = not _unregister_arena(self.client, host)
            finally:
                with self.condition:
                    self._retained_overflow_slots += int(retained)
                    self._overflow_allocating = 0
                    self.condition.notify_all()

    def accepting(self, *, count_skip=False):
        now = time.monotonic()
        if self.quarantined and not self.quarantine_permanent and now >= self.quarantine_until:
            with self.condition:
                self._maybe_recover_quarantine_locked(now)
        accepting = self.enabled and now >= self.cooldown_until
        if count_skip and not accepting:
            with self.condition:
                self.stats["skip_disabled_or_breaker"] += 1
        return accepting

    def has_free_slot_and_accepting(self):
        with self.condition:
            if not self.free:
                self._reap_wedged_gets_locked(time.monotonic())
            if not self._current_get_worker_available_locked():
                self.stats["skip_host_slots"] += 1
                return False
            if not self.accepting(count_skip=True):
                return False
            if not self.free:
                self._queue_overflow_slot_locked()
                self.stats["skip_host_slots"] += 1
                return False
            return True

    def _trip_breaker(self, lane="store", *, count_trip=True):
        self.cooldown_until = max(self.cooldown_until, time.monotonic() + self.settings.cooldown_s)
        if count_trip:
            self.stats["breaker_trips"] += 1
        self.consecutive_errors[lane] = 0
        self.outcomes[lane].clear()

    def _outcome(self, ok, lane="store"):
        # Keep lane-specific windows so healthy GETs cannot mask persistent H2D failures.
        window = self.outcomes[lane]
        window.append(not ok)
        self.consecutive_errors[lane] = 0 if ok else self.consecutive_errors[lane] + 1
        if self.consecutive_errors[lane] >= self.settings.failure_threshold or (
            len(window) == self.settings.window_size and sum(window) >= self.settings.error_rate * len(window)
        ):
            self._trip_breaker(lane)
            return True
        return False

    def _store_error(self, job, *, trip_breaker=False):
        if not job.store_failed:
            job.store_failed = True
            self.stats["store_errors"] += 1
            tripped = self._outcome(False)
            if trip_breaker and not tripped:
                self._trip_breaker("store")

    def submit_prefetch(
        self,
        room,
        attempt_id,
        token_ids,
        start_page,
        max_end_page,
        *,
        extra_key=None,
        cache_salt=None,
        scope=None,
        suffix_tokens=0,
        mm_candidate_tokens=0,
        decode_load=0.0,
    ):
        if scope is not None:
            if extra_key is not None or cache_salt:
                raise ValueError("Explicit scope cannot be combined with extra_key or cache_salt")
            if isinstance(scope, (str, bytes, bytearray)) or not isinstance(scope, Sequence):
                raise ValueError("Expected a sequence of strings for scope")
            scope = tuple(scope)
            if not all(isinstance(part, str) for part in scope):
                raise ValueError("Expected a sequence of strings for scope")
        key = (room, attempt_id)
        with self.condition:
            if not self.accepting():
                self.stats["skip_disabled_or_breaker"] += 1
                return False
            if key in self.attempts:
                return False
            if not self.free:
                self._reap_wedged_gets_locked(time.monotonic())
            if not self._current_get_worker_available_locked():
                self.stats["skip_host_slots"] += 1
                return False
            if not self.free:
                self._queue_overflow_slot_locked()
                self.stats["skip_host_slots"] += 1
                return False
            end = min(max_end_page, len(token_ids) // PAGE, start_page + self.slot_pages)
            if not 0 <= start_page < end:
                self.stats["skip_empty_range"] += 1
                return False
            pages = end - start_page
            mm_candidate_tokens = min(max(0, mm_candidate_tokens), pages * PAGE)
            effective_free = min(len(self.free), self.settings.host_slots)
            admit, reason = self.cost_model.evaluate_admission(
                pages,
                self.layout.size,
                effective_free,
                self.settings.host_slots,
                len(self.pod_fds),
                self.settings.max_inflight,
                decode_load=decode_load,
                suffix_tokens=suffix_tokens,
                mm_candidate_tokens=mm_candidate_tokens,
                pod_busy=self._pod_busy_slots() if self.settings.cost_model else 0,
                pod_max_inflight=self.settings.pod_max_inflight,
            )
            if not admit:
                self.stats[reason] += 1
                return False
            # The session can resize or rewrite its prompt while GET is pending.
            token_snapshot = np.array(token_ids[: end * PAGE], dtype=np.int64, copy=True)
            slot = self.free.pop()
            self.stats["prefetch_attempts"] += 1
            if mm_candidate_tokens:
                self.stats["mm_prefetch_attempts"] += 1
            executor = self.get_workers
            job = _Attempt(
                slot=slot,
                start=start_page,
                ready=start_page,
                target_end=end,
                deadline=time.monotonic() + self.settings.prefetch_timeout_s,
                decode_load=decode_load,
                suffix_tokens=suffix_tokens,
                executor=executor,
            )
            self.attempts[key] = job
            job.future = executor.submit(self._prefetch, key, job, token_snapshot, extra_key, cache_salt, scope)
            return True

    def _prefetch(self, key, job, token_snapshot, extra_key, salt, scope):
        size = self.layout.size
        end = job.target_end
        observed_end = None
        search_completed = False
        base = self._slot_host(job.slot).data_ptr()
        try:
            for model_namespace in self.namespaces:
                if job.stop:
                    return
                if time.monotonic() >= job.deadline:
                    raise TimeoutError("Store prefetch expired")
                # Each namespace has its own cumulative hash from token zero.
                # A caller-supplied scope is already encoded, without the model namespace.
                components = (
                    cache_namespace(model_namespace, extra_key, salt)
                    if scope is None
                    else join_namespace(model_namespace, scope)
                )
                hashes = gen_hashes(token_snapshot, PAGE, namespace_hasher(components))
                namespace_start = job.ready
                while job.ready < end:
                    start = job.ready
                    with self.condition:
                        if job.stop:
                            return
                        wave = self.cost_model.select_get_wave_pages(self.get_wave_pages, start - namespace_start)
                        stop = min(end, start + wave)
                        while not job.stop:
                            remaining = job.deadline - time.monotonic()
                            if remaining <= 0:
                                raise TimeoutError("Store prefetch expired")
                            delay = self.get_budget.delay((stop - start) * size)
                            if not delay:
                                break
                            self.stats["get_bandwidth_waits"] += 1
                            self.condition.wait(min(delay, remaining))
                        if job.stop:
                            return
                        job.in_store = True
                    keys = build_keys_batch(hashes[start:stop], PoolKind.KV, layout_version=self.layout_version)
                    ptrs = [base + (i - job.start) * size for i in range(start, stop)]
                    started = time.monotonic()
                    if hasattr(type(self.client), "batch_get_with_errors"):
                        ok, had_transport_error = self.client.batch_get_with_errors(keys, ptrs, [size] * len(keys))
                    else:
                        ok = self.client.batch_get(keys, ptrs, [size] * len(keys))
                        had_transport_error = False
                    elapsed = time.monotonic() - started
                    if len(ok) != len(keys):
                        raise ValueError("Wrong Store GET result count")
                    count = next((i for i, hit in enumerate(ok) if not hit), len(keys))
                    with self.condition:
                        job.in_store = False
                        if self.settings.cost_model:
                            transfer_hits = sum(ok)
                            job.fetched_pages += transfer_hits
                            self.cost_model.observe_store_wave(
                                len(keys) * size, count, len(keys), elapsed, transfer_hit_pages=transfer_hits
                            )
                        if time.monotonic() >= job.deadline:
                            self.stats["discarded_late_waves"] += 1
                            raise TimeoutError("Late Store GET completion")
                        # A probe may finish after admission stopped waiting. Its result
                        # still trains discovery, but can no longer extend the handoff.
                        observed_end = start + count
                        if job.stop:
                            if had_transport_error:
                                self.stats["store_transport_errors"] += 1
                                self._store_error(job)
                            return
                        job.ready += count
                        self.stats["prefetched_pages"] += count
                        self.stats["prefetched_bytes"] += count * size
                        if had_transport_error:
                            self.stats["store_transport_errors"] += 1
                            self._store_error(job)
                        self.condition.notify_all()
                    if had_transport_error or count < len(keys):
                        break
                if job.store_failed or job.ready == end:
                    break
            search_completed = not job.store_failed
            with self.condition:
                if not job.store_failed:
                    self._outcome(True)
                    if job.ready < end:
                        self.stats["store_misses" if job.ready == job.start else "store_partial_hits"] += 1
        except Exception:
            logger.exception("Decode L3 prefetch failed for %s", key)
            with self.condition:
                self._store_error(job)
        finally:
            with self.condition:
                if self.settings.cost_model and observed_end is not None and not job.store_failed:
                    hit_pages = observed_end - job.start
                    if hit_pages > 0 or search_completed:
                        self.cost_model.observe_attempt_result(hit_pages, end - job.start)
                job.in_store = False
                job.get_done = True
                if job.wedged:
                    self._wedged_slots.discard(job.slot)
                    if job.executor is not None and not any(
                        a.wedged and not a.get_done and a.executor is job.executor
                        for a in self.attempts.values()
                    ):
                        self._wedged_executors.discard(job.executor)
                self._prune_escaped_workers_locked()
                if job.stop and self.settings.cost_model:
                    self.cost_model.observe_adoption(job.adopted_pages, job.fetched_pages)
                if job.retired:
                    self._recycle(key, job)
                self.condition.notify_all()

    def should_wait_for_prefetch(self, room, attempt_id, *, decode_load=None):
        """Spend an optional admission budget across scheduler ticks, before allocation."""
        if not self.settings.wait_budget_s:
            return False
        with self.condition:
            job = self.attempts.get((room, attempt_id))
            if job is None or job.stop or job.get_done:
                return False
            now = time.monotonic()
            if job.wait_started_at is None:
                job.wait_started_at = now
            budget = self.settings.wait_budget_s
            if self.settings.cost_model:
                budget = self.cost_model.compute_wait_budget_s(
                    job, self.layout.size, len(self.pod_fds), self.settings.max_inflight, decode_load
                )
            return now < min(job.deadline, job.wait_started_at + budget)

    def ready_end(self, room, attempt_id, start_page, max_end_page, wait_budget_s=None):
        with self.condition:
            job = self.attempts.get((room, attempt_id))
            if not self.enabled or job is None or job.stop or start_page < job.start:
                return start_page
            budget = self.settings.wait_budget_s if wait_budget_s is None else wait_budget_s
            if budget > 0 and not job.get_done and job.ready < max_end_page:
                self.condition.wait_for(lambda: job.ready >= max_end_page or job.get_done or job.stop, budget)
            if job.stop or not self.enabled or job.ready <= start_page:
                self.stats["skip_no_ready_prefix"] += 1
                return start_page
            return max(start_page, min(max_end_page, job.ready))

    @staticmethod
    def _try_pod_slot(path):
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _pod_busy_slots(self):
        busy = 0
        for path in self.pod_paths:
            try:
                fd = self._try_pod_slot(path)
            except OSError:
                logger.exception("Cannot probe Decode pull Pod slot")
                return len(self.pod_paths)
            if fd is None:
                busy += 1
            else:
                os.close(fd)  # Release the probe immediately. Only a commit holds a slot.
        return busy

    def _take_pod_slot(self):
        for path in self.pod_paths:
            fd = self._try_pod_slot(path)
            if fd is not None:
                return fd
        return None

    def _release_pod_slot(self, job):
        if job.pod_fd is not None:
            self.pod_fds.remove(job.pod_fd)
            os.close(job.pod_fd)
            job.pod_fd = None

    def _take_commit_slot(self, key, job):
        deadline = time.monotonic() + 0.0015
        while True:
            if len(self.pod_fds) >= self.settings.max_inflight:
                self.stats["skip_rank_limit"] += 1
                return None
            try:
                fd = self._take_pod_slot()
            except OSError:
                logger.exception("Cannot acquire Decode pull Pod slot")
                break
            if fd is not None:
                return fd
            remaining = deadline - time.monotonic()
            if not self.settings.cost_model or remaining <= 0:
                break
            # The Pod slot can be released by another process. Let local GET,
            # cancellation and drain progress while waiting between probes.
            self.condition.wait(min(0.0002, remaining))
            if job.stop or not self.enabled or self.attempts.get(key) is not job:
                return None
            if time.monotonic() >= deadline:
                break
        self.stats["skip_pod_limit"] += 1
        return None

    def _stop_prefetch(self, job, adopted_pages=0):
        # The later of stop and GET completion knows the final transfer and commit
        # counts. Both transitions run under the condition and occur once per job.
        if not job.stop:
            job.stop = True
            job.adopted_pages = adopted_pages
            if job.get_done and self.settings.cost_model:
                self.cost_model.observe_adoption(adopted_pages, job.fetched_pages)
            self.condition.notify_all()

    def allocation_fence(self, room, attempt_id, stream):
        job = self.attempts[(room, attempt_id)]
        fence = self.scatter.fences[job.slot]
        if fence is not None:
            try:
                fence.record(stream)
            except RuntimeError:
                logger.exception("Cannot fence Decode allocation before H2D")
                with self.condition:
                    self.stats["skip_allocator_fence"] += 1
                    self._h2d_error(job)
                return None
        return fence

    def commit_h2d(self, room, attempt_id, start_page, dst_full_pages, *, fence_event=None):
        key = (room, attempt_id)
        with self.condition:
            job = self.attempts.get(key)
            count = len(dst_full_pages)
            if (
                job is None
                or job.stop
                or not self.enabled
                or (self.scatter.gpu and fence_event is None)
                or not job.start <= start_page <= start_page + count <= job.ready
            ):
                return False
            if self.settings.cost_model and count < self.settings.min_commit_pages:
                self.stats["skip_cost_min_commit_pages"] += 1
                return False
            if not count:
                return False
            fd = self._take_commit_slot(key, job)
            if fd is None:
                return False
            job.pod_fd = fd
            self.pod_fds.add(fd)
            source = self._slot_host(job.slot)[start_page - job.start : start_page - job.start + count]
            submitted_at = time.monotonic()
            if self.settings.cost_model:
                job.copy_sample_bytes = source.nbytes
                job.copy_submitted_at = submitted_at
            job.h2d_deadline = submitted_at + self.settings.h2d_timeout_s
            try:
                self.copy_worker.submit(self._copy, job, source, dst_full_pages, fence_event)
            except RuntimeError:
                # The prestarted executor rejected this submission, so no DMA can reference the pages.
                self._stop_prefetch(job)
                self._release_pod_slot(job)
                self.stats["skip_copy_submission"] += 1
                self._h2d_error(job)
                return False
            job.submitted = True
            self._stop_prefetch(job, count)
            self.stats["adopted_pages"] += count
            self.stats["adopted_bytes"] += count * self.layout.size
            return True

    def _copy(self, job, source, dst, fence):
        start = time.monotonic()
        try:
            with self.scatter.context():
                complete = self.scatter.copy(job.slot, source, dst, fence, lambda n: self._admit_copy_wave(job, n))
                if not complete:
                    with self.condition:
                        if job.cancel_copy.is_set():
                            job.copy_failed = True
                        else:
                            self._h2d_error(job, timeout=time.monotonic() >= job.h2d_deadline)
        except Exception:
            with self.condition:
                self._h2d_error(job)
            logger.exception("Decode FULL page scatter failed")
        finally:
            try:
                if self.scatter.gpu:
                    self.scatter.events[job.slot].record(self.scatter.stream)
                with self.condition:
                    now = time.monotonic()
                    if now >= job.h2d_deadline and not job.cancel_copy.is_set():
                        self._h2d_error(job, timeout=True)
                    job.copy_ms = (now - start) * 1000
                    job.event_recorded = True
            except Exception:
                with self.condition:
                    self._h2d_error(job)
                logger.exception("Cannot fence Decode H2D; holding destination pages")

    def _h2d_error(self, job, *, timeout=False):
        job.copy_failed = True
        if not job.h2d_fault_reported:
            job.h2d_fault_reported = True
            self.stats["h2d_timeouts" if timeout else "h2d_errors"] += 1
            self._outcome(False, "h2d")

    def _admit_copy_wave(self, job, nbytes):
        rate = self.settings.bw_limit_mbps * 1e6
        now = time.monotonic()
        if rate and self.next_copy_at > now:
            job.cancel_copy.wait(max(0, min(self.next_copy_at, job.h2d_deadline) - now))
        now = time.monotonic()
        if job.cancel_copy.is_set() or now >= job.h2d_deadline:
            return False
        if rate:
            self.next_copy_at = now + nbytes / rate
        return True

    def poll_h2d(self, room, attempt_id):
        with self.condition:
            job = self.attempts.get((room, attempt_id))
            if job is None or not job.submitted or job.copy_failed or job.cancel_copy.is_set():
                return "FAILED"
            try:
                ready = self._copy_event_ready(job)
            except Exception:
                self._h2d_error(job)
                return "FAILED"
            if ready:
                if job.copy_sample_bytes:
                    if self.scatter.copy_starts:
                        try:
                            elapsed = self.scatter.copy_starts[job.slot].elapsed_time(self.scatter.events[job.slot])
                        except RuntimeError:
                            elapsed = 0.0
                    else:
                        elapsed = max(0.05, (time.monotonic() - job.copy_submitted_at) * 1000.0)
                    self.cost_model.observe_h2d_copy(job.copy_sample_bytes, elapsed)
                    job.copy_sample_bytes = 0
                return "READY"
            if time.monotonic() >= job.h2d_deadline:
                self._h2d_error(job, timeout=True)
                job.cancel_copy.set()
                return "FAILED"
            return "PENDING"

    def _copy_event_ready(self, job):
        if not job.event_recorded or not self.scatter.events[job.slot].query():
            return False
        if self.settings.cost_model:
            # Admission measures live H2D occupancy. Remote ACK and an outstanding
            # Store GET may still hold this attempt and host slot after local DMA.
            self._release_pod_slot(job)
        return True

    def finish(self, room, attempt_id, forward_stream):
        key = (room, attempt_id)
        with self.condition:
            job = self.attempts[key]
            if forward_stream is not None:
                try:
                    forward_stream.wait_event(self.scatter.events[job.slot])
                except Exception:
                    self._h2d_error(job)
                    raise
            self._outcome(True, "h2d")
            elapsed = job.copy_ms  # Worker wall time, including wave pacing.
            self.stats["h2d_ms_sum"] += elapsed
            self.stats["h2d_ms_max"] = max(self.stats["h2d_ms_max"], elapsed)
            job.retired = True
            self._recycle(key, job)

    def _h2d_drained(self, job):
        if not job.submitted:
            return True
        try:
            return self._copy_event_ready(job)
        except Exception:
            self._h2d_error(job)
            return False

    def _recycle(self, key, job):
        h2d_drained = self._h2d_drained(job)
        if h2d_drained:
            # Release the pod-wide H2D flock as soon as local H2D finishes;
            # never hold a cross-rank flock waiting on a wedged remote GET.
            self._release_pod_slot(job)
        if not h2d_drained or not job.get_done:
            return False
        del self.attempts[key]
        self._wedged_slots.discard(job.slot)
        self.free.append(job.slot)
        return True

    def poll_local_resources(self):
        # Also runs after remote quarantine. Only local DMA can own this arena.
        if not self.attempts and not self.quarantined and not self._escaped_get_workers:
            return
        with self.condition:
            if self.closed:
                return
            now = time.monotonic()
            if self.quarantined and not self.quarantine_permanent:
                self._maybe_recover_quarantine_locked(now)
            self._prune_escaped_workers_locked()
            for key, job in list(self.attempts.items()):
                if job.in_store and now >= job.deadline:
                    self._handle_wedged_get_locked(job)
                if job.retired:
                    self._recycle(key, job)
                elif job.wedged and job.pod_fd is not None and self._h2d_drained(job):
                    self._release_pod_slot(job)

    def cancel_prefetch(self, room, attempt_id):
        with self.condition:
            job = self.attempts.get((room, attempt_id))
            if job is not None and job.submitted:
                raise RuntimeError("Submitted H2D requires GPU drain tracking")
            self.cancel_and_poll_quiescent(room, attempt_id)

    def cancel_and_poll_quiescent(self, room, attempt_id, *, gpu_only=False):
        """Poll destination ownership; a pending GET can only reference its host slot."""
        key = (room, attempt_id)
        with self.condition:
            job = self.attempts.get(key)
            if job is None:
                return True
            job.retired = True
            self._stop_prefetch(job)
            job.cancel_copy.set()
            if job.in_store and time.monotonic() >= job.deadline:
                self._handle_wedged_get_locked(job)
            if gpu_only and not job.get_done:
                drained = self._h2d_drained(job)
                if drained:
                    self._release_pod_slot(job)
                return drained
            return self._recycle(key, job)

    def invalidate_namespace(self):
        """In-place weight changes invalidate this deployment's stored pages."""
        with self.condition:
            self.stale = True
            self.set_enabled(False)

    def quarantine(self, pages=0, *, cooldown_s: float | None = None):
        if cooldown_s is not None and (
            isinstance(cooldown_s, bool)
            or not isinstance(cooldown_s, (int, float))
            or not math.isfinite(cooldown_s)
            or cooldown_s < 0
        ):
            raise ValueError("Invalid quarantine cooldown")
        with self.condition:
            self.stats["quarantines"] += 1
            self.stats["quarantined_private_pages"] += pages
            self.quarantined = True
            if cooldown_s is None:
                self.quarantine_permanent = True
                self.quarantine_until = 0.0
            elif not self.quarantine_permanent:
                until = time.monotonic() + float(cooldown_s)
                self.quarantine_until = max(self.quarantine_until, until)
                self.cooldown_until = max(self.cooldown_until, self.quarantine_until)
            self.enabled = False
            for job in self.attempts.values():
                self._stop_prefetch(job)

    def set_enabled(self, enabled):
        with self.condition:
            if enabled:
                if self.closed or self.stale:
                    return False
                if self.quarantined:
                    if self.quarantine_permanent or time.monotonic() < self.quarantine_until:
                        return False
                    self.quarantined = False
                    self.quarantine_until = 0.0
                    self.stats["quarantine_recoveries"] += 1
                self._manual_disabled = False
                self.enabled = True
                return True
            self._manual_disabled = True
            self.enabled = False
            for job in self.attempts.values():
                self._stop_prefetch(job)
            return True

    def snapshot(self):
        with self.condition:
            now = time.monotonic()
            if self.quarantined and not self.quarantine_permanent:
                self._maybe_recover_quarantine_locked(now)
            self._prune_escaped_workers_locked()
            quarantine_remaining = (
                0.0
                if not self.quarantined or self.quarantine_permanent
                else max(0.0, self.quarantine_until - now)
            )
            return dict(
                self.stats,
                enabled=self.enabled,
                quarantined=self.quarantined,
                quarantine_permanent=self.quarantine_permanent,
                quarantine_remaining_s=quarantine_remaining,
                stale_namespace=self.stale,
                cooldown_remaining_s=max(0, self.cooldown_until - now),
                namespace=self.namespace,
                device_name=self.device_name,
                numa_node=self.numa_node,
                host_bytes=self.host.nbytes + sum(buf.nbytes for buf in self._overflow_hosts.values()),
                active_h2d=len(self.pod_fds),
                active_attempts=len(self.attempts),
                wedged_slots=len(self._wedged_slots),
                overflow_slots=len(self._overflow_hosts),
                retained_overflow_slots=self._retained_overflow_slots,
                active_escaped_get_workers=len(self._escaped_get_workers),
                scatter_backend=self.scatter.copy_method,
                requested_scatter_backend=self.settings.scatter_backend,
                get_wave_pages=self.get_wave_pages,
                h2d_wave_pages=self.settings.wave_pages,
                get_concurrency=self.settings.get_concurrency,
                cost_model=self.cost_model.snapshot(),
                h2d_timing="worker_wall",
            )

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.set_enabled(False)
            for job in self.attempts.values():
                job.cancel_copy.set()
        # The synchronous SDK and stream fences cannot be interrupted safely.
        # A finalizer holds the client, MR and streams until outstanding users drain.
        cleanup = threading.Thread(target=self._close_after_drain, name="decode-l3-close", daemon=True)
        cleanup.start()
        cleanup.join(timeout=0.25)
        if cleanup.is_alive():
            logger.warning("Decode L3 close deferred until outstanding transfers or registrations drain")

    def _close_after_drain(self):
        # Local DMA owns the Pod flock. Drain it independently of remote
        # GET and MR registration, which may never return from the SDK.
        self.copy_worker.shutdown(wait=True)
        if self.scatter.gpu:
            try:
                with self.scatter.context():
                    self.scatter.stream.synchronize()
            except Exception:
                _undrained_readers.add(self)
                logger.exception("Decode L3 H2D drain failed; retaining the arenas and active Pod locks")
                with self.condition:
                    for job in self.attempts.values():
                        if self._h2d_drained(job):
                            self._release_pod_slot(job)
                return
        with self.condition:
            for job in self.attempts.values():
                self._release_pod_slot(job)
            self.condition.wait_for(lambda: self._overflow_allocating == 0)
            current_get = self.get_workers
            escaped = [executor for executor, _ in self._escaped_get_workers]
        current_get.shutdown(wait=True)
        for executor in escaped:
            executor.shutdown(wait=True)
        self.client.shutdown_get_workers()
        with self.condition:
            overflow_hosts = list(self._overflow_hosts.values())
            self._overflow_hosts.clear()
        try:
            _unregister_arena(self.client, self.host)
            for extra_host in overflow_hosts:
                _unregister_arena(self.client, extra_host)
        finally:
            with self.condition:
                self.attempts.clear()
                self._escaped_get_workers.clear()
                self._wedged_slots.clear()
                self._wedged_executors.clear()
