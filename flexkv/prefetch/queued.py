"""Nonblocking prefetch submission and state published by the task owner."""

from dataclasses import dataclass, field, replace
import logging
import os
from queue import Full
import threading
from threading import Lock
import time
from types import MappingProxyType
from typing import Mapping, NamedTuple, Optional, Tuple

import numpy as np

from .recs import StorageRuntimeMetrics
from .types import PrefetchOptions


logger = logging.getLogger(__name__)


@dataclass
class BootstrapQuery:
    """In-process receipt. Only the query worker publishes the final remote match."""

    read_budget_s: float
    matched_tokens: Optional[int] = None
    no_load_needed: bool = False


@dataclass(frozen=True)
class QueuedPrefetchRequest:
    job_id: int
    rid: str
    token_ids: np.ndarray
    options: PrefetchOptions
    namespace: Optional[Tuple[str, ...]] = None
    created_at: float = field(default_factory=time.monotonic)
    prepared_prefix: object = None
    bootstrap_query: Optional[BootstrapQuery] = None

    @property
    def deadline(self):
        candidate_tokens = max(0, len(self.token_ids) - self.options.candidate_start_token)
        return self.created_at + self.options.budget(candidate_tokens)


class QueuedPrefetchResult(NamedTuple):
    queried_tokens: int
    # Zero for partial results. Their spans still count towards L3 attribution.
    completed_prefix_end: int
    l3_loaded_spans: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class QueuedJobProgress:
    total_tokens: int
    start: int
    target: Optional[int]
    committed: int
    inflight_bytes: int
    remaining_bytes: int
    read_started_at: Optional[float]
    created_at: float
    query_pending: bool = False
    stalled_since: Optional[float] = None
    stopping: bool = False
    candidate_start: int = 0
    local_h2d_bytes: int = 0
    inflight_started_at: Optional[float] = None
    inflight_chunk_bytes: int = 0
    checkpoints: Tuple[int, ...] = ()
    block_size: int = 256
    min_load_tokens: int = 0
    cursor_tokens: int = 0
    swa_aware: bool = False
    ahead_inflight_bytes: Optional[int] = None
    fallback: bool = False


@dataclass(frozen=True)
class QueuedPrefetchState:
    epoch: Tuple[str, int]
    available_sessions: int
    pending: frozenset[int]
    ready: Mapping[int, QueuedPrefetchResult]
    reading: Mapping[int, Tuple[float, int]] = field(default_factory=dict)
    query_p90_s: Optional[float] = None
    formal_query_backlog: bool = False
    jobs_progress: Mapping[int, QueuedJobProgress] = field(default_factory=dict)
    storage_metrics: StorageRuntimeMetrics = field(default_factory=StorageRuntimeMetrics)
    circuit_open: bool = False


class QueuedPrefetch:
    def __init__(self, runtime, coordinator):
        self._runtime = runtime
        self._coordinator = coordinator
        self._handles = {}
        self._dispatch_lock = Lock()
        self._dispatching = set()
        self._generation = 0
        self._published_revision = None
        self._published_circuit_open = None
        self._state = None
        options = getattr(getattr(coordinator.backend, "engine", None), "_prefetch_options", None)
        default_limit = 4 if getattr(options, "policy", None) == "dynamic_etc" else 1
        self.formal_query_backlog_limit = int(os.getenv("FLEXKV_PREFETCH_FORMAL_QUERY_BACKLOG_LIMIT", str(default_limit)))
        if self.formal_query_backlog_limit < 0:
            raise ValueError("FLEXKV_PREFETCH_FORMAL_QUERY_BACKLOG_LIMIT must be nonnegative")
        self.batch_limit = coordinator.max_batch_graphs
        coordinator.separate_result_budget()
        self.publish()

    @property
    def state(self):
        if self._runtime.stopping or self._runtime.error is not None:
            raise RuntimeError(
                "FlexKV queued prefetch runtime stopped"
            ) from self._runtime.error
        return self._state

    def submit(self, requests, releases, *, seal_jobs=(), cap_targets=()):
        """Enqueue one batch, or return None when the task inbox is full."""
        generation = self._generation
        inbox = getattr(self._runtime, "commands", None)
        if inbox is not None and inbox.full():
            return None
        requests, releases = tuple(requests), tuple(releases)
        seal_jobs, cap_targets = tuple(seal_jobs), tuple(cap_targets)
        if threading.current_thread() is not threading.main_thread():
            for req in requests:
                prefix = req.prepared_prefix
                if prefix is not None and hasattr(prefix, 'sequence'):
                    prefix.sequence()
        try:
            if any(req.bootstrap_query is not None for req in requests):
                return self._submit_bootstrap(
                    requests, releases, seal_jobs, cap_targets, generation
                )
            submit_bg = getattr(self._runtime, "submit_background", self._runtime.submit)
            return submit_bg(
                self._apply, requests, releases, None, seal_jobs, cap_targets, generation
            )
        except Full:
            return None

    def _submit_bootstrap(self, requests, releases, seal_jobs, cap_targets, generation):
        # Start exists from the submitting thread. An earlier L2 command may
        # still own the runtime; the result is visible even before _apply runs.
        backend = self._coordinator.backend
        contexts = {}
        claimed_ids = set()

        def dispatch():
            for req in requests:
                if req.bootstrap_query is None or req.deadline <= time.monotonic():
                    continue
                with self._dispatch_lock:
                    state = self._state
                    if (
                        (req.options.fallback_on_timeout or req.options.policy == "dynamic_etc")
                        and getattr(state, "circuit_open", False)
                    ):
                        continue
                    if (
                        req.job_id in self._dispatching or req.job_id in state.pending
                        or req.job_id in state.ready
                    ):
                        continue
                    self._dispatching.add(req.job_id)
                    claimed_ids.add(req.job_id)
                try:
                    req.options.validate()
                    contexts[req.job_id] = backend.begin(
                        req.token_ids, req.namespace, 0, req.options,
                        prepared_prefix=req.prepared_prefix,
                        bootstrap_query=req.bootstrap_query,
                    )
                except Exception as exc:
                    contexts[req.job_id] = exc

        def discard_unclaimed(_):
            # Capacity, expiry, reset or runtime shutdown can prevent adoption.
            for ctx in contexts.values():
                if not isinstance(ctx, Exception):
                    backend.cancel_query(ctx)
            with self._dispatch_lock:
                self._dispatching.difference_update(claimed_ids)

        submit_setup = getattr(
            self._runtime, "submit_background_with_setup", self._runtime.submit_with_setup
        )
        future = submit_setup(
            dispatch, self._apply, requests, releases, contexts, seal_jobs, cap_targets, generation
        )
        future.add_done_callback(discard_unclaimed)
        return future

    def reset(self):
        self._runtime.call(self._reset)

    def _reset(self):
        self._generation += 1
        self._apply((), tuple(self._handles))

    def _apply(self, requests, releases, contexts=None, seal_jobs=(), cap_targets=(), generation=None):
        # Runs only on the TaskRuntime owner, like tick and the DMA callbacks.
        # Foreground reset can overtake queued prefetch commands.
        if generation is not None and generation != self._generation:
            return frozenset()
        coordinator = self._coordinator
        for job_id, cap in cap_targets:
            entry = self._handles.get(job_id)
            if entry is not None:
                coordinator.cap_target(entry[0], cap)
        for job_id in seal_jobs:
            entry = self._handles.get(job_id)
            if entry is not None:
                coordinator.seal_fallback(entry[0])
        for job_id in releases:
            entry = self._handles.pop(job_id, None)
            if entry is not None:
                coordinator.release(entry[0])
        coordinator.reap()
        considered = []
        for req in requests:
            if req.job_id in self._handles:
                considered.append(req.job_id)
                continue
            remaining = req.deadline - time.monotonic()
            if remaining <= 0:
                considered.append(req.job_id)
                continue
            if not coordinator.available_sessions():
                break
            considered.append(req.job_id)
            try:
                ctx = contexts.get(req.job_id) if contexts is not None else None
                if isinstance(ctx, Exception):
                    raise ctx
                handle = coordinator.start(
                    req.token_ids,
                    replace(req.options, timeout_budget_s=remaining),
                    req.namespace,
                    **({"prepared_prefix": req.prepared_prefix}
                       if req.prepared_prefix is not None else {}),
                    **({"bootstrap_query": req.bootstrap_query}
                       if req.bootstrap_query is not None else {}),
                    **({"query_context": ctx} if ctx is not None else {}),
                )
                if ctx is not None:
                    contexts.pop(req.job_id)
                    ctx.future.add_done_callback(lambda _: self._runtime.notify())
            except Exception as exc:
                logger.warning("[FlexKV] queued prefetch admission failed: %s", exc)
                continue
            self._handles[req.job_id] = (handle, len(req.token_ids))
        self.publish()
        return frozenset(considered)

    @staticmethod
    def _p90(samples):
        if len(samples) < 4:
            return None
        ordered = sorted(samples)
        return ordered[(9 * len(ordered) - 1) // 10]

    def publish(self):
        """Publish an immutable view when the owner changes session state."""
        coordinator = self._coordinator
        now = float(coordinator.clock())
        circuit_open = bool(
            not getattr(coordinator, "_breaker_shadow", False)
            and getattr(coordinator, "is_circuit_open", lambda _now=None: False)(now)
        )
        epoch = (coordinator.epoch, self._generation)
        revision = (epoch, coordinator.session_revision)
        if (
            revision == self._published_revision
            and circuit_open == getattr(self, "_published_circuit_open", None)
        ):
            return
        pending, ready, reading, jobs_progress = set(), {}, {}, {}
        formal_queries = 0
        read_p90 = self._p90(coordinator.read_latency)
        block_size = getattr(coordinator.backend, "block_size", 1)
        block_bytes = getattr(coordinator.backend, "block_bytes", block_size)
        submitted_bytes = 0
        last_read_prefix = {} if coordinator.chunk_reads else None
        for graph_id in coordinator.chunk_reads:
            owner = coordinator.graphs[graph_id]
            chunk = owner.chunks[graph_id]
            if not chunk.done:
                submitted_bytes += chunk.nbytes
                last_read_prefix[owner.handle] = submitted_bytes
        for job_id, (handle, queried_tokens) in tuple(self._handles.items()):
            session = coordinator.sessions.get(handle)
            if session is None or session.released or session.discard_result:
                del self._handles[job_id]
            elif session.terminal_at is None:
                pending.add(job_id)
                future = getattr(session.context, "future", None)
                scanning = future is not None and not future.done()
                if session.bootstrap_query is None and scanning and session.reason is None:
                    formal_queries += 1
                start = session.start if session.target is not None else session.options.candidate_start_token
                committed = max(start, coordinator.backend.result_end(session.context, session.committed))
                inflight_bytes = 0
                active_read_bytes = 0
                stalled_since = None
                inflight_started_at = None
                inflight_chunk_bytes = 0
                for graph_id, chunk in session.chunks.items():
                    inflight_bytes += chunk.nbytes
                    read = coordinator.chunk_reads[graph_id]
                    if not chunk.done:
                        active_read_bytes += chunk.nbytes
                        if inflight_started_at is None:
                            inflight_started_at = read.submitted_at
                            inflight_chunk_bytes = chunk.nbytes
                        if read.stalled and stalled_since is None:
                            stalled_since = read.submitted_at
                # The prefix through our last unfinished read includes all of
                # our own active reads. A new read would go at the tail.
                ahead = (last_read_prefix[handle] - active_read_bytes
                         if active_read_bytes else submitted_bytes)
                remaining_bytes = inflight_bytes + self._unsubmitted_bytes(coordinator, session)
                candidate_start = session.options.candidate_start_token
                local_h2d_bytes = max(0, committed - max(start, candidate_start)) // block_size * block_bytes
                context = session.context
                lock = getattr(context, "query_lock", None)
                if lock is not None:
                    with lock:
                        checkpoints = tuple(context.checkpoints)
                else:
                    checkpoints = tuple(getattr(context, "checkpoints", ()))
                jobs_progress[job_id] = QueuedJobProgress(
                    queried_tokens, start, session.target, committed, inflight_bytes,
                    remaining_bytes, session.read_started_at, session.created,
                    session.target is None or scanning, stalled_since,
                    session.reason not in (None, "complete"),
                    candidate_start, local_h2d_bytes, inflight_started_at, inflight_chunk_bytes,
                    checkpoints, block_size, session.options.min_load_tokens, session.cursor,
                    getattr(context, "swa_aware", False) or getattr(context, "mamba_aware", False),
                    ahead, session.fallback,
                )
                if session.fallback and committed > start:
                    ready[job_id] = QueuedPrefetchResult(queried_tokens, 0, ((start, committed),))
                if (session.read_started_at is not None and session.reason in (None, "complete")
                        and session.committed < session.target and stalled_since is None):
                    ready_at = (
                        now + remaining_bytes / coordinator.storage.bw_eff_bps
                        if read_p90 is None else session.read_started_at + read_p90
                    )
                    reading[job_id] = (
                        ready_at,
                        session.target - session.start,
                    )
            else:
                snapshot = coordinator.snapshot(handle)
                if snapshot.lease_valid and snapshot.l3_loaded_spans:
                    ready[job_id] = QueuedPrefetchResult(
                        queried_tokens,
                        snapshot.reusable_prefix_end_token
                        if snapshot.outcome == "complete" else 0,
                        snapshot.l3_loaded_spans,
                    )
        query_p90 = self._p90(coordinator.query_latency)
        self._state = QueuedPrefetchState(
            epoch,
            coordinator.available_sessions(),
            frozenset(pending),
            MappingProxyType(ready),
            MappingProxyType(reading),
            query_p90,
            formal_queries > self.formal_query_backlog_limit,
            MappingProxyType(jobs_progress),
            coordinator.storage.metrics(
                snapshot_risk=True,
                reserved_bytes=coordinator.reserved_bytes,
                query_p90_s=query_p90 if query_p90 is not None else max(coordinator.query_latency, default=None),
                stalled_chunks=coordinator.stalled_chunks,
                full_fetch_sessions=coordinator.full_fetch_sessions,
                partial_fetch_sessions=coordinator.partial_fetch_sessions,
                partial_fetch_saved_tokens=coordinator.partial_fetch_saved_tokens,
                fallback_sessions=coordinator.fallback_sessions,
                deadline_sessions=coordinator.deadline_sessions,
                max_reserved_bytes=coordinator.max_reserved_bytes,
                circuit_open=circuit_open,
                circuit_open_sessions=getattr(coordinator, "circuit_open_sessions", 0),
                circuit_shadow_sessions=getattr(coordinator, "circuit_shadow_sessions", 0),
            ),
            circuit_open,
        )
        self._published_revision = revision
        self._published_circuit_open = circuit_open

    @staticmethod
    def _unsubmitted_bytes(coordinator, session):
        if session.target is None or session.reason is not None or session.cursor >= session.target:
            return 0
        backend = coordinator.backend
        block_size = getattr(backend, "block_size", 1)
        block_bytes = getattr(backend, "block_bytes", block_size)
        blocks = (session.target - session.cursor) // block_size
        return (
            blocks * block_bytes
            + (getattr(backend, "swa_slot_bytes", 0) if session.options.swa_aware else 0)
            + (getattr(backend, "mamba_slot_bytes", 0) if getattr(session.options, "mamba_aware", False) else 0)
        )
