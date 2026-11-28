"""Nonblocking prefetch submission and state published by the task owner."""

from dataclasses import dataclass, field, replace
import logging
from queue import Full
from threading import Lock
import time
from types import MappingProxyType
from typing import Mapping, NamedTuple, Optional, Tuple

import numpy as np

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
    owns_token_snapshot: bool = False

    @property
    def deadline(self):
        candidate_tokens = max(0, len(self.token_ids) - self.options.candidate_start_token)
        return self.created_at + self.options.budget(candidate_tokens)


class QueuedPrefetchResult(NamedTuple):
    queried_tokens: int
    # Zero for partial results. Their spans still count towards L3 attribution.
    completed_prefix_end: int
    l3_loaded_spans: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class QueuedPrefetchState:
    epoch: Tuple[str, int]
    available_sessions: int
    pending: frozenset[int]
    ready: Mapping[int, QueuedPrefetchResult]
    reading: Mapping[int, Tuple[float, int]] = field(default_factory=dict)
    query_p90_s: Optional[float] = None
    formal_query_backlog: bool = False


class QueuedPrefetch:
    def __init__(self, runtime, coordinator):
        self._runtime = runtime
        self._coordinator = coordinator
        self._handles = {}
        self._dispatch_lock = Lock()
        self._dispatching = set()
        self._generation = 0
        self._published_revision = None
        self._state = None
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

    def submit(self, requests, releases):
        """Enqueue one batch, or return None when the task inbox is full."""
        inbox = getattr(self._runtime, "commands", None)
        if inbox is not None and inbox.full():
            return None
        requests, releases = tuple(requests), tuple(releases)
        if __import__('threading').current_thread() is not __import__('threading').main_thread():
            for req in requests:
                prefix = req.prepared_prefix
                if prefix is not None and hasattr(prefix, 'sequence'):
                    prefix.sequence()
        try:
            if any(req.bootstrap_query is not None for req in requests):
                return self._submit_bootstrap(requests, releases)
            submit_bg = getattr(self._runtime, 'submit_background', self._runtime.submit)
            return submit_bg(self._apply, requests, releases)
        except Full:
            return None

    def _submit_bootstrap(self, requests, releases):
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
                        **({"owns_token_snapshot": True} if req.owns_token_snapshot else {}),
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
            self._runtime, 'submit_background_with_setup', self._runtime.submit_with_setup
        )
        future = submit_setup(
            dispatch, self._apply, requests, releases, contexts
        )
        future.add_done_callback(discard_unclaimed)
        return future

    def reset(self):
        self._runtime.call(self._reset)

    def _reset(self):
        self._generation += 1
        self._apply((), tuple(self._handles))

    def _apply(self, requests, releases, contexts=None):
        # Runs only on the TaskRuntime owner, like tick and the DMA callbacks.
        coordinator = self._coordinator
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
                    **({"owns_token_snapshot": True} if req.owns_token_snapshot else {}),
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
        epoch = (coordinator.epoch, self._generation)
        revision = (epoch, coordinator.session_revision)
        if revision == self._published_revision:
            return
        pending, ready, reading = set(), {}, {}
        formal_queries = 0
        read_p90 = self._p90(coordinator.read_latency)
        for job_id, (handle, queried_tokens) in tuple(self._handles.items()):
            session = coordinator.sessions.get(handle)
            if session is None or session.released or session.discard_result:
                del self._handles[job_id]
            elif session.terminal_at is None:
                pending.add(job_id)
                if session.bootstrap_query is None:
                    future = getattr(session.context, "future", None)
                    if future is not None and not future.done():
                        formal_queries += 1
                if (
                    read_p90 is not None
                    and session.read_started_at is not None
                    and session.reason == "complete"
                    and session.committed < session.target
                ):
                    reading[job_id] = (
                        session.read_started_at + read_p90,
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
        self._state = QueuedPrefetchState(
            epoch,
            coordinator.available_sessions(),
            frozenset(pending),
            MappingProxyType(ready),
            MappingProxyType(reading),
            self._p90(coordinator.query_latency),
            formal_queries > 1,
        )
        self._published_revision = revision
