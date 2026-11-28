"""Single-owner session scheduler. The backend owns cache plans, not policy.

Backend methods: begin, resolve, reserve, submit_batch, complete, commit,
discard, release. resolve is nonblocking (None means metadata still pending).
An admitted chunk retains credit through commit/discard, including out-of-order
completion. Transport-accepted work is never cancelled or forgotten.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
import logging
import time
import uuid
from typing import Any, Dict, Optional

from .policy import freeze_policies, get_policy
from .types import (
    PrefetchCapacityExhausted,
    PrefetchHandle,
    PrefetchOptions,
    PrefetchSnapshot,
)


@dataclass
class Session:
    handle: PrefetchHandle
    options: PrefetchOptions
    created: float
    deadline: Optional[float]
    context: Any
    target: Optional[int] = None
    start: int = 0
    cursor: int = 0
    committed: int = 0
    chunks: OrderedDict = field(default_factory=OrderedDict)
    spans: list = field(default_factory=list)
    reason: Optional[str] = None
    sealed_seq: Optional[int] = None
    submitted: int = 0
    version: int = 0
    terminal_at: Optional[float] = None
    released: bool = False
    error: Optional[str] = None
    discard_result: bool = False
    sealed_at: Optional[float] = None
    read_started_at: Optional[float] = None
    bootstrap_query: Any = None


class PrefetchCoordinator:
    def __init__(
        self,
        backend,
        *,
        clock=time.monotonic,
        max_sessions=128,
        max_reserved_bytes=512 * 1024 * 1024,
        result_ttl_s=60.0,
        max_batch_graphs=32,
        max_data_sessions=0,
        epoch=None,
    ):
        if (
            max_sessions <= 0
            or max_reserved_bytes <= 0
            or max_batch_graphs <= 0
            or result_ttl_s <= 0
        ):
            raise ValueError("prefetch runtime limits must be positive")
        if (
            isinstance(max_data_sessions, bool)
            or not isinstance(max_data_sessions, int)
            or max_data_sessions < 0
        ):
            raise ValueError("max_data_sessions must be a nonnegative integer")
        self.max_data_sessions = max_data_sessions
        self._data_sessions = set()
        self.backend = backend
        self.clock = clock
        self.max_sessions = max_sessions
        self.max_reserved_bytes = max_reserved_bytes
        self.result_ttl_s = result_ttl_s
        self.max_batch_graphs = max_batch_graphs
        self.epoch = epoch or uuid.uuid4().hex
        self.sessions: Dict[PrefetchHandle, Session] = OrderedDict()
        self.expired = OrderedDict()  # bounded lightweight terminal tombstones
        self.graphs = {}
        self.reserved_bytes = 0
        self._next_id = 0
        self.accepting = True
        self._retained_results = None
        self._active_sessions = 0
        self.session_revision = 0
        self.query_latency = deque(maxlen=64)
        self.read_latency = deque(maxlen=64)
        freeze_policies()

    def separate_result_budget(self):
        """Enable distinct session and retained-result limits for an empty coordinator."""
        if self.sessions or self._retained_results is not None:
            raise RuntimeError("queued prefetch requires an unused coordinator")
        self._retained_results = OrderedDict()

    def available_sessions(self):
        if not self.accepting:
            return 0
        occupied = (
            len(self.sessions)
            if self._retained_results is None
            else self._active_sessions
        )
        return max(0, self.max_sessions - occupied)

    def start(self, tokens, options=None, namespace=None, client_id=0, *,
              prepared_prefix=None, bootstrap_query=None, query_context=None,
              owns_token_snapshot=False):
        options = options or PrefetchOptions()
        options.validate()
        if not self.accepting:
            raise RuntimeError("prefetch admission is closed")
        self.reap()
        if not self.available_sessions():
            raise RuntimeError("prefetch session capacity exhausted")
        handle = PrefetchHandle(self.epoch, self._next_id)
        self._next_id += 1
        now = self.clock()
        context = query_context
        if context is None:
            context = self.backend.begin(
                tokens, namespace, client_id, options,
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
                **({"bootstrap_query": bootstrap_query} if bootstrap_query is not None else {}),
                **({"owns_token_snapshot": True} if owns_token_snapshot else {}),
            )
        n = max(0, len(tokens) - options.candidate_start_token)
        deadline = now + options.budget(n) if options.policy == "timeout" else None
        self.sessions[handle] = Session(
            handle, options, now, deadline, context,
            bootstrap_query=bootstrap_query,
        )
        self._active_sessions += 1
        self.session_revision += 1
        return handle

    def _get(self, handle):
        if not isinstance(handle, PrefetchHandle) or handle.epoch != self.epoch:
            raise KeyError("unknown or stale prefetch handle")
        return self.sessions[handle]

    def seal(self, session, reason):
        if session.reason is None:
            session.reason = reason
            session.sealed_at = self.clock()
            session.sealed_seq = session.submitted
            session.version += 1
            self.backend.cancel_query(session.context)

    def stop(self, handle, reason="request_abort"):
        if handle in self.expired:
            return self.expired[handle]
        session = self._get(handle)
        self.seal(session, reason)
        if reason in ("reset", "shutdown"):
            session.discard_result = True
        self._finalize(session)
        return self.snapshot(handle)

    def demand(self, handles):
        for handle in handles:
            if handle in self.expired:
                continue
            session = self._get(handle)
            reason = get_policy(session.options.policy)(
                "demand", self.clock(), session.deadline
            )
            if reason:
                self.seal(session, reason)

    def tick(self):
        if getattr(self, "fatal_error", None) is not None:
            raise RuntimeError(
                "Prefetch coordinator halted after publication failure"
            ) from self.fatal_error
        batch = []
        self._yielded_to_caller = False
        runtime = getattr(getattr(self.backend, 'engine', None), '_runtime', None)
        checked = 0
        # Rotate active requests for fair bounded admission.
        for handle in list(self.sessions):
            session = self.sessions[handle]
            if session.terminal_at is not None:
                continue
            reason = get_policy(session.options.policy)(
                "tick", self.clock(), session.deadline
            )
            if reason:
                self.seal(session, reason)
            self._commit_ready(session)
            self._finalize(session)
            if session.reason is not None:
                continue
            if len(batch) >= self.max_batch_graphs:
                break
            if checked > 0 and runtime is not None and (
                runtime._callers_waiting > 0 or not runtime.commands.empty()
            ):
                self._yielded_to_caller = True
                break
            checked += 1
            try:
                chunk = self._plan_and_claim(session)
                if chunk is not None:
                    batch.append(chunk)
            except PrefetchCapacityExhausted:
                self.seal(session, "capacity")
                self._finalize(session)
            except Exception as exc:
                session.error = f"{type(exc).__name__}: {exc}"
                self.seal(session, "backend_error")
                self._finalize(session)
            self.sessions.move_to_end(handle)
        if batch:
            # The backend must either accept all descriptors into its bounded
            # outbox or report a known-not-submitted failure. Ambiguous transport
            # failures keep resources retained and make the runtime unhealthy.
            self.backend.submit_batch(batch)
        self.reap()
        return len(batch)

    def _plan_and_claim(self, session):
        """Reserve one chunk and record ownership before handing it to IPC."""
        self._extend_remote_target(session)
        if session.target is None:
            early = session.bootstrap_query
            final_metadata = early is not None and session.context.future.done()
            bounds = self.backend.resolve(session.context)
            if bounds is None:
                return None
            if early is not None:
                # A streaming exists query can still grow past the local prefix or
                # the minimum-load threshold. Resolve it again before claiming pages.
                if bounds[0] == bounds[1]:
                    if not final_metadata:
                        return None
                    # Seal a final miss or a sub-threshold gap before a streaming
                    # planner can grow the target. Normal bookkeeping retires it.
                    early.no_load_needed = True
                    self.seal(session, "complete")
                elif session.options.policy == "timeout":
                    session.deadline = self.clock() + early.read_budget_s
            elif bounds[0] == bounds[1]:
                # A streaming planner can publish its next window between
                # resolve() and the first claim. Read its cached length before
                # treating the local prefix as the end of an ordinary session.
                progress = getattr(self.backend, "remote_match_tokens", None)
                if progress is not None:
                    end = progress(session.context)
                    if end is not None and end - bounds[0] >= max(
                        1, session.options.min_load_tokens
                    ):
                        bounds = bounds[0], end
            self.query_latency.append(self.clock() - session.created)
            self.session_revision += 1
            session.start, session.target = bounds
            session.cursor = session.committed = session.start
            session.version += 1
            # resolve() can publish an empty window while a later exists
            # window is already confirmed. Sample that length before waiting,
            # so the local prefix is pinned on the same tick as the first GET.
            if session.cursor >= session.target:
                self._extend_remote_target(session)
        if session.cursor >= session.target:
            # A still-running exists scan can extend target after the first
            # confirmed window. When the future finishes between the earlier
            # extend and this check, read the final length before sealing.
            if not self._remote_query_settled(session):
                return None
            self._extend_remote_target(session)
            if session.cursor >= session.target:
                self.seal(session, "complete")
                self._finalize(session)
                return None
        # Finish a bounded wave of real reads before opening more sessions.
        # Every request keeps its metadata future, deadline and result lease;
        # waiting for this slot is not a capacity miss.
        if (
            self.max_data_sessions
            and session.handle not in self._data_sessions
            and len(self._data_sessions) >= self.max_data_sessions
        ):
            return None
        if len(session.chunks) >= session.options.max_inflight_chunks:
            return None
        ensure_pin = getattr(self.backend, "ensure_prefix_pinned", None)
        if ensure_pin is not None and not session.submitted and not session.chunks:
            start = ensure_pin(session.context, session.start)
            if start is None:
                return None
            if start < session.start:
                # The remote prefix already covers target (> the old start).
                # Re-read the evicted part before submitting any later chunk.
                session.start = session.cursor = session.committed = start
                session.version += 1
        chunk = self.backend.reserve(
            session.context,
            session.cursor,
            session.target,
            session.options,
            self.max_reserved_bytes - self.reserved_bytes,
        )
        if chunk is None:
            # Outstanding graphs hold temporary byte credits. A late session
            # without its first chunk must wait for those graphs to drain,
            # rather than turn transient contention into an empty cache miss.
            # With no reserved I/O, retain the permanent-capacity fallback.
            if not session.chunks and not self.reserved_bytes:
                self.seal(session, "capacity")
                self._finalize(session)
            return None
        # Planning may have consumed time: check again at CLAIMED.
        reason = get_policy(session.options.policy)(
            "tick", self.clock(), session.deadline
        )
        if reason:
            self.backend.discard(session.context, chunk)
            self.seal(session, reason)
            self._finalize(session)
            return None
        if (
            chunk.begin != session.cursor
            or chunk.end <= chunk.begin
            or chunk.end > session.target
        ):
            self.backend.discard(session.context, chunk)
            raise RuntimeError("invalid prefetch chunk span")
        if chunk.nbytes > self.max_reserved_bytes - self.reserved_bytes:
            self.backend.discard(session.context, chunk)
            raise RuntimeError("prefetch backend exceeded reservation budget")
        self._data_sessions.add(session.handle)
        if session.read_started_at is None:
            session.read_started_at = self.clock()
        session.chunks[chunk.graph.graph_id] = chunk
        self.graphs[chunk.graph.graph_id] = session
        self.reserved_bytes += chunk.nbytes
        session.cursor = chunk.end
        session.submitted += 1
        session.version += 1
        if self._remote_query_settled(session):
            self._extend_remote_target(session)
            if session.cursor >= session.target:
                self.seal(session, "complete")
                self.session_revision += 1
        return chunk

    def _extend_remote_target(self, session) -> None:
        """Grow the readable prefix as later exists windows confirm."""
        if session.target is None or session.reason is not None:
            return
        grow = getattr(self.backend, "remote_match_tokens", None)
        if grow is None:
            return
        tokens = grow(session.context)
        if (
            tokens is not None
            and tokens > session.target
            and tokens - session.start >= session.options.min_load_tokens
        ):
            session.target = tokens
            session.version += 1

    @staticmethod
    def _remote_query_settled(session) -> bool:
        future = getattr(session.context, "future", None)
        return future is None or future.done()

    def on_completion(self, completion):
        session = self.graphs.get(completion.graph_id)
        if session is None:
            return False
        chunk = session.chunks[completion.graph_id]
        self.backend.complete(chunk, completion)
        session.version += 1
        return True

    def _commit_ready(self, session):
        if getattr(self, "fatal_error", None) is not None:
            raise RuntimeError(
                "Prefetch coordinator halted after publication failure"
            ) from self.fatal_error
        while session.chunks:
            graph_id, chunk = next(iter(session.chunks.items()))
            if not chunk.done:
                break
            if session.discard_result or chunk.begin != session.committed:
                self.backend.discard(session.context, chunk)
            else:
                try:
                    end = self.backend.commit(session.context, chunk)
                except BaseException as exc:
                    # A cache mutation failure has ambiguous ownership; latch
                    # fatal_error and stop the runtime instead of retrying or
                    # double-freeing partially inserted data.
                    self.fatal_error = exc
                    self.accepting = False
                    session.error = f"publication failure: {exc}"
                    raise
                if not chunk.begin <= end <= chunk.end:
                    err = RuntimeError("invalid published prefetch prefix")
                    self.fatal_error = err
                    self.accepting = False
                    raise err
                if end > chunk.begin:
                    self._add_span(session, chunk.begin, end)
                session.committed = end
                if end != chunk.end and session.reason in (None, "complete"):
                    session.reason = "partial_read"
                    session.sealed_seq = session.submitted
                    if session.sealed_at is None:
                        session.sealed_at = self.clock()
            self.reserved_bytes -= chunk.nbytes
            del session.chunks[graph_id]
            self.graphs.pop(graph_id, None)
            session.version += 1

    @staticmethod
    def _add_span(session, begin, end):
        last = len(session.spans) - 1
        if last >= 0 and session.spans[last][1] == begin:
            session.spans[last] = (session.spans[last][0], end)
        else:
            session.spans.append((begin, end))

    def _finalize(self, session):
        if session.reason is None or session.chunks or session.terminal_at is not None:
            return
        session.terminal_at = self.clock()
        if session.read_started_at is not None and session.reason == "complete":
            self.read_latency.append(session.terminal_at - session.read_started_at)
        # No submitted graph remains here; releasing a data slot does not
        # release the separately retained CPU result/pin lease.
        self._data_sessions.discard(session.handle)
        self._active_sessions -= 1
        self.session_revision += 1
        session.version += 1
        snapshot = self.snapshot(session.handle)
        logging.getLogger(__name__).info(
            "[FlexKV-Prefetch] epoch=%s session_id=%d policy=%s reason=%s "
            "submitted_chunks=%d sealed_submit_seq=%d loaded_tokens=%d "
            "elapsed_ms=%.3f drain_ms=%.3f error=%r",
            session.handle.epoch,
            session.handle.session_id,
            session.options.policy,
            session.reason,
            session.submitted,
            session.sealed_seq,
            snapshot.loaded_tokens,
            (session.terminal_at - session.created) * 1000,
            (
                session.terminal_at
                - (
                    session.sealed_at
                    if session.sealed_at is not None
                    else session.terminal_at
                )
            )
            * 1000,
            session.error,
        )
        if session.released or session.discard_result:
            self.backend.release(session.context)
        elif self._retained_results is not None:
            if snapshot.loaded_tokens <= 0:
                self.release(session.handle)
                return
            self._retained_results[session.handle] = None
            if len(self._retained_results) > self.max_sessions:
                # Committed blocks remain in L2. Unpin the oldest unused
                # result and require the consumer to obtain a fresh GET.
                self.release(next(iter(self._retained_results)))

    def release(self, handle):
        if handle not in self.sessions:
            return
        session = self._get(handle)
        if session.released:
            return
        session.released = True
        self.session_revision += 1
        if self._retained_results is not None:
            self._retained_results.pop(handle, None)
        self.seal(session, "request_abort")
        if session.terminal_at is not None:
            self.backend.release(session.context)
        session.version += 1

    def snapshot(self, handle):
        if handle in self.expired:
            return self.expired[handle]
        session = self._get(handle)
        terminal = session.terminal_at is not None
        state = "terminal" if terminal else ("draining" if session.reason else "active")
        if session.target is None and not session.reason:
            state = "planning"
        reusable_end = self.backend.result_end(session.context, session.committed)
        spans = tuple(
            (begin, min(end, reusable_end))
            for begin, end in session.spans
            if begin < reusable_end
        )
        outcome = None
        if terminal:
            if session.reason in ("request_abort", "reset", "shutdown"):
                outcome = "aborted"
            elif session.error:
                outcome = "partial" if spans else "failed"
            elif session.target is not None and reusable_end == session.target:
                outcome = "complete" if spans else "empty"
            else:
                outcome = "partial" if spans else "empty"
        return PrefetchSnapshot(
            handle,
            session.version,
            state,
            terminal,
            outcome,
            session.reason,
            session.target,
            reusable_end,
            spans,
            len(session.chunks),
            sum(c.nbytes for c in session.chunks.values()),
            session.submitted,
            session.sealed_seq,
            not session.released and not session.discard_result,
            session.error,
        )

    def next_wakeup(self, poll_s):
        """Keep active work moving; retained results only need their TTL timer."""
        now = self.clock()
        delay = None
        for session in self.sessions.values():
            if session.terminal_at is None:
                return poll_s
            expiry = max(0, session.terminal_at + self.result_ttl_s - now)
            delay = expiry if delay is None else min(delay, expiry)
        return delay

    def reap(self):
        now = self.clock()
        for handle, session in list(self.sessions.items()):
            if session.terminal_at is None:
                continue
            # Explicitly released terminal sessions no longer hold a result
            # lease. Reclaim their admission slot immediately; only live result
            # leases need the TTL. Inflight sessions remain protected above.
            if session.released or now - session.terminal_at >= self.result_ttl_s:
                self.release(handle)
                self.expired[handle] = replace(
                    self.snapshot(handle),
                    version=session.version + 1,
                    state="expired",
                    outcome="expired",
                    lease_valid=False,
                    reusable_prefix_end_token=0,
                    l3_loaded_spans=(),
                )
                del self.sessions[handle]
                self.session_revision += 1
                while len(self.expired) > self.max_sessions * 4:
                    self.expired.popitem(last=False)

    def stop_all(self, reason):
        self.accepting = False
        for handle in list(self.sessions):
            self.stop(handle, reason)

    @property
    def drained(self):
        return not self.graphs
