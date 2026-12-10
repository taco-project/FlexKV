"""Single-owner session scheduler. The backend owns cache plans, not policy.

Backend methods: begin, resolve, reserve, submit_batch, complete, commit,
discard, release. resolve is nonblocking (None means metadata still pending).
An admitted chunk retains credit through commit/discard, including out-of-order
completion. Transport-accepted work is never cancelled or forgotten.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from hashlib import blake2b
import json
import logging
import math
import os
import sys
import time
import uuid
from typing import Any, Dict, Optional

from flexkv.metrics.l3_fault_observability import get_l3_fault_observer
from .policy import freeze_policies, get_policy
from .recs import DEFAULT_STORAGE_BW_BPS, RobustStorageBandwidthTracker
from .types import (
    PrefetchCapacityExhausted,
    PrefetchHandle,
    PrefetchOptions,
    PrefetchSnapshot,
)


_BREAKER_CLOSED = 0
_BREAKER_OPEN = 1
_BREAKER_HALF_OPEN = 2


@dataclass
class ChunkRead:
    submitted_at: float
    expected_s: float
    stall_at: float
    stalled: bool = False
    simulated_ready_at: float = 0.0
    completed_at: Optional[float] = None
    breaker_acked: bool = False


@dataclass
class Session:
    handle: PrefetchHandle
    options: PrefetchOptions
    created: float
    deadline: Optional[float]
    context: Any
    target: Optional[int] = None
    target_capped: bool = False
    query_settled: bool = False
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
    fallback: bool = False
    stall_injection_s: float = 0.0
    stalled_chunks: int = 0
    is_canary: bool = False
    canary_round: int = 0
    canary_verified_read: bool = False
    quarantined_ready: Optional[dict] = None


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
        if os.getenv("FLEXKV_PREFETCH_SESSION_TRACE") == "1":
            trace_logger = logging.getLogger(__name__)
            trace_logger.setLevel(logging.INFO)
            if not any(getattr(h, "_flexkv_session_trace", False) for h in trace_logger.handlers):
                handler = logging.StreamHandler(sys.stdout)
                handler._flexkv_session_trace = True
                trace_logger.addHandler(handler)
            trace_logger.propagate = False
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
        self._quarantined_inflight = 0
        self.reserved_bytes = 0
        self._next_id = 0
        self.accepting = True
        self._retained_results = None
        self._active_sessions = 0
        self._open_dynamic_sessions = 0
        self.session_revision = 0
        self.full_fetch_sessions = 0
        self.partial_fetch_sessions = 0
        self.partial_fetch_saved_tokens = 0
        self.fallback_sessions = 0
        self.deadline_sessions = 0
        self.query_latency = deque(maxlen=64)
        self.read_latency = deque(maxlen=64)
        self._sim_bw_bps = float(os.getenv("FLEXKV_TEST_SIM_L3_BW_GBPS", "0")) * 1e9
        self._sim_stall_prob = float(os.getenv("FLEXKV_TEST_L3_STALL_PROB", "0"))
        self._sim_stall_s = float(os.getenv("FLEXKV_TEST_L3_STALL_MS", "0")) / 1000
        if not (
            math.isfinite(self._sim_bw_bps) and self._sim_bw_bps >= 0
            and 0 <= self._sim_stall_prob <= 1
            and math.isfinite(self._sim_stall_s) and self._sim_stall_s >= 0
        ):
            raise ValueError("invalid FlexKV L3 fault injection settings")
        self._simulate_io = bool(self._sim_bw_bps or (self._sim_stall_prob and self._sim_stall_s))
        self._knobs_file = os.getenv("FLEXKV_TEST_KNOBS_FILE", "").strip()
        self._knobs_mtime_ns = -1
        self._sim_bw_ready_at = None
        self._delayed_completions = {}
        self.storage = RobustStorageBandwidthTracker(
            initial_bw_bps=self._sim_bw_bps or DEFAULT_STORAGE_BW_BPS,
            clock=self.clock,
        )
        self.chunk_reads: Dict[int, ChunkRead] = {}
        self._next_stall_at = math.inf
        self.stalled_chunks = 0
        self._unacked_stalled_chunks = 0
        self._breaker_stall_s = float(
            os.getenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "5.0")
        )
        self._breaker_min_stalled = int(
            os.getenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "4")
        )
        self._breaker_cooldown_s = float(
            os.getenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "5.0")
        )
        self._breaker_half_open_probes = int(
            os.getenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_HALF_OPEN_PROBES", "1")
        )
        self._breaker_shadow = (
            os.getenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_SHADOW", "0") == "1"
        )
        if not (
            math.isfinite(self._breaker_stall_s)
            and self._breaker_stall_s >= 0
            and self._breaker_min_stalled >= 1
            and math.isfinite(self._breaker_cooldown_s)
            and self._breaker_cooldown_s >= 0
            and self._breaker_half_open_probes >= 1
        ):
            raise ValueError("invalid FlexKV prefetch circuit breaker settings")
        self._stall_episode_since: Optional[float] = None
        self._breaker_state: int = _BREAKER_CLOSED
        self._breaker_opened_at: Optional[float] = None
        self._breaker_require_cooldown: bool = False
        self._active_canaries: Dict[PrefetchHandle, Session] = {}
        self._breaker_round: int = 0
        self._breaker_round_verified: bool = False
        self.circuit_open_sessions: int = 0
        self.circuit_shadow_sessions: int = 0
        self._last_reported_circuit_open: bool = False
        self._last_open_obs_ts: float = -math.inf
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

    def _refresh_test_knobs(self) -> None:
        if not self._knobs_file:
            return
        try:
            st = os.stat(self._knobs_file)
            if st.st_mtime_ns == self._knobs_mtime_ns:
                return
            with open(self._knobs_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            bw_bps = float(data.get("bw_gbps", 0.0)) * 1e9
            stall_prob = float(data.get("stall_prob", 0.0))
            stall_s = float(data.get("stall_ms", 0.0)) / 1000.0
            if (math.isfinite(bw_bps) and bw_bps >= 0.0
                    and math.isfinite(stall_prob) and 0.0 <= stall_prob <= 1.0
                    and math.isfinite(stall_s) and stall_s >= 0.0):
                self._sim_bw_bps = bw_bps
                self._sim_stall_prob = stall_prob
                self._sim_stall_s = stall_s
                self._simulate_io = bool(bw_bps or (stall_prob and stall_s))
                if not bw_bps:
                    self._sim_bw_ready_at = None
                self._knobs_mtime_ns = st.st_mtime_ns
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    @staticmethod
    def _fallback_enabled(options: PrefetchOptions) -> bool:
        return bool(options.fallback_on_timeout or options.policy == "dynamic_etc")

    def _min_chunk_bytes(self) -> int:
        return max(1, int(getattr(self.backend, "block_bytes", 1) or 1))

    def _has_quarantined_inflight(self) -> bool:
        return self._quarantined_inflight > 0

    def _quarantine(self, session: Session) -> None:
        if session.quarantined_ready is None:
            session.quarantined_ready = {
                graph_id: chunk for graph_id, chunk in session.chunks.items() if chunk.done
            }
            self._quarantined_inflight += len(session.chunks)

    @property
    def circuit_breaker_state(self) -> str:
        if self._breaker_state == _BREAKER_OPEN:
            return "open"
        if self._breaker_state == _BREAKER_HALF_OPEN:
            return "half_open"
        return "closed"

    def _capacity_fault_open(self) -> bool:
        return bool(
            (self.max_reserved_bytes - self.reserved_bytes) < self._min_chunk_bytes()
            and (self.stalled_chunks > 0 or self._has_quarantined_inflight())
        )

    def _raw_circuit_open(self, now: float) -> bool:
        if (
            self._unacked_stalled_chunks >= self._breaker_min_stalled
            and self._stall_episode_since is not None
            and (now - self._stall_episode_since) >= self._breaker_stall_s
        ):
            return True
        return self._capacity_fault_open()

    def _can_enter_half_open(self, now: float) -> bool:
        if self._capacity_fault_open():
            return False
        cooldown_elapsed = (
            self._breaker_cooldown_s > 0.0
            and self._breaker_opened_at is not None
            and (now - self._breaker_opened_at) >= self._breaker_cooldown_s
        )
        if self._breaker_require_cooldown:
            return cooldown_elapsed
        if not self._raw_circuit_open(now):
            return True
        return cooldown_elapsed

    def _open_breaker(self, now: float, *, require_cooldown: bool = False) -> None:
        if self._breaker_stall_s <= 0 or self._breaker_shadow:
            return
        self._breaker_state = _BREAKER_OPEN
        self._breaker_opened_at = now
        self._breaker_require_cooldown = require_cooldown
        for session in tuple(self._active_canaries.values()):
            self._fail_canary(session, now)

    def _close_breaker(self) -> None:
        self._breaker_state = _BREAKER_CLOSED
        self._breaker_opened_at = None
        self._breaker_require_cooldown = False
        if self._unacked_stalled_chunks > 0:
            for read in self.chunk_reads.values():
                if read.stalled:
                    read.breaker_acked = True
            self._unacked_stalled_chunks = 0
        self._stall_episode_since = None

    def _enter_half_open(self) -> None:
        self._breaker_round += 1
        self._breaker_round_verified = False
        self._breaker_state = _BREAKER_HALF_OPEN

    def _admit_canary(self, session: Session) -> None:
        session.is_canary = True
        session.canary_round = self._breaker_round
        self._active_canaries[session.handle] = session

    def _is_current_canary(self, session: Session) -> bool:
        return (
            self._breaker_state == _BREAKER_HALF_OPEN
            and session.canary_round == self._breaker_round
        )

    def _release_canary(self, session: Session) -> bool:
        session.is_canary = False
        current = self._is_current_canary(session)
        self._active_canaries.pop(session.handle, None)
        return current

    def _fail_canary(self, session: Session, now: float) -> None:
        if not session.is_canary:
            return
        # Discard unpublished chunks as their graphs drain. Keep the prefix
        # already committed under this session's lease.
        self._quarantine(session)
        self.seal(session, "partial_read")
        if session.reason == "complete":
            session.reason = "partial_read"
            session.version += 1
            self.session_revision += 1
        if self._release_canary(session):
            self._open_breaker(now, require_cooldown=self._breaker_cooldown_s > 0.0)

    def _sync_breaker_state(self, now: float) -> None:
        if self._breaker_stall_s <= 0 or self._breaker_shadow:
            return
        state = self._breaker_state
        if state == _BREAKER_CLOSED:
            if self._raw_circuit_open(now):
                self._open_breaker(now)
        elif state == _BREAKER_OPEN:
            if self._breaker_require_cooldown:
                if self._can_enter_half_open(now):
                    self._breaker_require_cooldown = False
                    self._enter_half_open()
            elif not self._raw_circuit_open(now):
                if self._breaker_cooldown_s > 0.0:
                    self._enter_half_open()
                else:
                    self._close_breaker()
            elif self._can_enter_half_open(now):
                self._enter_half_open()
        elif not self._active_canaries and self._capacity_fault_open():
            self._open_breaker(now)

    def is_circuit_open(self, now: Optional[float] = None) -> bool:
        """Read-only owner-thread check; never mutates coordinator state."""
        if self._breaker_stall_s <= 0:
            return False
        state = self._breaker_state
        if state == _BREAKER_CLOSED:
            if (
                self._unacked_stalled_chunks == 0
                and (self.max_reserved_bytes - self.reserved_bytes) >= self._min_chunk_bytes()
            ):
                return False
            now = self.clock() if now is None else now
            return self._raw_circuit_open(now)
        if state == _BREAKER_HALF_OPEN:
            return len(self._active_canaries) >= self._breaker_half_open_probes
        now = self.clock() if now is None else now
        if self._can_enter_half_open(now):
            return len(self._active_canaries) >= self._breaker_half_open_probes
        return True

    def _sync_circuit_breaker_observability(self, now: Optional[float] = None) -> None:
        now_s = self.clock() if now is None else now
        is_open = (not self._breaker_shadow) and self.is_circuit_open(now_s)
        if is_open != self._last_reported_circuit_open:
            self._last_reported_circuit_open = is_open
            self._last_open_obs_ts = now_s if is_open else -math.inf
            get_l3_fault_observer().update_circuit_breaker_state(id(self), is_open)
        elif is_open and (now_s - self._last_open_obs_ts) >= 0.5:
            self._last_open_obs_ts = now_s
            get_l3_fault_observer().update_circuit_breaker_state(id(self), True)

    def _record_circuit_breaker_session(
        self, *, shadow: bool, now: Optional[float] = None
    ) -> None:
        now_s = self.clock() if now is None else now
        if shadow:
            self.circuit_shadow_sessions += 1
        else:
            self.circuit_open_sessions += 1
        is_open = (not self._breaker_shadow) and self.is_circuit_open(now_s)
        self._last_reported_circuit_open = is_open
        if is_open:
            self._last_open_obs_ts = now_s
        get_l3_fault_observer().record_circuit_breaker_session(
            id(self), shadow=shadow, circuit_open=is_open
        )

    def _should_shed_for_circuit_breaker(
        self, options: PrefetchOptions, now: float
    ) -> bool:
        if not self._fallback_enabled(options) or not self.is_circuit_open(now):
            return False
        if self._breaker_shadow:
            self._record_circuit_breaker_session(shadow=True, now=now)
            return False
        if self._breaker_state == _BREAKER_CLOSED:
            self._open_breaker(now)
        return True

    def start(self, tokens, options=None, namespace=None, client_id=0, *,
              prepared_prefix=None, bootstrap_query=None, query_context=None):
        if self._knobs_file:
            self._refresh_test_knobs()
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
        if now > self._next_stall_at:
            self._update_stalls(now)
        if (
            self._breaker_state != _BREAKER_CLOSED
            or self._unacked_stalled_chunks > 0
            or (self.max_reserved_bytes - self.reserved_bytes) < self._min_chunk_bytes()
        ):
            self._sync_breaker_state(now)
        bypass = self._should_shed_for_circuit_breaker(options, now)
        context = query_context
        if context is None:
            if bypass and hasattr(self.backend, "begin_bypass"):
                context = self.backend.begin_bypass(
                    tokens, namespace, client_id, options,
                    bootstrap_query=bootstrap_query,
                )
            else:
                context = self.backend.begin(
                    tokens, namespace, client_id, options,
                    **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
                    **({"bootstrap_query": bootstrap_query} if bootstrap_query is not None else {}),
                )
        n = max(0, len(tokens) - options.candidate_start_token)
        deadline = now + options.budget(n) if options.policy in ("timeout", "dynamic_etc") else None
        session = Session(
            handle, options, now, deadline, context,
            bootstrap_query=bootstrap_query,
        )
        if self._sim_stall_prob and self._sim_stall_s:
            key = f"{handle.epoch}:{handle.session_id}".encode()
            if int.from_bytes(blake2b(key, digest_size=8).digest(), "big") < self._sim_stall_prob * (1 << 64):
                session.stall_injection_s = self._sim_stall_s
        self.sessions[handle] = session
        self._active_sessions += 1
        if options.policy == "dynamic_etc":
            self._open_dynamic_sessions += 1
        self.session_revision += 1
        if bypass:
            session.start = session.target = session.cursor = session.committed = (
                options.candidate_start_token
            )
            self._record_circuit_breaker_session(shadow=False, now=now)
            self.seal_fallback(handle, "circuit_open")
        elif (
            self._breaker_state == _BREAKER_HALF_OPEN
            and not self._breaker_shadow
            and len(self._active_canaries) < self._breaker_half_open_probes
        ):
            self._admit_canary(session)
            self._sync_circuit_breaker_observability(now)
        else:
            self._sync_circuit_breaker_observability(now)
        return handle

    def _get(self, handle):
        if not isinstance(handle, PrefetchHandle) or handle.epoch != self.epoch:
            raise KeyError("unknown or stale prefetch handle")
        return self.sessions[handle]

    def seal(self, session, reason):
        if session.reason is None:
            if session.options.policy == "dynamic_etc":
                self._open_dynamic_sessions -= 1
            if reason == "deadline":
                self.deadline_sessions += 1
            session.reason = reason
            session.sealed_at = self.clock()
            session.sealed_seq = session.submitted
            session.version += 1
            self.session_revision += 1
            self.backend.cancel_query(session.context)

    def cap_target(self, handle, cap_end_token: int) -> None:
        session = self.sessions.get(handle)
        if (session is None or session.terminal_at is not None or session.released
                or session.reason is not None or session.target is None
                or cap_end_token >= session.target):
            return
        cap = max(session.cursor, cap_end_token)
        if getattr(session.context, "swa_aware", False) or getattr(session.context, "mamba_aware", False):
            from bisect import bisect_left
            context = session.context
            lock = getattr(context, "query_lock", None)
            if lock is not None:
                with lock:
                    checkpoints = tuple(context.checkpoints)
            else:
                checkpoints = tuple(getattr(context, "checkpoints", ()))
            index = bisect_left(checkpoints, cap)
            if index == len(checkpoints):
                return
            cap = checkpoints[index]
        else:
            block = getattr(self.backend, "block_size", 1)
            minimum = max(session.cursor, session.start + block)
            aligned = (cap // block) * block
            cap = aligned if aligned >= minimum else ((minimum + block - 1) // block) * block
        if cap >= session.target:
            return
        self.partial_fetch_saved_tokens += session.target - cap
        if not session.target_capped:
            self.partial_fetch_sessions += 1
        session.target = cap
        session.target_capped = True
        session.version += 1
        self.session_revision += 1
        if session.cursor >= cap:
            self.seal(session, "complete")
            self._commit_ready(session)
            self._finalize(session)

    def seal_fallback(self, handle, reason="recs_fallback"):
        session = self.sessions.get(handle)
        if session is None or session.terminal_at is not None or session.released or session.fallback:
            return
        session.fallback = True
        self._quarantine(session)
        if session.is_canary and session.submitted:
            self._fail_canary(session, self.clock())
        if reason != "deadline":
            self.fallback_sessions += 1
        elif session.reason is not None and session.reason != "deadline":
            self.deadline_sessions += 1
        if session.reason is None:
            self.seal(session, reason)
        else:
            session.reason = reason
            session.sealed_at = self.clock()
            session.version += 1
            self.session_revision += 1
        self._commit_ready(session)
        self._finalize(session)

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
                self._seal_for_policy(session, reason)

    def _seal_for_policy(self, session, reason):
        if reason in ("deadline", "demand") and (
            (session.options.fallback_on_timeout and session.reason in (None, "complete", "partial_read"))
            or (session.options.policy == "dynamic_etc" and session.reason in (None, "complete"))
        ):
            self.seal_fallback(session.handle, reason)
        else:
            self.seal(session, reason)
            if session.reason == "deadline" and session.submitted:
                self._fail_canary(session, self.clock())

    def tick(self):
        if getattr(self, "fatal_error", None) is not None:
            raise RuntimeError(
                "Prefetch coordinator halted after publication failure"
            ) from self.fatal_error
        now = self.clock()
        if self._delayed_completions:
            for graph_id, (ready_at, completion) in tuple(self._delayed_completions.items()):
                if now >= ready_at:
                    del self._delayed_completions[graph_id]
                    self._complete(completion)
        if now > self._next_stall_at:
            self._update_stalls(now)
        if (
            self._breaker_state != _BREAKER_CLOSED
            or self._unacked_stalled_chunks > 0
            or (self.max_reserved_bytes - self.reserved_bytes) < self._min_chunk_bytes()
        ):
            self._sync_breaker_state(now)
        batch = []
        self._yielded_to_caller = False
        runtime = getattr(getattr(self.backend, "engine", None), "_runtime", None)
        checked = 0
        use_srpt = self._open_dynamic_sessions > 0
        sessions = self.sessions.values()
        if use_srpt:
            runnable, dynamic = [], []
        else:
            # Keep legacy commit, claim and rotation order.
            sessions = list(sessions)
        for session in sessions:
            if session.terminal_at is not None:
                continue
            reason = get_policy(session.options.policy)(
                "tick", self.clock(), session.deadline
            )
            if reason:
                self._seal_for_policy(session, reason)
            self._commit_ready(session)
            self._finalize(session)
            if session.reason is not None:
                continue
            if use_srpt:
                if (session.options.policy == "dynamic_etc"
                        and len(session.chunks) < session.options.max_inflight_chunks):
                    # Only these slots are reordered. A full session can still
                    # advance its metadata without taking a slot from its peers.
                    runnable.append(None)
                    dynamic.append(session)
                else:
                    runnable.append(session)
            else:
                if len(batch) >= self.max_batch_graphs or (
                    checked and self._yield_for_foreground(runtime)
                ):
                    break
                checked += 1
                self._claim_for_batch(session, batch)
                self.sessions.move_to_end(session.handle)
        if use_srpt:
            self._schedule_runnable(runnable, dynamic, now, batch, runtime)
        if batch:
            submitted_at = self.clock()
            for chunk in batch:
                self._track_submission(chunk, submitted_at)
            # The backend must either accept all descriptors into its bounded
            # outbox or report a known-not-submitted failure. Ambiguous transport
            # failures keep resources retained and make the runtime unhealthy.
            self.backend.submit_batch(batch)
        if (
            self._breaker_state != _BREAKER_CLOSED
            or self._unacked_stalled_chunks > 0
            or (self.max_reserved_bytes - self.reserved_bytes) < self._min_chunk_bytes()
        ):
            self._sync_breaker_state(self.clock())
        self.reap()
        self._sync_circuit_breaker_observability(self.clock())
        return len(batch)

    def _yield_for_foreground(self, runtime):
        if runtime is not None and (
            runtime._callers_waiting > 0 or not runtime.commands.empty()
        ):
            self._yielded_to_caller = True
            return True
        return False

    def _schedule_runnable(self, runnable, dynamic, now, batch, runtime):
        if len(dynamic) > 1:
            dynamic.sort(key=lambda session: self._srpt_priority(session, now))
        ordered_dynamic = iter(dynamic)
        for index, session in enumerate(runnable):
            # Keep one plan attempt per maintenance tick under foreground load.
            if len(batch) >= self.max_batch_graphs or (
                index > 0 and self._yield_for_foreground(runtime)
            ):
                return
            # Reorder only the dynamic slots in the round-robin sequence.
            if session is None:
                session = next(ordered_dynamic)
            self._claim_for_batch(session, batch)
            self.sessions.move_to_end(session.handle)
        if not dynamic or len(batch) >= self.max_batch_graphs:
            return

        # A first claim may have resolved metadata or advanced by a different
        # chunk size. Re-rank only the sessions that can pipeline another read.
        dynamic.clear()
        for chunk in batch:
            session = self.graphs[chunk.graph.graph_id]
            if (session.options.policy == "dynamic_etc" and session.reason is None
                    and session.cursor < session.target
                    and len(session.chunks) < session.options.max_inflight_chunks):
                dynamic.append(session)
        if len(dynamic) > 1:
            dynamic.sort(key=lambda session: self._srpt_priority(session, now))
        for session in dynamic:
            while (session.reason is None and session.cursor < session.target
                   and len(session.chunks) < session.options.max_inflight_chunks
                   and len(batch) < self.max_batch_graphs):
                if self._yield_for_foreground(runtime):
                    return
                if not self._claim_for_batch(session, batch):
                    break
            if len(batch) >= self.max_batch_graphs:
                break

    def _srpt_priority(self, session, now):
        stalled = bool(session.stalled_chunks)
        age = max(0.0, now - session.created)
        if age >= 0.5:
            return stalled, 0, session.created
        if session.target is None:
            bootstrap = session.bootstrap_query
            if not ((bootstrap is not None and bootstrap.matched_tokens is not None)
                    or self._remote_query_settled(session)):
                return stalled, 2, session.created
            remaining = 0
        else:
            remaining = max(0, session.target - session.cursor) + (
                (session.cursor - session.committed) >> 2
            )
        return stalled, 1, remaining - int(age * 65536.0)

    def _claim_for_batch(self, session, batch):
        try:
            chunk = self._plan_and_claim(session)
            if chunk is not None:
                batch.append(chunk)
                return True
        except PrefetchCapacityExhausted:
            self.seal(session, "capacity")
            self._finalize(session)
        except Exception as exc:
            session.error = f"{type(exc).__name__}: {exc}"
            self.seal(session, "backend_error")
            if session.submitted:
                self._fail_canary(session, self.clock())
            self._finalize(session)
        return False

    def _plan_and_claim(self, session):
        """Reserve one chunk and record ownership before handing it to IPC."""
        if session.is_canary and not self._is_current_canary(session):
            self._fail_canary(session, self.clock())
            return None
        if not session.is_canary and not session.chunks and session.submitted == 0:
            if self._should_shed_for_circuit_breaker(session.options, self.clock()):
                if session.target is None:
                    session.start = session.target = session.cursor = session.committed = (
                        session.options.candidate_start_token
                    )
                self._record_circuit_breaker_session(shadow=False)
                self.seal_fallback(session.handle, "circuit_open")
                return None
            if (
                self._breaker_state == _BREAKER_HALF_OPEN
                and not self._breaker_shadow
                and len(self._active_canaries) < self._breaker_half_open_probes
            ):
                self._admit_canary(session)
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
                elif session.options.policy in ("timeout", "dynamic_etc"):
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
            if not session.target_capped and not self._remote_query_settled(session):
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
            elif (
                not session.is_canary
                and not session.chunks
                and session.submitted == 0
                and self._breaker_stall_s > 0
                and self._fallback_enabled(session.options)
                and (self.stalled_chunks > 0 or self._has_quarantined_inflight())
            ):
                if self._breaker_shadow:
                    self._record_circuit_breaker_session(shadow=True)
                else:
                    now = self.clock()
                    self._open_breaker(now)
                    self._record_circuit_breaker_session(shadow=False, now=now)
                    self.seal_fallback(session.handle, "circuit_open")
            return None
        # Planning may have consumed time: check again at CLAIMED.
        reason = get_policy(session.options.policy)(
            "tick", self.clock(), session.deadline
        )
        if reason:
            self.backend.discard(session.context, chunk)
            self._seal_for_policy(session, reason)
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
        self.session_revision += 1
        if session.target_capped or self._remote_query_settled(session):
            self._extend_remote_target(session)
            if session.cursor >= session.target:
                self.seal(session, "complete")
        return chunk

    def _track_submission(self, chunk, now):
        graph_id = chunk.graph.graph_id
        expected_s = chunk.nbytes / self.storage.bw_eff_bps
        stall_at = now + self.storage.stall_limit(expected_s)
        read = ChunkRead(now, expected_s, stall_at)
        self.chunk_reads[graph_id] = read
        self._next_stall_at = min(self._next_stall_at, stall_at)
        if self._simulate_io:
            ready_at = now
            if self._sim_bw_bps:
                ready_at = max(now, self._sim_bw_ready_at or now) + chunk.nbytes / self._sim_bw_bps
                self._sim_bw_ready_at = ready_at
            session = self.graphs[graph_id]
            read.simulated_ready_at = ready_at + session.stall_injection_s
            session.stall_injection_s = 0.0

    def _update_stalls(self, now):
        self._next_stall_at = math.inf
        for graph_id, read in self.chunk_reads.items():
            session = self.graphs[graph_id]
            if read.stalled or session.chunks[graph_id].done:
                continue
            if now > read.stall_at:
                read.stalled = True
                session.stalled_chunks += 1
                self.stalled_chunks += 1
                if session.canary_round and not self._is_current_canary(session):
                    read.breaker_acked = True
                else:
                    if self._stall_episode_since is None or read.stall_at < self._stall_episode_since:
                        self._stall_episode_since = read.stall_at
                    self._unacked_stalled_chunks += 1
                if session.is_canary:
                    self._fail_canary(session, now)
                self.storage.note_stall()
                self.session_revision += 1
            else:
                self._next_stall_at = min(self._next_stall_at, read.stall_at)

    def _extend_remote_target(self, session) -> None:
        """Grow the readable prefix as later exists windows confirm."""
        if not session.query_settled and self._remote_query_settled(session):
            session.query_settled = True
            session.version += 1
            self.session_revision += 1
        if session.target is None or session.reason is not None or session.target_capped:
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
            self.session_revision += 1

    @staticmethod
    def _remote_query_settled(session) -> bool:
        future = getattr(session.context, "future", None)
        return future is None or future.done()

    def on_completion(self, completion):
        if completion.graph_id not in self.graphs:
            return False
        if self._simulate_io and completion.op_id == -1:
            ready_at = self.chunk_reads[completion.graph_id].simulated_ready_at
            if self.clock() < ready_at:
                self._delayed_completions[completion.graph_id] = (ready_at, completion)
                return True
        return self._complete(completion)

    def _complete(self, completion):
        session = self.graphs.get(completion.graph_id)
        if session is None:
            return False
        chunk = session.chunks[completion.graph_id]
        self.backend.complete(chunk, completion)
        session.version += 1
        if chunk.done:
            read = self.chunk_reads[completion.graph_id]
            if read.completed_at is None:
                read.completed_at = self.clock()
                if read.stalled:
                    self.stalled_chunks -= 1
                    if not read.breaker_acked:
                        self._unacked_stalled_chunks = max(0, self._unacked_stalled_chunks - 1)
                    session.stalled_chunks -= 1
                    if self._unacked_stalled_chunks == 0:
                        self._stall_episode_since = None
                if session.is_canary and self._chunk_read_failed(chunk):
                    self._fail_canary(session, read.completed_at)
            if session.quarantined_ready is not None:
                session.quarantined_ready[completion.graph_id] = chunk
            self.session_revision += 1
        return True

    @staticmethod
    def _chunk_read_failed(chunk) -> bool:
        if getattr(chunk, "failed", False):
            return True
        for result in (getattr(chunk, "completion", None), getattr(chunk, "swa_completion", None)):
            bitmap = getattr(result, "block_results", None)
            if bitmap is not None and not all(bitmap) and not getattr(result, "clean_cache_miss", False):
                return True
        return False

    def _commit_ready(self, session):
        if getattr(self, "fatal_error", None) is not None:
            raise RuntimeError(
                "Prefetch coordinator halted after publication failure"
            ) from self.fatal_error
        while session.chunks:
            ready = session.quarantined_ready
            if ready is not None and not ready:
                break
            graph_id, chunk = next(iter((session.chunks if ready is None else ready).items()))
            if not chunk.done:
                break
            end = chunk.begin
            discard = ready is not None or session.discard_result or chunk.begin != session.committed
            if discard:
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
                    if session.reason is None:
                        self.seal(session, "partial_read")
                    else:
                        session.reason = "partial_read"
            read = self.chunk_reads.pop(graph_id)
            checkpoint = getattr(chunk, "swa_completion", None)
            if end == chunk.end and (
                getattr(chunk, "swa_op_id", None) is None or (
                    getattr(checkpoint, "block_results", None) == (True,) and not getattr(checkpoint, "failed", False)
                )
            ):
                committed_bytes = chunk.nbytes
            elif end == chunk.begin:
                committed_bytes = 0
            else:
                block_size = getattr(self.backend, "block_size", 1)
                block_bytes = getattr(self.backend, "block_bytes", None)
                committed_bytes = (
                    (end - chunk.begin) // block_size * block_bytes if block_bytes is not None
                    else chunk.nbytes * (end - chunk.begin) // (chunk.end - chunk.begin)
                )
            result = getattr(chunk, "completion", None)
            full_clean_miss = getattr(result, "clean_cache_miss", False)
            read_failed = self._chunk_read_failed(chunk)
            if not discard and end < chunk.end and not full_clean_miss:
                read_failed = True
            visible_at = float(self.clock() if committed_bytes else read.completed_at)
            self.storage.record_chunk(
                chunk.nbytes, visible_at - read.submitted_at, committed_bytes=committed_bytes,
                expected_s=read.expected_s, native_bw_bps=getattr(result, "native_bw_bps", 0.0),
                read_failed=read_failed, timed_out=session.reason == "deadline",
                stall_observed=read.stalled, now=visible_at, clean_cache_miss=full_clean_miss,
            )
            if session.is_canary:
                if read_failed or session.reason == "deadline" or read.stalled:
                    self._fail_canary(session, self.clock())
                elif committed_bytes > 0:
                    session.canary_verified_read = True
            self.reserved_bytes -= chunk.nbytes
            del session.chunks[graph_id]
            self.graphs.pop(graph_id, None)
            if session.quarantined_ready is not None:
                session.quarantined_ready.pop(graph_id, None)
                self._quarantined_inflight -= 1
            if self._unacked_stalled_chunks == 0 and not self._has_quarantined_inflight():
                self._stall_episode_since = None
            session.version += 1
            self.session_revision += 1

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
        if session.read_started_at is not None and session.reason in ("complete", "deadline", "partial_read"):
            self.read_latency.append(session.terminal_at - session.read_started_at)
        # No submitted graph remains here; releasing a data slot does not
        # release the separately retained CPU result/pin lease.
        self._data_sessions.discard(session.handle)
        self._active_sessions -= 1
        if session.is_canary:
            if session.submitted and (
                session.fallback
                or session.error is not None
                or session.reason in ("deadline", "backend_error")
            ):
                self._fail_canary(session, session.terminal_at)
            elif self._release_canary(session):
                if session.canary_verified_read:
                    self._breaker_round_verified = True
                if not self._active_canaries and self._breaker_round_verified:
                    self._close_breaker()
        self.session_revision += 1
        session.version += 1
        snapshot = self.snapshot(session.handle)
        if (session.reason == "complete" and not session.target_capped
                and not session.fallback and snapshot.loaded_tokens > 0):
            self.full_fetch_sessions += 1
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
            session.fallback,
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
        if self._last_reported_circuit_open and self.drained:
            self._last_reported_circuit_open = False
            self._last_open_obs_ts = -math.inf
            get_l3_fault_observer().update_circuit_breaker_state(id(self), False)

    @property
    def drained(self):
        return not self.graphs
