"""Low-frequency periodic logging and Prometheus metrics for L3 Mooncake fault tolerance.

Tracks the four runtime fault-mitigation signals introduced for L3 stability:
- Metadata RPC bounded guard bypasses and wedged lanes (``_ClientMetadataRPCLane``)
- Prefetch circuit breaker state and shed/shadow sessions (``PrefetchCoordinator``)
- Mooncake remote PUT backpressure shedding and inflight budgets (``GlobalCacheEngine``)
- Mooncake peer quarantine / suspect isolation and escaped GET calls (``MooncakeStoreClient``)

Design guarantees:
- Zero log spam when healthy: nothing is logged while all fault deltas and active
  fault states are zero.
- Strict low-frequency summary logs (``[FlexKV-L3-Fault]``) controlled by
  ``FLEXKV_L3_FAULT_LOG_INTERVAL_S`` (default ``10.0`` seconds; ``0`` disables),
  with immediate first-onset emission on transition from healthy to degraded and
  one ``INFO`` recovery summary when active faults clear.
- Multiprocess-safe Prometheus metrics (``flexkv_py_*``): enabled automatically when
  ``FLEXKV_ENABLE_METRICS=1`` OR ``PROMETHEUS_MULTIPROC_DIR`` is set (unless
  ``FLEXKV_L3_FAULT_PROMETHEUS=0``), without starting extra HTTP servers.
- Zero lock nesting: callers invoke observer methods outside their internal locks,
  and the observer releases its own lock before logging.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple
from weakref import WeakKeyDictionary

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.debug import flexkv_logger

try:
    from prometheus_client import Counter, Gauge, REGISTRY, multiprocess

    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    Counter = None
    Gauge = None
    REGISTRY = None
    multiprocess = None


_DEFAULT_LOG_INTERVAL_S = 10.0
_MAX_LOGGED_PEERS = 8

_BYPASS_REASONS = ("busy", "timeout", "error", "thread_start_failed")
_BREAKER_MODES = ("open", "shadow")
_QUARANTINE_STATES = ("quarantined", "suspect")


def _parse_log_interval_s() -> float:
    raw = os.getenv("FLEXKV_L3_FAULT_LOG_INTERVAL_S")
    if raw is None or not raw.strip():
        return _DEFAULT_LOG_INTERVAL_S
    try:
        val = float(raw)
    except ValueError:
        return _DEFAULT_LOG_INTERVAL_S
    if not math.isfinite(val) or val < 0.0:
        return _DEFAULT_LOG_INTERVAL_S
    return val


def _should_enable_prometheus() -> bool:
    if not PROMETHEUS_AVAILABLE:
        return False
    override = os.getenv("FLEXKV_L3_FAULT_PROMETHEUS")
    if override is not None and override.strip():
        return override.strip().lower() not in {"0", "false", "no", "off"}
    return bool(
        GLOBAL_CONFIG_FROM_ENV.enable_metrics
        or os.getenv("FLEXKV_ENABLE_METRICS", "0").strip() == "1"
        or os.getenv("PROMETHEUS_MULTIPROC_DIR", "").strip()
    )


def remove_exited_worker_metrics(pid: Optional[int]) -> None:
    """Retire live gauges after the process owner confirms the worker exited."""
    directory = os.getenv("PROMETHEUS_MULTIPROC_DIR", "").strip()
    if pid is None or multiprocess is None or not directory:
        return
    try:
        multiprocess.mark_process_dead(pid, path=directory)
    except OSError:
        flexkv_logger.exception("Failed to retire Prometheus gauges for worker pid=%s", pid)


def _format_peer_list(peers: FrozenSet[str]) -> str:
    if not peers:
        return "[]"
    ordered = sorted(peers)
    if len(ordered) <= _MAX_LOGGED_PEERS:
        return "[" + ",".join(ordered) + "]"
    shown = ordered[:_MAX_LOGGED_PEERS]
    extra = len(ordered) - _MAX_LOGGED_PEERS
    return "[" + ",".join(shown) + f",+{extra}more]"


class _DummyMetric:
    def labels(self, *args, **kwargs):
        return self

    def inc(self, amount: float = 1) -> None:
        del amount

    def set(self, value: float) -> None:
        del value


class L3FaultPrometheusMetrics:
    """Prometheus Counters and Gauges for FlexKV L3 fault mitigation."""

    def __init__(self, enabled: bool, registry=None) -> None:
        self.enabled = bool(enabled and PROMETHEUS_AVAILABLE)
        if not self.enabled:
            dummy = _DummyMetric()
            self.metadata_rpc_bypasses_total = dummy
            self.metadata_rpc_wedged_lanes = dummy
            self.prefetch_circuit_breaker_sessions_total = dummy
            self.prefetch_circuit_breaker_open = dummy
            self.mooncake_put_shed_ops_total = dummy
            self.mooncake_inflight_put_ops = dummy
            self.mooncake_inflight_put_cpu_blocks = dummy
            self.mooncake_quarantined_peers = dummy
            self.mooncake_suspect_peers = dummy
            self.mooncake_escaped_get_calls = dummy
            self.mooncake_peer_quarantine_events_total = dummy
            return

        reg = REGISTRY if registry is None else registry
        multiproc = bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR"))
        livesum_kwargs = {"multiprocess_mode": "livesum"} if multiproc else {}
        livemax_kwargs = {"multiprocess_mode": "livemax"} if multiproc else {}

        self.metadata_rpc_bypasses_total = Counter(
            name="flexkv_py_mooncake_metadata_rpc_bypasses_total",
            documentation=(
                "Total Mooncake metadata RPC bypasses by reason "
                "(busy / timeout / error / thread_start_failed)"
            ),
            labelnames=["reason"],
            registry=reg,
        )
        self.metadata_rpc_wedged_lanes = Gauge(
            name="flexkv_py_mooncake_metadata_rpc_wedged_lanes",
            documentation="Current number of wedged Mooncake metadata RPC lanes",
            registry=reg,
            **livesum_kwargs,
        )
        self.prefetch_circuit_breaker_sessions_total = Counter(
            name="flexkv_py_prefetch_circuit_breaker_sessions_total",
            documentation=(
                "Total prefetch sessions handled by the L3 circuit breaker "
                "by mode (open / shadow)"
            ),
            labelnames=["mode"],
            registry=reg,
        )
        self.prefetch_circuit_breaker_open = Gauge(
            name="flexkv_py_prefetch_circuit_breaker_open",
            documentation="Whether the L3 prefetch circuit breaker is currently open (0 or 1)",
            registry=reg,
            **livemax_kwargs,
        )
        self.mooncake_put_shed_ops_total = Counter(
            name="flexkv_py_mooncake_put_shed_ops_total",
            documentation=(
                "Total Mooncake remote PUT operations shed due to inflight backpressure"
            ),
            registry=reg,
        )
        self.mooncake_inflight_put_ops = Gauge(
            name="flexkv_py_mooncake_inflight_put_ops",
            documentation="Current number of inflight Mooncake remote PUT operations",
            registry=reg,
            **livesum_kwargs,
        )
        self.mooncake_inflight_put_cpu_blocks = Gauge(
            name="flexkv_py_mooncake_inflight_put_cpu_blocks",
            documentation="Current CPU blocks pinned by inflight Mooncake remote PUT operations",
            registry=reg,
            **livesum_kwargs,
        )
        self.mooncake_quarantined_peers = Gauge(
            name="flexkv_py_mooncake_quarantined_peers",
            documentation="Current number of quarantined Mooncake peers",
            registry=reg,
            **livemax_kwargs,
        )
        self.mooncake_suspect_peers = Gauge(
            name="flexkv_py_mooncake_suspect_peers",
            documentation="Current number of suspect Mooncake peers under probe cap",
            registry=reg,
            **livemax_kwargs,
        )
        self.mooncake_escaped_get_calls = Gauge(
            name="flexkv_py_mooncake_escaped_get_calls",
            documentation="Current number of wedged/escaped Mooncake GET calls",
            registry=reg,
            **livesum_kwargs,
        )
        self.mooncake_peer_quarantine_events_total = Counter(
            name="flexkv_py_mooncake_peer_quarantine_events_total",
            documentation=(
                "Total Mooncake peer fault-isolation transitions by state "
                "(quarantined / suspect)"
            ),
            labelnames=["state"],
            registry=reg,
        )


_PROM_LOCK = threading.Lock()
_DEFAULT_PROM_METRICS: Optional[L3FaultPrometheusMetrics] = None


def get_shared_l3_fault_prometheus_metrics(
    *,
    registry=None,
) -> L3FaultPrometheusMetrics:
    """Return shared default-registry L3 fault Prometheus metrics (singleton).

    Sharing a single instance per process ensures ``FlexKVMetricsCollector`` and
    ``L3FaultObserver`` never register duplicate timeseries on ``REGISTRY``.
    """
    if registry is not None:
        return L3FaultPrometheusMetrics(
            enabled=_should_enable_prometheus(),
            registry=registry,
        )
    global _DEFAULT_PROM_METRICS
    should_enable = _should_enable_prometheus()
    if _DEFAULT_PROM_METRICS is not None and (
        _DEFAULT_PROM_METRICS.enabled or not should_enable
    ):
        return _DEFAULT_PROM_METRICS
    with _PROM_LOCK:
        if _DEFAULT_PROM_METRICS is None or (
            should_enable and not _DEFAULT_PROM_METRICS.enabled
        ):
            _DEFAULT_PROM_METRICS = L3FaultPrometheusMetrics(
                enabled=should_enable,
                registry=REGISTRY,
            )
        return _DEFAULT_PROM_METRICS


class L3FaultObserver:
    """Process-local aggregator for L3 fault metrics and low-frequency summary logs."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        log_interval_s: Optional[float] = None,
        prom_metrics: Optional[L3FaultPrometheusMetrics] = None,
    ) -> None:
        self._clock = clock
        self._log_interval_override = log_interval_s
        self._prom_override = prom_metrics
        self._lock = threading.Lock()
        self._pid = os.getpid()

        # Cumulative totals
        self._bypass_totals: Dict[str, int] = {r: 0 for r in _BYPASS_REASONS}
        self._breaker_totals: Dict[str, int] = {m: 0 for m in _BREAKER_MODES}
        self._shed_put_total: int = 0
        self._quarantine_event_totals: Dict[str, int] = {
            s: 0 for s in _QUARANTINE_STATES
        }

        # Window baselines (snapshot at last emitted summary)
        self._last_bypass_totals: Dict[str, int] = {r: 0 for r in _BYPASS_REASONS}
        self._last_breaker_totals: Dict[str, int] = {m: 0 for m in _BREAKER_MODES}
        self._last_shed_put_total: int = 0
        self._last_quarantine_event_totals: Dict[str, int] = {
            s: 0 for s in _QUARANTINE_STATES
        }

        # Per-source live gauges (prevents healthy sibling instances from clobbering)
        # A delayed publication keeps its identity alive, so the observer can
        # reject it even after the lane closed without retaining dead lanes.
        self._wedged_lanes: WeakKeyDictionary[object, Tuple[int, bool]] = WeakKeyDictionary()
        self._circuit_open_by_coord: Dict[int, bool] = {}
        self._put_inflight_by_engine: Dict[int, Tuple[int, int]] = {}
        # client_id -> (seq, quarantined, suspect, escaped_calls, escaped_bytes)
        self._peer_state_by_client: Dict[
            int, Tuple[int, FrozenSet[str], FrozenSet[str], int, int]
        ] = {}

        # Logging cadence state
        now = float(clock())
        self._last_emit_ts: Optional[float] = None
        self._last_recovery_ts: Optional[float] = None
        self._window_start_ts: float = now
        self._in_fault_episode: bool = False
        self._had_active_fault: bool = False
        self._log_timer: Optional[threading.Timer] = None

    def _log_interval_s(self) -> float:
        if self._log_interval_override is not None:
            return self._log_interval_override
        return _parse_log_interval_s()

    def _prom(self) -> L3FaultPrometheusMetrics:
        if self._prom_override is not None:
            return self._prom_override
        return get_shared_l3_fault_prometheus_metrics()

    # ------------------------------------------------------------------
    # Live gauges are published under the state lock to preserve update order.
    # ------------------------------------------------------------------

    def record_metadata_rpc_bypass(self, reason: str) -> None:
        if reason not in self._bypass_totals:
            reason = "error"
        prom = self._prom()
        if prom.enabled:
            prom.metadata_rpc_bypasses_total.labels(reason=reason).inc(1)
        log_record = None
        with self._lock:
            self._bypass_totals[reason] += 1
            log_record = self._maybe_prepare_log_locked()
        self._emit_log(log_record)

    def update_metadata_rpc_wedged_lane(
        self, lane: object, wedged: bool, seq: int
    ) -> None:
        prom = self._prom()
        log_record = None
        with self._lock:
            prev = self._wedged_lanes.get(lane)
            if prev is not None and seq <= prev[0]:
                return
            self._wedged_lanes[lane] = (seq, wedged)
            wedged_count = sum(1 for _, is_w in self._wedged_lanes.values() if is_w)
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.metadata_rpc_wedged_lanes.set(wedged_count)
        self._emit_log(log_record)

    def record_circuit_breaker_session(
        self,
        coord_id: int,
        *,
        shadow: bool,
        circuit_open: bool,
    ) -> None:
        mode = "shadow" if shadow else "open"
        prom = self._prom()
        if prom.enabled:
            prom.prefetch_circuit_breaker_sessions_total.labels(mode=mode).inc(1)
        log_record = None
        with self._lock:
            self._breaker_totals[mode] += 1
            if circuit_open:
                self._circuit_open_by_coord[coord_id] = True
            else:
                self._circuit_open_by_coord.pop(coord_id, None)
            any_open = any(self._circuit_open_by_coord.values())
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.prefetch_circuit_breaker_open.set(1 if any_open else 0)
        self._emit_log(log_record)

    def update_circuit_breaker_state(self, coord_id: int, circuit_open: bool) -> None:
        prom = self._prom()
        log_record = None
        with self._lock:
            prev = self._circuit_open_by_coord.get(coord_id, False)
            if prev == circuit_open and not circuit_open:
                return
            if circuit_open:
                self._circuit_open_by_coord[coord_id] = True
            else:
                self._circuit_open_by_coord.pop(coord_id, None)
            any_open = any(self._circuit_open_by_coord.values())
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.prefetch_circuit_breaker_open.set(1 if any_open else 0)
        self._emit_log(log_record)

    def record_mooncake_put_shed(
        self,
        engine_id: int,
        *,
        inflight_ops: int,
        inflight_cpu_blocks: int,
    ) -> None:
        prom = self._prom()
        if prom.enabled:
            prom.mooncake_put_shed_ops_total.inc(1)
        log_record = None
        with self._lock:
            self._shed_put_total += 1
            self._put_inflight_by_engine[engine_id] = (
                max(0, int(inflight_ops)),
                max(0, int(inflight_cpu_blocks)),
            )
            total_ops = sum(v[0] for v in self._put_inflight_by_engine.values())
            total_blocks = sum(v[1] for v in self._put_inflight_by_engine.values())
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.mooncake_inflight_put_ops.set(total_ops)
                prom.mooncake_inflight_put_cpu_blocks.set(total_blocks)
        self._emit_log(log_record)

    def update_mooncake_inflight_put(
        self,
        engine_id: int,
        *,
        inflight_ops: int,
        inflight_cpu_blocks: int,
    ) -> None:
        prom = self._prom()
        ops = max(0, int(inflight_ops))
        blocks = max(0, int(inflight_cpu_blocks))
        log_record = None
        with self._lock:
            if ops == 0 and blocks == 0:
                prev = self._put_inflight_by_engine.pop(engine_id, None)
                if prev is None and self._shed_put_total == self._last_shed_put_total:
                    return
            else:
                self._put_inflight_by_engine[engine_id] = (ops, blocks)
            total_ops = sum(v[0] for v in self._put_inflight_by_engine.values())
            total_blocks = sum(v[1] for v in self._put_inflight_by_engine.values())
            if self._shed_put_total != self._last_shed_put_total:
                log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.mooncake_inflight_put_ops.set(total_ops)
                prom.mooncake_inflight_put_cpu_blocks.set(total_blocks)
        self._emit_log(log_record)

    def update_peer_fault_state(
        self,
        client_id: int,
        *,
        seq: int,
        quarantined_peers: FrozenSet[str],
        suspect_peers: FrozenSet[str],
        escaped_get_calls: int,
        escaped_get_bytes: int = 0,
        new_quarantines: int = 0,
        new_suspects: int = 0,
    ) -> None:
        prom = self._prom()
        if prom.enabled:
            if new_quarantines > 0:
                prom.mooncake_peer_quarantine_events_total.labels(
                    state="quarantined"
                ).inc(new_quarantines)
            if new_suspects > 0:
                prom.mooncake_peer_quarantine_events_total.labels(
                    state="suspect"
                ).inc(new_suspects)

        log_record = None
        with self._lock:
            if new_quarantines > 0:
                self._quarantine_event_totals["quarantined"] += int(new_quarantines)
            if new_suspects > 0:
                self._quarantine_event_totals["suspect"] += int(new_suspects)
            prev = self._peer_state_by_client.get(client_id)
            if prev is None or seq > prev[0]:
                if quarantined_peers or suspect_peers or escaped_get_calls > 0:
                    self._peer_state_by_client[client_id] = (
                        seq,
                        quarantined_peers,
                        suspect_peers,
                        max(0, int(escaped_get_calls)),
                        max(0, int(escaped_get_bytes)),
                    )
                else:
                    self._peer_state_by_client[client_id] = (
                        seq,
                        frozenset(),
                        frozenset(),
                        0,
                        0,
                    )
            q_union, s_union, total_escaped, _ = self._aggregate_peer_state_locked()
            if (
                len(self._peer_state_by_client) > 256
                and not quarantined_peers
                and not suspect_peers
                and escaped_get_calls <= 0
            ):
                self._peer_state_by_client = {
                    cid: st
                    for cid, st in self._peer_state_by_client.items()
                    if st[1] or st[2] or st[3] > 0
                }
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.mooncake_quarantined_peers.set(len(q_union))
                prom.mooncake_suspect_peers.set(len(s_union))
                prom.mooncake_escaped_get_calls.set(total_escaped)
        self._emit_log(log_record)

    def remove_peer_client(self, client_id: int) -> None:
        prom = self._prom()
        log_record = None
        with self._lock:
            prev = self._peer_state_by_client.pop(client_id, None)
            if prev is None:
                return
            q_union, s_union, total_escaped, _ = self._aggregate_peer_state_locked()
            log_record = self._maybe_prepare_log_locked()
            if prom.enabled:
                prom.mooncake_quarantined_peers.set(len(q_union))
                prom.mooncake_suspect_peers.set(len(s_union))
                prom.mooncake_escaped_get_calls.set(total_escaped)
        self._emit_log(log_record)

    def snapshot(self) -> dict:
        """Return a consistent point-in-time snapshot of all L3 fault counters and gauges."""
        with self._lock:
            wedged_lanes = sum(1 for _, is_w in self._wedged_lanes.values() if is_w)
            circuit_open = any(self._circuit_open_by_coord.values())
            inflight_ops = sum(v[0] for v in self._put_inflight_by_engine.values())
            inflight_blocks = sum(v[1] for v in self._put_inflight_by_engine.values())
            q_union, s_union, escaped_calls, escaped_bytes = (
                self._aggregate_peer_state_locked()
            )
            return {
                "metadata_rpc_bypasses_total": sum(self._bypass_totals.values()),
                "metadata_rpc_bypasses_by_reason": dict(self._bypass_totals),
                "metadata_rpc_wedged_lanes": wedged_lanes,
                "circuit_open": circuit_open,
                "circuit_open_sessions_total": self._breaker_totals["open"],
                "circuit_shadow_sessions_total": self._breaker_totals["shadow"],
                "shed_mooncake_put_ops_total": self._shed_put_total,
                "mooncake_inflight_put_ops": inflight_ops,
                "mooncake_inflight_put_cpu_blocks": inflight_blocks,
                "quarantined_peers": tuple(sorted(q_union)),
                "suspect_peers": tuple(sorted(s_union)),
                "escaped_get_calls": escaped_calls,
                "escaped_get_bytes": escaped_bytes,
                "peer_quarantine_events_by_state": dict(self._quarantine_event_totals),
            }

    # ------------------------------------------------------------------
    # Internal aggregation and rate-limited log formatting
    # ------------------------------------------------------------------

    def _aggregate_peer_state_locked(
        self,
    ) -> Tuple[FrozenSet[str], FrozenSet[str], int, int]:
        if not self._peer_state_by_client:
            return frozenset(), frozenset(), 0, 0
        q_set: set[str] = set()
        s_set: set[str] = set()
        escaped_calls = 0
        escaped_bytes = 0
        for _, q_peers, s_peers, ec, eb in self._peer_state_by_client.values():
            if q_peers:
                q_set.update(q_peers)
            if s_peers:
                s_set.update(s_peers)
            escaped_calls += ec
            escaped_bytes += eb
        return frozenset(q_set), frozenset(s_set), escaped_calls, escaped_bytes

    def _maybe_prepare_log_locked(self) -> Optional[Tuple[str, str]]:
        interval_s = self._log_interval_s()
        if interval_s <= 0.0:
            self._cancel_periodic_log_locked()
            return None

        now = float(self._clock())
        record = self._prepare_log_window_locked(interval_s, now)
        if not self._had_active_fault:
            self._cancel_periodic_log_locked()
        elif self._log_timer is None:
            last_emit = now if self._last_emit_ts is None else self._last_emit_ts
            delay = max(0.001, last_emit + interval_s - now)
            timer = threading.Timer(delay, self._emit_periodic_log)
            timer.name = "flexkv-l3-fault-log"
            timer.daemon = True
            try:
                timer.start()
            except RuntimeError:
                # Event-driven logging remains available if a thread cannot start.
                pass
            else:
                self._log_timer = timer
        return record

    def _cancel_periodic_log_locked(self) -> None:
        if self._log_timer is not None:
            self._log_timer.cancel()
            self._log_timer = None

    def _emit_periodic_log(self) -> None:
        with self._lock:
            if self._log_timer is not threading.current_thread():
                return
            self._log_timer = None
            record = self._maybe_prepare_log_locked()
        self._emit_log(record)

    def _prepare_log_window_locked(
        self, interval_s: float, now: float
    ) -> Optional[Tuple[str, str]]:
        wedged_lanes = sum(1 for _, is_w in self._wedged_lanes.values() if is_w)
        circuit_open = any(self._circuit_open_by_coord.values())
        q_union, s_union, escaped_calls, escaped_bytes = (
            self._aggregate_peer_state_locked()
        )
        active_fault = bool(
            wedged_lanes > 0
            or circuit_open
            or q_union
            or s_union
            or escaped_calls > 0
        )

        bypass_deltas = {
            r: self._bypass_totals[r] - self._last_bypass_totals[r]
            for r in _BYPASS_REASONS
        }
        bypass_delta_total = sum(bypass_deltas.values())
        breaker_open_delta = (
            self._breaker_totals["open"] - self._last_breaker_totals["open"]
        )
        breaker_shadow_delta = (
            self._breaker_totals["shadow"] - self._last_breaker_totals["shadow"]
        )
        shed_put_delta = self._shed_put_total - self._last_shed_put_total
        q_event_delta = (
            self._quarantine_event_totals["quarantined"]
            - self._last_quarantine_event_totals["quarantined"]
        )
        s_event_delta = (
            self._quarantine_event_totals["suspect"]
            - self._last_quarantine_event_totals["suspect"]
        )
        any_delta = bool(
            bypass_delta_total
            or breaker_open_delta
            or breaker_shadow_delta
            or shed_put_delta
            or q_event_delta
            or s_event_delta
        )

        if active_fault:
            self._had_active_fault = True

        # Recovery transition: active fault states all returned to healthy after
        # we previously entered an active fault episode. Rate-limited against
        # rapid flap storms via _last_recovery_ts.
        is_recovery = (not active_fault) and self._had_active_fault and self._in_fault_episode
        if is_recovery:
            can_emit_recovery = (
                self._last_recovery_ts is None
                or (now - self._last_recovery_ts) >= interval_s
            )
            if can_emit_recovery:
                window_s = max(0.0, now - self._window_start_ts)
                msg = self._format_summary_locked(
                    status="recovered",
                    window_s=window_s,
                    wedged_lanes=wedged_lanes,
                    circuit_open=circuit_open,
                    q_union=q_union,
                    s_union=s_union,
                    escaped_calls=escaped_calls,
                    escaped_bytes=escaped_bytes,
                    bypass_deltas=bypass_deltas,
                    bypass_delta_total=bypass_delta_total,
                    breaker_open_delta=breaker_open_delta,
                    breaker_shadow_delta=breaker_shadow_delta,
                    shed_put_delta=shed_put_delta,
                    q_event_delta=q_event_delta,
                    s_event_delta=s_event_delta,
                )
                self._last_recovery_ts = now
                self._commit_window_locked(
                    now, in_fault_episode=False, had_active_fault=False
                )
                return ("info", msg)
            self._in_fault_episode = False
            self._had_active_fault = False
            return None

        if not active_fault and not any_delta:
            return None

        # Onset: emit immediately when entering from healthy state (provided we
        # did not just emit within interval_s during a flap storm); otherwise
        # emit once per interval_s while degraded.
        due = (
            self._last_emit_ts is None
            or (now - self._last_emit_ts) >= interval_s
        )
        if not due:
            self._in_fault_episode = True
            return None

        window_s = (
            0.0
            if (not self._in_fault_episode or self._last_emit_ts is None)
            else max(0.0, now - self._window_start_ts)
        )
        msg = self._format_summary_locked(
            status="degraded",
            window_s=window_s,
            wedged_lanes=wedged_lanes,
            circuit_open=circuit_open,
            q_union=q_union,
            s_union=s_union,
            escaped_calls=escaped_calls,
            escaped_bytes=escaped_bytes,
            bypass_deltas=bypass_deltas,
            bypass_delta_total=bypass_delta_total,
            breaker_open_delta=breaker_open_delta,
            breaker_shadow_delta=breaker_shadow_delta,
            shed_put_delta=shed_put_delta,
            q_event_delta=q_event_delta,
            s_event_delta=s_event_delta,
        )
        self._commit_window_locked(
            now,
            in_fault_episode=True,
            had_active_fault=self._had_active_fault or active_fault,
        )
        return ("warning", msg)

    def _commit_window_locked(
        self,
        now: float,
        *,
        in_fault_episode: bool,
        had_active_fault: bool,
    ) -> None:
        self._last_bypass_totals = dict(self._bypass_totals)
        self._last_breaker_totals = dict(self._breaker_totals)
        self._last_shed_put_total = self._shed_put_total
        self._last_quarantine_event_totals = dict(self._quarantine_event_totals)
        self._last_emit_ts = now
        self._window_start_ts = now
        self._in_fault_episode = in_fault_episode
        self._had_active_fault = had_active_fault

    def _format_summary_locked(
        self,
        *,
        status: str,
        window_s: float,
        wedged_lanes: int,
        circuit_open: bool,
        q_union: FrozenSet[str],
        s_union: FrozenSet[str],
        escaped_calls: int,
        escaped_bytes: int,
        bypass_deltas: Dict[str, int],
        bypass_delta_total: int,
        breaker_open_delta: int,
        breaker_shadow_delta: int,
        shed_put_delta: int,
        q_event_delta: int,
        s_event_delta: int,
    ) -> str:
        inflight_ops = sum(v[0] for v in self._put_inflight_by_engine.values())
        inflight_blocks = sum(v[1] for v in self._put_inflight_by_engine.values())
        bypass_total = sum(self._bypass_totals.values())
        return (
            f"[FlexKV-L3-Fault] status={status} window={window_s:.1f}s pid={self._pid} "
            f"metadata_rpc_bypasses=+{bypass_delta_total}"
            f"(total={bypass_total},busy=+{bypass_deltas['busy']},"
            f"timeout=+{bypass_deltas['timeout']},error=+{bypass_deltas['error']},"
            f"wedged_lanes={wedged_lanes}) "
            f"circuit_open={1 if circuit_open else 0} "
            f"circuit_open_sessions=+{breaker_open_delta}"
            f"(total={self._breaker_totals['open']},"
            f"shadow=+{breaker_shadow_delta}/{self._breaker_totals['shadow']}) "
            f"shed_mooncake_put_ops=+{shed_put_delta}"
            f"(total={self._shed_put_total},inflight_ops={inflight_ops},"
            f"inflight_cpu_blocks={inflight_blocks}) "
            f"quarantined_peers={len(q_union)}{_format_peer_list(q_union)} "
            f"suspect_peers={len(s_union)}{_format_peer_list(s_union)} "
            f"peer_events=+{q_event_delta}q/+{s_event_delta}s "
            f"escaped_get_calls={escaped_calls} escaped_get_bytes={escaped_bytes}"
        )

    @staticmethod
    def _emit_log(record: Optional[Tuple[str, str]]) -> None:
        if record is None:
            return
        level, msg = record
        if level == "info":
            flexkv_logger.info(msg)
        else:
            flexkv_logger.warning(msg)


_OBSERVER_LOCK = threading.Lock()
_GLOBAL_OBSERVER: Optional[L3FaultObserver] = None


def get_l3_fault_observer() -> L3FaultObserver:
    """Return the process-wide L3 fault observer singleton (fork-safe)."""
    global _GLOBAL_OBSERVER
    pid = os.getpid()
    obs = _GLOBAL_OBSERVER
    if obs is not None and obs._pid == pid:
        return obs
    with _OBSERVER_LOCK:
        if _GLOBAL_OBSERVER is None or _GLOBAL_OBSERVER._pid != pid:
            _GLOBAL_OBSERVER = L3FaultObserver()
        return _GLOBAL_OBSERVER


def reset_l3_fault_observer(
    observer: Optional[L3FaultObserver] = None,
) -> Optional[L3FaultObserver]:
    """Replace or clear the global observer (primarily for deterministic tests)."""
    global _GLOBAL_OBSERVER
    with _OBSERVER_LOCK:
        previous = _GLOBAL_OBSERVER
        _GLOBAL_OBSERVER = observer
    if previous is not None and previous is not observer and previous._pid == os.getpid():
        with previous._lock:
            previous._cancel_periodic_log_locked()
    return previous
