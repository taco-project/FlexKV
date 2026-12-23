"""Progress-aware L3 admission and storage estimates. No GPU dependencies."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
import math
import os
import time
from typing import Callable, Optional, Tuple


DEFAULT_STORAGE_BW_BPS = 4e9
DEFAULT_STALL_THRESHOLD_S = 1.0
DEFAULT_DEV_HALF_LIFE_S = 10.0
DEFAULT_MAX_DEV_S = 15.0


@dataclass(frozen=True, slots=True)
class StorageRuntimeMetrics:
    bw_eff_bps: float = DEFAULT_STORAGE_BW_BPS
    native_bw_bps: float = 0.0
    reserved_bytes: int = 0
    tail_excess_s: float = 0.0
    stall_ewma: float = 0.0
    wasted_bytes: int = 0
    completed_bytes: int = 0
    query_p90_s: Optional[float] = None
    stalled_chunks: int = 0
    full_fetch_sessions: int = 0
    partial_fetch_sessions: int = 0
    partial_fetch_saved_tokens: int = 0
    fallback_sessions: int = 0
    deadline_sessions: int = 0
    max_reserved_bytes: int = 0
    risk_sample_at: Optional[float] = None
    risk_half_life_s: float = 0.0
    risk_decay_min_dt_s: float = 0.0
    circuit_open: bool = False
    circuit_open_sessions: int = 0
    circuit_shadow_sessions: int = 0

    @property
    def scheduler_visible_bw_bps(self) -> float:
        return self.bw_eff_bps

    @property
    def wasted_fetch_ratio(self) -> float:
        return self.wasted_bytes / max(1, self.completed_bytes + self.wasted_bytes)


class RobustStorageBandwidthTracker:
    def __init__(
        self, *, initial_bw_bps: float = DEFAULT_STORAGE_BW_BPS, window: int = 32,
        alpha: float = 0.2, stall_threshold_s: float = DEFAULT_STALL_THRESHOLD_S,
        clock: Callable[[], float] = time.monotonic,
        dev_half_life_s: Optional[float] = None,
        max_dev_s: Optional[float] = None,
    ):
        if dev_half_life_s is None:
            dev_half_life_s = float(
                os.getenv("FLEXKV_RECS_DEV_HALF_LIFE_S", str(DEFAULT_DEV_HALF_LIFE_S))
            )
        if max_dev_s is None:
            max_dev_s = float(
                os.getenv("FLEXKV_RECS_MAX_DEV_S", str(DEFAULT_MAX_DEV_S))
            )
        if not (
            initial_bw_bps > 0
            and window >= 4
            and 0 < alpha <= 1
            and stall_threshold_s > 0
            and math.isfinite(dev_half_life_s)
            and math.isfinite(max_dev_s)
            and max_dev_s > 0
        ):
            raise ValueError("invalid storage tracker settings")
        self.stall_threshold_s = stall_threshold_s
        self._clock = clock
        self._dev_half_life_s = float(dev_half_life_s)
        self._decay_min_dt_s = (
            min(1e-3, 1e-4 * self._dev_half_life_s) if self._dev_half_life_s > 0.0 else 0.0
        )
        self._max_dev_s = float(max_dev_s)
        self._last_fault_ts = 0.0
        self._alpha = alpha
        self._bucket_size = max(1, (window + 3) // 4)
        self._bucket_index = 0
        self._bucket_count = 0
        self._bucket0 = self._bucket1 = self._bucket2 = self._bucket3 = 0.0
        self._visible_ewma = initial_bw_bps
        self._consecutive_fast = 0
        self._consecutive_slow = 0
        self.dev_s = 0.0
        self.scheduler_visible_bw_bps = initial_bw_bps
        self.native_bw_bps = 0.0
        self.stall_ewma = 0.0
        self.wasted_bytes = 0
        self.completed_bytes = 0

    @property
    def bw_eff_bps(self) -> float:
        return self.scheduler_visible_bw_bps

    def stall_limit(self, expected_s: float) -> float:
        return max(self.stall_threshold_s, 3 * expected_s)

    def _decayed_risk_state(self, now: Optional[float] = None) -> Tuple[float, float]:
        dev_s = self.dev_s
        stall_ewma = self.stall_ewma
        if dev_s <= 0.0 and stall_ewma <= 0.0:
            return 0.0, 0.0
        half_life = self._dev_half_life_s
        if half_life <= 0.0:
            return dev_s, stall_ewma
        if now is None:
            now = float(self._clock())
        dt = now - self._last_fault_ts
        if dt > self._decay_min_dt_s:
            decay = 0.5 ** (dt / half_life)
            dev_s *= decay
            stall_ewma *= decay
            if dev_s < 1e-6:
                dev_s = 0.0
            if stall_ewma < 1e-6:
                stall_ewma = 0.0
        return dev_s, stall_ewma

    def note_stall(self) -> None:
        now: Optional[float] = None
        if self._dev_half_life_s > 0.0:
            now = float(self._clock())
            if self.dev_s > 0.0 or self.stall_ewma > 0.0:
                self.dev_s, self.stall_ewma = self._decayed_risk_state(now)
        self.stall_ewma += self._alpha * (1 - self.stall_ewma)
        if now is not None:
            self._last_fault_ts = now

    def _update_visible(self, bw: float, *, regime_shift: bool = False) -> None:
        if regime_shift:
            self._bucket0 = min(self._bucket0, max(bw, 0.5 * self._bucket0))
            self._bucket1 = min(self._bucket1, max(bw, 0.5 * self._bucket1))
            self._bucket2 = min(self._bucket2, max(bw, 0.5 * self._bucket2))
            self._bucket3 = min(self._bucket3, max(bw, 0.5 * self._bucket3))
            self._visible_ewma = max(bw, 0.1 * self._visible_ewma)
        else:
            if bw < 0.5 * self.scheduler_visible_bw_bps:
                self._bucket0 *= 0.75
                self._bucket1 *= 0.75
                self._bucket2 *= 0.75
                self._bucket3 *= 0.75
            self._visible_ewma += self._alpha * (bw - self._visible_ewma)
        # Rotate on valid deliveries, so a timeout cannot age out the window.
        if self._bucket_count == self._bucket_size:
            self._bucket_index = (self._bucket_index + 1) & 3
            self._bucket_count = 0
            if self._bucket_index == 0:
                self._bucket0 = 0.0
            elif self._bucket_index == 1:
                self._bucket1 = 0.0
            elif self._bucket_index == 2:
                self._bucket2 = 0.0
            else:
                self._bucket3 = 0.0
        self._bucket_count += 1
        if self._bucket_index == 0:
            self._bucket0 = max(self._bucket0, bw)
        elif self._bucket_index == 1:
            self._bucket1 = max(self._bucket1, bw)
        elif self._bucket_index == 2:
            self._bucket2 = max(self._bucket2, bw)
        else:
            self._bucket3 = max(self._bucket3, bw)
        self.scheduler_visible_bw_bps = max(
            self._visible_ewma, self._bucket0, self._bucket1, self._bucket2, self._bucket3
        )

    def record_chunk(
        self, nbytes: int, elapsed_s: float, *, committed_bytes: int,
        expected_s: Optional[float] = None, native_bw_bps: float = 0.0,
        read_failed: bool = False, timed_out: bool = False, stall_observed: bool = False,
        now: Optional[float] = None, clean_cache_miss: bool = False,
    ) -> None:
        self.completed_bytes += committed_bytes
        self.wasted_bytes += nbytes - committed_bytes
        if expected_s is None:
            expected_s = nbytes / self.bw_eff_bps
        slow = elapsed_s > self.stall_limit(expected_s)
        fault = slow or timed_out or read_failed or stall_observed
        residual = max(0.0, elapsed_s - expected_s)
        if read_failed or timed_out:
            residual = max(residual, expected_s)
        if (self.dev_s > 0.0 or self.stall_ewma > 0.0) and self._dev_half_life_s > 0.0:
            now = float(self._clock()) if now is None else now
            self.dev_s, self.stall_ewma = self._decayed_risk_state(now)
        self.dev_s += 0.5 * (residual - self.dev_s)
        if self.dev_s > self._max_dev_s:
            self.dev_s = self._max_dev_s
        elif self.dev_s < 1e-6:
            self.dev_s = 0.0
        if fault:
            if not stall_observed:
                self.stall_ewma += self._alpha * (1 - self.stall_ewma)
        else:
            self.stall_ewma *= 1 - self._alpha
            if self.stall_ewma < 1e-6:
                self.stall_ewma = 0.0
        if (self.dev_s > 0.0 or self.stall_ewma > 0.0) and self._dev_half_life_s > 0.0:
            self._last_fault_ts = float(self._clock()) if now is None else now
        if not (read_failed or timed_out or stall_observed or clean_cache_miss) and elapsed_s > 0:
            bw = nbytes / elapsed_s
            fast = (math.isfinite(bw) and bw > 4 * self.bw_eff_bps
                    and committed_bytes == nbytes and not slow)
            self._consecutive_fast = self._consecutive_fast + 1 if fast else 0
            if self._consecutive_fast >= 3:
                # A single very short completion can be timestamp noise. Follow a
                # sustained step up gradually, even with no intermediate samples.
                self._update_visible(min(bw, 2 * self.bw_eff_bps))
                self._consecutive_slow = 0
            elif bw > 0 and math.isfinite(bw) and bw <= 4 * self.bw_eff_bps:
                if slow and bw < 0.25 * self.bw_eff_bps:
                    self._consecutive_slow += 1
                    if self._consecutive_slow >= 2:
                        self._update_visible(bw, regime_shift=True)
                else:
                    self._consecutive_slow = 0
                    self._update_visible(bw)
            else:
                self._consecutive_slow = 0
            if not slow and native_bw_bps > 0 and math.isfinite(native_bw_bps):
                if not self.native_bw_bps:
                    self.native_bw_bps = native_bw_bps
                elif 0.25 * self.native_bw_bps <= native_bw_bps <= 4 * self.native_bw_bps:
                    self.native_bw_bps += self._alpha * (native_bw_bps - self.native_bw_bps)
        else:
            self._consecutive_fast = self._consecutive_slow = 0

    def metrics(
        self, *, reserved_bytes=0, query_p90_s=None, stalled_chunks=0,
        now: Optional[float] = None, snapshot_risk: bool = False, **session_counters,
    ) -> StorageRuntimeMetrics:
        risk_sample_at = None
        dev_s, stall_ewma = self.dev_s, self.stall_ewma
        if dev_s > 0.0 or stall_ewma > 0.0:
            if snapshot_risk:
                risk_sample_at = self._last_fault_ts
            else:
                dev_s, stall_ewma = self._decayed_risk_state(now)
        return StorageRuntimeMetrics(
            self.bw_eff_bps, self.native_bw_bps, reserved_bytes, 2.0 * dev_s,
            stall_ewma, self.wasted_bytes, self.completed_bytes, query_p90_s, stalled_chunks,
            risk_sample_at=risk_sample_at, risk_half_life_s=self._dev_half_life_s,
            risk_decay_min_dt_s=self._decay_min_dt_s, **session_counters,
        )


@dataclass(frozen=True, slots=True)
class RECSPrefetchCandidate:
    total_tokens: int
    local_ready_tokens: int
    remaining_l3_tokens: int
    remaining_l3_bytes: int
    is_inflight: bool = False
    query_pending: bool = False
    inflight_bytes: int = 0
    query_elapsed_s: float = 0.0
    inflight_stall_s: float = 0.0
    local_h2d_bytes: int = 0
    stall_detected: bool = False
    inflight_chunk_bytes: int = 0
    checkpoints: Tuple[int, ...] = ()
    block_size: int = 256
    min_load_tokens: int = 0
    request_age_s: float = 0.0
    cursor_tokens: int = 0
    swa_aware: bool = False
    ahead_inflight_bytes: Optional[int] = None
    query_end_tokens: Optional[int] = None


@dataclass(frozen=True, slots=True)
class RECSPrefetchSignals:
    gpu_queue_wait_s: float = 0.0
    prefill_cost_coeffs: Optional[Tuple[float, float]] = None
    estimate_prefill_s: Optional[Callable[[int, int], float]] = None
    prefill_throughput_tps: float = 80000.0
    h2d_bw_bps: float = math.inf
    pd_inflight_bytes: int = 0
    pd_bw_bps: float = math.inf
    shared_nic_contention_weight: float = 1.0
    risk_weight: float = 1.0
    hysteresis_s: float = 0.08
    safety_margin_s: float = 0.02
    initial_query_s: float = 0.01
    initial_storage_bw_bps: float = DEFAULT_STORAGE_BW_BPS
    enable_partial_fetch: bool = True
    slo_target_s: float = 0.0
    prefill_chunk_tokens: int = 32768
    pd_stall_s: float = 0.0

    def __post_init__(self):
        if not isinstance(self.prefill_chunk_tokens, int) or self.prefill_chunk_tokens < 0:
            raise ValueError("prefill_chunk_tokens must be a nonnegative integer")
        for name in ("prefill_throughput_tps", "h2d_bw_bps", "pd_bw_bps", "initial_storage_bw_bps"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "gpu_queue_wait_s", "pd_inflight_bytes", "shared_nic_contention_weight", "risk_weight",
            "hysteresis_s", "safety_margin_s", "initial_query_s", "slo_target_s", "pd_stall_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.prefill_cost_coeffs is not None:
            linear, attention = self.prefill_cost_coeffs
            if any(not math.isfinite(value) or value < 0 for value in (linear, attention)):
                raise ValueError("prefill cost coefficients must be finite and nonnegative")

    def prefill_s(self, total: int, cached: int) -> float:
        if self.estimate_prefill_s is not None:
            estimate = self.estimate_prefill_s(total, cached)
            if math.isfinite(estimate) and estimate >= 0:
                return estimate
        if self.prefill_cost_coeffs is not None:
            linear, attention = self.prefill_cost_coeffs
            return (total - cached) * (linear + attention * (total + cached) / 2)
        return (total - cached) / self.prefill_throughput_tps


@dataclass(frozen=True, slots=True)
class Decision:
    should_wait: bool
    should_seal_fallback: bool
    dynamic_deadline_s: float
    etc_fetch_s: float
    etc_recompute_s: float
    crit_bw_bps: float
    effective_cached_tokens: int
    cap_end_tokens: Optional[int] = None


class RECSPrefetchAdvisor:
    def __init__(self, **signals):
        self.signals = RECSPrefetchSignals(**signals)
        self._signals_version = 0

    def update_signals(self, **signals) -> None:
        unchanged = True
        for name, value in signals.items():
            old = getattr(self.signals, name)
            if name == "gpu_queue_wait_s" and math.isfinite(value) and 0 <= value and abs(value - old) <= 1e-4:
                continue
            if value != old:
                unchanged = False
                break
        if unchanged:
            return
        updated = replace(self.signals, **signals)
        if updated != self.signals:
            self.signals = updated
            self._signals_version += 1

    def update_runtime_signals(self, *, gpu_queue_wait_s, pd_inflight_bytes, pd_bw_bps, pd_stall_s=0.0):
        if (not math.isfinite(gpu_queue_wait_s) or gpu_queue_wait_s < 0
                or not math.isfinite(pd_inflight_bytes) or pd_inflight_bytes < 0
                or not pd_bw_bps > 0 or not math.isfinite(pd_stall_s) or pd_stall_s < 0):
            raise ValueError("invalid runtime signals")
        signals = self.signals
        if (abs(gpu_queue_wait_s - signals.gpu_queue_wait_s) > 1e-4
                or pd_inflight_bytes != signals.pd_inflight_bytes
                or pd_bw_bps != signals.pd_bw_bps or pd_stall_s != signals.pd_stall_s):
            object.__setattr__(signals, "gpu_queue_wait_s", gpu_queue_wait_s)
            object.__setattr__(signals, "pd_inflight_bytes", pd_inflight_bytes)
            object.__setattr__(signals, "pd_bw_bps", pd_bw_bps)
            object.__setattr__(signals, "pd_stall_s", pd_stall_s)
            self._signals_version += 1

    def evaluate_batch(self, candidates, storage: StorageRuntimeMetrics, *, now: Optional[float] = None):
        """Evaluate candidates in scheduler order; deadlines are absolute on the supplied clock."""
        signals = self.signals
        bandwidth = storage.bw_eff_bps or signals.initial_storage_bw_bps
        inv_bw = 1.0 / bandwidth
        virt_gpu_queue_s = signals.gpu_queue_wait_s
        reserved_bytes = storage.reserved_bytes
        max_reserved_bytes = storage.max_reserved_bytes
        added_l3_bytes = 0
        est_fn = signals.estimate_prefill_s
        coeffs = signals.prefill_cost_coeffs
        simple_prefill = est_fn is None and coeffs is None
        step_size = 0 if simple_prefill else signals.prefill_chunk_tokens
        enable_partial = signals.enable_partial_fetch
        slo_target = signals.slo_target_s
        inv_tps = 1.0 / signals.prefill_throughput_tps
        inv_h2d = 0.0 if math.isinf(signals.h2d_bw_bps) else (1.0 / signals.h2d_bw_bps)
        pd_inflight = signals.pd_inflight_bytes
        pd_scale = (
            0.0
            if math.isinf(signals.pd_bw_bps) or pd_inflight == 0
            else signals.shared_nic_contention_weight / signals.pd_bw_bps
        )
        risk_weight = signals.risk_weight
        hysteresis_s = signals.hysteresis_s
        safety_margin_s = signals.safety_margin_s
        init_query_s = signals.initial_query_s
        tail_excess_s = storage.tail_excess_s
        stall_ewma = storage.stall_ewma
        if storage.risk_sample_at is not None and storage.risk_half_life_s > 0.0:
            if now is None:
                now = time.monotonic()
            age = now - storage.risk_sample_at
            if age > storage.risk_decay_min_dt_s:
                decay = 0.5 ** (age / storage.risk_half_life_s)
                tail_excess_s *= decay
                stall_ewma *= decay
                if tail_excess_s < 2e-6:
                    tail_excess_s = 0.0
                if stall_ewma < 1e-6:
                    stall_ewma = 0.0
        if now is None:
            now = 0.0
        stalled_chunks = storage.stalled_chunks
        base_ewma_risk = DEFAULT_STALL_THRESHOLD_S * stall_ewma if stall_ewma >= 0.05 else 0.0
        base_risk = base_ewma_risk if base_ewma_risk > tail_excess_s else tail_excess_s
        knee_pad = 1.5 * tail_excess_s
        if knee_pad < 0.08:
            knee_pad = 0.08
        query_p90_raw = storage.query_p90_s
        query_p90_val = init_query_s if query_p90_raw is None else query_p90_raw
        prefill_s_fn = signals.prefill_s
        inf_val = math.inf
        decisions = []
        append = decisions.append
        for candidate in candidates:
            total = candidate.total_tokens
            local_ready = candidate.local_ready_tokens
            cached = total if total < local_ready else local_ready
            cand_end = cached + candidate.remaining_l3_tokens
            target = total if total < cand_end else cand_end
            nbytes = candidate.remaining_l3_bytes
            inflight_b = candidate.inflight_bytes
            ahead = candidate.ahead_inflight_bytes
            if ahead is None:
                ahead = reserved_bytes + added_l3_bytes - inflight_b
                if ahead < 0:
                    ahead = 0
            else:
                ahead += added_l3_bytes
            h2d_local_s = candidate.local_h2d_bytes * inv_h2d
            if simple_prefill:
                prefill = (total - cached) * inv_tps
                fetch_compute = (total - target) * inv_tps
            elif est_fn is not None:
                prefill = est_fn(total, cached)
                if not math.isfinite(prefill) or prefill < 0:
                    prefill = ((total - cached) * (coeffs[0] + coeffs[1] * (total + cached) / 2)
                               if coeffs is not None else (total - cached) * inv_tps)
                fetch_compute = est_fn(total, target)
                if not math.isfinite(fetch_compute) or fetch_compute < 0:
                    fetch_compute = ((total - target) * (coeffs[0] + coeffs[1] * (total + target) / 2)
                                     if coeffs is not None else (total - target) * inv_tps)
            else:
                prefill = prefill_s_fn(total, cached)
                fetch_compute = prefill_s_fn(total, target)
            recompute = (virt_gpu_queue_s if virt_gpu_queue_s > h2d_local_s else h2d_local_s) + prefill
            query_s = 0.0
            if candidate.query_pending and target == cached:
                rem_q = candidate.query_elapsed_s - query_p90_val
                query_s = rem_q if rem_q > query_p90_val else query_p90_val
                query_end = candidate.query_end_tokens
                fetch_compute = (0.0 if query_end is None or query_end >= total
                                 else prefill_s_fn(total, max(cached, query_end)))
            if pd_scale:
                min_pd = nbytes if nbytes < pd_inflight else pd_inflight
                pd_s = min_pd * pd_scale
            else:
                pd_s = 0.0
            risk = base_risk
            hazard = False
            stall_s = candidate.inflight_stall_s
            if stall_s or candidate.stall_detected:
                expected_chunk_s = (candidate.inflight_chunk_bytes or inflight_b) * inv_bw
                if (candidate.stall_detected
                        or stall_s >= max(DEFAULT_STALL_THRESHOLD_S, expected_chunk_s + knee_pad)):
                    hazard = True
                    scaled_stall = 2.5 * stall_s
                    if scaled_stall < DEFAULT_STALL_THRESHOLD_S:
                        scaled_stall = DEFAULT_STALL_THRESHOLD_S
                    if scaled_stall > risk:
                        risk = scaled_stall
                elif stall_s > expected_chunk_s + knee_pad:
                    risk = max(risk, 1.5 * (stall_s - expected_chunk_s))
            elif stalled_chunks > 0 and not candidate.is_inflight and (
                ahead > 0 or reserved_bytes > 0 or candidate.query_pending
            ):
                # Price single-peer / transient stalls as latency risk so healthy
                # peers with free read lanes and byte capacity can still proceed;
                # only force hazard=True when multiple lanes stall or not even a
                # single block/chunk can fit in remaining byte capacity.
                rem_tokens = max(1, target - cached)
                rem_blocks = max(1, (rem_tokens + max(1, candidate.block_size) - 1) // max(1, candidate.block_size))
                min_chunk_bytes = max(1, (nbytes + rem_blocks - 1) // rem_blocks) if nbytes > 0 else 1
                capacity_exhausted = bool(
                    max_reserved_bytes > 0
                    and (max_reserved_bytes - reserved_bytes) < min_chunk_bytes
                )
                if stalled_chunks >= 4 or capacity_exhausted:
                    hazard = True
                channel_stall_risk = DEFAULT_STALL_THRESHOLD_S * stalled_chunks
                if hazard and channel_stall_risk < 2.5 * DEFAULT_STALL_THRESHOLD_S:
                    channel_stall_risk = 2.5 * DEFAULT_STALL_THRESHOLD_S
                if channel_stall_risk > risk:
                    risk = channel_stall_risk
            risk_s = risk_weight * risk
            if nbytes and pd_inflight and signals.pd_stall_s:
                # Shared-link backlog is already priced by bytes/rate. Charge
                # the observed stall for both full and partial reads.
                risk_s += signals.shared_nic_contention_weight * signals.pd_stall_s
            h2d_fetch_s = h2d_local_s + nbytes * inv_h2d
            fixed_s = fetch_compute + pd_s + risk_s + safety_margin_s
            read_bytes = ahead + nbytes if nbytes else 0
            restore_s = query_s + read_bytes * inv_bw + h2d_fetch_s
            fetch = (virt_gpu_queue_s if virt_gpu_queue_s > restore_s else restore_s) + fixed_s
            allowance = recompute + (hysteresis_s if candidate.is_inflight else 0.0)
            budget = allowance - fixed_s
            transfer_budget = budget - query_s - h2d_fetch_s
            wait = (not hazard) and (target > cached or candidate.query_pending) and (fetch < allowance)
            if not read_bytes:
                critical_bw = 0.0
            elif transfer_budget > 0.0 and budget >= virt_gpu_queue_s:
                critical_bw = read_bytes / transfer_budget
            else:
                critical_bw = inf_val
            # An already-running read may normally use hysteresis, but an SLO
            # feasible recompute must beat an infeasible full fetch.
            rem_slo = slo_target - candidate.request_age_s
            if slo_target > 0 and fetch > rem_slo and recompute <= rem_slo:
                wait = False
                allowance = recompute
            cap = None
            partial_compute = partial_contention = 0.0
            partial_bytes = nbytes
            if (enable_partial and not hazard and not candidate.query_pending
                    and target > cached and nbytes > 0
                    and (virt_gpu_queue_s > 0 or slo_target > 0
                         or (step_size and total - cached > step_size))):
                span = target - cached
                b3 = nbytes / span
                r0 = query_s + ahead * inv_bw + h2d_local_s
                alpha = b3 * (inv_bw + inv_h2d + (pd_scale if nbytes < pd_inflight else 0.0))
                overlap = int((virt_gpu_queue_s - r0) / alpha) if alpha > 0 and virt_gpu_queue_s > r0 else 0
                slo_x = 0
                if slo_target > 0 and fetch > rem_slo and rem_slo > r0 + risk_s + safety_margin_s:
                    slope = alpha - (prefill - fetch_compute) / span
                    if slope > 0:
                        slo_x = int((rem_slo - r0 - prefill - risk_s - safety_margin_s) / slope)
                points = candidate.checkpoints
                if overlap <= 0 and slo_x <= 0:
                    ends = ()
                elif points:
                    i = bisect_right(points, cached + overlap) - 1 if overlap > 0 else -1
                    j = bisect_right(points, cached + slo_x) - 1 if slo_x > 0 else -1
                    p_ov = points[i] if i >= 0 else cached
                    p_slo = points[j] if j >= 0 else cached
                    ends = (p_ov,) if p_ov == p_slo else (p_ov, p_slo)
                elif candidate.swa_aware:
                    ends = ()
                else:
                    block = max(1, candidate.block_size)
                    e_ov = (cached + overlap) // block * block if overlap > 0 else cached
                    e_slo = (cached + slo_x) // block * block if slo_x > 0 else cached
                    ends = (e_ov,) if e_ov == e_slo else (e_ov, e_slo)
                if step_size and total - cached > step_size:
                    # Fetch enough to drop one entire GPU prefill step.
                    step_end = total - ((total - cached - 1) // step_size) * step_size
                    index = bisect_left(points, step_end) if points else 0
                    if index < len(points):
                        step_end = points[index]
                    elif candidate.swa_aware:
                        step_end = cached
                    else:
                        block = max(1, candidate.block_size)
                        step_end = ((step_end + block - 1) // block) * block
                    if cached < step_end < target and step_end not in ends:
                        ends += (step_end,)
                best = fetch if wait else allowance
                partial_fixed = risk_s + safety_margin_s
                io_slope = b3 * (inv_bw + inv_h2d)
                for end in ends:  # At most three endpoints.
                    if not (cached < end < target and end >= candidate.cursor_tokens
                            and end - cached >= candidate.min_load_tokens):
                        continue
                    count = end - cached
                    if simple_prefill:
                        compute = (total - end) * inv_tps
                    elif est_fn is not None:
                        compute = est_fn(total, end)
                        if not math.isfinite(compute) or compute < 0:
                            compute = ((total - end) * (coeffs[0] + coeffs[1] * (total + end) / 2)
                                       if coeffs is not None else (total - end) * inv_tps)
                    else:
                        compute = prefill_s_fn(total, end)
                    restore = r0 + count * io_slope
                    contention = 0.0
                    if pd_scale:
                        pn = b3 * count
                        contention = (pn if pn < pd_inflight else pd_inflight) * pd_scale
                    etc = (virt_gpu_queue_s if virt_gpu_queue_s > restore else restore) + compute + contention + partial_fixed
                    if etc < best:
                        best, cap, partial_compute, partial_contention, partial_bytes = (
                            etc, end, compute, contention, int(b3 * count)
                        )
                if cap is not None:
                    wait = True
            effective_budget = budget
            if cap is not None:
                cap_allowance = (min(allowance, rem_slo)
                                 if slo_target > 0 and best <= rem_slo < allowance
                                 else allowance)
                effective_budget = cap_allowance - (partial_compute + partial_contention + partial_fixed)
            append(Decision(
                wait, not wait, now + (effective_budget if effective_budget > 0.0 else 0.0), fetch, recompute,
                critical_bw, (cap if cap is not None else target) if wait else cached, cap,
            ))
            if wait:
                rem_new = partial_bytes - inflight_b
                if rem_new > 0:
                    added_l3_bytes += rem_new
                virt_gpu_queue_s += partial_compute if cap is not None else fetch_compute
            else:
                virt_gpu_queue_s += prefill
        return decisions
