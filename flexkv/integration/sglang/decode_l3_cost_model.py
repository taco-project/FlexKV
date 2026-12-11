"""Online admission and wait policy for a single Decode reader. The reader owns the lock."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class DecodeL3CostSettings:
    cost_model: bool = False
    page_size: int = 256
    min_pull_pages: int = 4
    slot_reserve_pages: int = 64
    probe_wave_pages: int = 16
    cold_hit_threshold: float = 0.20
    pd_rdma_bw_mbps: float = 5000.0  # Decimal MB/s.
    min_net_gain_ms: float = 0.25
    max_decode_load: float = 0.90
    pod_max_inflight: int = 2
    wait_budget_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.cost_model, bool):
            raise ValueError("cost_model must be a Boolean")
        for name in ("page_size", "min_pull_pages", "slot_reserve_pages", "probe_wave_pages", "pod_max_inflight"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (
            0 <= self.cold_hit_threshold <= 1
            and 0 < self.max_decode_load <= 1
            and 1 <= self.pd_rdma_bw_mbps < math.inf
            and 0 <= self.min_net_gain_ms < math.inf
            and 0 <= self.wait_budget_s < math.inf
        ):
            raise ValueError("Invalid Decode L3 cost model threshold, bandwidth or wait budget")


class DecodeL3AttemptProgress(Protocol):
    start: int
    ready: int
    target_end: int
    decode_load: float


def _ewma(previous, sample, alpha, low, high):
    return min(high, max(low, previous + alpha * (sample - previous)))


def _finite(value, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    return default


class DecodeL3CostModel:
    def __init__(self, settings: DecodeL3CostSettings, slot_pages: int):
        if slot_pages < 1:
            raise ValueError("slot_pages must be positive")
        self.settings = settings
        self.reserve_pages = min(settings.slot_reserve_pages, slot_pages)
        self.ewma_store_mbps = 8000.0
        self.ewma_store_rpc_ms = 0.8
        self.ewma_h2d_mbps = 24000.0
        self.ewma_hit_rate = 0.65
        self.ewma_adoption_rate = 0.90
        self.wasted_prefetched_pages = 0
        self.zero_hit_streak = 0
        self.cold_probe_skips = 0
        self.last_dynamic_wait_ms = 0.0
        self.stats = Counter(
            cost_cold_probes=0,
            cost_probe_waves=0,
            cost_ramp_waves=0,
            cost_full_waves=0,
            cost_wait_checks=0,
            settled_prefetched_pages=0,
        )

    def observe_store_wave(
        self,
        requested_bytes: int,
        usable_hit_pages: int,
        requested_pages: int,
        elapsed_s: float,
        *,
        transfer_hit_pages: int | None = None,
    ) -> None:
        elapsed_s = _finite(elapsed_s, 0.0)
        if usable_hit_pages > 0:
            self.zero_hit_streak = 0
            self.cold_probe_skips = 0
        if elapsed_s <= 0 or requested_pages <= 0 or requested_bytes <= 0:
            return
        tx_hits = usable_hit_pages if transfer_hit_pages is None else max(usable_hit_pages, int(transfer_hit_pages))
        if tx_hits > 0:
            hit_bytes = requested_bytes * tx_hits / requested_pages
            if tx_hits >= 2 or hit_bytes >= 262_144:
                tx_elapsed_s = elapsed_s
                if tx_hits >= 4:
                    tx_elapsed_s = max(elapsed_s * 0.5, elapsed_s - self.ewma_store_rpc_ms * 1e-3)
                self.ewma_store_mbps = _ewma(
                    self.ewma_store_mbps, hit_bytes / (tx_elapsed_s * 1e6), 0.2, 100.0, 100000.0
                )
        if requested_pages <= 4 or tx_hits == 0:
            residual_ms = max(0.05, elapsed_s * 1000 - requested_bytes / (self.ewma_store_mbps * 1e3))
            self.ewma_store_rpc_ms = _ewma(self.ewma_store_rpc_ms, residual_ms, 0.2, 0.05, 50.0)

    def observe_h2d_copy(self, copied_bytes: int, elapsed_ms: float) -> None:
        elapsed_ms = _finite(elapsed_ms, 0.0)
        if copied_bytes > 0 and elapsed_ms > 0:
            self.ewma_h2d_mbps = _ewma(self.ewma_h2d_mbps, copied_bytes / (elapsed_ms * 1e3), 0.2, 500, 200000)

    def observe_attempt_result(self, hit_pages: int, target_pages: int) -> None:
        if target_pages > 0:
            self.ewma_hit_rate = _ewma(self.ewma_hit_rate, hit_pages / target_pages, 0.25, 0.0, 1.0)
            if hit_pages > 0:
                self.zero_hit_streak = 0
                self.cold_probe_skips = 0
            else:
                self.zero_hit_streak += 1

    def observe_adoption(self, adopted_pages: int, prefetched_pages: int) -> None:
        if prefetched_pages > 0:
            self.stats["settled_prefetched_pages"] += prefetched_pages
            self.ewma_adoption_rate = _ewma(self.ewma_adoption_rate, adopted_pages / prefetched_pages, 0.2, 0.0, 1.0)
            self.wasted_prefetched_pages += prefetched_pages - adopted_pages

    def is_cold(self) -> bool:
        return self.ewma_hit_rate < self.settings.cold_hit_threshold or self.zero_hit_streak >= 2

    def evaluate_admission(
        self,
        candidate_pages: int,
        page_bytes: int,
        free_slots: int,
        total_slots: int,
        active_h2d: int,
        max_inflight: int,
        decode_load: float = 0.0,
        suffix_tokens: int = 0,
        mm_candidate_tokens: int = 0,
        *,
        pod_busy: int = 0,
        pod_max_inflight: int | None = None,
    ) -> tuple[bool, str | None]:
        settings = self.settings
        if not settings.cost_model:
            return True, None
        if candidate_pages < settings.min_pull_pages:
            return False, "skip_cost_min_pages"
        small = candidate_pages < self.reserve_pages
        pod_limit = settings.pod_max_inflight if pod_max_inflight is None else pod_max_inflight
        last_pod_slot = pod_busy > 0 and pod_busy == pod_limit - 1
        if pod_busy >= pod_limit:
            return False, "skip_cost_pod_pressure"
        if active_h2d >= max_inflight and free_slots <= 1:
            return False, "skip_cost_rank_busy"
        if last_pod_slot and small:
            return False, "skip_cost_pod_pressure"
        if total_slots >= 2 and free_slots <= 1 and small and mm_candidate_tokens < settings.min_pull_pages * settings.page_size:
            return False, "skip_cost_slot_reserve"
        load = min(max(_finite(decode_load, 0.0), 0.0), 1.5)
        suffix_tokens = max(0, int(_finite(suffix_tokens, 0.0)))
        h2d_util = active_h2d / max(1, max_inflight)
        if load >= settings.max_decode_load and h2d_util >= 1.0 and small:
            return False, "skip_cost_tpot_pressure"

        nbytes = candidate_pages * page_bytes
        pd_save_ms = nbytes / (settings.pd_rdma_bw_mbps * 1e3)
        h2d_ms = nbytes / (self.ewma_h2d_mbps * 1e3)
        store_ms = self.ewma_store_rpc_ms + nbytes / (self.ewma_store_mbps * 1e3)
        prefill_slack_ms = suffix_tokens * 0.002
        store_drag_ms = 0.25 * max(0.0, store_ms - 2.0 * pd_save_ms - prefill_slack_ms)
        effective_yield = max(0.35, self.ewma_hit_rate) * max(0.25, self.ewma_adoption_rate)
        # Only adopted pages save P->D and incur H2D. Discarded GETs still occupy the shared fabric.
        copy_ms = h2d_ms * (1.0 + 2.5 * max(0.0, load - 0.5) ** 2 + 0.5 * h2d_util)
        waste_contention_ms = 0.10 * (1.0 - self.ewma_adoption_rate) * store_ms
        net_gain_ms = effective_yield * (pd_save_ms - copy_ms) - 0.15 * load - store_drag_ms - waste_contention_ms
        if net_gain_ms < settings.min_net_gain_ms:
            return False, "skip_cost_low_roi"
        if last_pod_slot and net_gain_ms < 2 * settings.min_net_gain_ms:
            return False, "skip_cost_pod_pressure"
        if not self.is_cold():
            return True, None
        if free_slots >= 2 or self.cold_probe_skips >= 3:
            self.cold_probe_skips = 0
            self.stats["cost_cold_probes"] += 1
            return True, None
        self.cold_probe_skips += 1
        return False, "skip_cost_low_roi"

    def select_get_wave_pages(self, get_wave_pages: int, ready_pages: int) -> int:
        if not self.settings.cost_model:
            return get_wave_pages
        probe = self.settings.probe_wave_pages
        if ready_pages == 0:
            self.stats["cost_probe_waves"] += 1
            first = probe if self.is_cold() or self.ewma_adoption_rate < 0.75 else max(probe, 32)
            return min(get_wave_pages, first)
        wave = min(get_wave_pages, max(probe * 2, ready_pages * 2))
        self.stats["cost_full_waves" if wave == get_wave_pages else "cost_ramp_waves"] += 1
        return wave

    def compute_wait_budget_s(
        self, job: DecodeL3AttemptProgress, page_bytes: int, active_h2d: int, max_inflight: int, decode_load: float | None = None
    ) -> float:
        self.stats["cost_wait_checks"] += 1
        remaining = max(0, job.target_end - job.ready)
        if remaining == 0:
            self.last_dynamic_wait_ms = 0.0
            return 0.0

        confirmed = job.ready > job.start
        probability = self.ewma_hit_rate
        if confirmed:
            probability = max(0.85, probability)
        elif self.zero_hit_streak >= 4:
            probability = 0.0

        load = min(max(_finite(job.decode_load if decode_load is None else decode_load, 0.0), 0.0), 1.5)
        t = min(1.0, max(0.0, (load - 0.5) / max(1e-6, self.settings.max_decode_load - 0.5)))
        scale = 1 - 0.85 * t
        if active_h2d >= max_inflight:
            scale *= 0.5
        rem_bytes = remaining * page_bytes
        save_s = rem_bytes / (self.settings.pd_rdma_bw_mbps * 1e6)
        copy_s = rem_bytes / (self.ewma_h2d_mbps * 1e6)
        store_s = self.ewma_store_rpc_ms * 1e-3 + rem_bytes / (self.ewma_store_mbps * 1e6)
        slack_s = max(0.0, _finite(getattr(job, "suffix_tokens", 0), 0.0)) * 2e-6
        congestion_scale = 1.0
        if store_s > save_s + slack_s:
            congestion_scale = max(0.0, (save_s + slack_s) / max(1e-6, store_s))
        budget = min(self.settings.wait_budget_s, probability * max(0.0, save_s - copy_s) * congestion_scale * scale)
        if not confirmed:
            budget = min(budget, max(0.002, 2.5 * store_s))
            if self.is_cold():
                budget = min(budget, 0.002)
        self.last_dynamic_wait_ms = budget * 1000
        return budget

    def snapshot(self):
        return dict(
            self.stats,
            enabled=self.settings.cost_model,
            ewma_store_mbps=self.ewma_store_mbps,
            ewma_store_rpc_ms=self.ewma_store_rpc_ms,
            ewma_h2d_mbps=self.ewma_h2d_mbps,
            ewma_hit_rate=self.ewma_hit_rate,
            ewma_adoption_rate=self.ewma_adoption_rate,
            wasted_prefetched_pages=self.wasted_prefetched_pages,
            zero_hit_streak=self.zero_hit_streak,
            cold_probe_skips=self.cold_probe_skips,
            last_dynamic_wait_ms=self.last_dynamic_wait_ms,
        )
