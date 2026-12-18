from dataclasses import replace

import pytest

from flexkv.prefetch.recs import (
    RECSPrefetchAdvisor,
    RECSPrefetchCandidate,
    RobustStorageBandwidthTracker,
    StorageRuntimeMetrics,
)

pytestmark = pytest.mark.unit


def test_storage_outliers_do_not_change_either_bandwidth_and_faults_decay():
    tracker = RobustStorageBandwidthTracker()
    nbytes = 40_000_000

    def healthy():
        tracker.record_chunk(nbytes, 0.01, committed_bytes=nbytes, native_bw_bps=8e9)

    for _ in range(32):
        healthy()
    tracker.record_chunk(nbytes, 9.5, committed_bytes=0, native_bw_bps=nbytes / 9.5)
    tracker.record_chunk(nbytes, 0.01, committed_bytes=nbytes // 2, read_failed=True)
    assert tracker.bw_eff_bps == pytest.approx(4e9)
    assert tracker.native_bw_bps == pytest.approx(8e9)
    assert tracker.stall_ewma > 0
    assert tracker.metrics().tail_excess_s > 0
    assert tracker.metrics().wasted_fetch_ratio == pytest.approx(1.5 / 34)
    for _ in range(80):
        healthy()
    assert tracker.stall_ewma == tracker.metrics().tail_excess_s == 0.0



def test_sustained_fast_completions_recover_without_intermediate_samples():
    tracker = RobustStorageBandwidthTracker()
    def complete(rate, **kwargs):
        tracker.record_chunk(40_000_000, 40_000_000 / rate,
                             committed_bytes=40_000_000, **kwargs)
    for _ in range(8):
        complete(2e9)
    initial = tracker.bw_eff_bps
    complete(25e9)
    complete(25e9, read_failed=True)
    complete(25e9)
    assert tracker.bw_eff_bps == initial
    for _ in range(64):
        complete(25e9)
    assert tracker.bw_eff_bps == pytest.approx(25e9, rel=0.05)



def test_stalled_shared_pd_cannot_turn_recompute_into_a_wait():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=80000, h2d_bw_bps=24e9,
                                  safety_margin_s=0, enable_partial_fetch=True)
    candidate = RECSPrefetchCandidate(32000, 0, 32000, 800_000_000)
    metrics = StorageRuntimeMetrics(bw_eff_bps=4e9)
    def decision(debt, stall):
        advisor.update_runtime_signals(gpu_queue_wait_s=0, pd_inflight_bytes=debt,
                                       pd_bw_bps=4e9, pd_stall_s=stall)
        return advisor.evaluate_batch([candidate], metrics)[0]
    assert decision(0, 0).should_wait
    healthy, stalled = decision(800_000_000, 0), decision(800_000_000, 2.1)
    assert healthy.etc_recompute_s == pytest.approx(0.4)
    assert healthy.etc_fetch_s == pytest.approx(0.433333333)
    assert not healthy.should_wait and not stalled.should_wait
    assert stalled.etc_fetch_s == pytest.approx(healthy.etc_fetch_s + 2.1)



def test_cold_storage_does_not_learn_from_first_timeout():
    tracker = RobustStorageBandwidthTracker()
    tracker.record_chunk(4_000_000, 9.5, committed_bytes=4_000_000)
    assert tracker.bw_eff_bps == 4e9
    assert tracker.stall_ewma > 0
    assert tracker.metrics().tail_excess_s == pytest.approx(9.499)



def test_bandwidth_filter_rolls_over_for_sustained_non_timeout_drop():
    tracker = RobustStorageBandwidthTracker(window=8)
    for _ in range(8):
        tracker.record_chunk(40_000_000, 0.01, committed_bytes=40_000_000)
    for _ in range(16):
        tracker.record_chunk(40_000_000, 9.5, committed_bytes=40_000_000, timed_out=True)
    assert tracker.bw_eff_bps == pytest.approx(4e9)
    for _ in range(16):
        tracker.record_chunk(40_000_000, 0.04, committed_bytes=40_000_000)
    assert 1e9 <= tracker.bw_eff_bps < 1.1e9



@pytest.mark.parametrize("rate", [500_000_000, 100_000_000])
def test_sustained_congestion_downshifts_and_enables_partial_fetch(rate):
    tracker = RobustStorageBandwidthTracker()
    chunk = 32_000_000
    for _ in range(32):
        tracker.record_chunk(chunk, chunk / 4e9, committed_bytes=chunk)
    rates = []
    for _ in range(40):
        tracker.record_chunk(chunk, chunk / rate, committed_bytes=chunk)
        rates.append(tracker.bw_eff_bps)
    assert all(a >= b >= rate for a, b in zip(rates, rates[1:]))
    assert rates[26] <= 1.1 * rate

    advisor = RECSPrefetchAdvisor(gpu_queue_wait_s=0.2, prefill_throughput_tps=2500,
                                  safety_margin_s=0, hysteresis_s=0)
    candidate = RECSPrefetchCandidate(1000, 0, 1000, 256_000_000, block_size=1)
    decision = advisor.evaluate_batch([candidate], tracker.metrics())[0]
    assert decision.should_wait and not decision.should_seal_fallback
    assert decision.cap_end_tokens is not None
    assert 0 < decision.cap_end_tokens < candidate.total_tokens



def test_consecutive_extreme_successes_downshift_but_fault_breaks_streak():
    tracker = RobustStorageBandwidthTracker()
    chunk = 128_000_000
    for _ in range(8):
        tracker.record_chunk(chunk, chunk / 4e9, committed_bytes=chunk)
    tracker.record_chunk(chunk, 1.28, committed_bytes=chunk)
    assert tracker.bw_eff_bps == 4e9
    tracker.record_chunk(chunk, 1.28, committed_bytes=0, timed_out=True)
    tracker.record_chunk(chunk, 1.28, committed_bytes=chunk)
    assert tracker.bw_eff_bps == 4e9
    tracker.record_chunk(chunk, 1.28, committed_bytes=chunk)
    assert tracker.bw_eff_bps == pytest.approx(2e9)
    for _ in range(10):
        tracker.record_chunk(chunk, 1.28, committed_bytes=chunk)
    assert 100_000_000 <= tracker.bw_eff_bps <= 200_000_000
    for _ in range(32):
        tracker.record_chunk(chunk, 1.28, committed_bytes=chunk)
    assert 100_000_000 <= tracker.bw_eff_bps <= 110_000_000



def test_runtime_signals_version_changes_only_for_material_updates():
    advisor = RECSPrefetchAdvisor()
    advisor.update_runtime_signals(gpu_queue_wait_s=0.00005, pd_inflight_bytes=0, pd_bw_bps=float("inf"))
    advisor.update_signals(gpu_queue_wait_s=0.00005)
    assert advisor._signals_version == 0
    advisor.update_runtime_signals(gpu_queue_wait_s=0.001, pd_inflight_bytes=42, pd_bw_bps=1e9)
    assert advisor._signals_version == 1
    advisor.update_runtime_signals(gpu_queue_wait_s=0.001, pd_inflight_bytes=42, pd_bw_bps=1e9)
    assert advisor._signals_version == 1



def test_burst_updates_both_virtual_queues_in_order():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100_000)
    candidate = RECSPrefetchCandidate(100_000, 0, 100_000, 200_000_000)
    decisions = advisor.evaluate_batch([candidate] * 24, StorageRuntimeMetrics(bw_eff_bps=1e9), now=10)
    assert 0 < sum(decision.should_wait for decision in decisions) < 24
    assert decisions[0].should_wait
    assert decisions[0].dynamic_deadline_s == pytest.approx(10.98)
    assert decisions[0].crit_bw_bps == pytest.approx(200_000_000 / 0.98)
    first_fallback = next(index for index, decision in enumerate(decisions) if decision.should_seal_fallback)
    assert decisions[first_fallback].etc_fetch_s > decisions[0].etc_fetch_s
    assert decisions[first_fallback + 1].etc_recompute_s == pytest.approx(2.0)
    assert decisions[first_fallback + 1].should_wait



def test_full_fetch_adds_uncached_suffix_to_next_gpu_queue():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100, safety_margin_s=0,
                                  hysteresis_s=0, enable_partial_fetch=False)
    first = RECSPrefetchCandidate(100, 0, 60, 10_000_000)
    second = RECSPrefetchCandidate(100, 0, 100, 10_000_000)
    decisions = advisor.evaluate_batch([first, second], StorageRuntimeMetrics(bw_eff_bps=100_000_000))
    assert decisions[0].should_wait and decisions[0].cap_end_tokens is None
    assert decisions[1].etc_recompute_s == pytest.approx(0.4 + 1.0)



def test_scheduler_signals_change_marginal_etc():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100_000)
    candidate = RECSPrefetchCandidate(100_000, 20_000, 40_000, 800_000_000)
    metrics = StorageRuntimeMetrics(bw_eff_bps=1e9)
    assert not advisor.evaluate_batch([candidate], metrics)[0].should_wait
    advisor.update_signals(gpu_queue_wait_s=1.0, prefill_cost_coeffs=(1e-5, 2e-10))
    wait = advisor.evaluate_batch([candidate], metrics)[0]
    assert wait.etc_recompute_s == pytest.approx(1.0 + 0.8 + 0.96)
    assert wait.should_wait
    advisor.update_signals(pd_inflight_bytes=800_000_000, pd_bw_bps=500e6, h2d_bw_bps=1e9)
    assert not advisor.evaluate_batch([candidate], metrics)[0].should_wait
    advisor.update_signals(estimate_prefill_s=lambda total, cached: (total - cached) / 200_000)
    assert advisor.evaluate_batch([candidate], metrics)[0].etc_recompute_s == pytest.approx(1.4)



def test_exact_ahead_includes_new_work_from_preceding_decisions():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100, safety_margin_s=0)
    candidates = [
        RECSPrefetchCandidate(100, 0, 100, 20_000_000, ahead_inflight_bytes=0),
        RECSPrefetchCandidate(100, 0, 100, 80_000_000, ahead_inflight_bytes=10_000_000),
    ]
    metrics = StorageRuntimeMetrics(bw_eff_bps=200_000_000, reserved_bytes=100_000_000)
    first, second = advisor.evaluate_batch(candidates, metrics)
    assert first.should_wait and second.should_wait
    assert second.etc_fetch_s == pytest.approx(0.55)



def test_moderate_inflight_slowdown_keeps_partial_fetch_and_proportional_risk():
    advisor = RECSPrefetchAdvisor(gpu_queue_wait_s=0.5, prefill_throughput_tps=500,
                                  safety_margin_s=0, hysteresis_s=0)
    candidate = RECSPrefetchCandidate(
        1000, 0, 1000, 16_000_000_000, is_inflight=True,
        inflight_chunk_bytes=32_000_000, inflight_stall_s=0.095, block_size=1,
    )
    metrics = StorageRuntimeMetrics(bw_eff_bps=4e9)
    decision = advisor.evaluate_batch([candidate], metrics)[0]
    assert decision.etc_fetch_s == pytest.approx(4 + 1.5 * (0.095 - 0.008))
    assert decision.should_wait and not decision.should_seal_fallback
    assert 0 < decision.cap_end_tokens < candidate.total_tokens
    for stalled in (replace(candidate, inflight_stall_s=1.0),
                    replace(candidate, stall_detected=True)):
        result = advisor.evaluate_batch([stalled], metrics)[0]
        assert result.should_seal_fallback and not result.should_wait
        assert result.cap_end_tokens is None
        assert result.etc_fetch_s >= 5.0



def test_hazard_requires_expected_chunk_plus_knee_when_above_one_second():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=1, safety_margin_s=0)
    candidate = RECSPrefetchCandidate(100, 0, 100, 120_000_000, is_inflight=True,
                                      inflight_chunk_bytes=120_000_000, inflight_stall_s=1.1)
    metrics = StorageRuntimeMetrics(bw_eff_bps=100_000_000)
    assert advisor.evaluate_batch([candidate], metrics)[0].should_wait
    result = advisor.evaluate_batch([replace(candidate, inflight_stall_s=1.28)], metrics)[0]
    assert result.should_seal_fallback and not result.should_wait



def test_partial_overlap_beats_recompute_and_full_and_obeys_cursor():
    advisor = RECSPrefetchAdvisor(gpu_queue_wait_s=1, prefill_throughput_tps=100,
                                  safety_margin_s=0, hysteresis_s=0)
    metrics = StorageRuntimeMetrics(bw_eff_bps=25_000_000)
    candidate = RECSPrefetchCandidate(100, 0, 100, 100_000_000, block_size=5)
    d = advisor.evaluate_batch([candidate], metrics)[0]
    assert d.should_wait and d.cap_end_tokens == 25
    assert 1 + .75 < d.etc_fetch_s and 1 + .75 < d.etc_recompute_s
    assert advisor.evaluate_batch([replace(candidate, cursor_tokens=30)], metrics)[0].cap_end_tokens is None
    assert advisor.evaluate_batch([replace(candidate, swa_aware=True)], metrics)[0].cap_end_tokens is None
    d = advisor.evaluate_batch([replace(candidate, checkpoints=(10, 20, 50, 75, 100))], metrics)[0]
    assert d.cap_end_tokens == 20



@pytest.mark.parametrize(
    "checkpoints, cap",
    [((), 29440), ((29000, 29500, 62000), 29500)],
)
def test_partial_fetch_can_drop_a_prefill_step_without_gpu_queue_or_slo(checkpoints, cap):
    def compute(total, cached):
        uncached = total - cached
        steps = (uncached + 32767) // 32768
        return 0.9 * steps + 1e-5 * uncached + 1e-11 * (total**2 - cached**2)

    advisor = RECSPrefetchAdvisor(estimate_prefill_s=compute, safety_margin_s=0)
    candidate = RECSPrefetchCandidate(
        62000, 0, 62000, 620_000_000, block_size=256,
        checkpoints=checkpoints, swa_aware=bool(checkpoints),
    )
    metrics = StorageRuntimeMetrics(bw_eff_bps=250_000_000)
    result = advisor.evaluate_batch([candidate], metrics)[0]
    assert result.should_wait and result.cap_end_tokens == cap
    assert result.etc_fetch_s > result.etc_recompute_s
    partial_etc = cap * 10000 / metrics.bw_eff_bps + compute(62000, cap)
    assert partial_etc < min(result.etc_fetch_s, result.etc_recompute_s)
    advisor.update_signals(prefill_chunk_tokens=0)
    assert advisor.evaluate_batch([candidate], metrics)[0].should_seal_fallback



@pytest.mark.parametrize('slo,queue,tps', [(2.0, 1.0, 100), (3.0, 1.0, 50)])
def test_partial_fetch_meets_slo_when_full_does_not(slo, queue, tps):
    advisor = RECSPrefetchAdvisor(gpu_queue_wait_s=queue, prefill_throughput_tps=tps,
                                  safety_margin_s=0, hysteresis_s=0, slo_target_s=slo)
    d = advisor.evaluate_batch([RECSPrefetchCandidate(100, 0, 100, 100_000_000, block_size=5)],
                               StorageRuntimeMetrics(bw_eff_bps=25_000_000))[0]
    assert d.cap_end_tokens == 25 and d.etc_fetch_s > slo
    assert queue + (100 - d.cap_end_tokens) / tps <= slo



def test_slo_feasible_recompute_overrides_inflight_hysteresis():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100, slo_target_s=1.1,
                                  safety_margin_s=0, hysteresis_s=1.0,
                                  enable_partial_fetch=False)
    candidate = RECSPrefetchCandidate(100, 0, 100, 120_000_000, is_inflight=True)
    decision = advisor.evaluate_batch([candidate], StorageRuntimeMetrics(bw_eff_bps=100_000_000))[0]
    assert decision.etc_recompute_s == 1.0
    assert decision.etc_fetch_s == 1.2
    assert decision.should_seal_fallback and not decision.should_wait
