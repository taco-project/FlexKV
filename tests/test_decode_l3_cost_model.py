from types import SimpleNamespace

import pytest

from flexkv.integration.sglang.decode_l3_cost_model import DecodeL3CostModel, DecodeL3CostSettings

pytestmark = pytest.mark.unit


def test_cost_model_calibration():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True), 128)
    model.observe_attempt_result(0, 64)
    model.observe_store_wave(32_000_000, 4, 4, 0.002)
    store_bw = 8000 * 0.8 + 0.2 * (32_000_000 / (0.0012 * 1e6))
    assert model.ewma_store_mbps == pytest.approx(store_bw)
    assert model.ewma_store_rpc_ms == pytest.approx(0.8 * 0.8 + 0.2 * 0.05)
    assert model.zero_hit_streak == 0
    model.observe_h2d_copy(32_000_000, 1)
    assert model.ewma_h2d_mbps == 25600
    model.observe_attempt_result(2, 4)
    assert model.ewma_hit_rate == pytest.approx(0.65 * 0.75**2 + 0.25 * 0.5)
    model.observe_store_wave(1, 0, 1, 1e6)
    assert model.ewma_store_rpc_ms == 50 and model.ewma_store_mbps == pytest.approx(store_bw)
    model.observe_h2d_copy(32_000_000, 1e-6)
    assert model.ewma_h2d_mbps == 200000


def test_adoption_feedback_tightens_admission_and_recovers():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True), slot_pages=1024)

    def admit(pages, **hints):
        return model.evaluate_admission(pages, 417_920, 3, 4, 1, 2, **hints)

    assert model.snapshot()["ewma_adoption_rate"] == 0.9
    assert admit(8) == (True, None)
    model.observe_adoption(0, 8)
    assert model.snapshot()["ewma_adoption_rate"] == pytest.approx(0.72)
    assert admit(8) == (False, "skip_cost_low_roi")
    assert admit(384, decode_load=0.9, pod_busy=7, pod_max_inflight=8) == (True, None)
    before = model.snapshot()
    model.observe_adoption(0, 0)
    assert model.snapshot() == before
    for _ in range(8):
        model.observe_adoption(8, 8)
    assert admit(8) == (True, None)
    stats = model.snapshot()
    assert stats["ewma_adoption_rate"] > 0.9
    assert stats["wasted_prefetched_pages"] == 8 and stats["settled_prefetched_pages"] == 72


@pytest.mark.parametrize(
    "cold,adoption,expected",
    [
        (False, 0.90, [32, 64, 128]),
        (True, 0.90, [16, 32, 96, 128]),
        (False, 0.70, [16, 32, 96, 128]),
    ],
)
def test_progressive_get_wave_sizes(cold, adoption, expected):
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True), 1024)
    model.ewma_adoption_rate = adoption
    if cold:
        model.zero_hit_streak = 2
    ready = 0
    for wave in expected:
        assert model.select_get_wave_pages(128, ready) == wave
        ready += wave
    assert model.select_get_wave_pages(8, 0) == 8
    assert model.select_get_wave_pages(8, ready) == 8
    assert DecodeL3CostModel(DecodeL3CostSettings(), 1024).select_get_wave_pages(128, 0) == 128


def test_store_wave_island_hits_calibrate_bandwidth_without_resetting_discovery():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True), 64)
    model.observe_attempt_result(0, 64)
    model.cold_probe_skips = 2
    model.observe_store_wave(2 * 417_920, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == pytest.approx(0.8 * 8000 + 0.2 * 417.92)
    assert model.zero_hit_streak == 1 and model.cold_probe_skips == 2
    bw = model.ewma_store_mbps
    model.observe_store_wave(2 * 4096, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == bw
    model.observe_store_wave(2 * 4096, 1, 2, 0.001, transfer_hit_pages=1)
    assert model.zero_hit_streak == model.cold_probe_skips == 0
    assert model.ewma_store_mbps == bw


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_cost_model_rejects_nonfinite_samples_and_defaults_nonfinite_hints(invalid):
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True, wait_budget_s=0.035), 64)
    before = model.snapshot()
    model.observe_store_wave(4_000_000, 4, 4, invalid)
    model.observe_h2d_copy(4_000_000, invalid)
    assert model.snapshot() == before
    args = (64, 417_920, 2, 2, 0, 1)
    assert model.evaluate_admission(*args, decode_load=invalid, suffix_tokens=invalid) == (True, None)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0, suffix_tokens=0)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert baseline > 0
    job.decode_load = job.suffix_tokens = invalid
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == baseline
    assert model.compute_wait_budget_s(job, 417_920, 0, 1, decode_load=invalid) == baseline


def test_store_congestion_reduces_admission_and_wait_unless_prefill_can_overlap():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True, pd_rdma_bw_mbps=12000.0, wait_budget_s=0.035), 64)
    args = (64, 417_920, 2, 2, 0, 1)
    job = SimpleNamespace(start=0, ready=16, target_end=64, decode_load=0.0, suffix_tokens=0)
    assert model.evaluate_admission(*args) == (True, None)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    model.ewma_store_mbps = 100
    assert model.evaluate_admission(*args) == (False, "skip_cost_low_roi")
    congested = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert 0 < congested < baseline / 20
    job.suffix_tokens = 150_000
    # Overlap hides request latency. Wasted traffic on the slow Store still costs fabric time.
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (False, "skip_cost_low_roi")
    for _ in range(16):
        model.observe_adoption(64, 64)
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (True, None)
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) > baseline


def test_flash_12k_multimodal_admitted_after_large_cross_node_wave():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True, wait_budget_s=0.035), 128)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.001)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.0052)
    assert model.ewma_store_rpc_ms == 0.8
    assert model.evaluate_admission(48, 417_920, 2, 4, 0, 2, suffix_tokens=256, mm_candidate_tokens=212) == (
        True,
        None,
    )


def test_unconfirmed_wait_caps_at_store_rpc_multiple():
    model = DecodeL3CostModel(DecodeL3CostSettings(cost_model=True, pd_rdma_bw_mbps=1, wait_budget_s=0.035), 64)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0)
    store_s = 0.0008 + 64 * 417_920 / 8e9
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == pytest.approx(2.5 * store_s)
