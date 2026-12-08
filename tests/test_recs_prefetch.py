from dataclasses import replace
import pickle
import json
import time
from types import SimpleNamespace
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Lock

import numpy as np
import pytest

from flexkv.common.transfer import CompletedOp
from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.queued import QueuedPrefetch, QueuedPrefetchRequest
from flexkv.prefetch.recs import (
    RECSPrefetchAdvisor,
    RECSPrefetchCandidate,
    RobustStorageBandwidthTracker,
    StorageRuntimeMetrics,
)
from flexkv.prefetch.types import PrefetchCapabilities, PrefetchOptions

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


@pytest.mark.parametrize("limit", [None, "", "0"])
def test_mooncake_pacer_disabled_has_no_clock_or_sleep(monkeypatch, limit):
    from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

    if limit is None:
        monkeypatch.delenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", raising=False)
    else:
        monkeypatch.setenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", limit)
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    client = MooncakeStoreClient(MooncakeStoreConfig())
    client.zero_copy_get_impl = lambda keys, ptrs, sizes: sizes
    assert not hasattr(client, "_bw_lock")
    monkeypatch.setattr(time, "monotonic", lambda: pytest.fail("disabled pacer read clock"))
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("disabled pacer slept"))
    assert client.batch_get(["a"], [1], [100]) == [True]
    assert client.get("a", 1, 100)


def test_mooncake_pacer_reserves_completed_bytes_across_callers(monkeypatch):
    from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

    monkeypatch.setenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", "1")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    client = MooncakeStoreClient(MooncakeStoreConfig())
    client.zero_copy_get_impl = lambda keys, ptrs, sizes: [size if key != "miss" else -1
                                                          for key, size in zip(keys, sizes)]
    assert client._bw_limit_bps == 1_000_000
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    first_sleep, second_sleep = Event(), Event()
    durations, durations_lock = [], Lock()

    def sleep(seconds):
        with durations_lock:
            durations.append(seconds)
            first = len(durations) == 1
        if first:
            first_sleep.set()
            assert second_sleep.wait(5), "another read could not reserve while the first slept"
        else:
            second_sleep.set()

    monkeypatch.setattr(time, "sleep", sleep)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(client.batch_get, ["a", "miss"], [1, 2], [100_000, 200_000])
        assert first_sleep.wait(5)
        second = executor.submit(client.get, "b", 3, 100_000)
        assert second.result(timeout=5)
        assert first.result(timeout=5) == [True, False]
    assert durations == pytest.approx([0.1, 0.2])
    assert client._bw_next_free_ts == pytest.approx(100.2)

    query_client = MooncakeStoreClient(MooncakeStoreConfig(), query_only=True)
    query_client.zero_copy_get_impl = lambda keys, ptrs, sizes: sizes
    assert query_client.get("a", 1, 100_000)
    assert len(durations) == 2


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


class Owner:
    stopping = False
    error = None
    full = False

    def submit(self, callback, *args):
        from queue import Full

        if self.full:
            raise Full
        future = Future()
        future.set_result(callback(*args))
        return future


class Storage:
    block_size = 1
    block_bytes = 1_000_000

    def __init__(self, target=100):
        self.target = target
        self.metadata_ready = True
        self.chunks = []
        self.discarded = []
        self.next_graph_id = 0

    def begin(self, tokens, namespace, client_id, options):
        return SimpleNamespace()

    def resolve(self, context):
        return (0, self.target) if self.metadata_ready else None

    def reserve(self, context, begin, target, options, available):
        end = min(target, begin + options.chunk_max_blocks, begin + available // self.block_bytes)
        if end == begin:
            return None
        graph_id = self.next_graph_id
        self.next_graph_id += 1
        return SimpleNamespace(
            graph=SimpleNamespace(graph_id=graph_id), begin=begin, end=end,
            nbytes=(end - begin) * self.block_bytes, done=False, completion=None,
        )

    def submit_batch(self, chunks):
        self.chunks.extend(chunks)

    def complete(self, chunk, completion):
        if completion.op_id == -1:
            chunk.done = True
        else:
            chunk.completion = completion

    def commit(self, context, chunk):
        end = chunk.begin
        for success in chunk.completion.block_results:
            if not success:
                break
            end += 1
        return end

    def discard(self, context, chunk):
        assert chunk.done
        self.discarded.append(chunk)

    def result_end(self, context, committed):
        return committed

    def cancel_query(self, context):
        pass

    def release(self, context):
        pass

    def complete_chunk(self, coordinator, index=-1, *, success=None):
        chunk = self.chunks[index]
        success = (True,) * (chunk.end - chunk.begin) if success is None else success
        graph_id = chunk.graph.graph_id
        coordinator.on_completion(CompletedOp(graph_id, 1, block_results=success, native_bw_bps=8e9))
        coordinator.on_completion(CompletedOp.completed_graph(graph_id))


def setup_queue(target=100, **settings):
    backend = Storage(target)
    clock = SimpleNamespace(now=time.monotonic())
    coordinator = PrefetchCoordinator(backend, clock=lambda: clock.now, epoch="test", **settings)
    queued = QueuedPrefetch(Owner(), coordinator)
    return backend, clock, coordinator, queued


def request(job_id, *, count=100, chunk_size=5, timeout=60):
    return QueuedPrefetchRequest(
        job_id, str(job_id), np.arange(count),
        PrefetchOptions(
            policy="dynamic_etc", chunk_max_blocks=chunk_size, max_inflight_chunks=1, timeout_budget_s=timeout,
        ),
    )


def test_submission_order_ahead_bytes_keep_first_read_waiting(monkeypatch):
    backend, clock, coordinator, queued = setup_queue(max_batch_graphs=2)
    backend.begin = lambda tokens, namespace, client_id, options: SimpleNamespace(
        target=options.chunk_max_blocks
    )
    backend.resolve = lambda context: (0, context.target)
    queued.submit([request(1, chunk_size=20), request(2, chunk_size=80), request(3)], ()).result()
    coordinator.tick()
    coordinator.storage.scheduler_visible_bw_bps = 200_000_000
    queued.publish()
    state = queued.state
    assert state.storage_metrics.reserved_bytes == 100_000_000
    assert state.jobs_progress[1].ahead_inflight_bytes == 0
    assert state.jobs_progress[2].ahead_inflight_bytes == 20_000_000
    assert state.jobs_progress[3].ahead_inflight_bytes == 100_000_000

    leader = connector(True, queued=queued)
    leader.configure_recs_prefetch(prefill_throughput_tps=100, safety_margin_s=0, hysteresis_s=0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    legacy = RECSPrefetchCandidate(100, 0, 20, 20_000_000, True, inflight_bytes=20_000_000)
    assert leader._recs_advisor.evaluate_batch([legacy], state.storage_metrics)[0].should_seal_fallback
    leader.sync_queued_prefetch(state, ((1, "first"), (2, "second"), (3, "third")))
    assert leader.should_wait_for_queued_prefetch("first")
    assert leader.observed_l3_prefix_end("first") == 20

    backend.complete_chunk(coordinator, index=0)
    queued.publish()
    assert queued.state.jobs_progress[2].ahead_inflight_bytes == 0
    assert queued.state.jobs_progress[3].ahead_inflight_bytes == 80_000_000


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


def test_submission_order_uses_last_unfinished_chunk_across_interleaved_sessions():
    backend, _, coordinator, queued = setup_queue(max_batch_graphs=3)
    first = request(1, chunk_size=20)
    first = replace(first, options=replace(first.options, max_inflight_chunks=2))
    queued.submit([first, request(2, chunk_size=40)], ()).result()
    coordinator.tick()
    queued.publish()
    # A1, B1, A2. A counts B1, whereas B counts only A1.
    assert [chunk.nbytes for chunk in backend.chunks] == [20_000_000, 40_000_000, 20_000_000]
    assert queued.state.jobs_progress[1].ahead_inflight_bytes == 40_000_000
    assert queued.state.jobs_progress[2].ahead_inflight_bytes == 20_000_000
    backend.complete_chunk(coordinator, index=2)
    queued.publish()
    # A2 still owns its buffer until A1 completes, but is off the RDMA queue.
    assert queued.state.jobs_progress[1].inflight_bytes == 40_000_000
    assert queued.state.jobs_progress[1].ahead_inflight_bytes == 0
    assert queued.state.jobs_progress[2].ahead_inflight_bytes == 20_000_000


def connector(leader, *, scatter=None, queued=None):
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn._sync_ctx = SimpleNamespace(is_sync_leader=leader, needs_sync=scatter is not None, scatter=scatter)
    conn._queued_prefetch_enabled = True
    conn._queued_prefetch = queued
    conn._queued_prefetch_epoch = None
    conn._queued_prefetch_pending = {}
    conn._queued_prefetch_ready = {}
    conn._queued_prefetch_waiting = frozenset()
    conn._queued_prefetch_releases = set()
    conn._prefetch_loaded_tokens = {}
    conn._prefetch_loaded_spans = {}
    conn.configure_recs_prefetch(prefill_throughput_tps=100)
    return conn


def test_hazard_fallback_and_zero_false_fallback_on_healthy_store(monkeypatch):
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100)
    healthy = RECSPrefetchCandidate(100, 0, 100, 5_000_000, True, inflight_bytes=5_000_000)
    assert all(d.should_wait for d in advisor.evaluate_batch([healthy] * 32, StorageRuntimeMetrics()))

    backend, clock, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    queued.publish()
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    leader = connector(True, queued=queued)
    visible = ((1, "slow"),)
    leader.sync_queued_prefetch(queued.state, visible)
    assert leader.should_wait_for_queued_prefetch("slow")
    # A moderate slowdown stays eligible; a one-second hang forces fallback.
    clock.now += 0.083
    assert leader.queued_prefetch_delta(queued.state, visible, ()) == {}
    clock.now += 0.918
    assert leader.queued_prefetch_delta(queued.state, visible, ())['waiting'] == frozenset()
    leader.sync_queued_prefetch(queued.state, visible)
    assert not leader.should_wait_for_queued_prefetch("slow")
    assert not backend.discarded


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


@pytest.mark.benchmark
def test_cpu_hotpath_microbenchmark_gate():
    _, _, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    queued.publish()
    leader = connector(True, queued=queued)
    state = queued.state
    # SGLang supplies a list and a set on every scheduler poll.
    visible, submitted = [(1, "rid")], set()
    leader.sync_queued_prefetch(state, visible, submitted=submitted)
    assert leader.queued_prefetch_delta(state, visible, submitted) == {}
    empty_delta = leader.queued_prefetch_delta(state, visible, submitted)
    assert leader.queued_prefetch_delta(state, visible, submitted) is empty_delta
    with pytest.raises(TypeError):
        empty_delta["waiting"] = ()
    start = time.perf_counter_ns()
    for _ in range(10_000):
        leader.queued_prefetch_delta(state, visible, submitted)
    tick_ns = (time.perf_counter_ns() - start) / 10_000

    advisor = RECSPrefetchAdvisor()
    candidates = [RECSPrefetchCandidate(100_000, 0, 100_000, 20_000_000) for _ in range(32)]
    metrics = StorageRuntimeMetrics()
    start = time.perf_counter_ns()
    for _ in range(1_000):
        advisor.evaluate_batch(candidates, metrics)
    batch_ns = (time.perf_counter_ns() - start) / 1_000
    assert tick_ns < 1_500, f"unchanged tick took {tick_ns:.0f} ns"
    assert batch_ns < 35_000, f"32-candidate batch took {batch_ns:.0f} ns"


def test_recs_trace_records_changes_only(tmp_path, monkeypatch):
    path = tmp_path / "decisions.jsonl"
    monkeypatch.setenv("FLEXKV_RECS_TRACE_FILE", str(path))
    _, _, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    queued.publish()
    leader = connector(True, queued=queued)
    visible = [(1, "rid")]
    leader.sync_queued_prefetch(queued.state, visible, submitted=set())
    assert hasattr(leader, "_recs_trace_queue")
    records = leader._recs_trace_queue
    class NoEnqueue:
        def put(self, value):
            pytest.fail("unchanged polls must not enqueue trace records")
    leader._recs_trace_queue = NoEnqueue()
    for _ in range(1000):
        assert not leader.queued_prefetch_delta(queued.state, visible, set())
    leader._recs_trace_queue = records
    leader.update_recs_runtime_signals(gpu_queue_wait_s=0.0, pd_inflight_bytes=100_000_000, pd_bw_bps=1e6)
    leader.sync_queued_prefetch(queued.state, visible, submitted=set())
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and (not path.exists() or len(path.read_text().splitlines()) < 2):
        time.sleep(0.02)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["ts"] > 0 and rows[0]["mono_ts"] > 0
    assert rows[0]["decisions"][0]["rid"] == "rid"
    assert "etc_fetch_ms" in rows[0]["decisions"][0]
    assert rows[1]["pd_inflight_mb"] == 100
    assert leader._recs_trace_queue.empty()


def test_session_trace_enables_info_logging(monkeypatch):
    import logging
    log = logging.getLogger("flexkv.prefetch.coordinator")
    old_level, old_propagate, old_handlers = log.level, log.propagate, log.handlers[:]
    try:
        log.setLevel(logging.WARNING)
        monkeypatch.setenv("FLEXKV_PREFETCH_SESSION_TRACE", "1")
        setup_queue()
        assert log.isEnabledFor(logging.INFO)
        assert any(getattr(h, "_flexkv_session_trace", False) for h in log.handlers)
    finally:
        log.handlers[:] = old_handlers
        log.setLevel(old_level)
        log.propagate = old_propagate


def test_poll_cache_invalidates_for_inputs_and_never_hides_unapplied_delta(monkeypatch):
    _, clock, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    queued.publish()
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    leader = connector(True, queued=queued)
    visible, submitted = [(1, "rid")], set()
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    assert leader.queued_prefetch_delta(queued.state, visible, submitted) == {}
    assert leader._recs_last_state_obj is queued.state

    leader.update_recs_runtime_signals(gpu_queue_wait_s=0.0, pd_inflight_bytes=100_000_000, pd_bw_bps=1e6)
    delta = leader.queued_prefetch_delta(queued.state, visible, submitted)
    assert delta["waiting"] == frozenset()
    assert leader.queued_prefetch_delta(queued.state, visible, submitted) == delta
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    # The asynchronous seal now also publishes the fallback counter.
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    assert leader.queued_prefetch_delta(queued.state, visible, submitted) == {}

    visible.clear()
    assert leader.queued_prefetch_delta(queued.state, visible, submitted)["pending"] == {}
    visible.append((2, "other"))
    submitted.add(2)
    assert leader.queued_prefetch_delta(queued.state, visible, submitted)["pending"] == {"other": 2}


def test_truncated_query_prices_unavoidable_suffix_and_uses_scheduler_arrival(monkeypatch):
    backend, clock, coordinator, queued = setup_queue()
    backend.metadata_ready = False
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    queued.publish()
    leader = connector(True, queued=queued)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    advisor = leader._recs_advisor
    evaluate = advisor.evaluate_batch
    captured = []
    def observe(candidates, storage, now):
        candidates = list(candidates)
        decisions = evaluate(candidates, storage, now=now)
        captured.append((candidates[0], decisions[0]))
        return decisions
    monkeypatch.setattr(advisor, "evaluate_batch", observe)
    start = clock.now - 2.0
    leader.queued_prefetch_delta(queued.state, [(1, "1", 1000, start)], ())
    candidate, decision = captured[-1]
    assert (candidate.total_tokens, candidate.query_end_tokens, candidate.request_age_s) == (1000, 100, 2)
    assert decision.etc_recompute_s == pytest.approx(10)
    assert 9 <= decision.etc_fetch_s < 10
    assert candidate.query_elapsed_s < 0.1
    leader.queued_prefetch_delta(queued.state, [(1, "1")], ())
    candidate, old = captured[-1]
    assert candidate.total_tokens == 100 and old.etc_fetch_s < 1


def test_cold_start_publishes_all_pending_jobs_without_latency_history():
    backend, _, coordinator, queued = setup_queue(max_reserved_bytes=5 * Storage.block_bytes)
    backend.metadata_ready = False
    assert queued.submit([request(1), request(2), request(3)], ()).result() == {1, 2, 3}
    coordinator.tick()
    queued.publish()
    assert queued.state.pending == queued.state.jobs_progress.keys() == {1, 2, 3}
    assert all(job.query_pending and job.target is None for job in queued.state.jobs_progress.values())
    leader = connector(True, queued=queued)
    visible = ((1, "1"), (2, "2"), (3, "3"))
    leader.sync_queued_prefetch(queued.state, visible)
    assert leader._queued_prefetch_waiting == {"1", "2", "3"}
    assert leader.observed_l3_prefix_end("1") == 0

    backend.metadata_ready = True
    coordinator.tick()
    queued.publish()
    assert not coordinator.read_latency
    assert set(queued.state.reading) == {1}
    assert queued.state.jobs_progress[1].inflight_bytes == 5 * Storage.block_bytes
    assert queued.state.jobs_progress[2].remaining_bytes == 100 * Storage.block_bytes
    assert queued.state.jobs_progress[2].read_started_at is None
    leader.sync_queued_prefetch(queued.state, visible)
    assert leader._queued_prefetch_waiting == {"1", "2", "3"}
    assert leader.observed_l3_prefix_end("2") == 100


def test_ninety_percent_waits_but_stalled_five_percent_seals_and_preserves_prefix(monkeypatch):
    backend, clock, coordinator, queued = setup_queue()
    queued.submit([request(1), request(2, chunk_size=90)], ()).result()
    coordinator.tick()
    clock.now += 0.01
    backend.complete_chunk(coordinator, 0)
    backend.complete_chunk(coordinator, 1)
    coordinator.tick()
    clock.now += 0.01
    queued.publish()
    assert {job: progress.committed for job, progress in queued.state.jobs_progress.items()} == {1: 5, 2: 90}
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100)
    near_end = RECSPrefetchCandidate(100, 90, 10, 10_000_000, True)
    assert advisor.evaluate_batch([near_end], StorageRuntimeMetrics(tail_excess_s=0.04))[0].should_wait

    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    leader = connector(True, queued=queued)
    visible = ((1, "slow"), (2, "near"))
    leader.sync_queued_prefetch(queued.state, visible)
    assert leader._queued_prefetch_waiting == {"slow", "near"}
    assert leader.observed_l3_prefix_end("near") == 100

    near_handle = queued._handles[2][0]
    second_wave = {
        coordinator.graphs[chunk.graph.graph_id].handle: index
        for index, chunk in enumerate(backend.chunks[2:], start=2)
    }
    backend.complete_chunk(coordinator, second_wave[near_handle])
    coordinator.tick()
    queued.publish()
    assert queued.state.ready[2].completed_prefix_end == 100
    clock.now += 9.49
    coordinator.tick()
    queued.publish()
    assert queued.state.jobs_progress[1].stalled_since is not None
    assert queued.state.storage_metrics.stalled_chunks == 1
    assert queued.state.storage_metrics.stall_ewma > 0
    assert queued.state.storage_metrics.native_bw_bps == pytest.approx(8e9)
    leader.sync_queued_prefetch(queued.state, visible)
    assert leader.check_prefetch_progress("slow")
    assert leader.observed_l3_prefix_end("slow") == 5
    assert leader.pop_prefetch_loaded_span("slow") == (5, 0)
    handle, _ = queued._handles[1]
    snapshot = coordinator.snapshot(handle)
    assert snapshot.stop_reason == "recs_fallback"
    assert snapshot.l3_loaded_spans == ((0, 5),)
    assert snapshot.inflight_bytes == 5 * Storage.block_bytes
    assert not backend.discarded

    backend.complete_chunk(coordinator, second_wave[handle])
    coordinator.tick()
    queued.publish()
    snapshot = coordinator.snapshot(handle)
    assert snapshot.terminal and snapshot.lease_valid and snapshot.l3_loaded_spans == ((0, 5),)
    assert queued.state.ready[1].l3_loaded_spans == ((0, 5),)
    assert len(backend.chunks) == 4 and len(backend.discarded) == 1
    assert queued.state.storage_metrics.wasted_bytes == 5 * Storage.block_bytes
    assert queued.state.storage_metrics.completed_bytes == 105 * Storage.block_bytes


def test_partial_read_records_bytes_and_risk_before_any_full_request_completes():
    backend, clock, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    clock.now += 0.01
    backend.complete_chunk(coordinator, success=(True, True, False, True, False))
    coordinator.tick()
    queued.publish()
    assert queued.state.ready[1].l3_loaded_spans == ((0, 2),)
    metrics = queued.state.storage_metrics
    assert metrics.completed_bytes == 2 * Storage.block_bytes
    assert metrics.wasted_bytes == 3 * Storage.block_bytes
    assert metrics.native_bw_bps == 0.0
    assert metrics.stall_ewma > 0


@pytest.mark.parametrize("policy", ["dynamic_etc", "timeout"])
@pytest.mark.parametrize("queued_path", [True, False])
@pytest.mark.parametrize("committed", [0, 5])
def test_hard_deadline_releases_request_and_quarantines_inflight(policy, queued_path, committed):
    assert "dynamic_etc" in PrefetchCapabilities().policies
    backend, clock, coordinator, queued = setup_queue(
        target=committed + 5, max_sessions=1, max_reserved_bytes=5 * Storage.block_bytes,
    )
    job = request(1, timeout=0.2)
    options = replace(job.options, policy=policy, fallback_on_timeout=True)
    if queued_path:
        queued.submit([replace(job, options=options)], ()).result()
        handle, _ = queued._handles[1]
    else:
        handle = coordinator.start(job.token_ids, options)
    rid = "slow"
    leader = connector(True, queued=queued)
    if policy == "timeout":
        del leader._recs_advisor
    if not queued_path:
        leader._queued_prefetch_enabled = False
        leader._chunked_prefetch = True
        leader._prefetch_sessions = {rid: handle}
        leader._prefetch_result_sessions = {}

        def progress(handles, *, demand_handles):
            coordinator.demand(demand_handles)
            return {handle: coordinator.snapshot(handle) for handle in handles}

        leader.kv_manager = SimpleNamespace(
            progress_prefetch=progress, release_prefetch=coordinator.release,
        )

    coordinator.tick()
    if committed:
        backend.complete_chunk(coordinator)
        coordinator.tick()
    visible = ((1, rid),)
    if queued_path:
        queued.publish()
        leader.sync_queued_prefetch(queued.state, visible)
    assert not leader.check_prefetch_progress(rid)

    clock.now += 0.21
    if queued_path:
        coordinator.tick()
        queued.publish()
        leader.sync_queued_prefetch(queued.state, visible)
    assert leader.check_prefetch_progress(rid)
    snapshot = coordinator.snapshot(handle)
    assert snapshot.fallback and not snapshot.terminal
    assert snapshot.stop_reason == "deadline"
    assert leader.pop_prefetch_loaded_span(rid) == (
        committed, 0 if committed else None,
    )
    assert coordinator.reserved_bytes == 5 * Storage.block_bytes
    assert not coordinator.available_sessions()
    assert not backend.discarded

    leader._release_prefetch_result(rid)
    if queued_path:
        assert leader._queued_prefetch_releases == {1}
        queued.submit((), leader._queued_prefetch_releases).result()
    assert coordinator.reserved_bytes == 5 * Storage.block_bytes

    backend.complete_chunk(coordinator)
    coordinator.tick()
    queued.publish()
    assert queued.state.available_sessions == 1
    assert not queued.state.pending and not queued.state.ready and not coordinator.reserved_bytes
    assert backend.discarded == [backend.chunks[-1]]
    assert queued.state.storage_metrics.wasted_bytes == 5 * Storage.block_bytes


def test_fault_injection_delays_visibility_then_drains(monkeypatch):
    monkeypatch.setenv("FLEXKV_TEST_SIM_L3_BW_GBPS", "0.01")
    monkeypatch.setenv("FLEXKV_TEST_L3_STALL_PROB", "1")
    monkeypatch.setenv("FLEXKV_TEST_L3_STALL_MS", "9500")
    backend, clock, coordinator, queued = setup_queue(target=10)
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    backend.complete_chunk(coordinator)
    clock.now += 9.9
    coordinator.tick()
    queued.publish()
    assert queued.state.jobs_progress[1].stalled_since is not None
    assert queued.state.jobs_progress[1].committed == 0
    clock.now += 0.11
    coordinator.tick()
    assert len(backend.chunks) == 2
    backend.complete_chunk(coordinator)
    clock.now += 0.49
    coordinator.tick()
    queued.publish()
    assert not queued.state.ready
    clock.now += 0.02
    coordinator.tick()
    queued.publish()
    assert queued.state.ready[1].completed_prefix_end == 10


def test_fault_injection_selects_same_sessions_for_fixed_epoch(monkeypatch):
    monkeypatch.setenv("FLEXKV_TEST_L3_STALL_PROB", "0.5")
    monkeypatch.setenv("FLEXKV_TEST_L3_STALL_MS", "1500")

    def selected_sessions():
        _, _, coordinator, queued = setup_queue()
        queued.submit([request(job) for job in range(24)], ()).result()
        return {session.handle.session_id for session in coordinator.sessions.values() if session.stall_injection_s}

    selected = selected_sessions()
    assert 0 < len(selected) < 24
    assert selected == selected_sessions()


def test_lockstep_shares_waiting_ready_and_l3_prefix_and_retries_seal(monkeypatch):
    wire = []

    def send(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        wire[:] = [pickle.dumps(payload)]
        return payload

    def receive(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        return pickle.loads(wire[0])

    backend, clock, coordinator, queued = setup_queue()
    queued.submit([request(1), request(2, chunk_size=100)], ()).result()
    coordinator.tick()
    clock.now += 0.01
    backend.complete_chunk(coordinator, 0)
    backend.complete_chunk(coordinator, 1)
    coordinator.tick()
    queued.publish()
    leader = connector(True, scatter=send, queued=queued)
    followers = [connector(False, scatter=receive) for _ in range(3)]
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    visible = ((1, "pending"), (2, "ready"))

    def exchange(waiting, prefix):
        leader.sync_queued_prefetch(queued.state, visible)
        for follower in followers:
            follower.sync_queued_prefetch(queued.state, visible)
        for conn in [leader, *followers]:
            assert conn._queued_prefetch_waiting == waiting
            assert conn._queued_prefetch_ready == leader._queued_prefetch_ready
            assert conn.observed_l3_prefix_end("pending") == prefix
            assert conn.observed_l3_prefix_end("ready") == 100
            assert conn.get_recs_metrics() == leader.get_recs_metrics()

    exchange({"pending"}, 100)
    clock.now += 9.5
    coordinator.tick()
    queued.publish()
    queued._runtime.full = True
    exchange(set(), 5)
    assert leader._queued_prefetch_seals == {1}
    queued._runtime.full = False
    exchange(set(), 5)
    assert not leader._queued_prefetch_seals
    assert all(conn.check_prefetch_progress("pending") for conn in [leader, *followers])
    assert 1 in queued.state.ready and 1 in queued.state.pending


def test_swa_cap_snaps_and_finishes_at_reusable_checkpoint():
    backend, _, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    handle = queued._handles[1][0]
    session = coordinator.sessions[handle]
    session.context.swa_aware = True
    session.context.checkpoints = (10, 20, 100)
    session.context.reusable_end = 0
    backend.remote_match_tokens = lambda ctx: 100
    original_commit = backend.commit

    def commit(ctx, chunk):
        end = original_commit(ctx, chunk)
        if end in ctx.checkpoints:
            ctx.reusable_end = end
        return end

    backend.commit = commit
    backend.result_end = lambda ctx, end: min(end, ctx.reusable_end)
    coordinator.tick()
    queued.publish()
    assert queued.state.jobs_progress[1].checkpoints == (10, 20, 100)
    assert queued.state.jobs_progress[1].cursor_tokens == 5
    queued.submit((), (), cap_targets=((1, 7),)).result()
    assert session.target == 10 and session.target_capped
    coordinator._extend_remote_target(session)
    assert session.target == 10
    backend.complete_chunk(coordinator)
    coordinator.tick()
    assert backend.chunks[-1].end == 10
    backend.complete_chunk(coordinator)
    coordinator.tick()
    queued.publish()
    snapshot = coordinator.snapshot(handle)
    assert snapshot.outcome == "complete"
    assert snapshot.reusable_prefix_end_token == 10
    assert queued.state.ready[1].completed_prefix_end == 10


def test_cap_target_alignment_and_inflight_floor():
    backend, _, coordinator, queued = setup_queue(target=100)
    backend.block_size = 4
    queued.submit([request(1)], ()).result()
    handle = queued._handles[1][0]
    session = coordinator.sessions[handle]
    session.target, session.start, session.cursor, session.committed = 100, 0, 9, 0
    coordinator.cap_target(handle, 11)
    assert session.target == 12
    coordinator.cap_target(handle, 100)
    assert session.target == 12
    session.context.swa_aware = True
    session.context.checkpoints = (8, 12)
    session.target, session.target_capped = 100, False
    coordinator.cap_target(handle, 13)
    assert session.target == 100 and not session.target_capped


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


def test_connector_sends_and_retries_partial_cap(monkeypatch):
    backend, clock, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    coordinator.storage.scheduler_visible_bw_bps = 25_000_000
    queued.publish()
    leader = connector(True, queued=queued)
    leader.configure_recs_prefetch(gpu_queue_wait_s=1, prefill_throughput_tps=100,
                                   safety_margin_s=0, hysteresis_s=0)
    monkeypatch.setattr(time, 'monotonic', lambda: clock.now)
    queued._runtime.full = True
    leader.sync_queued_prefetch(queued.state, ((1, 'r'),))
    assert leader._queued_prefetch_caps == {1: 25}
    assert leader.observed_l3_prefix_end('r') == 25
    queued._runtime.full = False
    leader.sync_queued_prefetch(queued.state, ((1, 'r'),))
    assert not leader._queued_prefetch_caps
    assert leader._queued_prefetch_applied_caps == {1: 25}
    assert coordinator.sessions[queued._handles[1][0]].target == 25
    for _ in range(5):
        if coordinator.sessions[queued._handles[1][0]].terminal_at is not None:
            break
        backend.complete_chunk(coordinator)
        coordinator.tick()
    queued.publish()
    assert queued.state.ready[1].completed_prefix_end == 25


def test_partial_deadline_with_negative_full_budget_memoizes_connector_polls(monkeypatch):
    from flexkv.integration.sglang.connector import _EMPTY_RECS_DELTA

    _, clock, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    coordinator.storage.scheduler_visible_bw_bps = 25_000_000
    queued.publish()
    leader = connector(True, queued=queued)
    # A steep early compute saving makes partial fetch useful despite the
    # full fetch's P/D contention alone exceeding its entire allowance.
    cost = lambda total, cached: 10.0 if cached == 0 else (0.0 if cached == total else 1.0)
    leader.configure_recs_prefetch(gpu_queue_wait_s=1, estimate_prefill_s=cost,
        pd_inflight_bytes=100_000_000, pd_bw_bps=100_000_000 / 12,
        safety_margin_s=0, hysteresis_s=0, slo_target_s=6)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    advisor = leader._recs_advisor
    evaluate = advisor.evaluate_batch
    seen = []
    def record(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        seen.extend(result)
        return result
    monkeypatch.setattr(advisor, "evaluate_batch", record)
    visible = ((1, "r"),)
    submitted = set()
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    decision = seen[0]
    assert decision.cap_end_tokens is not None
    assert decision.etc_fetch_s > decision.etc_recompute_s
    assert decision.etc_recompute_s - 12 <= 0
    assert decision.dynamic_deadline_s > clock.now
    # Apply any resulting delta, then allow the first empty poll to populate
    # the cache. Subsequent polls must use its identity-stable fast path.
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    # The applied cap publishes new session counters in the next snapshot.
    leader.sync_queued_prefetch(queued.state, visible, submitted=submitted)
    assert not leader.queued_prefetch_delta(queued.state, visible, submitted)
    calls = len(seen)
    for _ in range(3):
        assert leader.queued_prefetch_delta(queued.state, visible, submitted) is _EMPTY_RECS_DELTA
    assert len(seen) == calls


def test_query_settlement_republishes_checkpoint_state_without_target_growth():
    backend, _, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    session = coordinator.sessions[queued._handles[1][0]]
    session.context.future = Future()
    session.context.checkpoints = (50, 100)
    coordinator.tick()
    queued.publish()
    assert queued.state.jobs_progress[1].query_pending
    session.context.future.set_result(None)
    coordinator.tick()
    queued.publish()
    assert not queued.state.jobs_progress[1].query_pending
    assert queued.state.jobs_progress[1].checkpoints == (50, 100)


@pytest.mark.benchmark
@pytest.mark.parametrize("checkpoints", [(), (10, 20, 50, 75), tuple(range(1, 101))])
def test_active_partial_fetch_batch_cpu_budget(checkpoints):
    advisor = RECSPrefetchAdvisor(gpu_queue_wait_s=1, prefill_throughput_tps=100,
                                  safety_margin_s=0, hysteresis_s=0)
    candidate = RECSPrefetchCandidate(100, 0, 100, 100_000_000, block_size=5, checkpoints=checkpoints)
    candidates = [candidate] * 32
    metrics = StorageRuntimeMetrics(bw_eff_bps=25_000_000)
    assert advisor.evaluate_batch(candidates, metrics)[0].cap_end_tokens == (20 if len(checkpoints) == 4 else 25)
    samples = []
    for _ in range(3):
        start = time.perf_counter_ns()
        for _ in range(1000):
            advisor.evaluate_batch(candidates, metrics)
        samples.append((time.perf_counter_ns() - start) / 1000)
    assert min(samples) < 50_000, f'32 active candidates took {min(samples) / 1000:.1f} us'


def test_slo_feasible_recompute_overrides_inflight_hysteresis():
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=100, slo_target_s=1.1,
                                  safety_margin_s=0, hysteresis_s=1.0,
                                  enable_partial_fetch=False)
    candidate = RECSPrefetchCandidate(100, 0, 100, 120_000_000, is_inflight=True)
    decision = advisor.evaluate_batch([candidate], StorageRuntimeMetrics(bw_eff_bps=100_000_000))[0]
    assert decision.etc_recompute_s == 1.0
    assert decision.etc_fetch_s == 1.2
    assert decision.should_seal_fallback and not decision.should_wait


def test_seal_drops_unsent_cap():
    backend, _, coordinator, queued = setup_queue()
    queued.submit([request(1)], ()).result()
    coordinator.tick()
    leader = connector(True, queued=queued)
    leader._queued_prefetch_seals = {1}
    leader._queued_prefetch_caps = {1: 20}
    assert leader.submit_queued_prefetch((), ())
    assert not leader._queued_prefetch_caps
    assert coordinator.sessions[queued._handles[1][0]].fallback


def test_fault_injection_file_rejects_nonfinite_and_partial_json(tmp_path, monkeypatch):
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLEXKV_TEST_KNOBS_FILE", str(path))
    coordinator = PrefetchCoordinator(Storage(10))
    for value in ('{"bw_gbps": Infinity}', '{"stall_ms": Infinity}', '{', '[]'):
        path.write_text(value)
        coordinator._refresh_test_knobs()
        assert coordinator._sim_bw_bps == coordinator._sim_stall_s == 0
        assert not coordinator._simulate_io


def test_tokenizer_slot_allows_only_control_commands_under_recs():
    conn = connector(True)
    conn._chunked_prefetch_options = SimpleNamespace(policy="dynamic_etc")
    pending = Future()
    conn._queued_prefetch_futures = [(pending, frozenset())]
    assert conn.can_submit_tokenizer_prefetch
    conn._queued_prefetch_futures.append((Future(), frozenset({1})))
    assert not conn.can_submit_tokenizer_prefetch
    conn._queued_prefetch_futures = [(Future(), frozenset()) for _ in range(3)]
    assert not conn.can_submit_tokenizer_prefetch
    conn._queued_prefetch_futures = [(pending, frozenset())]
    conn._chunked_prefetch_options.policy = "timeout"
    assert not conn.can_submit_tokenizer_prefetch


@pytest.mark.parametrize("policy, override, expected", [("timeout", None, 1), ("dynamic_etc", None, 4), ("timeout", "3", 3)])
def test_formal_query_backlog_limit(monkeypatch, policy, override, expected):
    monkeypatch.delenv("FLEXKV_PREFETCH_FORMAL_QUERY_BACKLOG_LIMIT", raising=False)
    if override is not None:
        monkeypatch.setenv("FLEXKV_PREFETCH_FORMAL_QUERY_BACKLOG_LIMIT", override)
    backend = Storage(10)
    backend.engine = SimpleNamespace(_prefetch_options=SimpleNamespace(policy=policy))
    coordinator = PrefetchCoordinator(backend)
    assert QueuedPrefetch(Owner(), coordinator).formal_query_backlog_limit == expected


def test_merged_read_bandwidth_is_apportioned_once():
    import ast
    from pathlib import Path
    from flexkv.common.transfer import TransferType
    from flexkv.transfer.worker_op import WorkerTransferResult

    source = Path("flexkv/transfer/worker.py").read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "MooncakeStoreTransferWorker")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_merged_mooncake_kv")
    times = iter([0, 1_000_000_000, 2_000_000_000])
    scope = {"time": SimpleNamespace(perf_counter_ns=lambda: next(times)), "TransferType": TransferType,
             "WorkerTransferResult": WorkerTransferResult, "List": list, "flexkv_logger": SimpleNamespace(error=lambda *a, **k: None)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "worker.py", "exec"), scope)
    ops = [SimpleNamespace(transfer_op_id=i, src_block_ids=[i], transfer_type=TransferType.REMOTE2H) for i in range(2)]
    emitted = []
    worker = SimpleNamespace(
        _preprocess_kv=lambda op: ([1], [4 if op.transfer_op_id == 0 else 8], ["k"]),
        _transfer_impl=lambda *args: ([True, True], True),
        _emit_transfer_result=lambda op, result, start: emitted.append(result),
    )
    scope["_run_merged_mooncake_kv"](worker, ops)
    assert [r.native_bw_bps for r in emitted] == [4, 8]


@pytest.mark.parametrize("policy, threshold", [("timeout", 1), ("dynamic_etc", 4)])
def test_formal_query_gate_crosses_configured_threshold(monkeypatch, policy, threshold):
    monkeypatch.delenv("FLEXKV_PREFETCH_FORMAL_QUERY_BACKLOG_LIMIT", raising=False)
    backend = Storage(10)
    backend.engine = SimpleNamespace(_prefetch_options=SimpleNamespace(policy=policy))
    backend.begin = lambda *args, **kwargs: SimpleNamespace(future=Future())
    coordinator = PrefetchCoordinator(backend)
    queued = QueuedPrefetch(Owner(), coordinator)
    for i in range(threshold + 1):
        job = request(i, count=10)
        queued.submit([job], ())
        assert queued.state.formal_query_backlog == (i + 1 > threshold)


def test_session_transition_metrics_replicate_through_connector():
    backend, clock, coordinator, queued = setup_queue(target=5)
    queued.submit([request(1, count=5, chunk_size=5)], ()).result()
    coordinator.tick()
    backend.complete_chunk(coordinator)
    coordinator.tick()
    queued.publish()
    leader = connector(True, queued=queued)
    leader.sync_queued_prefetch(queued.state, ())
    assert leader.get_recs_metrics()["full_fetch_sessions"] == 1
    coordinator._finalize(coordinator.sessions[queued._handles[1][0]])
    assert coordinator.full_fetch_sessions == 1

    backend.target = 100
    queued.submit([request(2)], ()).result()
    coordinator.tick()
    handle = queued._handles[2][0]
    coordinator.cap_target(handle, 80)
    coordinator.cap_target(handle, 60)
    coordinator.cap_target(handle, 60)
    queued.publish()
    leader.sync_queued_prefetch(queued.state, ())
    metrics = leader.get_recs_metrics()
    assert metrics["partial_fetch_sessions"] == 1
    assert metrics["partial_fetch_saved_tokens"] == 40
    coordinator.seal_fallback(handle)
    coordinator.seal_fallback(handle)
    queued.publish()
    leader.sync_queued_prefetch(queued.state, ())
    assert leader.get_recs_metrics()["fallback_sessions"] == 1

    queued.submit([request(3, timeout=0.1)], ()).result()
    coordinator.tick()
    clock.now += 0.2
    coordinator.tick()
    queued.publish()
    leader.sync_queued_prefetch(queued.state, ())
    metrics = leader.get_recs_metrics()
    assert metrics["deadline_sessions"] == 1
    assert metrics["fallback_sessions"] == 1


def test_recs_session_counters_replicate_to_follower_without_new_channel():
    wire = []
    def scatter_send(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        wire[:] = [pickle.dumps(payload)]
        return payload
    def scatter_receive(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        return pickle.loads(wire[0])
    backend, _, coordinator, queued = setup_queue(target=5)
    queued.submit([request(1, count=5)], ()).result()
    coordinator.tick()
    backend.complete_chunk(coordinator)
    coordinator.tick()
    queued.publish()
    leader = connector(True, scatter=scatter_send, queued=queued)
    follower = connector(False, scatter=scatter_receive)
    leader.sync_queued_prefetch(queued.state, ())
    follower.sync_queued_prefetch()
    assert leader.get_recs_metrics()["full_fetch_sessions"] == 1
    assert follower.get_recs_metrics() == leader.get_recs_metrics()
    leader.sync_queued_prefetch(queued.state, ())
    assert "recs_metrics" not in pickle.loads(wire[0])
