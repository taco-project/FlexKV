"""HA recovery tests for PR 1: RECS wall-clock decay, breaker half-open/escape, and Mooncake recovery."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import flexkv.external.mooncake_store_utils as mc_mod
from flexkv.common.transfer import CompletedOp
from flexkv.external.mooncake_store_utils import (
    MooncakeStoreClient,
    MooncakeStoreConfig,
    close_client_bounded_metadata_rpc,
    run_client_bounded_metadata_rpc,
)
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.queued import QueuedPrefetch
from flexkv.prefetch.recs import (
    RECSPrefetchAdvisor,
    RECSPrefetchCandidate,
    RobustStorageBandwidthTracker,
)
from flexkv.prefetch.types import PrefetchOptions


class _Clock:
    def __init__(self, now: float = 100.0):
        self.now = now
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now


class _FakeChunk:
    def __init__(self, graph_id: int, begin: int, end: int, nbytes: int):
        self.graph = SimpleNamespace(graph_id=graph_id)
        self.begin = begin
        self.end = end
        self.nbytes = nbytes
        self.done = False
        self.failed = False
        self.completion = None


class _FakeBackend:
    block_size = 1
    block_bytes = 1024

    def __init__(self, target: int = 5, chunk_tokens: int = 5):
        self.target = target
        self.chunk_tokens = chunk_tokens
        self.begin_calls = 0
        self.bypass_calls = 0
        self.next_graph_id = 1
        self.submitted = []
        self.discarded = []
        self.committed = []
        self.released = 0

    def begin(self, tokens, namespace, client_id, options, **kwargs):
        del namespace, client_id, kwargs
        self.begin_calls += 1
        fut: Future = Future()
        fut.set_result((None, self.target))
        return SimpleNamespace(tokens=tokens, start=options.candidate_start_token, future=fut)

    def begin_bypass(self, tokens, namespace, client_id, options, *, bootstrap_query=None):
        del namespace, client_id, bootstrap_query
        self.bypass_calls += 1
        fut: Future = Future()
        fut.set_result((None, 0))
        return SimpleNamespace(
            tokens=tokens, start=options.candidate_start_token, future=fut, bypassed=True
        )

    def resolve(self, context):
        return context.start, min(len(context.tokens), self.target)

    def reserve(self, context, cursor, target, options, budget_bytes):
        del context, options
        max_blocks = budget_bytes // self.block_bytes
        if max_blocks <= 0 or cursor >= target:
            return None
        take = min(self.chunk_tokens, target - cursor, max_blocks)
        if take <= 0:
            return None
        gid = self.next_graph_id
        self.next_graph_id += 1
        return _FakeChunk(gid, cursor, cursor + take, take * self.block_bytes)

    def submit_batch(self, batch):
        self.submitted.extend(batch)

    def complete(self, chunk, completion):
        if completion.op_id == -1:
            chunk.done = True
            chunk.failed = completion.failed
        else:
            chunk.completion = completion

    def commit(self, context, chunk):
        del context
        if chunk.failed:
            self.discarded.append(chunk)
            return chunk.begin
        self.committed.append(chunk)
        bitmap = None if chunk.completion is None else chunk.completion.block_results
        if bitmap is not None:
            return chunk.begin + next((i for i, hit in enumerate(bitmap) if not hit), len(bitmap))
        return chunk.end

    def discard(self, context, chunk):
        del context
        self.discarded.append(chunk)

    @staticmethod
    def result_end(context, committed):
        del context
        return committed

    @staticmethod
    def cancel_query(context):
        del context

    def release(self, context):
        del context
        self.released += 1

    def finish_chunk(
        self, coordinator: PrefetchCoordinator, chunk: _FakeChunk, *, failed: bool = False
    ):
        blocks = chunk.end - chunk.begin
        coordinator.on_completion(
            CompletedOp(
                graph_id=chunk.graph.graph_id,
                op_id=1,
                failed=failed,
                block_results=tuple([not failed] * blocks),
                native_bw_bps=4e9,
            )
        )
        coordinator.on_completion(
            CompletedOp(graph_id=chunk.graph.graph_id, op_id=-1, failed=failed)
        )


# ---------------------------------------------------------------------------
# 1. P0-1: RECS Wall-Clock Exponential Decay & Clamp
# ---------------------------------------------------------------------------


def test_recs_15s_jitter_decays_to_zero_without_new_chunks():
    clock = _Clock(now=100.0)
    tracker = RobustStorageBandwidthTracker(
        initial_bw_bps=4e9, clock=clock, dev_half_life_s=10.0, max_dev_s=15.0
    )
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=80_000.0, safety_margin_s=0.02)
    cand = RECSPrefetchCandidate(
        total_tokens=32_000,
        local_ready_tokens=0,
        remaining_l3_tokens=32_000,
        remaining_l3_bytes=64_000_000,
    )

    # Healthy baseline admits prefetch.
    assert advisor.evaluate_batch([cand], tracker.metrics())[0].should_wait is True

    # Inject a 15s jitter chunk: RECS immediately rejects prefetching.
    tracker.record_chunk(4_000_000, 15.001, committed_bytes=4_000_000)
    m0 = tracker.metrics()
    assert m0.tail_excess_s == pytest.approx(15.0)
    assert m0.stall_ewma == pytest.approx(0.2)
    assert advisor.evaluate_batch([cand], m0)[0].should_wait is False

    # Advance 10s (1 half-life) with ZERO new chunks submitted -> halved.
    clock.now += 10.0
    m1 = tracker.metrics()
    assert m1.tail_excess_s == pytest.approx(7.5)
    assert m1.stall_ewma == pytest.approx(0.1)

    # Advance another 50s (total 60s = 6 half-lives) -> 1/64 of initial risk,
    # advisor automatically resumes waiting without any new chunks!
    clock.now += 50.0
    m2 = tracker.metrics()
    assert m2.tail_excess_s == pytest.approx(15.0 / 64.0)
    assert m2.stall_ewma == pytest.approx(0.2 / 64.0)
    assert advisor.evaluate_batch([cand], m2)[0].should_wait is True

    # Advance far enough for full zeroing (< 1e-6 threshold).
    clock.now += 300.0
    m3 = tracker.metrics()
    assert m3.tail_excess_s == 0.0
    assert m3.stall_ewma == 0.0


def test_queued_snapshot_risk_decays_without_a_new_revision(monkeypatch):
    monkeypatch.setenv("FLEXKV_RECS_DEV_HALF_LIFE_S", "10")
    clock = _Clock()
    coordinator = PrefetchCoordinator(_FakeBackend(), clock=clock)
    coordinator.storage.record_chunk(4_000_000, 15.001, committed_bytes=4_000_000)
    queue = QueuedPrefetch(SimpleNamespace(stopping=False, error=None), coordinator)
    snapshot = queue.state
    metrics = snapshot.storage_metrics
    revision = coordinator.session_revision
    candidate = RECSPrefetchCandidate(32_000, 0, 32_000, 64_000_000)
    advisor = RECSPrefetchAdvisor(prefill_throughput_tps=80_000.0, safety_margin_s=0.02)

    assert metrics.risk_sample_at == clock.now
    assert metrics.risk_half_life_s == 10
    assert not advisor.evaluate_batch([candidate], metrics, now=clock.now)[0].should_wait
    clock.now += 10
    queue.publish()
    assert queue.state is snapshot and coordinator.session_revision == revision
    assert advisor.evaluate_batch([candidate], metrics, now=clock.now) == advisor.evaluate_batch(
        [candidate], coordinator.storage.metrics(now=clock.now), now=clock.now,
    )
    clock.now += 50
    queue.publish()
    assert queue.state is snapshot
    assert advisor.evaluate_batch([candidate], metrics, now=clock.now)[0].should_wait
    assert metrics.tail_excess_s == pytest.approx(15)
    assert metrics.stall_ewma == pytest.approx(0.2)


def test_recs_max_dev_clamp_and_decay_before_new_sample(monkeypatch):
    monkeypatch.setenv("FLEXKV_RECS_DEV_HALF_LIFE_S", "5.0")
    monkeypatch.setenv("FLEXKV_RECS_MAX_DEV_S", "12.0")
    clock = _Clock(now=50.0)
    tracker = RobustStorageBandwidthTracker(initial_bw_bps=4e9, clock=clock)

    # Huge 100s stall is clamped at max_dev_s = 12.0 -> tail_excess_s == 24.0.
    tracker.record_chunk(4_000_000, 100.0, committed_bytes=0, timed_out=True)
    assert tracker.dev_s == pytest.approx(12.0)
    assert tracker.metrics().tail_excess_s == pytest.approx(24.0)

    # After 10s (2 half-lives -> decayed dev_s = 3.0), a healthy chunk blends
    # against decayed 3.0 -> 1.5 (NOT against stale 12.0 -> 6.0!).
    clock.now += 10.0
    tracker.record_chunk(40_000_000, 0.01, committed_bytes=40_000_000)
    assert tracker.dev_s == pytest.approx(1.5)
    assert tracker.metrics().tail_excess_s == pytest.approx(3.0)


def test_recs_decay_disabled_when_half_life_nonpositive(monkeypatch):
    monkeypatch.setenv("FLEXKV_RECS_DEV_HALF_LIFE_S", "0")
    clock = _Clock(now=10.0)
    tracker = RobustStorageBandwidthTracker(initial_bw_bps=4e9, clock=clock)

    tracker.record_chunk(4_000_000, 10.001, committed_bytes=4_000_000)
    clock.now += 1000.0
    m = tracker.metrics()
    assert m.tail_excess_s == pytest.approx(10.0)
    assert m.stall_ewma == pytest.approx(0.2)
    assert clock.calls == 0


def test_recs_healthy_fast_path_never_calls_clock_and_coordinator_wires_clock():
    clock = _Clock(now=200.0)
    tracker = RobustStorageBandwidthTracker(initial_bw_bps=4e9, clock=clock)

    for _ in range(100):
        tracker.record_chunk(40_000_000, 0.01, committed_bytes=40_000_000)
        m = tracker.metrics()
        assert m.tail_excess_s == 0.0
        assert m.stall_ewma == 0.0
    assert clock.calls == 0

    # Coordinator passes its clock into RobustStorageBandwidthTracker.
    coord_clock = _Clock(now=500.0)
    coord = PrefetchCoordinator(_FakeBackend(), clock=coord_clock)
    coord.storage.note_stall()
    assert coord.storage._last_fault_ts == 500.0
    coord_clock.now += 10.0
    assert coord.storage.metrics().stall_ewma == pytest.approx(0.1)

    calls = coord_clock.calls
    coord.storage.record_chunk(40_000_000, 0.01, committed_bytes=40_000_000, now=510.0)
    assert coord.storage.metrics(now=520.0).stall_ewma == pytest.approx(0.04)
    assert coord_clock.calls == calls


# ---------------------------------------------------------------------------
# 2. P0-3: Prefetch Circuit Breaker Open -> Half-Open -> Closed & Escape
# ---------------------------------------------------------------------------


def test_breaker_open_to_half_open_to_closed_and_canary_retrip(monkeypatch):
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "2")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "5.0")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "4.0")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_HALF_OPEN_PROBES", "1")

    clock = _Clock(now=100.0)
    backend = _FakeBackend(target=5, chunk_tokens=5)
    coord = PrefetchCoordinator(
        backend,
        clock=clock,
        max_sessions=16,
        max_reserved_bytes=64 * _FakeBackend.block_bytes,
    )
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=60.0, fallback_on_timeout=True)
    tokens = np.arange(8, dtype=np.int64)

    # Healthy fast path: is_circuit_open() must not even call clock().
    calls_before = clock.calls
    assert coord.is_circuit_open() is False
    assert clock.calls == calls_before

    # Trip breaker with 2 stalled chunks for >= 5s.
    h0 = coord.start(tokens, opts)
    h1 = coord.start(tokens, opts)
    coord.tick()
    assert len(backend.submitted) == 2
    clock.now += 7.0
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert coord.is_circuit_open() is True

    # While open and before cooldown, requests are shed.
    h_shed1 = coord.start(tokens, opts)
    assert coord.snapshot(h_shed1).stop_reason == "circuit_open"

    # Drain stalled chunks -> transitions OPEN -> HALF_OPEN (not immediately CLOSED).
    backend.finish_chunk(coord, backend.submitted[0])
    backend.finish_chunk(coord, backend.submitted[1])
    coord.tick()
    assert coord.circuit_breaker_state == "half_open"
    assert coord.is_circuit_open() is False

    # First session is admitted as canary; concurrent 2nd session is shed!
    h_canary_fail = coord.start(tokens, opts)
    assert not coord.snapshot(h_canary_fail).fallback
    assert coord.is_circuit_open() is True
    h_shed2 = coord.start(tokens, opts)
    assert coord.snapshot(h_shed2).stop_reason == "circuit_open"

    # Canary submits chunk and FAILS -> breaker re-opens for another full cooldown (4s).
    coord.tick()
    canary_chunk = backend.submitted[2]
    backend.finish_chunk(coord, canary_chunk, failed=True)
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert coord.is_circuit_open() is True
    h_shed_after_fail = coord.start(tokens, opts)
    assert coord.snapshot(h_shed_after_fail).stop_reason == "circuit_open"

    # Wait full 4s cooldown -> re-enters HALF_OPEN; launch canary that stalls & wedges forever!
    clock.now += 4.0
    coord.tick()
    assert coord.circuit_breaker_state == "half_open"
    assert coord.is_circuit_open() is False

    h_bad_canary = coord.start(tokens, opts)
    coord.tick()
    bad_canary_chunk = backend.submitted[3]
    assert coord.is_circuit_open() is True  # probe slot busy

    clock.now += 2.0  # > stall_threshold_s (1.0s) -> canary stalls -> re-opens breaker!
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert coord.is_circuit_open() is True
    assert not coord._active_canaries  # probe slot released despite wedged canary!

    # During the new 4s cooldown, traffic is shed.
    clock.now += 2.0
    h_shed3 = coord.start(tokens, opts)
    assert coord.snapshot(h_shed3).stop_reason == "circuit_open"

    # After the new 4s cooldown elapses, a 2nd canary is admitted and completes cleanly -> CLOSED!
    clock.now += 2.5
    coord.tick()
    assert coord.circuit_breaker_state == "half_open"
    h_good_canary = coord.start(tokens, opts)
    coord.tick()
    good_chunk = backend.submitted[4]
    assert coord.is_circuit_open() is True  # concurrent session blocked while canary runs
    backend.finish_chunk(coord, good_chunk, failed=False)
    coord.tick()

    assert coord.circuit_breaker_state == "closed"
    assert coord.is_circuit_open() is False

    # Full traffic now passes concurrently (wedged bad_canary_chunk is acked)!
    h_ok1 = coord.start(tokens, opts)
    h_ok2 = coord.start(tokens, opts)
    assert not coord.snapshot(h_ok1).fallback
    assert not coord.snapshot(h_ok2).fallback

    # Clean up wedged chunk.
    backend.finish_chunk(coord, bad_canary_chunk)
    coord.tick()


@pytest.mark.parametrize("stale_failed", [False, True])
@pytest.mark.parametrize("round_failed", [False, True])
def test_breaker_waits_for_all_current_probes_and_ignores_old_round(
    monkeypatch, stale_failed, round_failed,
):
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "5")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "0.1")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_HALF_OPEN_PROBES", "2")
    coord_clock = _Clock()
    backend = _FakeBackend()
    coord = PrefetchCoordinator(backend, clock=coord_clock)
    options = PrefetchOptions(policy="timeout", timeout_budget_s=60, fallback_on_timeout=True)
    tokens = np.arange(5, dtype=np.int64)

    coord._open_breaker(coord_clock.now)
    coord.start(tokens, options)
    stale = coord.start(tokens, options)
    coord.tick()
    failed_chunk, stale_chunk = backend.submitted
    backend.finish_chunk(coord, failed_chunk, failed=True)
    coord.tick()
    assert coord.circuit_breaker_state == "open"

    coord_clock.now += 0.2
    coord.tick()
    first = coord.start(tokens, options)
    last = coord.start(tokens, options)
    coord.tick()
    assert coord.sessions[stale].canary_round < coord.sessions[first].canary_round
    assert coord.sessions[first].canary_round == coord.sessions[last].canary_round
    first_chunk, last_chunk = backend.submitted[2:]

    backend.finish_chunk(coord, stale_chunk, failed=stale_failed)
    coord.tick()
    assert coord.circuit_breaker_state == "half_open"
    assert len(coord._active_canaries) == 2
    backend.finish_chunk(coord, first_chunk)
    coord.tick()
    assert coord.circuit_breaker_state == "half_open"
    assert len(coord._active_canaries) == 1
    backend.finish_chunk(coord, last_chunk, failed=round_failed)
    coord.tick()
    assert coord.circuit_breaker_state == ("open" if round_failed else "closed")


def test_stalled_canary_seals_submissions_while_submitted_chunks_keep_their_leases(monkeypatch):
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "5")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "0.5")
    clock = _Clock()
    backend = _FakeBackend(target=9, chunk_tokens=3)
    coord = PrefetchCoordinator(backend, clock=clock)
    coord._open_breaker(clock.now)
    handle = coord.start(np.arange(9, dtype=np.int64), PrefetchOptions(
        policy="timeout", timeout_budget_s=60, fallback_on_timeout=True, max_inflight_chunks=2,
    ))
    coord.tick()
    coord.tick()
    first, second = backend.submitted
    held_bytes = first.nbytes + second.nbytes
    assert coord.reserved_bytes == held_bytes

    clock.now += 2
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert coord.snapshot(handle).state == "draining"
    assert coord.reserved_bytes == held_bytes
    backend.finish_chunk(coord, first)
    coord.tick()
    clock.now += 0.6
    coord.tick()
    assert len(backend.submitted) == 2 and coord.reserved_bytes == second.nbytes
    backend.finish_chunk(coord, second)
    coord.tick()
    assert coord.snapshot(handle).terminal
    assert coord.reserved_bytes == 0 and len(backend.submitted) == 2
    assert backend.discarded == [first, second]
    assert not backend.committed


@pytest.mark.parametrize("failure", ["head", "out_of_order", "peer"])
def test_failed_canary_discards_unpublished_chunks_and_keeps_prefix(monkeypatch, failure):
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_HALF_OPEN_PROBES", "2")
    clock = _Clock()
    backend = _FakeBackend(target=12, chunk_tokens=3)
    coord = PrefetchCoordinator(backend, clock=clock)
    coord._open_breaker(clock.now)
    options = PrefetchOptions(policy="timeout", timeout_budget_s=60, max_inflight_chunks=3)
    handle = coord.start(np.arange(12, dtype=np.int64), options)
    for _ in range(3):
        coord.tick()
    prefix, head, middle = backend.submitted
    backend.finish_chunk(coord, prefix)
    coord.tick()
    tail = backend.submitted[3]
    backend.finish_chunk(coord, tail)
    coord.tick()
    assert backend.committed == [prefix]

    if failure == "peer":
        coord.start(np.arange(3, dtype=np.int64), options)
        coord.tick()
        failing_chunk = backend.submitted[4]
    elif failure == "out_of_order":
        failing_chunk = middle
    else:
        failing_chunk = head
    pending = [chunk for chunk in (head, middle) if chunk is not failing_chunk]
    backend.finish_chunk(coord, failing_chunk, failed=True)
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert set(backend.discarded) == {failing_chunk, tail}
    assert coord.reserved_bytes == sum(chunk.nbytes for chunk in pending)

    for chunk in reversed(pending):
        backend.finish_chunk(coord, chunk)
        coord.tick()
        assert backend.discarded[-1] is chunk
    assert coord.reserved_bytes == 0
    assert not coord._has_quarantined_inflight()
    assert backend.committed == [prefix]
    snapshot = coord.snapshot(handle)
    assert snapshot.terminal and snapshot.lease_valid
    assert snapshot.l3_loaded_spans == ((0, prefix.end),)


def test_breaker_checks_quarantined_graphs_at_capacity_without_scanning():
    class LookupOnlyGraphs(dict):
        def values(self):
            raise AssertionError("capacity checks must not scan graph owners")

    backend = _FakeBackend(target=6, chunk_tokens=3)
    coord = PrefetchCoordinator(
        backend, clock=_Clock(), max_reserved_bytes=6 * backend.block_bytes,
    )
    coord.graphs = LookupOnlyGraphs()
    handle = coord.start(np.arange(6, dtype=np.int64), PrefetchOptions(max_inflight_chunks=2))
    coord.tick()
    coord.tick()
    first, second = backend.submitted
    assert not coord._capacity_fault_open()
    coord.seal_fallback(handle)
    coord.seal_fallback(handle)
    assert coord._quarantined_inflight == 2
    coord.tick()
    assert coord._capacity_fault_open()
    backend.finish_chunk(coord, second)
    coord.tick()
    assert coord._quarantined_inflight == 1
    assert not coord._capacity_fault_open()
    backend.finish_chunk(coord, first)
    coord.tick()
    assert coord._quarantined_inflight == 0
    assert backend.discarded == [second, first]


def test_breaker_zero_get_canary_releases_slot_without_acknowledging_wedges(monkeypatch):
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "1")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "2")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "3")
    clock = _Clock(now=10.0)
    backend = _FakeBackend()
    coord = PrefetchCoordinator(
        backend, clock=clock, max_reserved_bytes=64 * backend.block_bytes,
    )
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=100.0, fallback_on_timeout=True)
    tokens = np.arange(8, dtype=np.int64)

    coord.start(tokens, opts)
    coord.tick()
    wedged_id = backend.submitted[0].graph.graph_id
    clock.now += 4
    coord.tick()
    assert coord.circuit_breaker_state == "open"

    clock.now += 3
    backend.target = 0
    miss = coord.start(tokens, opts)
    assert coord.sessions[miss].is_canary
    coord.tick()
    assert coord.sessions[miss].terminal_at is not None
    assert coord.sessions[miss].submitted == 0
    assert len(backend.submitted) == 1
    assert coord.circuit_breaker_state == "half_open"
    assert not coord._active_canaries
    assert coord._unacked_stalled_chunks == 1
    assert not coord.chunk_reads[wedged_id].breaker_acked

    backend.target = 5
    probe = coord.start(tokens, opts)
    assert coord.sessions[probe].is_canary
    coord.tick()
    backend.finish_chunk(coord, backend.submitted[1])
    coord.tick()
    assert coord.circuit_breaker_state == "closed"
    assert coord.chunk_reads[wedged_id].breaker_acked


@pytest.mark.parametrize(("bitmap", "miss", "expected_end", "expected_state"), [
    ((True, False, True), True, 1, "closed"),
    ((False, False, False), True, 0, "half_open"),
    ((True, False, True), False, 0, "open"),
])
def test_canary_distinguishes_clean_miss_from_short_read(bitmap, miss, expected_end, expected_state):
    clock = _Clock()
    backend = _FakeBackend(target=3, chunk_tokens=3)
    coord = PrefetchCoordinator(backend, clock=clock)
    coord._open_breaker(clock.now)
    handle = coord.start(np.arange(3, dtype=np.int64), PrefetchOptions(policy="dynamic_etc"))
    coord.tick()
    chunk = backend.submitted[0]
    coord.on_completion(CompletedOp(
        chunk.graph.graph_id, 1, block_results=bitmap, clean_cache_miss=miss,
    ))
    coord.on_completion(CompletedOp.completed_graph(chunk.graph.graph_id))
    coord.tick()

    assert coord.circuit_breaker_state == expected_state
    assert coord.snapshot(handle).loaded_tokens == expected_end
    assert (chunk not in backend.discarded) is miss
    assert (coord.storage.stall_ewma == 0) is miss
    assert coord.reserved_bytes == 0
    assert not coord._active_canaries


@pytest.mark.parametrize("committed_pages", [1, 3])
def test_swa_miss_does_not_change_full_publication_or_bandwidth(monkeypatch, committed_pages):
    clock = _Clock()
    backend = _FakeBackend(target=3, chunk_tokens=3)
    monkeypatch.setattr(backend, "commit", lambda _context, chunk: chunk.begin + committed_pages)
    coord = PrefetchCoordinator(backend, clock=clock)
    coord._open_breaker(clock.now)
    handle = coord.start(np.arange(3, dtype=np.int64), PrefetchOptions(policy="dynamic_etc"))
    coord.tick()
    chunk = backend.submitted[0]
    clock.now += 0.01
    coord.on_completion(CompletedOp(
        chunk.graph.graph_id, 1, block_results=(True, True, True), native_bw_bps=4e9,
    ))
    chunk.swa_completion = CompletedOp(
        chunk.graph.graph_id, 2, block_results=(False,), clean_cache_miss=True,
    )
    coord.on_completion(CompletedOp.completed_graph(chunk.graph.graph_id))
    coord.tick()

    assert coord.snapshot(handle).loaded_tokens == committed_pages
    if committed_pages == 3:
        assert coord.circuit_breaker_state == "closed"
        assert coord.storage.native_bw_bps == 4e9
    else:
        assert coord.circuit_breaker_state == "open"
        assert coord.storage.stall_ewma > 0


def test_breaker_stale_wedge_escape_retrips_on_new_stalls_and_cooldown_zero_disables(monkeypatch):
    # Part A: After stale wedge escape closes breaker, NEW stalls can still trip it again.
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "2")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "5.0")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "3.0")
    clock = _Clock(now=10.0)
    backend = _FakeBackend(target=5, chunk_tokens=5)
    coord = PrefetchCoordinator(
        backend,
        clock=clock,
        max_sessions=16,
        max_reserved_bytes=64 * _FakeBackend.block_bytes,
    )
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=100.0, fallback_on_timeout=True)
    tokens = np.arange(8, dtype=np.int64)

    # 2 chunks wedge permanently -> OPEN.
    coord.start(tokens, opts)
    coord.start(tokens, opts)
    coord.tick()
    clock.now += 7.0
    coord.tick()
    assert coord.circuit_breaker_state == "open"

    # Cooldown elapses -> HALF_OPEN -> canary succeeds -> CLOSED (acks old 2 wedged chunks).
    clock.now += 3.0
    h_c = coord.start(tokens, opts)
    coord.tick()
    backend.finish_chunk(coord, backend.submitted[2])
    coord.tick()
    assert coord.circuit_breaker_state == "closed"
    assert coord.stalled_chunks == 2  # old chunks still in flight
    assert coord._unacked_stalled_chunks == 0

    # 1 new stall does NOT re-trip (min_stalled=2).
    coord.start(tokens, opts)
    coord.tick()
    clock.now += 7.0
    coord.tick()
    assert coord.circuit_breaker_state == "closed"
    assert coord.is_circuit_open() is False

    # 2nd new stall DOES re-trip after stall duration!
    coord.start(tokens, opts)
    coord.tick()
    clock.now += 2.0
    coord.tick()
    assert coord.circuit_breaker_state == "open"
    assert coord.is_circuit_open() is True

    # Part B: FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S=0 closes immediately without HALF_OPEN.
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_COOLDOWN_S", "0")
    clock2 = _Clock(now=10.0)
    backend2 = _FakeBackend(target=5, chunk_tokens=5)
    coord2 = PrefetchCoordinator(
        backend2,
        clock=clock2,
        max_sessions=8,
        max_reserved_bytes=64 * _FakeBackend.block_bytes,
    )
    coord2.start(tokens, opts)
    coord2.start(tokens, opts)
    coord2.tick()
    clock2.now += 7.0
    coord2.tick()
    assert coord2.circuit_breaker_state == "open"
    backend2.finish_chunk(coord2, backend2.submitted[0])
    backend2.finish_chunk(coord2, backend2.submitted[1])
    coord2.tick()
    assert coord2.circuit_breaker_state == "closed"


# ---------------------------------------------------------------------------
# 3. P1-2: Adaptive Byte-Scaled Suspect Threshold & Early Un-Quarantine
# ---------------------------------------------------------------------------


class _FakeReplica:
    def __init__(self, endpoint: str):
        self._ep = endpoint

    def is_memory_replica(self) -> bool:
        return True

    def get_memory_descriptor(self):
        return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))


def test_adaptive_byte_scaled_suspect_threshold_large_vs_small(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "20")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MIN_BW_GBPS", "2.0")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    large_entered = threading.Event()
    release_large = threading.Event()
    replica_lookups = 0

    class _Store:
        def batch_get_replica_desc(self, keys):
            nonlocal replica_lookups
            replica_lookups += 1
            return {k: [_FakeReplica("10.0.0.1:15000")] for k in keys}

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs
            if keys[0] == "large_k":
                large_entered.set()
                release_large.wait(timeout=5.0)
            return list(sizes)

    client = MooncakeStoreClient(MooncakeStoreConfig())
    client._store = _Store()

    # Verify exact threshold calculation: 20ms + 512 MiB / (2.0e9 B/s) ~= 288.4 ms.
    half_gib = 512 * 1024 * 1024
    eff_large_ns = client._effective_suspect_ns(half_gib)
    assert eff_large_ns == 20_000_000 + int(half_gib * 1_000_000_000 / 2.0e9)
    assert eff_large_ns > 250_000_000

    # Small batch (64 B) stays ~20 ms.
    eff_small_ns = client._effective_suspect_ns(64)
    assert 20_000_000 <= eff_small_ns < 20_001_000

    # A 512 MiB healthy read taking 60ms (> 20ms base, < 288ms scaled) MUST NOT trip fault state!
    t = threading.Thread(
        target=lambda: client.batch_get(["large_k"], [1], [half_gib]), daemon=True
    )
    t.start()
    assert large_entered.wait(timeout=1.0)
    time.sleep(0.06)
    assert client.has_peer_fault_state() is False
    release_large.set()
    t.join(timeout=1.0)
    assert replica_lookups == 0
    assert not client._quarantined_peers
    assert not client._suspect_peers
    client.shutdown_get_workers()

    # FLEXKV_MOONCAKE_PEER_SUSPECT_MIN_BW_GBPS=0 disables scaling -> flat base_ns.
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MIN_BW_GBPS", "0")
    client_flat = MooncakeStoreClient(MooncakeStoreConfig())
    assert client_flat._effective_suspect_ns(half_gib) == 20_000_000
    client_flat.shutdown_get_workers()


@pytest.mark.parametrize("sdk_return,should_unquarantine", [
    ([4096, -704], True),
    ([-704, -704], True),
    ([4096, 2048], False),
    ([0, 0], False),
    ([4096, -1], False),
    ([-1, -1], False),     # transport error -> keep quarantined!
    ("raise", False),      # exception -> keep quarantined!
])
def test_early_unquarantine_on_clean_cache_miss_vs_transport_error(
    monkeypatch, sdk_return, should_unquarantine
):
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "15")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    entered = threading.Event()
    release = threading.Event()

    class _Store:
        def batch_get_replica_desc(self, keys):
            return {
                k: [_FakeReplica("10.0.0.1:15000" if k.startswith("A") else "10.0.0.2:15000")]
                for k in keys
            }

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs
            if keys[0].startswith("A_slow"):
                entered.set()
                release.wait(timeout=5.0)
                if sdk_return == "raise":
                    raise RuntimeError("rdma transport failure")
                return list(sdk_return)
            return list(sizes)

    client = MooncakeStoreClient(MooncakeStoreConfig())
    client._store = _Store()

    err_box = []

    def _run_slow():
        try:
            client.batch_get(["A_slow_0", "A_slow_1"], [1, 2], [4096, 4096])
        except Exception as exc:
            err_box.append(exc)

    t = threading.Thread(target=_run_slow, daemon=True)
    t.start()
    assert entered.wait(timeout=1.0)
    time.sleep(0.03)

    # Trigger attribution & quarantine of peer A via a concurrent healthy call on peer B.
    assert client.batch_get(["B_ok"], [3], [64]) == [True]
    assert "10.0.0.1:15000" in client._quarantined_peers

    # Release slow call and check whether peer A was un-quarantined.
    release.set()
    t.join(timeout=1.0)
    if sdk_return == "raise":
        assert len(err_box) == 1
    if should_unquarantine:
        assert "10.0.0.1:15000" not in client._quarantined_peers
        assert "10.0.0.1:15000" not in client._suspect_peers
        assert client.batch_get(["A_after"], [4], [64]) == [True]
    else:
        assert "10.0.0.1:15000" in client._quarantined_peers
    client.shutdown_get_workers()


@pytest.mark.parametrize("second_result,clean", [(-704, True), (2048, False)])
def test_suspect_probe_classifies_miss_and_short_read(monkeypatch, second_result, clean):
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "15")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    class _Store:
        def batch_get_replica_desc(self, keys):
            return {k: [_FakeReplica("10.0.0.2:15000")] for k in keys}

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs, sizes
            return [4096 if k == "k0" else second_result for k in keys]

    client = MooncakeStoreClient(MooncakeStoreConfig())
    client._store = _Store()
    client._suspect_peers["10.0.0.2:15000"] = time.perf_counter_ns() + 5_000_000_000

    res, transport_error = client.batch_get_with_errors(["k0", "k1"], [1, 2], [4096, 4096])
    assert res == [True, False]
    assert transport_error is not clean
    assert "10.0.0.2:15000" not in client._suspect_peers
    assert ("10.0.0.2:15000" not in client._quarantined_peers) is clean
    client.shutdown_get_workers()


@pytest.mark.parametrize("concurrency", [1, 2])
def test_get_admission_uses_raw_bytes_per_outer_and_sdk_batch(monkeypatch, concurrency):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", str(concurrency))
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    client = MooncakeStoreClient(MooncakeStoreConfig(max_get_batch_bytes=16_384))
    counts = []
    original = client._effective_suspect_ns

    def record_bytes(raw_bytes):
        counts.append(raw_bytes)
        return original(raw_bytes)

    def sum_outside_cond(values, start=0):
        assert not client._get_cond._is_owned()
        return sum(values, start)

    monkeypatch.setattr(mc_mod, "sum", sum_outside_cond, raising=False)
    monkeypatch.setattr(client, "_effective_suspect_ns", record_bytes)
    monkeypatch.setattr(client, "zero_copy_get_impl", lambda keys, ptrs, sizes: list(sizes))
    try:
        assert client.batch_get(["a", "b", "c"], [1, 2, 3], [1024, 4096, 8192]) == [True] * 3
        assert counts[0] == 13_312
        assert sorted(counts[1:]) == [1024, 4096, 8192]
    finally:
        client.shutdown_get_workers()



@pytest.mark.parametrize("failed_reply", ["raise", []])
def test_peer_fault_preserves_good_groups_and_distinguishes_unattributed_reply(monkeypatch, failed_reply):
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    client = MooncakeStoreClient(MooncakeStoreConfig(max_get_batch_bytes=3 * 4096))
    now = time.perf_counter_ns()
    client._quarantined_peers["10.0.0.1:15000"] = now + 5_000_000_000
    calls = []

    class Store:
        def batch_get_replica_desc(self, keys):
            return {
                "quarantined": [_FakeReplica("10.0.0.1:15000")],
                "first": [_FakeReplica("10.0.0.1:15001")],
                "failed": [_FakeReplica("10.0.0.1:15002")],
                "failed_next": [_FakeReplica("10.0.0.1:15002")],
                "miss": [_FakeReplica("10.0.0.1:15003")],
                "last": [_FakeReplica("10.0.0.1:15003")],
                "unknown": [_FakeReplica("10.0.0.1:15003"), object()],
            }

        def batch_get_into(self, keys, ptrs, sizes):
            calls.extend(keys)
            if keys == ["failed"]:
                if failed_reply == "raise":
                    raise RuntimeError("SDK failure")
                return failed_reply
            return [-704 if key == "miss" else size for key, size in zip(keys, sizes, strict=True)]

    client._store = Store()
    keys = ["first", "failed", "failed_next", "quarantined", "miss", "last", "unknown"]
    try:
        assert client.batch_get_with_status(keys, [1] * len(keys), [4096] * len(keys)) == [
            4096, None, None, None, -704, 4096, None,
        ]
        assert calls == ["first", "failed", "miss", "last"]
        assert "10.0.0.1:15002" in client._quarantined_peers
    finally:
        client.shutdown_get_workers()


def test_partial_descriptor_reply_does_not_blame_sole_known_provider(monkeypatch):
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    client = MooncakeStoreClient(MooncakeStoreConfig())
    now = time.perf_counter_ns()
    client._active_get_calls[3] = [
        now - 1_000_000_000, ("healthy", "unattributed"), 0, False, 0, 12288, 1,
    ]
    monkeypatch.setattr(
        client, "_lookup_key_peers",
        lambda keys: {"healthy": ("10.0.0.1:15000",), "unattributed": ()},
    )

    client._refresh_peer_fault_state(now)

    assert not client._quarantined_peers
    assert not client._suspect_peers
    assert not client._call_attributed_peers


# ---------------------------------------------------------------------------
# 4. Wedged _ClientMetadataRPCLane Recycle & Cap + check_server HTTP 500 Fix
# ---------------------------------------------------------------------------


def test_wedged_metadata_lane_recycles_and_respects_max_wedged_cap(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_LANE_RECYCLE_S", "0.05")
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_MAX_WEDGED_THREADS", "2")

    owner = SimpleNamespace()
    gates = [threading.Event(), threading.Event(), threading.Event()]
    entered = [threading.Event(), threading.Event(), threading.Event()]
    call_idx = 0
    idx_lock = threading.Lock()

    def _wedging_rpc():
        nonlocal call_idx
        with idx_lock:
            my_idx = call_idx
            call_idx += 1
        if my_idx < 3:
            entered[my_idx].set()
            gates[my_idx].wait(timeout=5.0)
            return f"late-{my_idx}"
        return "recovered"

    try:
        # 1st RPC wedges on worker 0 and times out at 20ms.
        ok0, val0 = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.02, lane_owner=owner
        )
        assert (ok0, val0) == (False, None)
        assert entered[0].wait(timeout=1.0)

        # Before recycle_s (50ms), caller bypasses immediately without spawning worker 1.
        ok_b, val_b = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.02, lane_owner=owner
        )
        assert (ok_b, val_b) == (False, None)
        assert call_idx == 1

        # Wait past recycle_s -> recycles (1/2 wedged detached), spawns worker 1 which also wedges.
        time.sleep(0.06)
        ok1, _ = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.02, lane_owner=owner
        )
        assert ok1 is False
        assert entered[1].wait(timeout=1.0)
        lane = owner._bounded_rpc_lane
        assert lane.recycles == 1
        assert len(lane.wedged_threads) == 1

        # Wait past recycle_s again -> recycles (2/2 wedged detached), spawns worker 2 which also wedges.
        time.sleep(0.06)
        ok2, _ = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.02, lane_owner=owner
        )
        assert ok2 is False
        assert entered[2].wait(timeout=1.0)
        assert lane.recycles == 2
        assert len(lane.wedged_threads) == 2

        # Wait past recycle_s again -> cap (2/2) reached! MUST NOT spawn worker 3!
        time.sleep(0.06)
        ok_cap, _ = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.02, lane_owner=owner
        )
        assert ok_cap is False
        assert lane.recycles == 2
        assert call_idx == 3
        assert lane.exhausted_bypasses == 1
        assert lane.busy_bypasses == 1
        assert lane.timeouts == 3

        # Unblock detached worker 0 -> thread exits -> slot reclaimed -> next recycle succeeds and recovers!
        gates[0].set()
        detached = lane.wedged_threads[0]
        detached.join(timeout=1.0)
        assert not detached.is_alive()
        time.sleep(0.01)
        ok_rec, val_rec = run_client_bounded_metadata_rpc(
            owner, _wedging_rpc, timeout_s=0.2, lane_owner=owner
        )
        assert (ok_rec, val_rec) == (True, "recovered")
        assert lane.recycles == 3
        assert not lane.exhaustion_reported
    finally:
        for g in gates:
            g.set()
        close_client_bounded_metadata_rpc(owner)


def test_wedged_metadata_lane_recycle_disabled_when_zero(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_LANE_RECYCLE_S", "0")
    owner = SimpleNamespace()
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def _rpc():
        nonlocal calls
        calls += 1
        entered.set()
        release.wait(timeout=5.0)
        return "ok"

    try:
        assert run_client_bounded_metadata_rpc(owner, _rpc, timeout_s=0.02, lane_owner=owner) == (
            False,
            None,
        )
        assert entered.wait(timeout=1.0)
        time.sleep(0.05)
        assert run_client_bounded_metadata_rpc(owner, _rpc, timeout_s=0.02, lane_owner=owner) == (
            False,
            None,
        )
        assert calls == 1
        assert owner._bounded_rpc_lane.recycles == 0
    finally:
        release.set()
        close_client_bounded_metadata_rpc(owner)


@pytest.mark.parametrize("global_segment_size", [0, 1024 * 1024])
def test_check_server_rejects_http_500_and_accepts_http_200(monkeypatch, global_segment_size):
    client = object.__new__(MooncakeStoreClient)
    client._config = MooncakeStoreConfig(
        master_addr="10.0.0.1:50051",
        master_metrics_port=9003,
        global_segment_size=global_segment_size,
    )

    # 1. Persistent HTTP 500 with non-empty body MUST time out (never false-healthy!).
    real_sleep = time.sleep
    monkeypatch.setattr(mc_mod, "SETUP_TIMEOUT", 0.05)
    monkeypatch.setattr(mc_mod.time, "sleep", lambda _: real_sleep(0.01))
    monkeypatch.setattr(
        mc_mod.requests,
        "get",
        Mock(return_value=SimpleNamespace(status_code=500, text="Internal Server Error")),
    )
    with pytest.raises(ValueError, match="timeout"):
        client.check_server()

    # 2. HTTP 500 followed by HTTP 200 with mounted segment succeeds on retry!
    responses = iter(
        [
            SimpleNamespace(status_code=500, text="Internal Server Error"),
            SimpleNamespace(status_code=503, text="Service Unavailable"),
            SimpleNamespace(status_code=200, text="seg-1"),
        ]
    )
    get_mock = Mock(side_effect=lambda *a, **kw: next(responses))
    monkeypatch.setattr(mc_mod, "SETUP_TIMEOUT", 5.0)
    monkeypatch.setattr(mc_mod.time, "sleep", lambda _: None)
    monkeypatch.setattr(mc_mod.requests, "get", get_mock)
    client.check_server()
    assert get_mock.call_count == 3


# ---------------------------------------------------------------------------
# 5. Healthy-Path Microbenchmark Sanity
# ---------------------------------------------------------------------------


def test_healthy_path_microbenchmark_zero_overhead():
    clock = _Clock(now=100.0)
    tracker = RobustStorageBandwidthTracker(clock=clock)
    advisor = RECSPrefetchAdvisor()
    cands = [RECSPrefetchCandidate(32768, 0, 32768, 64_000_000) for _ in range(8)]
    coord = PrefetchCoordinator(SimpleNamespace(block_bytes=1024), clock=clock)

    n_fast = 20_000
    t0 = time.perf_counter()
    for _ in range(n_fast):
        m = tracker.metrics()
    metrics_us = (time.perf_counter() - t0) / n_fast * 1e6

    t0 = time.perf_counter()
    for _ in range(n_fast):
        assert coord.is_circuit_open() is False
    breaker_us = (time.perf_counter() - t0) / n_fast * 1e6

    n_eval = 2_000
    t0 = time.perf_counter()
    for _ in range(n_eval):
        advisor.evaluate_batch(cands, m)
    eval_us = (time.perf_counter() - t0) / n_eval * 1e6

    # Neither healthy metrics() nor healthy is_circuit_open() should call clock().
    assert clock.calls == 0
    assert metrics_us < 50.0
    assert breaker_us < 50.0
    assert eval_us < 200.0
