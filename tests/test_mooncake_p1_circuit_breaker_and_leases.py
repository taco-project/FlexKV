"""P1 regressions: L3 stall circuit breaker, RECS stall pricing, best_effort escape, and lease cleanup."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.transfer import CompletedOp
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.queued import QueuedPrefetchResult, QueuedPrefetchState
from flexkv.prefetch.recs import RECSPrefetchAdvisor, RECSPrefetchCandidate, StorageRuntimeMetrics
from flexkv.prefetch.types import PrefetchOptions
from tests.flexkv_cpu_test_support import load_control_plane

load_control_plane()

from flexkv.integration.sglang.connector import FlexKVConnector  # noqa: E402


class _Clock:
    def __init__(self, now: float = 100.0):
        self.now = now

    def __call__(self) -> float:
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

    def __init__(self, target: int = 10, chunk_tokens: int = 5):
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
        return SimpleNamespace(tokens=tokens, start=options.candidate_start_token)

    def begin_bypass(self, tokens, namespace, client_id, options, *, bootstrap_query=None):
        del namespace, client_id
        self.bypass_calls += 1
        if bootstrap_query is not None:
            bootstrap_query.matched_tokens = 0
            bootstrap_query.no_load_needed = True
        return SimpleNamespace(tokens=tokens, start=options.candidate_start_token, bypassed=True)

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

    def finish_chunk(self, coordinator: PrefetchCoordinator, chunk: _FakeChunk, *, failed: bool = False):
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


class _InlineRuntime:
    stopping = False
    error = None

    def __init__(self):
        self.commands = SimpleNamespace(full=lambda: False, empty=lambda: True)
        self._callers_waiting = 0

    def submit_background(self, fn, *args):
        from concurrent.futures import Future

        fut: Future = Future()
        fut.set_result(fn(*args))
        return fut

    submit = submit_background

    def call(self, fn, *args):
        return fn(*args)

    def notify(self):
        pass


def _make_leader_connector() -> FlexKVConnector:
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 1
    conn._label = "test"
    conn._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
        world_rank=0,
        should_send_slot_mapping_to_remote=False,
    )
    conn.kv_manager = Mock()
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._ongoing_prefetches = {}
    conn._ongoing_prefetch_deadlines = {}
    conn._prefetch_contexts = {}
    conn._prefetch_planned_tokens = {}
    conn._prefetch_loaded_tokens = {}
    conn._prefetch_loaded_spans = {}
    conn._prefetch_sessions = {}
    conn._prefetch_result_sessions = {}
    conn._launched_load_tids = []
    conn._launched_load_contexts = {}
    conn._prepared_layerwise_loads = {}
    conn._layerwise_batch_launch_error = None
    conn._swa_kv_pool = None
    conn._prefetch_enabled = True
    conn._chunked_prefetch = False
    conn._queued_prefetch_enabled = False
    conn._queued_prefetch_ready = {}
    conn._queued_prefetch_pending = {}
    conn._queued_prefetch_waiting = frozenset()
    conn._queued_prefetch_l3_targets = {}
    conn._queued_prefetch_fallback_jobs = {}
    conn._queued_prefetch_releases = set()
    conn._queued_prefetch_retained_jobs = OrderedDict()
    conn._queued_prefetch_known_jobs = OrderedDict()
    conn._queued_prefetch_epoch = ("ep", 0)
    return conn


def test_circuit_breaker_trips_on_quarantined_capacity_and_sheds_in_zero_ms():
    clock = _Clock()
    backend = _FakeBackend(target=5, chunk_tokens=5)
    # Exactly 1 chunk worth of reservation capacity.
    coord = PrefetchCoordinator(
        backend,
        clock=clock,
        max_sessions=8,
        max_reserved_bytes=5 * _FakeBackend.block_bytes,
    )
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=2.0, fallback_on_timeout=True)
    tokens = np.arange(8, dtype=np.int64)

    # Session 0 claims the sole reservation slot; Session 1 is already queued behind it.
    h0 = coord.start(tokens, opts)
    h1 = coord.start(tokens, replace(opts, timeout_budget_s=20.0))
    assert backend.begin_calls == 2
    coord.tick()
    assert len(backend.submitted) == 1

    # Session 0 hits its 2.0s deadline while its RDMA read stays hung in quarantine.
    clock.now += 2.05
    coord.tick()
    snap0 = coord.snapshot(h0)
    assert snap0.fallback and not snap0.terminal and snap0.stop_reason == "deadline"

    # Session 1 (which had a 20s timeout!) immediately escapes via circuit_open on the same tick!
    snap1 = coord.snapshot(h1)
    assert snap1.fallback and snap1.terminal and snap1.stop_reason == "circuit_open"

    # Subsequent Session 2 bypasses backend.begin() completely (0 remote metadata RPCs, 0ms wait).
    h2 = coord.start(tokens, replace(opts, timeout_budget_s=30.0))
    assert backend.begin_calls == 2
    assert backend.bypass_calls == 1
    snap2 = coord.snapshot(h2)
    assert snap2.fallback and snap2.terminal and snap2.stop_reason == "circuit_open"
    assert coord.circuit_open_sessions == 2

    # Once the hung chunk finally completes, quarantine clears and normal L3 reads resume.
    backend.finish_chunk(coord, backend.submitted[0])
    coord.tick()
    assert not coord.is_circuit_open()
    h3 = coord.start(tokens, opts)
    assert backend.begin_calls == 3
    coord.tick()
    assert len(backend.submitted) == 2
    assert not coord.snapshot(h3).fallback


def test_circuit_breaker_half_open_probe_admits_single_probe_then_recovers():
    clock = _Clock()
    backend = _FakeBackend(target=5, chunk_tokens=5)
    # Plenty of byte budget so sustained stall duration (not byte exhaustion) trips the breaker.
    coord = PrefetchCoordinator(
        backend,
        clock=clock,
        max_sessions=8,
        max_reserved_bytes=32 * _FakeBackend.block_bytes,
    )
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=30.0, fallback_on_timeout=True)
    tokens = np.arange(8, dtype=np.int64)

    h0 = coord.start(tokens, opts)
    coord.tick()
    assert len(backend.submitted) == 1

    # Stall limit (~1.0s) + breaker_stall_s (1.0s) -> breaker opens at +2.1s.
    clock.now += 2.2
    coord.tick()
    assert coord.stalled_chunks == 1
    assert coord.is_circuit_open()

    # Wait cooldown (2.0s): exactly ONE half-open probe is admitted; concurrent arrival sheds!
    clock.now += 2.1
    h_probe = coord.start(tokens, opts)
    h_shed = coord.start(tokens, opts)
    assert not coord.snapshot(h_probe).fallback
    assert coord.snapshot(h_shed).stop_reason == "circuit_open"
    assert backend.bypass_calls == 1

    # Probe succeeds -> breaker closes temporarily for healthy peers even before h0 finishes!
    coord.tick()
    probe_chunk = backend.submitted[-1]
    clock.now += 0.01
    backend.finish_chunk(coord, probe_chunk)
    coord.tick()
    assert coord.snapshot(h_probe).outcome == "complete"
    assert not coord.is_circuit_open()

    h_healthy = coord.start(tokens, opts)
    assert not coord.snapshot(h_healthy).fallback
    assert not coord.snapshot(h0).terminal and coord.snapshot(h0).inflight_chunks == 1


def test_recs_prices_channel_stall_for_unstarted_candidates_under_high_gpu_queue():
    advisor = RECSPrefetchAdvisor(
        gpu_queue_wait_s=5.0,
        prefill_throughput_tps=8_000.0,
    )
    # Unstarted candidate (is_inflight=False, inflight_bytes=0) queued behind a stalled chunk.
    candidate = RECSPrefetchCandidate(
        total_tokens=32_768,
        local_ready_tokens=0,
        remaining_l3_tokens=32_768,
        remaining_l3_bytes=64_000_000,
        is_inflight=False,
        query_pending=False,
        inflight_bytes=0,
    )
    healthy_metrics = StorageRuntimeMetrics(bw_eff_bps=8e9, reserved_bytes=64_000_000, stalled_chunks=0)
    stalled_metrics = StorageRuntimeMetrics(bw_eff_bps=8e9, reserved_bytes=64_000_000, stalled_chunks=1)

    assert advisor.evaluate_batch([candidate], healthy_metrics)[0].should_wait is True
    stalled_decision = advisor.evaluate_batch([candidate], stalled_metrics)[0]
    assert stalled_decision.should_wait is False
    assert stalled_decision.should_seal_fallback is True


def test_best_effort_demand_falls_back_immediately_with_committed_prefix(monkeypatch):
    import flexkv.integration.sglang.connector as connector_mod
    from flexkv.common.config import CacheConfig, ModelConfig

    cfg = CacheConfig(enable_chunked_prefetch=True, prefetch_options={"policy": "best_effort"})
    monkeypatch.setattr(
        connector_mod.FlexKVConfig,
        "from_env",
        lambda: SimpleNamespace(
            cache_config=cfg,
            model_config=ModelConfig(),
            post_init_from_sglang_config=Mock(return_value=SimpleNamespace()),
        ),
    )

    class _StopInit(Exception):
        pass

    monkeypatch.setattr(connector_mod, "FlexKVComm", Mock(side_effect=_StopInit))
    with pytest.raises(_StopInit):
        FlexKVConnector(
            sgl_model_config=SimpleNamespace(),
            server_args=SimpleNamespace(hicache_storage_prefetch_policy="best_effort"),
            page_size=16,
            kvcache=None,
            tp_rank=0,
            dp_rank=0,
            pp_rank=0,
            attn_cp_rank=0,
        )
    assert cfg.prefetch_options["fallback_on_timeout"] is True

    clock = _Clock()
    backend = _FakeBackend(target=10, chunk_tokens=5)
    coord = PrefetchCoordinator(backend, clock=clock, max_reserved_bytes=16 * _FakeBackend.block_bytes)
    opts = PrefetchOptions(policy="best_effort", max_inflight_chunks=1, fallback_on_timeout=True)
    handle = coord.start(np.arange(12, dtype=np.int64), opts)

    # Chunk 1 completes (5 tokens committed); Chunk 2 is submitted and hangs in RDMA.
    coord.tick()
    backend.finish_chunk(coord, backend.submitted[0])
    coord.tick()
    assert len(backend.submitted) == 2

    conn = _make_leader_connector()
    conn._chunked_prefetch = True
    conn._chunked_prefetch_options = opts
    conn._prefetch_sessions = {"req-be": handle}
    conn.kv_manager = SimpleNamespace(
        progress_prefetch=lambda handles, *, demand_handles: (
            coord.demand(demand_handles) or {h: coord.snapshot(h) for h in handles}
        ),
        release_prefetch=coord.release,
    )

    # Demand immediately unblocks SGLang with the 5 committed tokens while Chunk 2 stays quarantined!
    assert conn.check_prefetch_progress("req-be") is True
    snap = coord.snapshot(handle)
    assert snap.fallback and not snap.terminal and snap.stop_reason == "demand"
    assert conn.pop_prefetch_loaded_span("req-be") == (5, 0)
    assert not backend.discarded

    conn._release_prefetch_result("req-be")
    backend.finish_chunk(coord, backend.submitted[1])
    coord.tick()
    assert backend.discarded == [backend.submitted[1]]
    assert coord.reserved_bytes == 0


def test_legacy_non_chunked_prefetch_escapes_on_timeout_and_best_effort():
    now_box = [50.0]
    conn = _make_leader_connector()
    conn._legacy_prefetch_policy = "timeout"
    conn._legacy_prefetch_timeout_s = 0.5
    conn.kv_manager.prefetch_async.return_value = (42, 16)
    conn.kv_manager.try_wait.return_value = {}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("flexkv.integration.sglang.connector.time.monotonic", lambda: now_box[0])
        assert conn.prefetch_async("r-timeout", [1, 2, 3, 4]) == 42
        assert conn.check_prefetch_progress("r-timeout") is False
        conn.kv_manager.cancel.assert_not_called()

        now_box[0] += 0.6
        assert conn.check_prefetch_progress("r-timeout") is True
        conn.kv_manager.cancel.assert_called_once_with([42])
        assert "r-timeout" not in conn._ongoing_prefetches
        assert conn.pop_prefetch_loaded_tokens("r-timeout") == 0

    # best_effort escapes on the first scheduler demand check if still running.
    conn._legacy_prefetch_policy = "best_effort"
    conn._legacy_prefetch_timeout_s = 0.0
    conn.kv_manager.cancel.reset_mock()
    conn.kv_manager.prefetch_async.return_value = (43, 16)
    assert conn.prefetch_async("r-be", [1, 2, 3, 4]) == 43
    assert conn.check_prefetch_progress("r-be") is True
    conn.kv_manager.cancel.assert_called_once_with([43])


def test_layerwise_restore_zero_hit_lookup_and_retired_queued_jobs_release_leases():
    # 1. lookup_kv(release_prefetch_result=False) releases immediately when hit_length == 0.
    conn = _make_leader_connector()
    conn._prefetch_result_sessions = {"miss": "lease-miss", "lw-imm": "lease-imm", "lw-def": "lease-def"}
    conn.kv_manager.get_match.return_value = (-1, 0)
    res = conn.lookup_kv(
        [1, 2, 3, 4], torch.ones(4, dtype=torch.bool), rid="miss", release_prefetch_result=False
    )
    assert res == (-1, 0)
    conn.kv_manager.release_prefetch.assert_called_once_with("lease-miss")

    # 2. Immediate start_load_kv_layerwise releases lease on launch.
    conn.enable_layerwise = True
    conn.layer_done_counter = SimpleNamespace(
        num_counters=4,
        consumer_index=-1,
        update_producer=lambda: 0,
        expected_transfer_count=lambda pid, allow_unclaimed_active=False: 1,
        register_task=lambda tid, pid: None,
        set_consumer=lambda tid: None,
        events=[SimpleNamespace(pending_transfers=lambda: 1)],
        coalesce_prepared_batch=lambda tids, pid: None,
    )
    conn._pending_lookups["lw-imm"] = 101
    conn.kv_manager.launch.return_value = [201]
    assert conn.start_load_kv_layerwise("lw-imm", torch.arange(4, dtype=torch.int64), defer_launch=False) == (4, 0)
    assert "lw-imm" not in conn._prefetch_result_sessions

    # 3. Deferred layerwise keeps lease across release_pending, and releases on batch launch!
    conn._pending_lookups["lw-def"] = 102
    assert conn.start_load_kv_layerwise("lw-def", torch.arange(4, dtype=torch.int64), defer_launch=True) == (4, 0)
    assert "lw-def" in conn._prefetch_result_sessions
    conn._launch_prepared_layerwise_batch(
        [conn._prepared_layerwise_loads["lw-def"]], [102], 0
    )
    assert "lw-def" not in conn._prefetch_result_sessions

    # 4. Queued mode: after rid leaves visible_jobs, _release_prefetch_result and cancel_prefetch still release job_id!
    qconn = _make_leader_connector()
    qconn._chunked_prefetch = True
    qconn._queued_prefetch_enabled = True
    ready_res = QueuedPrefetchResult(16, 16, ((0, 16),))
    state = QueuedPrefetchState(("ep", 0), 1, frozenset({22}), {11: ready_res})
    qconn.sync_queued_prefetch(state, ((11, "admitted-ready"), (22, "aborted-pending")))
    assert "admitted-ready" in qconn._queued_prefetch_ready
    assert "aborted-pending" in qconn._queued_prefetch_pending

    # Next tick: both requests left visible_jobs (one admitted to running_batch, one aborted).
    qconn.sync_queued_prefetch(state, ())
    assert "admitted-ready" not in qconn._queued_prefetch_ready
    assert "aborted-pending" not in qconn._queued_prefetch_pending

    qconn._release_prefetch_result("admitted-ready")
    qconn.cancel_prefetch("aborted-pending")
    assert qconn._queued_prefetch_releases == {11, 22}
