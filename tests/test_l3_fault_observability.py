"""Unit tests for L3 Mooncake fault-tolerance observability (periodic logs + Prometheus)."""

from __future__ import annotations

import ctypes
from importlib import import_module
from importlib.util import find_spec
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from prometheus_client import CollectorRegistry, multiprocess

from tests.flexkv_cpu_test_support import Hasher, NativeOnly, gen_hashes, load_control_plane

load_control_plane()


def _load_global_cache_engine_cls():
    if find_spec("flexkv.c_ext") is not None:
        return import_module("flexkv.cache.cache_engine").GlobalCacheEngine

    cdll = ctypes.CDLL

    def load_library(name, *args, **kwargs):
        if name == "libc.so.6":
            return cdll(None, *args, **kwargs)
        if name == "libcudart.so":
            return SimpleNamespace()
        return cdll(name, *args, **kwargs)

    shim = ModuleType("flexkv.c_ext")
    shim.Hasher = Hasher
    shim.gen_hashes = gen_hashes
    shim.get_hash_size = lambda: 8
    for name in (
        "CRadixNode",
        "CRadixTreeIndex",
        "CMatchResult",
        "transfer_kv_blocks",
        "transfer_kv_blocks_ssd",
        "TPTransferThreadGroup",
        "LayerwiseTransferGroup",
    ):
        setattr(shim, name, NativeOnly)

    had_c_ext = "flexkv.c_ext" in sys.modules
    old_c_ext = sys.modules.get("flexkv.c_ext")
    sys.modules["flexkv.c_ext"] = shim
    try:
        with patch.object(ctypes, "CDLL", load_library):
            return import_module("flexkv.cache.cache_engine").GlobalCacheEngine
    finally:
        if had_c_ext:
            sys.modules["flexkv.c_ext"] = old_c_ext
        else:
            sys.modules.pop("flexkv.c_ext", None)


GlobalCacheEngine = _load_global_cache_engine_cls()

from flexkv.common.transfer import CompletedOp  # noqa: E402
from flexkv.external.mooncake_store_utils import (  # noqa: E402
    MooncakeStoreClient,
    close_client_bounded_metadata_rpc,
    run_client_bounded_metadata_rpc,
)
from flexkv.metrics.l3_fault_observability import (  # noqa: E402
    L3FaultObserver,
    L3FaultPrometheusMetrics,
    remove_exited_worker_metrics,
    reset_l3_fault_observer,
)
from flexkv.prefetch.coordinator import PrefetchCoordinator  # noqa: E402
from flexkv.prefetch.queued import QueuedPrefetch  # noqa: E402
from flexkv.prefetch.types import PrefetchOptions  # noqa: E402


pytestmark = pytest.mark.unit


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += delta
        return self.now


class _TestLane:
    pass


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelno, record.getMessage()))


@pytest.fixture()
def fault_obs_env():
    """Install a deterministic L3FaultObserver with an isolated Prometheus registry."""
    clock = _FakeClock(100.0)
    registry = CollectorRegistry()
    prom = L3FaultPrometheusMetrics(enabled=True, registry=registry)
    observer = L3FaultObserver(clock=clock, log_interval_s=10.0, prom_metrics=prom)
    prev = reset_l3_fault_observer(observer)

    from flexkv.common.debug import flexkv_logger

    handler = _LogCapture()
    flexkv_logger.logger.addHandler(handler)
    try:
        yield clock, registry, prom, observer, handler
    finally:
        flexkv_logger.logger.removeHandler(handler)
        reset_l3_fault_observer(prev)


def _metric_value(registry: CollectorRegistry, name: str, labels: dict | None = None) -> float:
    val = registry.get_sample_value(name, labels or {})
    return 0.0 if val is None else float(val)


def _fault_logs(handler: _LogCapture) -> list[tuple[int, str]]:
    return [
        (lvl, msg) for lvl, msg in handler.records if "[FlexKV-L3-Fault]" in msg
    ]


# ---------------------------------------------------------------------------
# 1. Low-frequency logging cadence, silence when healthy, flap protection
# ---------------------------------------------------------------------------


def test_healthy_updates_emit_no_logs_and_rate_limits_bursts(fault_obs_env):
    clock, registry, _, observer, handler = fault_obs_env

    # Healthy baseline updates must stay completely silent.
    observer.update_circuit_breaker_state(1, False)
    observer.update_mooncake_inflight_put(1, inflight_ops=4, inflight_cpu_blocks=32)
    observer.update_mooncake_inflight_put(1, inflight_ops=0, inflight_cpu_blocks=0)
    assert _fault_logs(handler) == []

    # Burst of 50 busy bypasses within 5s -> only 1 onset WARNING immediately.
    for _ in range(50):
        observer.record_metadata_rpc_bypass("busy")
        clock.advance(0.1)

    logs = _fault_logs(handler)
    assert len(logs) == 1
    assert logs[0][0] == logging.WARNING
    assert "status=degraded" in logs[0][1]
    assert "metadata_rpc_bypasses=+1(total=1,busy=+1" in logs[0][1]
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_metadata_rpc_bypasses_total",
        {"reason": "busy"},
    ) == 50.0

    # After 10s elapses, next event flushes the accumulated +50 window delta.
    clock.advance(5.5)
    observer.record_metadata_rpc_bypass("busy")
    logs = _fault_logs(handler)
    assert len(logs) == 2
    assert "metadata_rpc_bypasses=+50(total=51,busy=+50" in logs[1][1]


def test_log_interval_zero_disables_logs_but_keeps_prometheus(fault_obs_env):
    clock, registry, prom, _, handler = fault_obs_env
    observer = L3FaultObserver(clock=clock, log_interval_s=0.0, prom_metrics=prom)
    reset_l3_fault_observer(observer)

    observer.record_metadata_rpc_bypass("timeout")
    observer.record_mooncake_put_shed(1, inflight_ops=16, inflight_cpu_blocks=64)
    assert _fault_logs(handler) == []
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_metadata_rpc_bypasses_total",
        {"reason": "timeout"},
    ) == 1.0
    assert _metric_value(registry, "flexkv_py_mooncake_put_shed_ops_total") == 1.0


def test_active_fault_logs_periodically_without_further_events(fault_obs_env, monkeypatch):
    _, _, prom, _, handler = fault_obs_env
    observer = L3FaultObserver(log_interval_s=0.05, prom_metrics=prom)
    periodic_summary = threading.Event()
    emit_log = observer._emit_log

    def capture(record):
        emit_log(record)
        if record and record[0] == "warning" and len(_fault_logs(handler)) >= 2:
            periodic_summary.set()

    monkeypatch.setattr(observer, "_emit_log", capture)
    reset_l3_fault_observer(observer)
    try:
        observer.update_circuit_breaker_state(1, True)
        assert periodic_summary.wait(timeout=2.0)
        assert all("circuit_open=1" in msg for _, msg in _fault_logs(handler))

        observer.update_circuit_breaker_state(1, False)
        assert observer._log_timer is None
        assert _fault_logs(handler)[-1][0] == logging.INFO
        assert "status=recovered" in _fault_logs(handler)[-1][1]
    finally:
        reset_l3_fault_observer(None)


def test_rapid_peer_flapping_is_rate_limited(fault_obs_env):
    clock, _, _, observer, handler = fault_obs_env

    for i in range(1, 40):
        observer.update_peer_fault_state(
            1,
            seq=i * 2 - 1,
            quarantined_peers=frozenset({"10.0.0.1"}),
            suspect_peers=frozenset(),
            escaped_get_calls=1,
            new_quarantines=1,
        )
        clock.advance(0.05)
        observer.update_peer_fault_state(
            1,
            seq=i * 2,
            quarantined_peers=frozenset(),
            suspect_peers=frozenset(),
            escaped_get_calls=0,
        )
        clock.advance(0.05)

    # At most 1 onset WARNING + 1 recovery INFO inside a single 10s window.
    logs = _fault_logs(handler)
    assert len(logs) == 2
    assert logs[0][0] == logging.WARNING and "status=degraded" in logs[0][1]
    assert logs[1][0] == logging.INFO and "status=recovered" in logs[1][1]


def test_multi_client_peer_gauge_union_and_seq_ordering(fault_obs_env):
    _, registry, _, observer, _ = fault_obs_env

    # Client A quarantines peer1; healthy Client B must not clobber Client A.
    observer.update_peer_fault_state(
        101,
        seq=2,
        quarantined_peers=frozenset({"10.0.0.1"}),
        suspect_peers=frozenset({"10.0.0.2"}),
        escaped_get_calls=1,
        new_quarantines=1,
        new_suspects=1,
    )
    observer.update_peer_fault_state(
        202,
        seq=1,
        quarantined_peers=frozenset(),
        suspect_peers=frozenset(),
        escaped_get_calls=0,
    )
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 1.0
    assert _metric_value(registry, "flexkv_py_mooncake_suspect_peers") == 1.0
    assert _metric_value(registry, "flexkv_py_mooncake_escaped_get_calls") == 1.0

    # Stale lower seq for Client A is ignored.
    observer.update_peer_fault_state(
        101,
        seq=1,
        quarantined_peers=frozenset(),
        suspect_peers=frozenset(),
        escaped_get_calls=0,
    )
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 1.0

    # Client B quarantines same peer1 + new peer3 -> union size is 2.
    observer.update_peer_fault_state(
        202,
        seq=2,
        quarantined_peers=frozenset({"10.0.0.1", "10.0.0.3"}),
        suspect_peers=frozenset(),
        escaped_get_calls=2,
        new_quarantines=2,
    )
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 2.0
    assert _metric_value(registry, "flexkv_py_mooncake_escaped_get_calls") == 3.0


# ---------------------------------------------------------------------------
# 2. Metadata RPC bounded guard integration (lane.bypasses + wedged_lanes)
# ---------------------------------------------------------------------------


def test_late_gauge_write_cannot_overwrite_recovery(fault_obs_env, monkeypatch):
    _, registry, prom, observer, _ = fault_obs_env
    lane = _TestLane()
    entered = threading.Event()
    resume = threading.Event()
    recovery_started = threading.Event()
    recovery_done = threading.Event()
    original_set = prom.metadata_rpc_wedged_lanes.set

    def delayed_set(value):
        if value == 1:
            entered.set()
            assert resume.wait(5)
        original_set(value)

    def recover():
        recovery_started.set()
        observer.update_metadata_rpc_wedged_lane(lane, False, 2)
        recovery_done.set()

    monkeypatch.setattr(prom.metadata_rpc_wedged_lanes, "set", delayed_set)
    threading.Thread(target=observer.update_metadata_rpc_wedged_lane, args=(lane, True, 1), daemon=True).start()
    try:
        assert entered.wait(2)
        threading.Thread(target=recover, daemon=True).start()
        assert recovery_started.wait(2)
        assert not recovery_done.wait(0.1)
    finally:
        resume.set()
    assert recovery_done.wait(2)
    assert _metric_value(registry, "flexkv_py_mooncake_metadata_rpc_wedged_lanes") == 0


def test_close_fences_delayed_timeout_publication(fault_obs_env, monkeypatch):
    _, registry, _, observer, _ = fault_obs_env
    client = SimpleNamespace()
    rpc_started = threading.Event()
    release_rpc = threading.Event()
    publishing_timeout = threading.Event()
    allow_publish = threading.Event()
    update = observer.update_metadata_rpc_wedged_lane

    def hung_rpc():
        rpc_started.set()
        assert release_rpc.wait(timeout=5.0)

    def delay_timeout(lane, wedged, seq):
        if wedged:
            publishing_timeout.set()
            assert allow_publish.wait(timeout=5.0)
        update(lane, wedged, seq)

    monkeypatch.setattr(observer, "update_metadata_rpc_wedged_lane", delay_timeout)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(run_client_bounded_metadata_rpc, client, hung_rpc, timeout_s=0.05)
        try:
            assert rpc_started.wait(timeout=2.0)
            assert publishing_timeout.wait(timeout=2.0)
            close_client_bounded_metadata_rpc(client)
        finally:
            allow_publish.set()
            release_rpc.set()
        assert result.result(timeout=2.0) == (False, None)

    worker = client._bounded_rpc_lane.thread
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert observer.snapshot()["metadata_rpc_wedged_lanes"] == 0
    assert _metric_value(registry, "flexkv_py_mooncake_metadata_rpc_wedged_lanes") == 0


def test_metadata_rpc_timeout_busy_bypass_error_and_recovery(fault_obs_env):
    clock, registry, _, observer, handler = fault_obs_env
    client = SimpleNamespace()
    release = threading.Event()
    entered = threading.Event()

    def _hung_rpc():
        entered.set()
        release.wait(timeout=5.0)
        return [1]

    # 1. Timeout marks lane as wedged and logs onset.
    ok, res = run_client_bounded_metadata_rpc(client, _hung_rpc, timeout_s=0.05)
    assert (ok, res) == (False, None)
    assert entered.wait(timeout=1.0)
    assert client._bounded_rpc_lane.bypasses == 1
    assert _metric_value(registry, "flexkv_py_mooncake_metadata_rpc_wedged_lanes") == 1.0
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_metadata_rpc_bypasses_total",
        {"reason": "timeout"},
    ) == 1.0

    # 2. Follow-up callers hit 0ms busy-bypass.
    for _ in range(4):
        assert run_client_bounded_metadata_rpc(client, lambda: [1], timeout_s=0.05) == (False, None)
    assert client._bounded_rpc_lane.bypasses == 5
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_metadata_rpc_bypasses_total",
        {"reason": "busy"},
    ) == 4.0

    # 3. Hung RPC drains -> wedged_lanes returns to 0 and emits recovery log.
    clock.advance(2.0)
    release.set()
    deadline = time.monotonic() + 2.0
    while _metric_value(registry, "flexkv_py_mooncake_metadata_rpc_wedged_lanes") > 0:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    logs = _fault_logs(handler)
    assert any("status=degraded" in msg and "wedged_lanes=1" in msg for _, msg in logs)
    assert any(
        lvl == logging.INFO and "status=recovered" in msg and "wedged_lanes=0" in msg
        for lvl, msg in logs
    )

    # 4. RPC raising Exception records reason="error".
    ok_err, res_err = run_client_bounded_metadata_rpc(
        client, lambda: (_ for _ in ()).throw(RuntimeError("boom")), timeout_s=0.5
    )
    assert (ok_err, res_err) == (False, None)
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_metadata_rpc_bypasses_total",
        {"reason": "error"},
    ) == 1.0

    close_client_bounded_metadata_rpc(client)
    assert observer.snapshot()["metadata_rpc_wedged_lanes"] == 0


# ---------------------------------------------------------------------------
# 3. PrefetchCoordinator circuit breaker integration + StorageRuntimeMetrics
# ---------------------------------------------------------------------------


class _FakeChunk:
    def __init__(self, graph_id: int, begin: int, end: int, nbytes: int) -> None:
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

    def __init__(self) -> None:
        self.next_gid = 1

    def begin(self, tokens, namespace, client_id, options, **kwargs):
        del namespace, client_id, kwargs
        fut: Future = Future()
        fut.set_result((None, len(tokens)))
        return SimpleNamespace(tokens=tokens, start=options.candidate_start_token, future=fut)

    def begin_bypass(self, tokens, namespace, client_id, options, *, bootstrap_query=None):
        del namespace, client_id, bootstrap_query
        fut: Future = Future()
        fut.set_result((None, 0))
        return SimpleNamespace(tokens=tokens, start=options.candidate_start_token, future=fut)

    def resolve(self, context):
        return context.start, len(context.tokens)

    def reserve(self, context, cursor, target, options, budget_bytes):
        del context, options
        if budget_bytes < self.block_bytes or cursor >= target:
            return None
        gid = self.next_gid
        self.next_gid += 1
        take = min(4, target - cursor)
        return _FakeChunk(gid, cursor, cursor + take, take * self.block_bytes)

    def submit_batch(self, batch):
        del batch

    def complete(self, chunk, completion):
        if completion.op_id == -1:
            chunk.done = True
            chunk.failed = completion.failed

    def commit(self, context, chunk):
        del context
        return chunk.end

    def discard(self, context, chunk):
        del context, chunk

    def cancel_query(self, context):
        del context

    def release(self, context):
        del context

    def result_end(self, context, committed):
        del context
        return committed


def test_prefetch_circuit_breaker_metrics_logs_and_storage_metrics(
    fault_obs_env, monkeypatch
):
    clock, registry, _, _, handler = fault_obs_env
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "2.0")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "1")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_SHADOW", "0")

    backend = _FakeBackend()
    coord = PrefetchCoordinator(
        backend,
        max_reserved_bytes=1024 * 64,
        clock=clock,
    )
    queued = QueuedPrefetch(SimpleNamespace(stopping=False, error=None), coord)
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=60.0, fallback_on_timeout=True)

    # Start one session so a chunk is submitted and becomes stalled.
    h1 = coord.start(list(range(16)), opts)
    assert coord.tick() == 1
    assert _metric_value(registry, "flexkv_py_prefetch_circuit_breaker_open") == 0.0

    # Advance past stall threshold + breaker stall duration -> breaker opens.
    clock.advance(5.0)
    coord.tick()
    assert coord.is_circuit_open()
    assert _metric_value(registry, "flexkv_py_prefetch_circuit_breaker_open") == 1.0

    # New session is shed immediately under open circuit breaker.
    coord.start(list(range(16)), opts)
    assert coord.circuit_open_sessions == 1
    assert _metric_value(
        registry,
        "flexkv_py_prefetch_circuit_breaker_sessions_total",
        {"mode": "open"},
    ) == 1.0

    queued.publish()
    assert queued.state.storage_metrics.circuit_open is True
    assert queued.state.storage_metrics.circuit_open_sessions == 1
    assert queued.state.storage_metrics.circuit_shadow_sessions == 0

    # Complete the stalled chunk -> circuit closes and emits recovery log.
    gid = next(iter(coord.graphs))
    coord.on_completion(CompletedOp(graph_id=gid, op_id=-1))
    clock.advance(1.0)
    coord.tick()
    assert not coord.is_circuit_open()
    assert _metric_value(registry, "flexkv_py_prefetch_circuit_breaker_open") == 0.0

    logs = _fault_logs(handler)
    assert any("status=degraded" in msg and "circuit_open=1" in msg for _, msg in logs)
    assert any(
        lvl == logging.INFO and "status=recovered" in msg and "circuit_open=0" in msg
        for lvl, msg in logs
    )
    coord.stop(h1, "reset")


def test_prefetch_circuit_breaker_shadow_mode_metrics(fault_obs_env, monkeypatch):
    clock, registry, _, _, handler = fault_obs_env
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_STALL_S", "2.0")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_MIN_STALLED", "1")
    monkeypatch.setenv("FLEXKV_PREFETCH_CIRCUIT_BREAKER_SHADOW", "1")

    backend = _FakeBackend()
    coord = PrefetchCoordinator(backend, max_reserved_bytes=1024 * 64, clock=clock)
    queued = QueuedPrefetch(SimpleNamespace(stopping=False, error=None), coord)
    opts = PrefetchOptions(policy="timeout", timeout_budget_s=60.0, fallback_on_timeout=True)

    h1 = coord.start(list(range(16)), opts)
    assert coord.tick() == 1
    clock.advance(5.0)
    coord.tick()
    assert coord.is_circuit_open()
    # Shadow mode does NOT set circuit_open gauge to 1, but DOES count shadow sessions.
    assert _metric_value(registry, "flexkv_py_prefetch_circuit_breaker_open") == 0.0

    h2 = coord.start(list(range(16)), opts)
    assert coord.circuit_shadow_sessions == 1
    assert coord.circuit_open_sessions == 0
    assert _metric_value(
        registry,
        "flexkv_py_prefetch_circuit_breaker_sessions_total",
        {"mode": "shadow"},
    ) == 1.0
    queued.publish()
    assert queued.state.storage_metrics.circuit_open is False
    assert queued.state.storage_metrics.circuit_shadow_sessions == 1

    logs = _fault_logs(handler)
    assert any("shadow=+1/1" in msg for _, msg in logs)
    coord.stop(h2, "reset")
    coord.stop(h1, "reset")


# ---------------------------------------------------------------------------
# 4. GlobalCacheEngine shed_mooncake_put_ops + inflight gauges
# ---------------------------------------------------------------------------


def test_global_cache_engine_put_shed_and_inflight_metrics(fault_obs_env):
    _, registry, _, _, handler = fault_obs_env

    eng = GlobalCacheEngine.__new__(GlobalCacheEngine)
    eng._mooncake_put_epoch = 0
    eng._inflight_mooncake_put_ops = 16
    eng._inflight_mooncake_put_cpu_blocks = 128
    eng.shed_mooncake_put_ops = 0

    eng._sync_mooncake_inflight_put_observability()
    assert _metric_value(registry, "flexkv_py_mooncake_inflight_put_ops") == 16.0
    assert _metric_value(registry, "flexkv_py_mooncake_inflight_put_cpu_blocks") == 128.0
    assert _fault_logs(handler) == []

    eng._record_mooncake_put_shed()
    assert eng.shed_mooncake_put_ops == 1
    assert _metric_value(registry, "flexkv_py_mooncake_put_shed_ops_total") == 1.0
    logs = _fault_logs(handler)
    assert len(logs) == 1
    assert "shed_mooncake_put_ops=+1(total=1,inflight_ops=16,inflight_cpu_blocks=128)" in logs[0][1]

    eng._release_remote_put_credit([0, 64])
    assert _metric_value(registry, "flexkv_py_mooncake_inflight_put_ops") == 15.0
    assert _metric_value(registry, "flexkv_py_mooncake_inflight_put_cpu_blocks") == 64.0


# ---------------------------------------------------------------------------
# 5. MooncakeStoreClient _quarantined_peers / _suspect_peers / escaped GETs
# ---------------------------------------------------------------------------


def test_mooncake_client_peer_quarantine_and_recovery_observability(fault_obs_env):
    clock, registry, _, _, handler = fault_obs_env

    client = MooncakeStoreClient.__new__(MooncakeStoreClient)
    client._init_pid = os.getpid()
    client._config = SimpleNamespace(max_get_batch_bytes=0)
    client._get_concurrency = 1
    client._get_max_inflight_bytes = 0
    client._get_executor = None
    client._get_closed = False
    client._is_setup = True
    client._query_only = False
    client._bw_limit_bps = 0.0
    client._metadata_timeout_s = 1.0
    client._ensure_get_state()
    client._peer_suspect_ns = 20_000_000  # 20ms
    client._peer_quarantine_ns = 10_000_000_000  # 10s
    client._store = SimpleNamespace(
        batch_get_replica_desc=lambda ks: {k: ["10.130.9.70:15989"] for k in ks}
    )

    entered = threading.Event()
    release = threading.Event()

    def _fake_get(keys, ptrs, sizes):
        del ptrs
        if keys == ["k_bad"]:
            entered.set()
            release.wait(timeout=5.0)
        return list(sizes)

    client.zero_copy_get_impl = _fake_get

    res_box: list[list[bool]] = []
    t = threading.Thread(
        target=lambda: res_box.append(client.batch_get(["k_bad"], [0x1000], [64])),
        daemon=True,
    )
    t.start()
    assert entered.wait(timeout=1.0)
    time.sleep(0.04)

    # Trigger peer attribution & quarantine while the first call is still wedged.
    assert client._refresh_peer_fault_state(time.perf_counter_ns()) is True
    assert "10.130.9.70:15989" in client._quarantined_peers
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 1.0
    assert _metric_value(registry, "flexkv_py_mooncake_escaped_get_calls") == 1.0
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_peer_quarantine_events_total",
        {"state": "quarantined"},
    ) == 1.0

    logs = _fault_logs(handler)
    assert any(
        "status=degraded" in msg and "quarantined_peers=1[10.130.9.70:15989]" in msg
        for _, msg in logs
    )

    # Unblock call with full byte counts -> clears quarantine and emits recovery.
    clock.advance(2.0)
    release.set()
    t.join(timeout=2.0)
    assert res_box == [[True]]
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 0.0
    assert _metric_value(registry, "flexkv_py_mooncake_escaped_get_calls") == 0.0

    logs = _fault_logs(handler)
    assert any(
        lvl == logging.INFO
        and "status=recovered" in msg
        and "quarantined_peers=0[]" in msg
        for lvl, msg in logs
    )

    client.shutdown_get_workers()


def test_mooncake_client_mixed_peer_suspect_observability(fault_obs_env):
    clock, registry, _, _, handler = fault_obs_env

    client = MooncakeStoreClient.__new__(MooncakeStoreClient)
    client._init_pid = os.getpid()
    client._config = SimpleNamespace(max_get_batch_bytes=0)
    client._get_concurrency = 1
    client._get_max_inflight_bytes = 0
    client._get_executor = None
    client._get_closed = False
    client._is_setup = True
    client._query_only = False
    client._bw_limit_bps = 0.0
    client._metadata_timeout_s = 1.0
    client._ensure_get_state()
    client._peer_suspect_ns = 20_000_000
    client._peer_quarantine_ns = 10_000_000_000
    client._store = SimpleNamespace(
        batch_get_replica_desc=lambda ks: {
            "k1": ["10.130.9.70:15989"],
            "k2": ["10.130.9.138:15989"],
        }
    )

    entered = threading.Event()
    release = threading.Event()

    def _fake_get(keys, ptrs, sizes):
        del keys, ptrs
        entered.set()
        release.wait(timeout=5.0)
        return list(sizes)

    client.zero_copy_get_impl = _fake_get

    t = threading.Thread(
        target=lambda: client.batch_get(["k1", "k2"], [0x1000, 0x2000], [64, 64]),
        daemon=True,
    )
    t.start()
    assert entered.wait(timeout=1.0)
    time.sleep(0.04)

    assert client._refresh_peer_fault_state(time.perf_counter_ns()) is True
    assert _metric_value(registry, "flexkv_py_mooncake_quarantined_peers") == 0.0
    assert _metric_value(registry, "flexkv_py_mooncake_suspect_peers") == 2.0
    assert _metric_value(
        registry,
        "flexkv_py_mooncake_peer_quarantine_events_total",
        {"state": "suspect"},
    ) == 2.0
    logs = _fault_logs(handler)
    assert any(
        "suspect_peers=2[10.130.9.138:15989,10.130.9.70:15989]" in msg for _, msg in logs
    )

    clock.advance(2.0)
    release.set()
    t.join(timeout=2.0)
    assert _metric_value(registry, "flexkv_py_mooncake_suspect_peers") == 0.0
    client.shutdown_get_workers()


# ---------------------------------------------------------------------------
# 6. Multiprocess Prometheus export (PROMETHEUS_MULTIPROC_DIR without HTTP server)
#    and FlexKVMetricsCollector deduplication
# ---------------------------------------------------------------------------


def test_multiproc_prometheus_export_across_subprocesses(tmp_path, monkeypatch):
    """Subprocess with PROMETHEUS_MULTIPROC_DIR exports all 4 signals cleanly."""
    multiproc_dir = tmp_path / "prom_multiproc"
    multiproc_dir.mkdir()
    script = """
import os
from flexkv.metrics.l3_fault_observability import get_l3_fault_observer

class Lane:
    pass

obs = get_l3_fault_observer()
obs.record_metadata_rpc_bypass("busy")
lane = Lane()
obs.update_metadata_rpc_wedged_lane(lane, True, 1)
obs.record_circuit_breaker_session(1, shadow=False, circuit_open=True)
obs.record_mooncake_put_shed(1, inflight_ops=8, inflight_cpu_blocks=32)
obs.update_peer_fault_state(
    1,
    seq=1,
    quarantined_peers=frozenset({"10.1.1.1", "10.1.1.2"}),
    suspect_peers=frozenset({"10.1.1.3"}),
    escaped_get_calls=2,
    new_quarantines=2,
    new_suspects=1,
)
"""
    env = dict(os.environ)
    env["PROMETHEUS_MULTIPROC_DIR"] = str(multiproc_dir)
    env["FLEXKV_ENABLE_METRICS"] = "0"
    env["FLEXKV_L3_FAULT_LOG_INTERVAL_S"] = "0"
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [sys.executable, "-c", script], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    _, errors = proc.communicate(timeout=10)
    assert proc.returncode == 0, errors

    reg = CollectorRegistry()
    multiprocess.MultiProcessCollector(reg, path=str(multiproc_dir))
    assert _metric_value(
        reg, "flexkv_py_mooncake_metadata_rpc_bypasses_total", {"reason": "busy"}
    ) == 1.0
    assert _metric_value(reg, "flexkv_py_mooncake_metadata_rpc_wedged_lanes") == 1.0
    assert _metric_value(
        reg, "flexkv_py_prefetch_circuit_breaker_sessions_total", {"mode": "open"}
    ) == 1.0
    assert _metric_value(reg, "flexkv_py_prefetch_circuit_breaker_open") == 1.0
    assert _metric_value(reg, "flexkv_py_mooncake_put_shed_ops_total") == 1.0
    assert _metric_value(reg, "flexkv_py_mooncake_inflight_put_ops") == 8.0
    assert _metric_value(reg, "flexkv_py_mooncake_inflight_put_cpu_blocks") == 32.0
    assert _metric_value(reg, "flexkv_py_mooncake_quarantined_peers") == 2.0
    assert _metric_value(reg, "flexkv_py_mooncake_suspect_peers") == 1.0
    assert _metric_value(reg, "flexkv_py_mooncake_escaped_get_calls") == 2.0
    assert _metric_value(
        reg, "flexkv_py_mooncake_peer_quarantine_events_total", {"state": "quarantined"}
    ) == 2.0
    assert _metric_value(
        reg, "flexkv_py_mooncake_peer_quarantine_events_total", {"state": "suspect"}
    ) == 1.0

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(multiproc_dir))
    remove_exited_worker_metrics(proc.pid)
    assert not any((multiproc_dir).glob(f"gauge_live*_{proc.pid}.db"))
    assert reg.get_sample_value("flexkv_py_mooncake_escaped_get_calls") is None
    assert reg.get_sample_value("flexkv_py_mooncake_quarantined_peers") is None
    assert _metric_value(reg, "flexkv_py_mooncake_put_shed_ops_total") == 1.0


def test_collector_shares_l3_fault_metrics_without_duplicate_registration():
    """FlexKVMetricsCollector and L3FaultObserver share default-registry metrics cleanly."""
    script = """
import os
os.environ["FLEXKV_ENABLE_METRICS"] = "1"
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
GLOBAL_CONFIG_FROM_ENV.enable_metrics = True
from flexkv.metrics import collector as col_mod
col_mod._metrics_server_auto_started = True  # do not bind a port in unit test
from flexkv.metrics.l3_fault_observability import get_l3_fault_observer

obs = get_l3_fault_observer()
obs.record_metadata_rpc_bypass("timeout")
c = col_mod.FlexKVMetricsCollector()
assert c.enabled is True
assert c.mooncake_metadata_rpc_bypasses_total is obs._prom().metadata_rpc_bypasses_total
assert c.prefetch_circuit_breaker_open is obs._prom().prefetch_circuit_breaker_open
assert c.mooncake_put_shed_ops_total is obs._prom().mooncake_put_shed_ops_total
assert c.mooncake_quarantined_peers is obs._prom().mooncake_quarantined_peers
"""
    env = dict(os.environ)
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    env["FLEXKV_L3_FAULT_LOG_INTERVAL_S"] = "0"
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_collector_honors_explicit_l3_metrics_disable():
    script = """
from flexkv.metrics import collector
from flexkv.metrics.l3_fault_observability import get_l3_fault_observer

collector._metrics_server_auto_started = True
assert collector.FlexKVMetricsCollector().enabled
assert not get_l3_fault_observer()._prom().enabled
"""
    env = dict(os.environ, FLEXKV_ENABLE_METRICS="1", FLEXKV_L3_FAULT_PROMETHEUS="0")
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
