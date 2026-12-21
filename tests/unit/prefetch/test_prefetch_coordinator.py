"""PrefetchCoordinator credit, drain, stop and lease ownership; no I/O or sleeps."""
from functools import partial
import random

import pytest

from flexkv.metrics import collector as metrics_module
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.types import PrefetchOptions
from prefetch_fakes import Backend, Clock, finish


def setup(policy="wait_complete", **kwargs):
    clock, backend = Clock(), Backend()
    coordinator = PrefetchCoordinator(backend, clock=clock, max_reserved_bytes=20)
    options = PrefetchOptions(policy=policy, chunk_max_blocks=4, timeout_budget_s=5, **kwargs)
    return coordinator, backend, clock, coordinator.start(list(range(20)), options)


def test_peer_io_holding_all_credits_is_not_a_permanent_cache_miss():
    b = Backend(target=4)
    c = PrefetchCoordinator(b, max_reserved_bytes=4)
    first, second = [c.start(list(range(4)), PrefetchOptions(chunk_max_blocks=4))
                     for _ in range(2)]
    c.tick()
    assert len(b.sent) == 1 and c.reserved_bytes == 4
    assert not c.snapshot(second).terminal
    finish(c, b.sent[0])
    c.tick()
    assert c.snapshot(first).terminal and len(b.sent) == 2
    finish(c, b.sent[1])
    c.tick()
    assert c.snapshot(second).outcome == "complete"
    assert c.snapshot(second).loaded_tokens == 4


@pytest.mark.parametrize("bad", [
    dict(max_data_sessions=-1), dict(max_data_sessions=True), dict(max_data_sessions="1"),
    dict(timeout_budget_s=-1), dict(timeout_budget_s=float("nan")),
    dict(timeout_budget_s=float("inf")), dict(timeout_budget_s=True),
    dict(policy="waite_complete"), dict(chunk_max_blocks=0), dict(chunk_max_blocks=True),
    dict(max_inflight_chunks=-1), dict(candidate_start_token=-2),
])
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        if "max_data_sessions" in bad:
            PrefetchCoordinator(Backend(), **bad)
        else:
            PrefetchOptions(**bad).validate()


@pytest.mark.parametrize("policy", ["wait_complete", "timeout", "best_effort"])
def test_completes_without_polling_and_returns_all_resources(policy):
    c, b, clock, h = setup(policy)
    assert c.next_wakeup(0.002) == 0.002
    for _ in range(10):
        c.tick()
        for chunk in [x for x in b.sent if not x.done]:
            finish(c, chunk)
    s = c.snapshot(h)
    assert s.terminal and s.outcome == "complete"
    assert s.loaded_tokens == 20 and s.l3_loaded_spans == ((0, 20),)
    assert not b.allocations and not c.graphs and c.reserved_bytes == 0
    # A retained result only needs a wakeup at its TTL, then never again.
    assert c.next_wakeup(0.002) == c.result_ttl_s
    clock.now = c.result_ttl_s
    assert c.next_wakeup(0.002) == 0
    c.tick()
    assert c.snapshot(h).state == "expired" and len(b.releases) == 1
    assert c.next_wakeup(0.002) is None


def test_release_during_drain_keeps_credit_until_last_graph_completes():
    c, b, clock, h = setup()
    c.max_sessions = 1
    c.tick()
    c.tick()
    c.release(h)
    c.release(h)
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        c.start([1])
    finish(c, b.sent[1])  # out-of-order completion cannot retire the session
    c.tick()
    assert h in c.sessions and not b.releases
    finish(c, b.sent[0])
    c.tick()
    assert h not in c.sessions
    assert c.snapshot(h).terminal and not c.snapshot(h).lease_valid
    assert not c.graphs and c.reserved_bytes == 0 and not b.allocations
    assert len(b.releases) == 1
    assert c.start([1]) != h


def test_released_terminal_sessions_return_admission_without_waiting_for_ttl():
    clock, b = Clock(), Backend(target=0)
    c = PrefetchCoordinator(b, clock=clock, max_sessions=2)
    handles = []
    for _ in range(1000):
        handles.append(h := c.start([1]))
        c.tick()
        c.release(h)
        c.release(h)
        assert h not in c.sessions and c.snapshot(h).terminal
        c.demand([h])
        assert c.stop(h).terminal
    assert clock.now == 0 and len(b.releases) == 1000  # no TTL hides a leaked slot
    assert len(c.expired) == 8 and not c.sessions  # tombstones are bounded
    assert c.next_wakeup(0.002) is None
    with pytest.raises(KeyError):
        c.snapshot(handles[0])


def test_terminal_metrics_wait_for_drain_and_count_only_reusable_prefix(monkeypatch):
    prometheus = pytest.importorskip("prometheus_client")
    registry = prometheus.CollectorRegistry()
    for name in ("Counter", "Gauge", "Histogram"):
        monkeypatch.setattr(metrics_module, name,
                            partial(getattr(prometheus, name), registry=registry))
    monkeypatch.setattr(metrics_module, "_should_enable_metrics", lambda: True)
    monkeypatch.setattr(metrics_module, "_auto_start_metrics_server", lambda: None)
    monkeypatch.setattr(metrics_module, "_global_collector", None)
    collector = metrics_module.init_global_collector()
    assert metrics_module.init_global_collector() is collector
    clock, backend = Clock(), Backend()
    backend.result_end = lambda context, committed: min(4, committed)  # SWA protects chunk 1
    c = PrefetchCoordinator(backend, clock=clock, metrics=collector)
    h = c.start(list(range(20)), PrefetchOptions(policy="best_effort", chunk_max_blocks=4))
    c.tick()
    c.tick()
    clock.now = 1
    c.demand([h])
    finish(c, backend.sent[1])
    clock.now = 2
    c.tick()
    labels = dict(policy="best_effort", reason="demand")
    sessions = dict(labels, outcome="partial")
    assert registry.get_sample_value("flexkv_prefetch_sessions_total", sessions) is None
    finish(c, backend.sent[0])
    clock.now = 3
    c.tick()
    c.release(h)
    c.release(h)
    c.tick()
    assert registry.get_sample_value("flexkv_prefetch_sessions_total", sessions) == 1
    assert registry.get_sample_value("flexkv_prefetch_loaded_tokens_total",
                                     dict(policy="best_effort")) == 4
    assert registry.get_sample_value("flexkv_prefetch_elapsed_seconds_sum", labels) == 3
    assert registry.get_sample_value("flexkv_prefetch_drain_seconds_sum", labels) == 2
    # Free-form labels collapse to "other" so tenants/requests cannot explode cardinality.
    collector.record_prefetch_terminal("tenant-123", "request-456", "custom", 5, 1.0, 0.5)
    other = dict(policy="other", reason="other", outcome="other")
    assert registry.get_sample_value("flexkv_prefetch_sessions_total", other) == 1


@pytest.mark.parametrize("seed", range(50))
def test_randomized_completion_stop_schedules(seed):
    rng = random.Random(seed)
    c, b, clock, h = setup(max_inflight_chunks=3)
    frozen = None
    for _ in range(100):
        c.tick()
        if frozen is None and rng.random() < 0.08:
            c.stop(h)
            frozen = len(b.sent)
        pending = [x for x in b.sent if not x.done]
        if pending:
            chunk = rng.choice(pending)
            finish(c, chunk, rng.randint(0, chunk.end - chunk.begin))
        assert frozen is None or len(b.sent) == frozen
        assert c.reserved_bytes <= 20
        if c.snapshot(h).terminal:
            break
    c.tick()
    s = c.snapshot(h)
    assert s.terminal and not b.allocations and c.reserved_bytes == 0
    cursor = 0
    for chunk in b.commits:
        assert chunk.begin == cursor
        cursor += chunk.success
    assert s.loaded_tokens == cursor
