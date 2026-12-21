"""HierarchyLRCacheEngine.reset (abd5c9f): stop the indexes, clear redis behind
a global barrier, and reuse the mempool only after every node finished."""
from types import SimpleNamespace

import pytest

pytest.importorskip("flexkv.c_ext")

from flexkv.cache.hie_cache_engine import HierarchyLRCacheEngine


class _Index:
    def __init__(self, events, name, reset_error=None, start_ok=True):
        self.events, self.name, self.started = events, name, True
        self.reset_error, self.start_ok = reset_error, start_ok

    def stop(self):
        self.events.append(f"{self.name}_stop")
        self.started = False

    def reset(self):
        self.events.append(f"{self.name}_reset")
        if self.reset_error:
            raise self.reset_error

    def start(self, channel):
        self.events.append(f"{self.name}_start")
        self.started = self.start_ok
        return self.start_ok


def _engine(local=None, ready=(True,), has_blocks=(False,), timeout_ms=100):
    events, ready, has_blocks = [], list(ready), list(has_blocks)

    def record(name, result):
        return lambda *args: events.append(name) or (result() if callable(result) else result)

    def sequence(values):
        return lambda: values.pop(0) if len(values) > 1 else values[0]

    eng = object.__new__(HierarchyLRCacheEngine)
    eng.local_index = _Index(events, "local", **(local or {}))
    eng.remote_index = _Index(events, "remote")
    eng.mempool = SimpleNamespace(reset=record("mempool_reset", None))
    eng.local_ch = SimpleNamespace(
        begin_reset_barrier=record("begin_barrier", 7),
        mark_reset_barrier_arrival=record("arrive", True),
        is_reset_barrier_ready=record("ready?", sequence(ready)),
        has_any_block_keys=record("scan", sequence(has_blocks)),
        finish_reset_barrier=record("finish_barrier", True))
    eng.remote_ch = object()
    eng.device_type, eng.reset_barrier_timeout_ms, eng.reset_barrier_poll_ms = "t", timeout_ms, 1
    return eng, events


def test_reset_cleans_up_everywhere_before_reusing_the_mempool():
    eng, events = _engine()
    eng.reset()
    assert events == ["local_stop", "remote_stop", "begin_barrier", "local_reset", "remote_reset",
                      "arrive", "ready?", "scan", "finish_barrier", "mempool_reset",
                      "remote_start", "local_start"]
    assert eng.local_index.started and eng.remote_index.started


def test_reset_waits_until_no_node_holds_blocks():
    eng, events = _engine(ready=(False, True, True), has_blocks=(True, True, False))
    eng.reset()
    assert events.count("scan") == 3
    assert events.index("mempool_reset") > len(events) - 1 - events[::-1].index("scan")


@pytest.mark.parametrize("kwargs, error", [
    ({"local": {"reset_error": RuntimeError("redis cleanup failed")}}, "redis cleanup failed"),
    ({"has_blocks": (True,), "timeout_ms": 1}, "physical blocks were not reset"),
    ({"local": {"start_ok": False}}, "Failed to restart local radix tree"),
])
def test_failed_reset_leaves_both_indexes_stopped(kwargs, error):
    eng, events = _engine(**kwargs)
    with pytest.raises(RuntimeError, match=error):
        eng.reset()
    assert not eng.local_index.started and not eng.remote_index.started
    if "start_ok" not in kwargs.get("local", {}):
        assert "mempool_reset" not in events and "local_start" not in events
