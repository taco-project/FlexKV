"""Exercise the Mooncake PUT lookup's two pause boundaries."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from flexkv.common.type import PreparedStoreMatch
from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine
from flexkv.kvtask import KVTaskEngine, KVTaskManager
from flexkv.prefetch.runtime import TaskRuntime


@pytest.fixture
def lookup_engine(monkeypatch):
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine._bg_pause_cond = threading.Condition()
    engine._bg_pause_until = 0.0
    engine._store_lookup_closing = False
    executor = engine._store_lookup_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="flexkv-store-lookup"
    )
    engine._store_lookup_client = object()
    engine._store_lookup_rpc_lane = NS()
    engine.transfer_handles = []
    engine.tasks = {}
    engine.graph_to_task = {}
    engine.cache_config = NS(tokens_per_block=2)
    remote = Mock(spec=MooncakeStoreCacheEngine)
    engine.cache_engine = NS(remote_cache_engine=remote)
    monkeypatch.setattr(engine, "_update_tasks", Mock())
    monkeypatch.setattr(KVTaskManager, "shutdown", Mock())
    waiting = threading.Event()
    wait = engine._bg_pause_cond.wait

    def observe_wait(timeout=None):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(engine._bg_pause_cond, "wait", observe_wait)
    runtime = engine._runtime = TaskRuntime(engine)
    runtime.start()
    try:
        yield engine, runtime, remote, waiting
    finally:
        runtime.stop()
        executor.shutdown(wait=True, cancel_futures=True)
        engine._runtime = None
        engine._store_lookup_executor = None


@pytest.mark.parametrize("release", ["resume", "stop", "deadline", "shutdown"])
def test_store_lookup_waits_before_remote_match(monkeypatch, lookup_engine, release):
    engine, runtime, remote, waiting = lookup_engine
    monkeypatch.setattr(runtime, "max_pause_s", 0.12 if release == "deadline" else 5)
    validate = Mock()
    runtime.pause()
    result = engine.submit_store_lookup([1, 2, 3], ["ns"], validate_slots=validate)
    assert waiting.wait(1)
    assert not result.done()
    remote.match.assert_not_called()
    validate.assert_not_called()
    if release == "shutdown":
        engine.shutdown()
        with pytest.raises(RuntimeError, match="shutting down"):
            result.result(timeout=1)
        remote.match.assert_not_called()
        return
    if release != "deadline":
        getattr(runtime, release)()
    prepared = result.result(timeout=1)
    assert isinstance(prepared, PreparedStoreMatch)
    assert prepared.remote_match is remote.match.return_value
    assert remote.match.call_args.kwargs == {
        "query_client": engine._store_lookup_client,
        "rpc_lane_owner": engine._store_lookup_rpc_lane,
    }
    assert not runtime.is_paused()
    validate.assert_called_once_with()


def test_store_lookup_yields_between_remote_match_and_slot_validation(
    monkeypatch, lookup_engine
):
    engine, runtime, remote, waiting = lookup_engine
    monkeypatch.setattr(runtime, "max_pause_s", 5)
    in_match, finish_match = threading.Event(), threading.Event()
    match = object()
    validate = Mock()

    def remote_match(*args, **kwargs):
        assert threading.current_thread().name.startswith("flexkv-store-lookup")
        in_match.set()
        assert finish_match.wait(2)
        return match

    remote.match.side_effect = remote_match
    result = engine.submit_store_lookup([1, 2], None, validate_slots=validate)
    try:
        assert in_match.wait(1)
        runtime.pause()
        finish_match.set()
        assert waiting.wait(1)
        validate.assert_not_called()
        assert not result.done()
        assert runtime.call(lambda: 42) == 42
        runtime.resume()
        assert result.result(timeout=1).remote_match is match
        validate.assert_called_once_with()
    finally:
        finish_match.set()
