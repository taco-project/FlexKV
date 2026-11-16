from concurrent.futures import Future
from types import SimpleNamespace as NS
import pytest
from flexkv.integration.sglang.l2_runtime.async_store import install_poll_receiver
from test_async_store import fixture as async_fixture, pending, until


@pytest.fixture
def fixture():
    yield from async_fixture.__wrapped__()


def test_announced_empty_never_sends_completion_or_releases_source(fixture):
    f = fixture
    f.options.block = True
    assert f.ledger.enqueue(pending()) and f.entered.wait(2)
    f.connector._l2_async_poll_announced = False
    calls = []
    f.connector._sync_ctx.needs_sync = True
    f.connector._sync_ctx.scatter = lambda *args, **kwargs: calls.append(args)
    for _ in range(32):
        assert f.ledger.prepare_poll() is False
        assert f.ledger.poll() == []
    assert not calls and "a" in f.ledger.jobs and (f.ledger.compact_skips == 32)


def test_completed_future_is_retained_until_replicated_poll(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    f.drained.set()
    until(f.ledger.prepare_poll)
    future = f.ledger.poll_future
    for _ in range(8):
        assert f.ledger.prepare_poll() and f.ledger.poll_future is future
    assert "a" in f.ledger.jobs and f.ledger.retired == 0
    f.connector._l2_async_poll_announced = True
    assert f.ledger.poll() == ["a"] and (not f.ledger.jobs) and (f.ledger.retired == 1)


def test_empty_query_rearms_without_publishing_a_completion(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    assert f.entered.wait(2)
    assert f.ledger.prepare_poll() is False
    old = f.ledger.poll_future
    until(old.done)
    assert old.result() == [] and (not f.ledger.prepare_poll())
    assert f.ledger.poll_future is not old and "a" in f.ledger.jobs


def test_worker_error_is_announced_then_latched_on_every_rank_path(fixture):
    f = fixture
    f.options.fail = True
    assert f.ledger.enqueue(pending())
    until(f.ledger.prepare_poll)
    assert f.ledger.error
    f.connector._l2_async_poll_announced = True
    with pytest.raises(RuntimeError):
        f.ledger.poll()
    assert "a" in f.ledger.jobs


def test_fence_ignores_stale_empty_announcement(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    f.drained.set()
    f.connector._l2_async_poll_announced = False
    f.ledger.fence()
    assert not f.ledger.jobs and f.ledger.generation == 1


def test_receiver_invalidates_prior_announcement_before_skipped_receive(monkeypatch):
    from flexkv.integration.sglang.l2_runtime import idle_store as idle_store_ab

    connector = NS(_l2_async_poll_announced=False)
    cache = NS(flexkv_connector=connector)
    monkeypatch.setattr(idle_store_ab, "cache", lambda: cache)

    class Receiver:
        def recv_requests(self):
            assert connector._l2_async_poll_announced is None
            return "skipped"

    install_poll_receiver(NS(SchedulerRequestReceiver=Receiver))
    assert Receiver().recv_requests() == "skipped"
