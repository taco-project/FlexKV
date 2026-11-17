import threading
from types import SimpleNamespace as NS
import pytest
from flexkv.prefetch.handoff import HandoffRuntime


@pytest.fixture
def owner():
    value = HandoffRuntime(object())
    value.start()
    try:
        yield value
    finally:
        value.stop()


def test_paused_store_queue_does_not_delay_caller_gets(owner):
    entered = threading.Event()
    owner.pause()
    job = owner.submit(entered.set)
    caller = threading.get_ident()
    assert [owner.call(threading.get_ident) for _ in range(32)] == [caller] * 32
    assert not entered.is_set() and (not job.done())
    owner.resume()
    assert entered.wait(2)
    job.result(2)


def test_pause_allows_current_job_to_finish_without_starting_second(owner):
    first = threading.Event()
    release = threading.Event()
    second = threading.Event()
    a = owner.submit(lambda: (first.set(), release.wait(2)))
    try:
        assert first.wait(2)
        b = owner.submit(second.set)
        owner.pause()
        release.set()
        a.result(2)
        assert not second.wait(0.03)
        assert owner.call(lambda: 42) == 42
    finally:
        release.set()
        owner.resume()
    b.result(2)


def test_fence_unpauses_and_drains_accepted_commands(owner):
    owner.pause()
    jobs = [owner.submit(lambda i=i: i) for i in range(32)]
    owner.flush(2)
    assert [job.result(2) for job in jobs] == list(range(32))


def test_shutdown_unpauses_without_abandoning_sources(owner):
    owner.pause()
    values = []
    jobs = [owner.submit(values.append, i) for i in range(32)]
    owner.stop()
    assert values == list(range(32)) and all(j.done() for j in jobs)
