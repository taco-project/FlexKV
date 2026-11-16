from concurrent.futures import ThreadPoolExecutor
import threading
import time
import pytest
from flexkv.prefetch.handoff import HandoffRuntime


@pytest.fixture
def runtime():
    value = HandoffRuntime(object())
    value.start()
    try:
        yield value
    finally:
        value.stop()


def test_synchronous_calls_stay_on_caller_and_queued_calls_use_worker(runtime):
    caller = threading.get_ident()
    assert [runtime.call(threading.get_ident) for _ in range(32)] == [caller] * 32
    assert runtime.submit(threading.get_ident).result(2) == runtime.thread.ident


def test_direct_and_queued_engine_mutations_never_overlap(runtime):
    active = 0
    peak = 0
    values = []
    lock = threading.Lock()

    def mutate(value):
        nonlocal active, peak
        assert runtime.is_owner
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.0001)
        assert runtime.call(threading.get_ident) == threading.get_ident()
        values.append(value)
        with lock:
            active -= 1

    futures = [runtime.submit(mutate, i) for i in range(100)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: runtime.call(mutate, i), range(100, 300)))
    for f in futures:
        f.result(3)
    assert peak == 1 and active == 0 and (sorted(values) == list(range(300)))


def test_try_call_skips_busy_owner_without_running_second_mutation(runtime):
    entered = threading.Event()
    release = threading.Event()
    f = runtime.submit(lambda: (entered.set(), release.wait(2)))
    try:
        assert entered.wait(2)
        assert runtime.try_call(lambda: pytest.fail("second owner executed")) == (
            False,
            None,
        )
        assert not release.is_set()
    finally:
        release.set()
        f.result(3)
    assert runtime.try_call(lambda: 42) == (True, 42)


def test_queued_ownership_cannot_be_cancelled_by_its_future(runtime):
    entered = threading.Event()
    release = threading.Event()
    first = runtime.submit(lambda: (entered.set(), release.wait(2)))
    try:
        assert entered.wait(2)
        result = runtime.submit(lambda: 42)
        assert not result.cancel()
    finally:
        release.set()
        first.result(3)
    assert result.result(3) == 42


def test_job_error_is_reported_without_losing_later_owned_jobs(runtime):
    first = runtime.submit(lambda: (_ for _ in ()).throw(RuntimeError("injected")))
    with pytest.raises(RuntimeError, match="injected"):
        first.result(2)
    assert runtime.submit(lambda: 42).result(2) == 42
    runtime.flush(2)


def test_close_drains_accepted_jobs_before_returning(runtime):
    seen = []
    futures = [runtime.submit(seen.append, i) for i in range(100)]
    runtime.stop()
    assert seen == list(range(100))
    assert all(x.done() and x.exception() is None for x in futures)
    with pytest.raises(RuntimeError):
        runtime.call(lambda: None)
    with pytest.raises(RuntimeError):
        runtime.submit(lambda: None)
