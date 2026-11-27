from collections import deque
from concurrent.futures import Future
import queue
import threading
import time
from types import SimpleNamespace as NS
import pytest
import torch
from flexkv.prefetch.handoff import HandoffRuntime as TaskRuntime
from flexkv.prefetch.runtime import TaskRuntime as PollingRuntime
from flexkv.integration.sglang.async_store import StoreLedger, _StoreLookup


class Connector:
    pass


class Engine:
    transfer_handles = ()

    def _update_tasks(self, timeout):
        pass

    def _reap_completed_tasks(self):
        pass

    def _next_runtime_wakeup(self, poll_s):
        return None


def pending(rid="a"):
    return NS(
        store_key=rid,
        token_ids=[1, 2, 3, 4],
        cpu_indices=torch.arange(4),
        swa_indices=torch.arange(4),
        sglang_req_id=rid,
        namespace=["salt"],
    )


@pytest.fixture
def fixture():
    engine = Engine()
    engine._runtime = TaskRuntime(engine)
    engine._runtime.start()
    c = Connector()
    c._sync_ctx = NS(is_sync_leader=True, needs_sync=False)
    c._swa_kv_pool = object()
    c.page_size = 1
    c.kv_manager = NS(server_client_mode=False, kv_task_engine=engine)
    drained = threading.Event()
    observed = []
    entered = threading.Event()
    unblock = threading.Event()
    options = NS(block=False, fail=False, skipped=False)

    def store(shadow, rid, tokens, full, **kwargs):
        assert engine._runtime.is_owner and (not shadow._sync_ctx.needs_sync)
        assert full.device.type == kwargs["swa_indices"].device.type == "cpu"
        observed.append(
            (threading.get_ident(), rid, full.clone(), kwargs["swa_indices"].clone())
        )
        entered.set()
        if options.block:
            assert unblock.wait(3)
        if options.fail:
            raise RuntimeError("uncertain launch")
        if options.skipped:
            return -1
        shadow._inflight_stores[rid] = len(observed)
        return len(observed)

    def completed(shadow):
        assert engine._runtime.is_owner
        if not drained.is_set():
            return []
        answer = list(shadow._inflight_stores)
        shadow._inflight_stores.clear()
        return answer

    ledger = StoreLedger(c, store, completed)
    value = NS(
        engine=engine,
        connector=c,
        ledger=ledger,
        drained=drained,
        entered=entered,
        unblock=unblock,
        options=options,
        observed=observed,
    )
    try:
        yield value
    finally:
        unblock.set()
        engine._runtime.stop()


def until(predicate, timeout=3):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.001)


def test_submit_and_completion_poll_do_not_wait_for_blocked_planning(fixture):
    f = fixture
    f.options.block = True
    assert f.ledger.enqueue(pending()) and f.entered.wait(2)
    assert f.ledger.poll() == [] and "a" in f.ledger.jobs
    assert not f.unblock.is_set()
    f.unblock.set()
    f.drained.set()
    until(lambda: f.ledger.poll() == ["a"])
    assert f.ledger.jobs == {} and f.ledger.retired == 1


def test_mooncake_lookup_can_wait_while_task_owner_runs_reads(fixture):
    f = fixture
    metadata = Future()
    match = object()
    observed = []
    f.ledger.lookup = lambda tokens, namespace, *, validate_slots: metadata
    store = f.ledger.store

    def store_with_match(*args, prepared_remote_match, **kwargs):
        observed.append(prepared_remote_match)
        return store(*args, **kwargs)

    f.ledger.store = store_with_match
    assert f.ledger.enqueue(pending())
    assert f.ledger.poll() == []
    assert f.engine._runtime.submit(lambda: "read progressed").result(timeout=2) == "read progressed"
    assert not f.entered.is_set()
    metadata.set_result(match)
    until(lambda: f.ledger.prepare_poll() or f.entered.is_set())
    assert f.entered.wait(2)
    assert f.ledger.poll() == [] and "a" in f.ledger.jobs
    assert observed == [match]
    f.drained.set()
    until(lambda: f.ledger.poll() == ["a"])


def test_accepted_lookup_dispatch_respects_receipt_order_and_retries_full_queue(monkeypatch):
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_ON_LOOKUP", "1")
    ledger = StoreLedger(NS(), None, None, lookup=object())
    submitted = []
    full = True

    def submit(operation, pending, match):
        if full:
            raise queue.Full
        submitted.append((pending, match))
        return Future()

    runtime = NS(submit=submit)
    monkeypatch.setattr(ledger, "_runtime", lambda: runtime)
    first = _StoreLookup("first", Future())
    second = _StoreLookup("second", Future())
    failed = _StoreLookup("failed", Future())
    for job in (first, second, failed):
        ledger.record_accepted(job.pending, job)

    second.future.set_result("b")
    failed.future.set_exception(RuntimeError("lookup failed"))
    assert not submitted
    first.future.set_result("a")
    assert first.submitted is second.submitted is failed.submitted is None

    full = False
    ledger._dispatch_completed_lookups(runtime)
    assert submitted == [("first", "a"), ("second", "b")]
    assert ledger.jobs["first"] is first.submitted
    assert ledger.jobs["second"] is second.submitted
    assert ledger.jobs["failed"].result() == -1
    ledger._dispatch_completed_lookups(runtime)
    assert len(submitted) == 2


def test_accepted_lookup_launches_before_scheduler_poll(fixture, monkeypatch):
    f = fixture
    lookup = Future()
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_ON_LOOKUP", "1")
    store = f.ledger.store
    f.ledger = StoreLedger(
        f.connector,
        lambda *args, prepared_remote_match, **kwargs: store(*args, **kwargs),
        f.ledger.completed,
        lookup=lambda tokens, namespace, *, validate_slots: lookup,
    )
    assert f.ledger.enqueue(pending())
    assert not f.entered.is_set()
    lookup.set_result(object())
    assert f.entered.wait(2)
    assert "a" in f.ledger.jobs and f.ledger.lookup_callback_dispatches == 1
    f.drained.set()
    until(lambda: f.ledger.poll() == ["a"])


@pytest.mark.parametrize("background", ["0", "1"])
def test_lookup_callback_yields_to_foreground_poll(monkeypatch, background):
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_ON_LOOKUP", "1")
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", background)
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "5000")
    runtime = PollingRuntime(Engine())
    ledger = StoreLedger(NS(), None, lambda shadow: [], lookup=object())
    monkeypatch.setattr(ledger, "_runtime", lambda: runtime)
    monkeypatch.setattr(ledger, "_shadow", object)
    execute = []

    def store(pending, match):
        execute.append((pending, match))
        return 1

    monkeypatch.setattr(ledger, "_execute", store)
    runtime.pause()
    runtime.start()
    try:
        lookup = _StoreLookup("receipt", Future())
        ledger.record_accepted("receipt", lookup)
        # Execute the future callback from the runtime owner too. It must
        # never launch the resolved PUT inline during a foreground RPC.
        runtime.submit(lookup.future.set_result, "match").result(timeout=1)
        assert ledger.prepare_poll() is False
        assert ledger.poll_future is not None
        assert ledger.poll_future.result(timeout=1) == []
        assert not execute
        assert (lookup.submitted is not None) == (background == "1")
        runtime.resume()
        ledger.prepare_poll()
        assert lookup.submitted is not None
        assert lookup.submitted.result(timeout=1) == 1
        assert execute == [("receipt", "match")]
    finally:
        runtime.stop()


def test_direct_async_store_queues_behind_forward_pause(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_STORE_PRIORITY", "1")
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "1")
    runtime = PollingRuntime(Engine())
    ledger = StoreLedger(NS(), None, None)
    monkeypatch.setattr(ledger, "_runtime", lambda: runtime)
    monkeypatch.setattr(ledger, "_execute", lambda pending: pending)
    runtime.pause()
    runtime.start()
    try:
        put = ledger.submit("receipt")
        assert runtime.submit(lambda: 42).result(timeout=1) == 42
        assert not put.done()
        runtime.resume()
        assert put.result(timeout=1) == "receipt"
    finally:
        runtime.stop()


def test_full_owner_queue_retries_completion_poll_without_latching(monkeypatch):
    ledger = StoreLedger(NS(), None, None)
    job = Future()
    ledger.jobs["receipt"] = job
    poll = Future()
    attempts = iter([queue.Full(), poll])

    def submit(fn, snapshot):
        assert snapshot == (("receipt", job),)
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    runtime = NS(error=None, stopping=False, submit=submit)
    monkeypatch.setattr(ledger, "_runtime", lambda: runtime)
    assert ledger.prepare_poll() is False
    assert ledger.error is None and ledger.poll_future is None
    assert ledger.jobs == {"receipt": job}

    assert ledger.prepare_poll() is False
    assert ledger.poll_future is poll


def test_failed_lookup_returns_source_in_completion_frame(fixture, caplog):
    f = fixture
    metadata = Future()
    f.ledger.lookup = lambda tokens, namespace, *, validate_slots: metadata
    assert f.ledger.enqueue(pending())
    metadata.set_exception(RuntimeError("Mooncake query failed"))
    until(lambda: f.ledger.poll() == ["a"])
    assert not f.ledger.jobs and f.ledger.error is None
    assert "Mooncake query failed" in caplog.text
    assert not f.entered.is_set()


def test_planned_task_is_not_a_completed_source_lease(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    assert f.entered.wait(2)
    for _ in range(8):
        assert f.ledger.poll() == []
        time.sleep(0.002)
    assert "a" in f.ledger.jobs
    f.drained.set()
    until(lambda: f.ledger.poll() == ["a"])
    assert not f.ledger.jobs


def test_skipped_put_retires_once_without_stale_query_receipts(fixture):
    f = fixture
    f.options.skipped = True
    assert f.ledger.enqueue(pending())
    until(lambda: f.ledger.poll() == ["a"])
    for _ in range(10):
        assert f.ledger.poll() == []
    assert f.ledger.retired == 1


def test_backpressure_retains_preparation_without_fake_task_id(fixture):
    f = fixture
    f.ledger.capacity = 1
    assert f.ledger.enqueue(pending("a"))
    assert not f.ledger.enqueue(pending("b"))
    assert list(f.ledger.jobs) == ["a"] and f.ledger.enqueued == 1
    f.drained.set()
    until(lambda: f.ledger.poll() == ["a"])
    assert f.ledger.enqueue(pending("b"))
    until(lambda: f.ledger.poll() == ["b"])


def test_queue_full_is_retryable_and_keeps_no_unaccepted_receipt(fixture):
    f = fixture
    runtime = f.engine._runtime
    old = runtime.submit
    runtime.submit = lambda *a, **k: (_ for _ in ()).throw(queue.Full())
    assert (
        not f.ledger.enqueue(pending())
        and (not f.ledger.jobs)
        and (f.ledger.error is None)
    )
    runtime.submit = old
    assert f.ledger.enqueue(pending())


def test_unknown_launch_error_latches_and_retains_source_receipts(fixture):
    f = fixture
    f.options.fail = True
    assert f.ledger.enqueue(pending())

    def poll():
        try:
            f.ledger.poll()
        except RuntimeError:
            return True
        return False

    until(poll)
    assert f.ledger.error and "a" in f.ledger.jobs
    with pytest.raises(RuntimeError):
        f.ledger.fence()
    with pytest.raises(RuntimeError):
        f.ledger.enqueue(pending("b"))


def test_fence_waits_for_actual_graph_drain_then_advances_generation(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    finished = threading.Event()
    errors = []

    def fence():
        try:
            f.ledger.fence()
            finished.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=fence)
    thread.start()
    try:
        assert not finished.wait(0.03) and "a" in f.ledger.jobs
        f.drained.set()
        assert finished.wait(2)
        assert not f.ledger.jobs and f.ledger.generation == 1 and (not errors)
    finally:
        thread.join(3)


@pytest.mark.parametrize(
    "kind", ["generation", "unknown_rid", "duplicate", "wrong_frame"]
)
def test_invalid_completion_never_releases_source(fixture, kind):
    f = fixture
    assert f.ledger.enqueue(pending())

    def wire(value, channel):
        frame = dict(value[0])
        if kind == "generation":
            frame["generation"] += 1
        elif kind == "unknown_rid":
            frame["done"] = ["other"]
        elif kind == "duplicate":
            frame["done"] = ["a", "a"]
        else:
            frame["frame"] = "wrong"
        return [frame]

    f.connector._sync_ctx.needs_sync = True
    f.connector._sync_ctx.scatter = wire
    with pytest.raises(RuntimeError):
        f.ledger.poll()
    assert "a" in f.ledger.jobs and f.ledger.error


def test_follower_keeps_lease_until_leader_complete_frame(fixture):
    f = fixture
    f.connector._sync_ctx.is_sync_leader = False
    f.connector._sync_ctx.needs_sync = True
    frames = deque(
        [
            dict(
                frame="flexkv.async-store.probe.v1",
                generation=0,
                rid="a",
                accepted=True,
                error="",
            ),
            [
                dict(
                    frame="flexkv.async-store.probe.v1", generation=0, done=[], error=""
                )
            ],
            [
                dict(
                    frame="flexkv.async-store.probe.v1",
                    generation=0,
                    done=["a"],
                    error="",
                )
            ],
        ]
    )
    f.connector._sync_ctx.scatter = lambda value, channel: frames.popleft()
    f.connector.kv_manager = None
    assert f.ledger.enqueue(pending()) and f.ledger.jobs == {"a": None}
    assert f.ledger.poll() == [] and "a" in f.ledger.jobs
    assert f.ledger.poll() == ["a"] and (not f.ledger.jobs)


def test_duplicate_source_and_timeout_are_fail_closed(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    with pytest.raises(RuntimeError, match="Duplicate"):
        f.ledger.enqueue(pending())
    with pytest.raises(RuntimeError, match="timed out"):
        f.ledger.poll(deadline=0)
    assert "a" in f.ledger.jobs and f.ledger.error


def test_missing_swa_snapshot_is_rejected_by_owner(fixture):
    f = fixture
    p = pending()
    p.swa_indices = None
    assert f.ledger.enqueue(p)

    def poll():
        try:
            f.ledger.poll()
        except RuntimeError:
            return True
        return False

    until(poll)
    assert f.ledger.error and "a" in f.ledger.jobs and (not f.observed)


def test_submit_is_single_owner_and_preserves_fifo(fixture):
    f = fixture
    futures = [
        f.engine._runtime.submit(lambda i=i: (threading.get_ident(), i))
        for i in range(200)
    ]
    result = [x.result(2) for x in futures]
    assert [i for (_, i) in result] == list(range(200))
    assert {owner for (owner, _) in result} == {f.engine._runtime.thread.ident}


def test_failed_completion_fanout_latches_without_retiring_lease(fixture):
    f = fixture
    assert f.ledger.enqueue(pending())
    f.connector._sync_ctx.needs_sync = True
    f.connector._sync_ctx.scatter = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("uncertain fanout")
    )
    with pytest.raises(RuntimeError, match="uncertain fanout"):
        f.ledger.poll()
    assert f.ledger.error and "a" in f.ledger.jobs


def test_shadow_tails_are_separate_and_fence_drains_only_on_owner(fixture, monkeypatch):
    f = fixture
    runtime = f.engine._runtime
    f.connector._store_tail_tasks = {10: "scheduler"}
    shadow = runtime.submit(f.ledger._shadow).result(timeout=2)
    assert shadow._store_tail_tasks == {}

    def add_tail():
        shadow._store_tail_tasks[20] = "owner"

    runtime.submit(add_tail).result(timeout=2)
    calls = []

    def drain(connector):
        assert runtime.is_owner and connector is shadow
        calls.append(dict(connector._store_tail_tasks))
        if len(calls) == 2:
            connector._store_tail_tasks.pop(20)

    monkeypatch.setattr(type(f.connector), "_drain_store_tails", drain, raising=False)
    f.ledger.fence()
    assert calls == [{20: "owner"}, {20: "owner"}]
    assert f.connector._store_tail_tasks == {10: "scheduler"}
    assert shadow._store_tail_tasks == {} and f.ledger.generation == 1
