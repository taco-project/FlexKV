from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.queued import (
    QueuedPrefetch,
    QueuedPrefetchRequest,
    QueuedPrefetchResult,
    QueuedPrefetchState,
)
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.prefetch.types import PrefetchOptions


class Backend:
    def __init__(self):
        self.released = []

    def begin(self, tokens, namespace, client_id, options):
        return object()

    def resolve(self, context):
        return None

    def cancel_query(self, context):
        pass

    def result_end(self, context, committed):
        return committed

    def release(self, context):
        self.released.append(context)

    def discard(self, context, chunk):
        pass

    def complete(self, chunk, completion):
        chunk.done = completion.op_id == -1


@pytest.fixture
def engine():
    backend = Backend()
    coordinator = PrefetchCoordinator(backend, max_sessions=1)
    engine = SimpleNamespace(
        transfer_handles=[],
        _prefetch=coordinator,
        _update_tasks=lambda **kwargs: None,
        _reap_completed_tasks=lambda: None,
        _next_runtime_wakeup=coordinator.next_wakeup,
    )
    runtime = TaskRuntime(engine)
    runtime.start()
    try:
        queued = runtime.call(QueuedPrefetch, runtime, coordinator)
        engine._queued_prefetch = queued
        yield runtime, queued, coordinator, backend
    finally:
        runtime.stop()


def job(job_id):
    return QueuedPrefetchRequest(
        job_id, "same-public-rid", np.arange(8), PrefetchOptions(policy="timeout")
    )


def wait_for_state(queued, predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        state = queued.state
        if predicate(state):
            return state
        time.sleep(0.001)
    raise AssertionError(f"unexpected queued prefetch state: {queued.state}")


def test_submission_returns_before_the_owner_and_capacity_is_bounded(engine):
    runtime, queued, _, _ = engine
    blocker = Event()
    try:
        entered = Event()

        def block_owner():
            entered.set()
            assert blocker.wait(2)

        runtime.submit(block_owner)
        assert entered.wait(2)
        future = queued.submit((job(1), job(2)), ())
        assert not future.done()
        assert queued.state.pending == frozenset()
    finally:
        blocker.set()
    assert future.result(timeout=2) == {1}
    assert queued.state.pending == {1}
    assert queued.state.available_sessions == 0


def test_completion_returns_admission_credit_while_result_is_retained(engine):
    runtime, queued, coordinator, backend = engine

    def complete_current(result_tokens):
        session = next(s for s in coordinator.sessions.values() if s.terminal_at is None)
        session.target = 8
        if result_tokens:
            session.spans = [(0, result_tokens)]
            session.committed = result_tokens
        coordinator.stop(session.handle, reason="complete")

    queued.submit((job(1),), ()).result(timeout=2)
    runtime.call(complete_current, 8)
    state = wait_for_state(queued, lambda view: 1 in view.ready)
    complete = QueuedPrefetchResult(8, 8, ((0, 8),))
    assert state.available_sessions == 1 and state.ready[1] == complete
    assert backend.released == []

    assert queued.submit((job(2),), ()).result(timeout=2) == {2}
    assert queued.state.pending == {2}
    assert queued.state.ready[1] == complete
    runtime.call(complete_current, 4)
    state = wait_for_state(queued, lambda view: 2 in view.ready)
    assert state.ready == {2: QueuedPrefetchResult(8, 0, ((0, 4),))}
    assert state.available_sessions == 1
    assert len(backend.released) == 1

    queued.submit((job(3),), (2,)).result(timeout=2)
    runtime.call(complete_current, 0)
    state = wait_for_state(queued, lambda view: view.available_sessions == 1)
    assert not state.pending and not state.ready
    assert len(backend.released) == 3


def test_owner_honors_time_already_spent_in_the_inbox(engine):
    _, queued, coordinator, _ = engine
    req = replace(job(1), options=PrefetchOptions(policy="timeout", timeout_budget_s=10))
    expired = replace(req, job_id=2, created_at=time.monotonic() - 11)
    req = replace(req, created_at=time.monotonic() - 3)
    assert queued.submit((expired, req), ()).result(timeout=2) == {1, 2}
    assert queued.state.pending == {1}
    session = next(iter(coordinator.sessions.values()))
    assert abs(session.deadline - req.deadline) < 0.1


def test_reset_cancels_queued_work_and_changes_the_view_epoch(engine):
    runtime, queued, coordinator, backend = engine
    previous_epoch = queued.state.epoch
    queued.submit((job(1),), ()).result(timeout=2)

    def hold_transfer():
        session = next(iter(coordinator.sessions.values()))
        chunk = SimpleNamespace(done=False, nbytes=1, begin=0, end=1, graph=SimpleNamespace(graph_id=1))
        session.chunks[1] = chunk
        coordinator.graphs[1] = session
        coordinator.reserved_bytes = 1
        coordinator._track_submission(chunk, coordinator.clock())
        return session

    session = runtime.call(hold_transfer)
    queued.reset()
    state = wait_for_state(queued, lambda view: view.epoch != previous_epoch)
    assert not state.pending and not state.ready
    assert state.available_sessions == 0  # Sealed active work drains on the owner.
    assert not backend.released

    def finish_transfer():
        session.discard_result = True
        coordinator.on_completion(SimpleNamespace(graph_id=1, op_id=-1))

    runtime.call(finish_transfer)
    wait_for_state(queued, lambda view: view.available_sessions == 1)
    assert len(backend.released) == 1


def test_prefetch_queued_before_foreground_reset_is_discarded(engine):
    runtime, queued, _, _ = engine
    assert runtime.background_commands is not None
    entered, reset = Event(), Event()

    def reset_before_servicing_background():
        entered.set()
        assert reset.wait(2)
        queued.reset()

    resetting = runtime.submit(reset_before_servicing_background)
    try:
        assert entered.wait(2)
        pending = queued.submit((job(1),), (), seal_jobs=(1,), cap_targets=((1, 4),))
        assert not pending.done()
    finally:
        reset.set()

    resetting.result(timeout=2)
    assert pending.result(timeout=2) == set()
    assert not queued.state.pending
    assert queued.submit((job(2),), ()).result(timeout=2) == {2}


def make_connector(leader, scatter):
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn._sync_ctx = SimpleNamespace(
        needs_sync=True, is_sync_leader=leader, scatter=scatter
    )
    conn._queued_prefetch_enabled = True
    conn._queued_prefetch_epoch = None
    conn._queued_prefetch_pending = {}
    conn._queued_prefetch_ready = {}
    conn._queued_prefetch_releases = set()
    conn._prefetch_loaded_tokens = {}
    conn._prefetch_loaded_spans = {}
    return conn


def test_one_group_exchange_shares_only_eligible_jobs_and_result_deltas():
    wire = []

    def send(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        wire.append(payload)
        return payload

    def receive(payload, *, channel):
        assert channel == FlexKVScatterChannel.PREFETCH_BATCH
        return wire.pop(0)

    leader, follower = make_connector(True, send), make_connector(False, receive)
    state = QueuedPrefetchState(("epoch", 0), 0, frozenset({1}), {})
    leader.sync_queued_prefetch(state, ((1, "request"),))
    follower.sync_queued_prefetch()
    for conn in (leader, follower):
        assert not conn.check_prefetch_progress("request")
        assert conn.check_prefetch_progress("never-started")
        assert conn.queued_prefetch_prefix_end("request", 24) == 0

    ready = QueuedPrefetchResult(24, 20, ((4, 8), (12, 16)))
    state = QueuedPrefetchState(("epoch", 0), 1, frozenset(), {1: ready})
    leader.sync_queued_prefetch(state, ((1, "request"),))
    follower.sync_queued_prefetch()
    for conn in (leader, follower):
        assert conn.check_prefetch_progress("request")
        assert conn.pop_prefetch_loaded_span("request") == (8, 4)
        assert conn.queued_prefetch_prefix_end("request", 24) == 20
        assert conn.queued_prefetch_prefix_end("request", 32) == 0
        assert conn.queued_prefetch_prefix_end("other-attempt", 24) == 0
        conn._release_prefetch_result("request")
    assert leader._queued_prefetch_releases == {1}
    assert not follower._queued_prefetch_releases

    leader.sync_queued_prefetch(state, ((1, "request"),))
    assert wire[-1] == {"error": None}
    follower.sync_queued_prefetch()
    assert leader.pop_prefetch_loaded_span("request") == (0, None)
    assert follower.pop_prefetch_loaded_span("request") == (0, None)

    # Job 1 was attached to an older request object with the same public RID.
    leader.sync_queued_prefetch(state, ((2, "request"),))
    follower.sync_queued_prefetch()
    assert not leader._queued_prefetch_ready and not follower._queued_prefetch_ready
    for conn in (leader, follower):
        assert conn.queued_prefetch_prefix_end("request", 24) == 0
    assert not wire


def test_wait_vote_starts_only_for_a_near_complete_read_and_expires(monkeypatch):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._queued_prefetch_ready = {}
    connector._queued_prefetch_pending = {"rid": 1}
    connector._queued_prefetch_epoch = ("epoch", 0)
    connector._queued_prefetch_wait_deadlines = {}
    connector._queued_prefetch_waiting = frozenset()
    connector.configure_queued_prefetch_wait(10, 80000)

    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    state = QueuedPrefetchState(("epoch", 0), 0, frozenset({1}), {})
    assert connector.queued_prefetch_delta(state, [(1, "rid")], set()) == {}

    active = replace(state, reading={1: (1.007, 4096)})
    vote = connector.queued_prefetch_delta(active, [(1, "rid")], set())
    assert vote["waiting"] == {"rid"}
    connector._queued_prefetch_waiting = vote["waiting"]
    now[0] = 1.012
    slow = replace(state, reading={1: (1.016, 4096)})
    assert connector.queued_prefetch_delta(slow, [(1, "rid")], set())["waiting"] == set()
