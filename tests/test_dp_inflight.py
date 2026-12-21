# SPDX-License-Identifier: Apache-2.0
"""Exercise DP restarts with real cache plans and controlled completion events."""
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.request import KVResponseStatus
from flexkv.common.transfer import CompletedOp, TransferType
from flexkv.kvtask import TaskStatus
from flexkv.server.request import RegisterDPClientRequest, UnregisterDPClientRequest
from flexkv.server.server import ClientManager, KVServer
from test_cancel_task_rollback import TPB, _assert_no_locks, _op_id_of, _seq, _tokens
from test_dp_unregister import make_engine

pytestmark = pytest.mark.unit


@pytest.fixture
def engine(monkeypatch):
    engine = make_engine(monkeypatch)
    second = Mock()
    second.wait.return_value = []
    engine.transfer_handles.append(second)
    engine.required_completed_count = 2
    return engine


def _report(engine, handle, *messages):
    handle.wait.return_value = messages
    engine._update_tasks(timeout=0)
    handle.wait.return_value = []


def _finish_handle(engine, handle, graph, *, failed=False):
    # A failed PUT handle completes D2H but never finishes its SSD write.
    messages = [CompletedOp(graph.graph_id, op.op_id) for op in graph._op_map.values()
                if not (failed and op.transfer_type == TransferType.H2DISK)]
    messages.append(CompletedOp(graph.graph_id, -1, failed=failed))
    _report(engine, handle, *messages)


def _assert_drained(engine):
    assert not engine.tasks and not engine.graph_to_task and not engine._terminal_tasks
    assert engine._detached_count == 0
    assert not engine.uncompleted_graphs
    assert not engine.uncompleted_ops and not engine.uncompleted_op_results
    _assert_no_locks(engine.cache_engine.cpu_cache_engine)
    _assert_no_locks(engine.cache_engine.ssd_cache_engine)


@pytest.mark.parametrize("old_failed", [False, True], ids=["success", "ssd-failure"])
def test_reused_batch_id_after_unregister(engine, monkeypatch, old_failed):
    monkeypatch.setattr("flexkv.server.server.get_zmq_socket", Mock())
    first, second = engine.transfer_handles
    cpu = engine.cache_engine.cpu_cache_engine
    ssd = engine.cache_engine.ssd_cache_engine

    server = object.__new__(KVServer)
    server.model_config = engine.model_config
    server.context = None
    server.client_manager = ClientManager(max_num_dp_client=1)
    server.kv_task_engine = engine
    server._prefetch_clients = {}
    server._pending_waits = []

    requests = [_tokens(2, seed=i) for i in range(4)]

    def register_and_launch(start):
        # DP 0 restarts its client-side counter at 0 on each registration.
        server._handle_register_dp_client_request(
            RegisterDPClientRequest(0, engine.model_config, "unused"))
        slots = []
        for tid in (0, 1):
            tokens = requests[start + tid]
            engine.put_match(tokens, dp_client_id=0, task_id=tid)
            slots.append(np.arange(tokens.size) + (start + tid) * tokens.size)
        assert engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=2) == [2]
        return engine.tasks[2]

    old = register_and_launch(0)
    old_graph = old.graph
    server._handle_unregister_dp_client_request(UnregisterDPClientRequest(0))
    new = register_and_launch(2)
    new_graph = new.graph
    assert old_graph.graph_id != new_graph.graph_id

    _finish_handle(engine, first, old_graph)
    assert old.status == new.status == TaskStatus.RUNNING
    assert old_graph.graph_id in engine.graph_to_task
    assert cpu.mempool.num_used_blocks == ssd.mempool.num_used_blocks == 8

    _finish_handle(engine, second, old_graph, failed=old_failed)
    assert new.status == TaskStatus.RUNNING
    assert engine.tasks[2] is new and engine.try_wait(2) == {}
    assert engine.graph_to_task == {new_graph.graph_id: 2}
    assert old.status == (TaskStatus.FAILED if old_failed else TaskStatus.COMPLETED)
    assert cpu.mempool.num_used_blocks == 8
    assert ssd.mempool.num_used_blocks == (4 if old_failed else 8)
    for i, tokens in enumerate(requests):
        assert cpu.match(_seq(tokens)).num_matched_blocks == (2 if i < 2 else 0)
        assert ssd.match(_seq(tokens)).num_matched_blocks == (2 if i < 2 and not old_failed else 0)

    _finish_handle(engine, first, new_graph)
    _finish_handle(engine, second, new_graph)
    assert engine.try_wait(2)[2].status == KVResponseStatus.SUCCESS
    for tokens in requests[2:]:
        assert cpu.match(_seq(tokens)).num_matched_blocks == 2
        assert ssd.match(_seq(tokens)).num_matched_blocks == 2
    _assert_drained(engine)


@pytest.mark.parametrize("kind", ["get", "put"])
@pytest.mark.parametrize("count", [1, 2], ids=["single", "batch"])
def test_repeated_restart_wait_and_cancel_target_current_task(engine, kind, count):
    cpu = engine.cache_engine.cpu_cache_engine
    task_id = 0 if count == 1 else 2

    def launch(start):
        slots = []
        for tid in range(count):
            tokens = _tokens(1, start + tid)
            if kind == "get":
                cpu.insert(_seq(tokens), cpu.take(1))
                engine.get_match(tokens, task_id=tid)
            else:
                engine.put_match(tokens, task_id=tid)
            slots.append(np.arange(TPB) + (start + tid) * TPB)
        assert engine.launch_tasks(list(range(count)), slots, as_batch=count > 1,
                                   batch_id=2) == [task_id]
        return engine.tasks[task_id]

    # Keep two previous registrations draining while a third owns the same ID.
    oldest = launch(0)
    engine.unregister_dp_client(0)
    assert engine.try_wait(task_id)[task_id].status == KVResponseStatus.NOTFOUND
    cancelled = launch(2)
    engine.cancel_tasks(task_id)
    assert cancelled.cancel_requested and not oldest.cancel_requested
    engine.unregister_dp_client(0)
    current = launch(4)
    old_key = (oldest.graph.graph_id,)
    cancelled_key = (cancelled.graph.graph_id,)
    assert set(engine.tasks) == {old_key, cancelled_key, task_id}
    assert engine._detached_count == 2
    assert engine.tasks[old_key] is oldest and engine.tasks[cancelled_key] is cancelled

    # The middle graph finishes before the current graph, the oldest after it.
    for handle in engine.transfer_handles:
        _finish_handle(engine, handle, cancelled.graph)
    assert cancelled.status == TaskStatus.CANCELLED
    assert current.status == oldest.status == TaskStatus.RUNNING
    assert engine.try_wait(task_id) == {}
    for handle in engine.transfer_handles:
        _finish_handle(engine, handle, current.graph)
    assert engine.wait(task_id, timeout=0, completely=True)[task_id].status == KVResponseStatus.SUCCESS
    assert set(engine.tasks) == {old_key}
    assert engine._detached_count == 1
    assert engine.graph_to_task == {oldest.graph.graph_id: old_key}
    assert engine.has_running_graphs()
    for handle in engine.transfer_handles:
        _finish_handle(engine, handle, oldest.graph)
    assert oldest.status == TaskStatus.COMPLETED
    _assert_drained(engine)


def test_early_put_return_then_first_handle_fails_after_restart(engine):
    cpu = engine.cache_engine.cpu_cache_engine
    ssd = engine.cache_engine.ssd_cache_engine
    tokens = _tokens(1, 0)
    engine.put_async(tokens, np.arange(TPB), task_id=0)
    old = engine.tasks[0]
    graph = old.graph
    first, second = engine.transfer_handles
    for handle in (first, second):
        _report(engine, handle, CompletedOp(graph.graph_id, _op_id_of(graph, TransferType.D2H)))
    assert engine.wait(0, timeout=0)[0].status == KVResponseStatus.SUCCESS
    assert old.request_returned and old.status == TaskStatus.RUNNING
    engine.unregister_dp_client(0)
    engine.put_async(_tokens(1, 1), np.arange(TPB) + TPB, task_id=0)
    new = engine.tasks[0]

    _report(engine, first, CompletedOp.failed_graph(graph.graph_id))
    assert old.status == TaskStatus.RUNNING
    assert engine.uncompleted_graphs == {graph.graph_id: (1, True)}
    assert cpu.mempool.num_used_blocks == ssd.mempool.num_used_blocks == 2
    _report(engine, second, CompletedOp(graph.graph_id, _op_id_of(graph, TransferType.H2DISK)),
            CompletedOp.completed_graph(graph.graph_id))
    assert old.status == TaskStatus.FAILED
    assert cpu.match(_seq(tokens)).num_matched_blocks == 1
    assert ssd.match(_seq(tokens)).num_matched_blocks == 0
    assert (cpu.mempool.num_used_blocks, ssd.mempool.num_used_blocks) == (2, 1)
    assert engine.try_wait(0) == {} and engine.tasks[0] is new
    for handle in (first, second):
        _finish_handle(engine, handle, new.graph)
    assert engine.try_wait(0)[0].status == KVResponseStatus.SUCCESS
    _assert_drained(engine)


@pytest.mark.parametrize("empty", [True, False], ids=["empty-get", "unclaimed-put"])
def test_old_result_expiry_does_not_remove_reused_id(engine, monkeypatch, empty):
    if empty:
        _, mask = engine.get_match(_tokens(1, 0), task_id=0)
        assert not mask.any()
    else:
        engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)
        for handle in engine.transfer_handles:
            _finish_handle(engine, handle, engine.tasks[0].graph)
    assert engine.tasks[0].status == TaskStatus.COMPLETED
    completed_at = engine._terminal_tasks[0]
    engine.unregister_dp_client(0)
    _assert_drained(engine)

    engine.put_async(_tokens(1, 1), np.arange(TPB), task_id=0)
    new = engine.tasks[0]
    monkeypatch.setattr("flexkv.kvtask.time.monotonic", lambda: completed_at + 1801)
    engine._reap_completed_tasks()
    assert engine.tasks[0] is new and engine.try_wait(0) == {}
    for handle in engine.transfer_handles:
        _finish_handle(engine, handle, new.graph)
    assert engine.try_wait(0)[0].status == KVResponseStatus.SUCCESS
    _assert_drained(engine)
