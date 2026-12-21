"""A GET that inherits an in-flight DISK2H prefetch (#382): prefetch failure reaches the
inheritor, and the shared CPU blocks stay pinned until every owner releases them."""
from functools import partial
import queue
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine, TransferPlanHandle
from flexkv.common.transfer import DeviceType, TransferOp, TransferType
from flexkv.kvtask import KVTaskEngine, TaskStatus, TaskType
from flexkv.transfer.transfer_engine import TransferEngine
from task_fakes import install, make_task


def disk2h(graph_id, gate=None):
    ids = np.array([0], dtype=np.int64)
    op = TransferOp(graph_id=graph_id, transfer_type=TransferType.DISK2H, src_block_ids=ids,
                    dst_block_ids=ids + 1, dp_client_id=0, io_skipped=gate is not None,
                    span_gate=gate)
    op.pending_count = 1
    return op


@pytest.mark.parametrize("arrives", ["parked", "late", "chained"])
def test_prefetch_failure_fails_gated_inherited_ops(arrives):
    eng = TransferEngine.__new__(TransferEngine)
    eng._completed_op_keys, eng._failed_gate_graph_ids = set(), set()
    eng._failed_graph_ids, eng._failed_parent_op_ids = set(), set()
    eng._child_to_parent_op_id, eng._child_id_to_child, eng._parked_skip_io = {}, {}, {}
    eng.op_id_to_op, eng.op_id_to_nvtx_range = {}, {}
    eng.completed_queue, eng.scheduler, eng.pin_buffer = queue.Queue(), MagicMock(), None
    prefetch = disk2h(10)
    eng.op_id_to_op[prefetch.op_id] = prefetch
    skip = disk2h(20, gate=((10, prefetch.op_id),))
    if arrives == "late":
        eng._handle_failed_op(prefetch.op_id)
        eng._emit_drained_graph_failures()
        while not eng.completed_queue.empty():
            eng.completed_queue.get_nowait()
    assert eng._assign_or_complete_op(skip) is None
    if arrives == "chained":
        eng._park_skip_io(disk2h(30, gate=((20, skip.op_id),)))
    if arrives != "late":
        assert skip.op_id in eng._parked_skip_io
        eng._handle_failed_op(prefetch.op_id)
    assert eng._parked_skip_io == {}
    expected = {"parked": {10, 20}, "late": {20}, "chained": {10, 20, 30}}[arrives]
    assert expected <= eng._failed_graph_ids
    if arrives != "chained":
        eng._emit_drained_graph_failures()
        msgs = [eng.completed_queue.get_nowait() for _ in range(eng.completed_queue.qsize())]
        assert all(m.failed for m in msgs) and {m.graph_id for m in msgs} == expected


@pytest.mark.parametrize("calls,expected", [
    (["acquire", "complete", "complete", "release"], ["complete"]),  # owner waits for inheritor
    (["acquire", "abort", "release"], ["abort"]),
    (["acquire", "release", "complete"], ["complete"]),  # inheritor cancelled first
    (["acquire", "precommit_owner", "release"], ["precommit", "complete"]),
])
def test_plan_handle_runs_once_after_the_last_owner_releases(calls, expected):
    events = []
    precommit = (lambda: events.append("precommit")) if "precommit_owner" in calls else None
    handle = TransferPlanHandle(complete=lambda: events.append("complete"),
                                abort=lambda: events.append("abort"), precommit=precommit)
    actions = dict(acquire=handle.acquire, release=handle.release, complete=handle,
                   precommit_owner=handle, abort=handle.abort)
    for call in calls[:-1]:
        actions[call]()
    # Nothing commits while another owner holds the plan; precommit runs at owner completion.
    assert events == ([] if precommit is None else ["precommit"]) and not handle.consumed
    actions[calls[-1]]()
    assert events == expected and handle.consumed


@pytest.mark.parametrize("precommit_blocks", [None, 5])
def test_prefetch_mask_is_clamped_until_the_shared_handle_publishes(precommit_blocks):
    pending = NS(device_type=DeviceType.CPU,
                 publish_result=NS(published_remote_blocks=None, failed=False))

    def precommit(deferred_inserts):
        deferred_inserts[0].publish_result.published_remote_blocks = precommit_blocks

    handle = TransferPlanHandle(
        complete=partial(lambda **kw: None, deferred_inserts=[pending]), abort=lambda: None,
        precommit=partial(precommit, deferred_inserts=[pending]) if precommit_blocks else None)
    handle.acquire()
    handle()
    task = NS(callback=handle)
    # Without a precommit the deferred insert has not published: report nothing yet.
    assert KVTaskEngine._prefetch_published_remote_blocks(task) == (precommit_blocks or 0)
    handle.release()
    assert handle.consumed


def test_inherited_get_pins_parent_plan_and_skips_cancelled_or_unlaunched_prefetch(make_engine):
    engine = make_engine()
    events = []
    parent = TransferPlanHandle(complete=lambda: events.append("complete"),
                                abort=lambda: events.append("abort"))
    tokens = np.array([1, 2, 3, 4], dtype=np.int64)
    graph = NS(graph_id=100, num_ops=1, _op_map={1: NS(transfer_type=TransferType.DISK2H)})
    prefetch = install(engine, make_task(1, graph, task_type=TaskType.PREFETCH, token_ids=tokens,
                                         status=TaskStatus.READY, callback=parent))
    engine.prefetch_tasks[engine._gen_prefetch_key(tokens, None)] = 1
    engine.cache_engine = NS(supports_prefetch_inherit=True, tokens_per_block=2,
                             build_inherited_get_graph=lambda *a: (
                                 NS(graph_id=200, _op_map={}), 99, np.array([10, 11])))
    assert engine._inflight_prefetch_task(tokens) is None  # graph not launched yet
    prefetch.status = TaskStatus.RUNNING
    assert engine._inflight_prefetch_task(tokens) is prefetch
    engine._create_inherited_get_task(2, prefetch, tokens, np.arange(5, 9), None, 0, False)
    assert engine._inherited_dependants == {1: [2]}
    assert engine.tasks[2].return_mask.tolist() == [True] * 4
    prefetch.cancel_requested = True
    parent.abort()
    assert events == []  # the GET still reads the shared CPU blocks
    assert engine._inflight_prefetch_task(tokens) is None
    engine.tasks[2].callback.abort()
    assert events == ["abort"]


def test_failed_prefetch_fails_only_unlaunched_dependants(make_engine):
    engine = make_engine()
    tasks = [install(engine, make_task(i, NS(graph_id=100 * i, num_ops=1), task_type=kind,
                                       status=status))
             for i, kind, status in [(1, TaskType.PREFETCH, TaskStatus.RUNNING),
                                     (2, TaskType.GET, TaskStatus.RUNNING),
                                     (3, TaskType.GET, TaskStatus.READY)]]
    engine._inherited_dependants = {1: [2, 3]}
    engine._fail_task(1)
    # In-flight DMA is drained and failed by TransferEngine; an unlaunched plan rolls back now.
    assert [t.status for t in tasks] == [TaskStatus.FAILED, TaskStatus.RUNNING, TaskStatus.FAILED]
    assert 2 in engine.tasks


def test_prefetch_early_commit_pins_new_node_until_release():
    engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    engine._cache_tree_lock, cpu = threading.RLock(), MagicMock()
    engine.cache_engines = {DeviceType.CPU: cpu}
    engine._commit_deferred_insert = MagicMock(return_value="cpu-node")
    pending, deferred_release = NS(device_type=DeviceType.CPU), MagicMock()
    state = {"deferred_release": deferred_release, "locked_nodes": []}
    engine._prefetch_commit_plan([pending], state)
    engine._commit_deferred_insert.assert_called_once_with(pending, release=deferred_release)
    cpu.lock_node.assert_called_once_with("cpu-node")
    engine._release_prefetch_plan(state, {}, None)
    deferred_release.flush.assert_called_once()
    cpu.unlock.assert_called_once_with("cpu-node")
