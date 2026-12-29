# SPDX-License-Identifier: Apache-2.0
"""Regression tests for inherited GET lifecycle (issue #352).

Covers:
1. Failure propagation across ``span_gate`` when a prefetch graph fails while
   an inherited GET's skip-io op is parked (and when it arrives after failure).
2. Transitive failure propagation across chained gates.
3. ``TransferPlanHandle`` refcounting for complete/abort interleavings.
4. Skipping ``cancel_requested`` prefetches in ``_inflight_prefetch_task`` and
   pinning the parent plan handle in ``_create_inherited_get_task``.
"""

import queue
import threading
from collections import OrderedDict
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine, TransferPlanHandle
from flexkv.common.transfer import DeviceType, TransferOp, TransferType
from flexkv.kvtask import KVTask, KVTaskEngine, KVTaskManager, TaskStatus, TaskType
from flexkv.transfer.transfer_engine import TransferEngine

pytestmark = pytest.mark.unit


def _make_minimal_engine() -> TransferEngine:
    eng = TransferEngine.__new__(TransferEngine)
    eng._completed_op_keys = set()
    eng._failed_gate_graph_ids = set()
    eng._failed_graph_ids = set()
    eng._failed_parent_op_ids = set()
    eng._child_to_parent_op_id = {}
    eng._child_id_to_child = {}
    eng.op_id_to_op = {}
    eng.op_id_to_nvtx_range = {}
    eng._parked_skip_io = {}
    eng.completed_queue = queue.Queue()
    eng.scheduler = MagicMock()
    eng.pin_buffer = None
    return eng


def test_parked_inherited_skip_op_fails_when_prefetch_graph_fails():
    eng = _make_minimal_engine()
    prefetch_op = TransferOp(
        graph_id=10,
        transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0, 1], dtype=np.int64),
        dst_block_ids=np.array([2, 3], dtype=np.int64),
        dp_client_id=0,
    )
    prefetch_op.pending_count = 1
    eng.op_id_to_op[prefetch_op.op_id] = prefetch_op

    skip_op = TransferOp(
        graph_id=20,
        transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0, 1], dtype=np.int64),
        dst_block_ids=np.array([2, 3], dtype=np.int64),
        dp_client_id=0,
        io_skipped=True,
        span_gate=((10, prefetch_op.op_id),),
    )
    assert eng._assign_or_complete_op(skip_op) is None
    assert skip_op.op_id in eng._parked_skip_io

    eng._handle_failed_op(prefetch_op.op_id)

    assert skip_op.op_id not in eng._parked_skip_io
    assert 10 in eng._failed_graph_ids
    assert 20 in eng._failed_graph_ids
    eng.scheduler.fail_graph.assert_any_call(10)
    eng.scheduler.fail_graph.assert_any_call(20)

    eng._emit_drained_graph_failures()
    failed = set()
    while not eng.completed_queue.empty():
        msg = eng.completed_queue.get_nowait()
        if getattr(msg, "failed", False):
            failed.add(msg.graph_id)
    assert failed == {10, 20}


def test_skip_op_arriving_after_prefetch_failed_fails_immediately():
    eng = _make_minimal_engine()
    prefetch_op = TransferOp(
        graph_id=10,
        transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([1], dtype=np.int64),
        dp_client_id=0,
    )
    prefetch_op.pending_count = 1
    eng.op_id_to_op[prefetch_op.op_id] = prefetch_op
    eng._handle_failed_op(prefetch_op.op_id)
    eng._emit_drained_graph_failures()
    while not eng.completed_queue.empty():
        eng.completed_queue.get_nowait()

    late_skip = TransferOp(
        graph_id=30,
        transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([1], dtype=np.int64),
        dp_client_id=0,
        io_skipped=True,
        span_gate=((10, prefetch_op.op_id),),
    )
    assert eng._assign_or_complete_op(late_skip) is None
    assert late_skip.op_id not in eng._parked_skip_io
    assert 30 in eng._failed_graph_ids

    eng._emit_drained_graph_failures()
    msg = eng.completed_queue.get_nowait()
    assert msg.failed and msg.graph_id == 30


def test_chained_parked_dependants_fail_transitively():
    eng = _make_minimal_engine()
    p = TransferOp(
        graph_id=1, transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([1], dtype=np.int64),
        dp_client_id=0,
    )
    p.pending_count = 1
    eng.op_id_to_op[p.op_id] = p

    g1 = TransferOp(
        graph_id=2, transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([1], dtype=np.int64),
        dp_client_id=0, io_skipped=True, span_gate=((1, p.op_id),),
    )
    g2 = TransferOp(
        graph_id=3, transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([1], dtype=np.int64),
        dp_client_id=0, io_skipped=True, span_gate=((2, g1.op_id),),
    )
    eng._park_skip_io(g1)
    eng._park_skip_io(g2)

    eng._handle_failed_op(p.op_id)
    assert eng._parked_skip_io == {}
    assert {1, 2, 3}.issubset(eng._failed_graph_ids)


def test_transfer_plan_handle_refcount_complete_and_abort():
    events = []
    h = TransferPlanHandle(
        complete=lambda: events.append("complete"),
        abort=lambda: events.append("abort"),
    )
    h.acquire()
    h()
    assert events == []
    h()  # duplicate owner call must be a no-op
    assert events == []
    h.release()
    assert events == ["complete"]

    events2 = []
    h2 = TransferPlanHandle(
        complete=lambda: events2.append("complete"),
        abort=lambda: events2.append("abort"),
    )
    h2.acquire()
    h2.abort()
    assert events2 == []
    h2.release()
    assert events2 == ["abort"]

    events3 = []
    h3 = TransferPlanHandle(
        complete=lambda: events3.append("complete"),
        abort=lambda: events3.append("abort"),
    )
    h3.acquire()
    h3.release()  # inheritor cancelled before owner finishes
    assert events3 == []
    h3()
    assert events3 == ["complete"]


def test_inflight_prefetch_skips_cancelled_and_inherited_get_pins_handle():
    eng = KVTaskEngine.__new__(KVTaskEngine)
    eng.tasks = {}
    eng.prefetch_tasks = {}
    eng.graph_to_task = {}
    eng._gen_prefetch_key = lambda token_ids, namespace=None: "k"
    eng._inherited_dependants = {}
    eng._log_task_created = lambda task: None

    events = []
    parent_handle = TransferPlanHandle(
        complete=lambda: events.append("complete"),
        abort=lambda: events.append("abort"),
        precommit=partial(lambda **kw: None, deferred_inserts=[
            SimpleNamespace(device_type=DeviceType.CPU, staged_start_block=0),
        ]),
    )
    disk2h_op = SimpleNamespace(
        transfer_type=TransferType.DISK2H, io_skipped=False,
        dst_block_ids=np.array([10, 11], dtype=np.int64))
    fake_graph = SimpleNamespace(graph_id=100, _op_map={1: disk2h_op})
    prefetch = KVTask(
        task_id=1,
        task_type=TaskType.PREFETCH,
        task_end_op_id=1,
        task_end_op_finished=False,
        status=TaskStatus.RUNNING,
        token_ids=np.array([1, 2, 3, 4], dtype=np.int64),
        slot_mapping=np.zeros(4, dtype=np.int64),
        token_mask=None,
        graph=fake_graph,
        return_mask=np.ones(4, dtype=np.bool_),
        callback=parent_handle,
        op_callback_dict={},
    )
    eng.tasks[1] = prefetch
    eng.prefetch_tasks["k"] = 1

    get_graph = SimpleNamespace(graph_id=200, _op_map={})
    eng.cache_engine = SimpleNamespace(
        supports_prefetch_inherit=True,
        tokens_per_block=2,
        slot_mapping_to_block_ids=GlobalCacheEngine.slot_mapping_to_block_ids,
        build_inherited_get_graph=lambda pg, sm, dp: (
            get_graph, 99, np.array([10, 11], dtype=np.int64)
        ),
    )

    assert eng._inflight_prefetch_task(prefetch.token_ids) is prefetch
    assert eng._create_inherited_get_task(
        task_id=2,
        prefetch_task=prefetch,
        token_ids=prefetch.token_ids,
        slot_mapping=np.array([5, 6, 7, 8], dtype=np.int64),
        token_mask=None,
        dp_client_id=0,
        is_fake_slot_mapping=False,
    ) is True
    get_task = eng.tasks[2]
    assert isinstance(get_task.callback, TransferPlanHandle)

    # Cancelling/aborting the prefetch must not release blocks while GET holds a ref.
    prefetch.cancel_requested = True
    parent_handle.abort()
    assert events == []
    # A newly arriving GET must not inherit a cancel_requested prefetch.
    assert eng._inflight_prefetch_task(prefetch.token_ids) is None

    # Once the inherited GET finishes (or aborts), the parent's deferred abort runs.
    get_task.callback.abort()
    assert events == ["abort"]


def test_inflight_prefetch_skips_unlaunched_ready_prefetch():
    eng = KVTaskEngine.__new__(KVTaskEngine)
    eng.tasks = {}
    eng.prefetch_tasks = {"k": 1}
    eng._gen_prefetch_key = lambda token_ids, namespace=None: "k"
    eng.cache_engine = SimpleNamespace(supports_prefetch_inherit=True)

    disk2h_op = SimpleNamespace(transfer_type=TransferType.DISK2H, io_skipped=False)
    prefetch = KVTask(
        task_id=1,
        task_type=TaskType.PREFETCH,
        task_end_op_id=1,
        task_end_op_finished=False,
        status=TaskStatus.READY,
        token_ids=np.array([1, 2], dtype=np.int64),
        slot_mapping=np.zeros(2, dtype=np.int64),
        token_mask=None,
        graph=SimpleNamespace(graph_id=100, _op_map={1: disk2h_op}),
        return_mask=np.ones(2, dtype=np.bool_),
        callback=None,
        op_callback_dict={},
    )
    eng.tasks[1] = prefetch
    assert eng._inflight_prefetch_task(prefetch.token_ids) is None


def test_deferred_handle_clamps_until_commit():
    pending = SimpleNamespace(
        device_type=DeviceType.CPU,
        publish_result=SimpleNamespace(published_remote_blocks=None, failed=False),
    )
    h = TransferPlanHandle(
        complete=partial(lambda **kw: None, deferred_inserts=[pending]),
        abort=lambda: None,
    )
    h.acquire()
    h()
    assert not h.consumed
    task = SimpleNamespace(callback=h)
    # An unconsumed handle means the deferred insert has not published yet:
    # its unknown/not-yet-run publish_result must clamp the mask to zero.
    assert KVTaskEngine._prefetch_published_remote_blocks(task) == 0
    h.release()
    assert h.consumed
    assert KVTaskEngine._prefetch_published_remote_blocks(task) == 0

def test_plan_handle_precommit_runs_at_owner_completion():
    events = []
    h = TransferPlanHandle(
        complete=lambda: events.append("complete"),
        abort=lambda: events.append("abort"),
        precommit=lambda: events.append("precommit"),
    )
    h.acquire()
    h()
    assert events == ["precommit"]
    assert not h.consumed
    h.release()
    assert events == ["precommit", "complete"]
    assert h.consumed


def test_fail_task_only_eagerly_fails_unlaunched_dependants():
    manager = KVTaskManager.__new__(KVTaskManager)
    manager.tasks = {}
    manager.graph_to_task = {}
    manager._terminal_tasks = OrderedDict()
    manager._inherited_dependants = {}
    manager._log_task_terminal = lambda task, status: None

    def make_task(task_id, kind, status, graph_id):
        return KVTask(
            task_id=task_id,
            task_type=kind,
            task_end_op_id=1,
            task_end_op_finished=False,
            status=status,
            token_ids=np.zeros(1, dtype=np.int64),
            slot_mapping=np.zeros(1, dtype=np.int64),
            token_mask=None,
            graph=SimpleNamespace(graph_id=graph_id, num_ops=1),
            return_mask=np.ones(1, dtype=np.bool_),
            callback=None,
            op_callback_dict={},
        )

    prefetch = make_task(1, TaskType.PREFETCH, TaskStatus.RUNNING, 100)
    running_get = make_task(2, TaskType.GET, TaskStatus.RUNNING, 200)
    ready_get = make_task(3, TaskType.GET, TaskStatus.READY, 300)
    manager.tasks = {1: prefetch, 2: running_get, 3: ready_get}
    manager.graph_to_task = {100: 1, 200: 2, 300: 3}
    manager._inherited_dependants = {1: [2, 3]}

    manager._fail_task(1)

    # In-flight DMA owns its lifecycle; TransferEngine drains and fails it.
    assert running_get.status == TaskStatus.RUNNING
    assert 2 in manager.tasks
    # No graph was launched, so its plan can be rolled back immediately.
    assert ready_get.status == TaskStatus.FAILED
    assert prefetch.status == TaskStatus.FAILED

def test_precommit_publishes_remote_blocks_before_release():
    pending = SimpleNamespace(
        device_type=DeviceType.CPU,
        publish_result=SimpleNamespace(published_remote_blocks=None, failed=False),
    )

    def precommit(deferred_inserts=None):
        deferred_inserts[0].publish_result.published_remote_blocks = 5

    h = TransferPlanHandle(
        complete=lambda: None,
        abort=lambda: None,
        precommit=partial(precommit, deferred_inserts=[pending]),
    )
    h.acquire()
    h()
    task = SimpleNamespace(callback=h)
    assert KVTaskEngine._prefetch_published_remote_blocks(task) == 5
    assert not h.consumed
    h.release()

def test_prefetch_early_commit_pins_new_node_until_release():
    engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    engine._cache_tree_lock = threading.RLock()
    cpu_engine = MagicMock()
    engine.cache_engines = {DeviceType.CPU: cpu_engine}
    engine._commit_deferred_insert = MagicMock(return_value="cpu-node")
    pending = SimpleNamespace(device_type=DeviceType.CPU)
    deferred_release = MagicMock()
    state = {"deferred_release": deferred_release, "locked_nodes": []}

    engine._prefetch_commit_plan([pending], state)
    engine._commit_deferred_insert.assert_called_once_with(
        pending, release=deferred_release)
    cpu_engine.lock_node.assert_called_once_with("cpu-node")
    assert state["locked_nodes"] == [(cpu_engine, "cpu-node")]

    engine._release_prefetch_plan(state, {}, None)
    deferred_release.flush.assert_called_once()
    cpu_engine.unlock.assert_called_once_with("cpu-node")
