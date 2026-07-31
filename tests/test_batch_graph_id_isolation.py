"""Regression tests for batch task/graph ID isolation."""

from typing import Optional, Tuple

import numpy as np
import pytest

from flexkv.common.transfer import (
    CompletedOp,
    TransferOp,
    TransferOpGraph,
    TransferType,
    merge_to_batch_graph,
)


pytestmark = pytest.mark.unit
_BATCH_ID_SENTINEL = 1 << 60


@pytest.fixture(scope="module")
def kvtask_module():
    try:
        from flexkv import kvtask
    except (ImportError, OSError) as exc:
        pytest.skip(f"KVTask engine dependencies are unavailable: {exc}")
    return kvtask


def _make_graph(
    transfer_type: TransferType,
    *,
    graph_id: Optional[int] = None,
) -> Tuple[TransferOpGraph, int]:
    graph = TransferOpGraph()
    if graph_id is not None:
        graph.set_graph_id(graph_id)
    op = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=transfer_type,
        src_block_ids=np.array([1], dtype=np.int64),
        dst_block_ids=np.array([2], dtype=np.int64),
    )
    graph.add_transfer_op(op)
    return graph, op.op_id


def _make_task(
    kvtask_module,
    task_id: int,
    task_type,
    graph: TransferOpGraph,
    task_end_op_id: int,
):
    return kvtask_module.KVTask(
        task_id=task_id,
        task_type=task_type,
        task_end_op_id=task_end_op_id,
        task_end_op_finished=False,
        status=kvtask_module.TaskStatus.READY,
        token_ids=np.array([task_id], dtype=np.int64),
        slot_mapping=np.array([task_id], dtype=np.int64),
        token_mask=np.ones(1, dtype=np.bool_),
        graph=graph,
        return_mask=np.ones(1, dtype=np.bool_),
        callback=lambda: None,
        op_callback_dict={},
    )


def _make_engine(kvtask_module, *tasks):
    engine = kvtask_module.KVTaskEngine.__new__(kvtask_module.KVTaskEngine)
    engine.tasks = {task.task_id: task for task in tasks}
    engine.graph_to_task = {task.graph.graph_id: task.task_id for task in tasks}
    return engine


def test_merged_graph_keeps_constructor_allocated_id():
    child_graph, child_end_op_id = _make_graph(TransferType.H2D)

    merged_graph, _, _ = merge_to_batch_graph(
        _BATCH_ID_SENTINEL,
        [child_graph],
        [child_end_op_id],
        {},
    )

    assert merged_graph.graph_id != _BATCH_ID_SENTINEL
    assert all(op.graph_id == merged_graph.graph_id for op in merged_graph._op_map.values())


def test_empty_batch_graphs_have_distinct_constructor_ids():
    first, first_end_op_id, _ = merge_to_batch_graph(_BATCH_ID_SENTINEL, [], [], {})
    second, second_end_op_id, _ = merge_to_batch_graph(_BATCH_ID_SENTINEL, [], [], {})

    assert first_end_op_id == second_end_op_id == -1
    assert first.graph_id != _BATCH_ID_SENTINEL
    assert second.graph_id != _BATCH_ID_SENTINEL
    assert first.graph_id != second.graph_id


def test_graph_mapping_rejects_overwrite_and_checks_owner_on_remove(
    kvtask_module,
):
    engine = kvtask_module.KVTaskEngine.__new__(kvtask_module.KVTaskEngine)
    engine.graph_to_task = {7: 11}

    with pytest.raises(
        RuntimeError,
        match=r"graph_id 7 already belongs to task 11",
    ):
        engine._register_graph_mapping(7, 12)

    engine._remove_graph_mapping(7, 12)
    assert engine.graph_to_task == {7: 11}

    engine._remove_graph_mapping(7, 11)
    assert engine.graph_to_task == {}


def test_interleaved_get_put_batch_cannot_orphan_get_completion(
    kvtask_module,
):
    """Reproduce the graph/task ID collision pattern from the HY3 log."""
    get_batch_id = _BATCH_ID_SENTINEL
    put_batch_id = get_batch_id + 1
    put_child_id = 114
    get_child_id = 115

    # The active PUT child occupies the graph id that the old implementation
    # would force onto the next GET batch.
    put_child_graph, put_child_end_op_id = _make_graph(
        TransferType.D2H,
        graph_id=get_batch_id,
    )
    get_child_graph, get_child_end_op_id = _make_graph(TransferType.H2D)
    put_child = _make_task(
        kvtask_module,
        put_child_id,
        kvtask_module.TaskType.PUT,
        put_child_graph,
        put_child_end_op_id,
    )
    get_child = _make_task(
        kvtask_module,
        get_child_id,
        kvtask_module.TaskType.GET,
        get_child_graph,
        get_child_end_op_id,
    )
    engine = _make_engine(kvtask_module, put_child, get_child)

    get_batch_graph = engine.merge_to_batch_kvtask(
        get_batch_id,
        [get_child_id],
        kvtask_module.TaskType.BATCH_GET,
    )
    put_batch_graph = engine.merge_to_batch_kvtask(
        put_batch_id,
        [put_child_id],
        kvtask_module.TaskType.BATCH_PUT,
    )

    assert get_batch_graph.graph_id != get_batch_id
    assert get_batch_graph.graph_id != put_batch_graph.graph_id
    assert engine.graph_to_task[get_batch_graph.graph_id] == get_batch_id
    assert engine.graph_to_task[put_batch_graph.graph_id] == put_batch_id

    # A successful H2D graph completion must still resolve to the GET batch
    # after the interleaved PUT child has been merged and removed.
    engine._get_completed_ops = lambda _timeout: [CompletedOp.completed_graph(get_batch_graph.graph_id)]
    engine._update_tasks()

    assert engine.tasks[get_batch_id].status is kvtask_module.TaskStatus.COMPLETED
    assert engine.tasks[get_batch_id].task_end_op_finished
    assert get_batch_graph.graph_id not in engine.graph_to_task
    assert engine.graph_to_task[put_batch_graph.graph_id] == put_batch_id
