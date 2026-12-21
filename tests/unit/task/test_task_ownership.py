"""Task ownership: cancel, release and reset must wait for in-flight graphs."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.transfer import CompletedOp
from flexkv.kvtask import TaskStatus, TaskType
from task_fakes import install, make_task


@pytest.fixture
def owned(make_engine):
    def make(status=TaskStatus.RUNNING, kind=TaskType.GET, num_handles=1):
        engine = make_engine(num_handles=num_handles)
        engine.cache_engine = Mock()
        engine._finalize_prefetch_return_mask = Mock()
        plan = Mock()
        task = install(engine, make_task(7, NS(graph_id=13, num_ops=2, _op_map={}), task_type=kind,
                                         task_end_op_id=11, status=status,
                                         return_mask=np.ones(4, dtype=bool), callback=plan))
        task.prefetch_key = 19
        engine.prefetch_tasks[19] = 7
        return engine, task, plan

    return make


def assert_released(engine):
    assert engine.tasks == engine.graph_to_task == engine.prefetch_tasks == {}


@pytest.mark.parametrize("kind", list(TaskType))
@pytest.mark.parametrize("failed", [False, True])
def test_running_cancel_keeps_ownership_until_graph_drains(owned, kind, failed):
    engine, task, plan = owned(kind=kind)
    engine.cancel_tasks([7])
    engine.cancel_tasks([7])  # idempotent while draining
    assert task.cancel_requested and task.status == TaskStatus.RUNNING
    assert engine.tasks[7] is task and engine.graph_to_task == {13: 7}
    assert engine.prefetch_tasks == {19: 7} and not plan.mock_calls
    task.task_end_op_finished = True
    assert not engine.check_completed(7)  # early data-path completion is not enough
    if failed:
        engine._fail_task(7)
    else:
        engine._mark_completed(7)
    plan.abort.assert_called_once_with()
    plan.assert_not_called()
    assert task.status == TaskStatus.CANCELLED
    assert_released(engine)
    assert task.op_callback_dict == {} and task.graph is None


def test_terminal_response_wait_recycles_all_indexes(owned):
    engine, task, plan = owned()
    engine._mark_completed(7)
    assert engine.tasks[7] is task
    assert engine.try_wait([7])[7].status.value == "success"
    plan.assert_called_once_with()
    assert_released(engine)


def test_chunked_reset_retains_stop_and_drain_until_transfers_finish(owned):
    engine, task, plan = owned()
    engine._prefetch = coordinator = NS(stop_all=Mock(), drained=False, sessions={}, expired={},
                                        accepting=False, epoch="old")
    with pytest.raises(RuntimeError, match="cache reset is draining"):
        engine.reset_cache()
    coordinator.stop_all.assert_called_once_with("reset")
    assert engine.tasks[7] is task and engine.graph_to_task == {13: 7}
    engine.cache_engine.reset.assert_not_called()
    plan.abort.assert_not_called()
    engine.cancel_tasks(7)
    engine._mark_completed(7)
    coordinator.drained = True
    engine.reset_cache()
    assert coordinator.accepting and coordinator.epoch != "old"
    engine.cache_engine.reset.assert_called_once_with()
    assert not engine.tasks and not engine._terminal_tasks


@pytest.mark.parametrize("failed", [False, True])
def test_cancel_waits_for_every_transfer_handle_before_abort(owned, failed):
    engine, task, plan = owned(num_handles=2)
    writer_commit = Mock()
    task.op_callback_dict[11] = writer_commit
    first, second = engine.transfer_handles
    first.pending = [CompletedOp(13, 11), CompletedOp(13, -1)]
    engine.cancel_tasks([7])
    engine._update_tasks(timeout=0)
    assert engine.tasks[7] is task
    plan.abort.assert_not_called()
    writer_commit.assert_not_called()
    second.pending = [CompletedOp(13, 11), CompletedOp(13, -1, failed=failed)]
    engine._update_tasks(timeout=0)
    writer_commit.assert_called_once()  # completed writers can still publish
    plan.abort.assert_called_once_with()
    plan.assert_not_called()
    assert_released(engine)
    assert engine.uncompleted_graphs == engine.uncompleted_ops == {}
