"""Run against both source and Cython builds; the old Cython build segfaults."""
from collections import deque
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType


def make_task(tid, kind=TaskType.PREFETCH, status=TaskStatus.RUNNING,
              queued=False):
    return KVTask(tid, kind, -1, False, status, np.arange(64), None,
                  None, None, np.zeros(64, dtype=bool), None, {},
                  prefetch_queued=queued)


@pytest.mark.parametrize('limit', [1, 2])
def test_full_prefetch_admission_queues_without_planning(limit):
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.task_id_lock = threading.Lock()
    engine.task_id_counter = 100
    engine.max_inflight_prefetches = limit
    engine._prefetch_queue = deque()
    engine.tasks = {i: make_task(i) for i in range(limit)}
    engine.create_prefetch_task = Mock(side_effect=AssertionError('planned too early'))

    for tid in range(100, 104):
        assert engine.prefetch_async(np.arange(128), namespace=['tenant']) == tid
        pending = engine.tasks[tid]
        assert pending.prefetch_queued
        assert pending.prefetch_namespace == ['tenant']
    assert list(engine._prefetch_queue) == list(range(100, 104))
    engine.create_prefetch_task.assert_not_called()


def test_finished_and_non_prefetch_tasks_do_not_consume_admission_slots():
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.max_inflight_prefetches = 1
    engine.tasks = {
        0: make_task(0, status=TaskStatus.COMPLETED),
        1: make_task(1, status=TaskStatus.CANCELLED),
        2: make_task(2, status=TaskStatus.FAILED),
        3: make_task(3, kind=TaskType.GET),
        4: make_task(4, status=TaskStatus.READY, queued=True),
        5: make_task(5, status=TaskStatus.READY, queued=True),
    }
    engine._prefetch_queue = deque([999, 1, 4, 5])
    created_ns = engine.tasks[4].created_ns

    def plan(tid, tokens, **kwargs):
        engine.tasks[tid] = make_task(tid, status=TaskStatus.READY)

    def launch(tid):
        engine.tasks[tid].status = TaskStatus.RUNNING

    engine.create_prefetch_task = Mock(side_effect=plan)
    engine._process_empty_graph = Mock()
    engine._launch_task = Mock(side_effect=launch)
    engine._pump_prefetch_queue()

    assert engine.create_prefetch_task.call_count == 1
    assert engine.create_prefetch_task.call_args.args[0] == 4
    assert engine.tasks[4].created_ns == created_ns
    assert not engine.tasks[4].prefetch_queued
    assert engine.tasks[5].prefetch_queued
    assert list(engine._prefetch_queue) == [5]
    engine._launch_task.assert_called_once_with(4)
