"""Task builders shared by the task tests."""
import numpy as np

from flexkv.kvtask import KVTask, TaskStatus, TaskType

TPB = 16


def make_task(task_id=1, graph=None, **over):
    fields = dict(
        task_id=task_id, task_type=TaskType.GET, task_end_op_id=0,
        task_end_op_finished=False, status=TaskStatus.RUNNING,
        token_ids=np.arange(4), slot_mapping=np.arange(4), token_mask=np.ones(4),
        graph=graph, return_mask=np.zeros(4, dtype=bool), callback=None, op_callback_dict={})
    fields.update(over)
    return KVTask(**fields)


def install(engine, task):
    engine.tasks[task.task_id] = task
    if task.graph is not None:
        engine.graph_to_task[task.graph.graph_id] = task.task_id
    return task
