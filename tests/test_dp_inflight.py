# SPDX-License-Identifier: Apache-2.0
"""A late completion belongs to the old graph even if its batch ID was reused."""
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.request import KVResponseStatus
from flexkv.common.transfer import CompletedOp, TransferType
from flexkv.kvtask import TaskStatus
from test_cancel_task_rollback import _assert_no_locks, _seq, _tokens
from test_dp_unregister import make_engine

pytestmark = pytest.mark.unit


def _finish_handle(engine, handle, graph, *, failed=False):
    # A failed PUT handle completes D2H but never finishes its SSD write.
    messages = [CompletedOp(graph.graph_id, op.op_id) for op in graph._op_map.values()
                if not (failed and op.transfer_type == TransferType.H2DISK)]
    messages.append(CompletedOp(graph.graph_id, -1, failed=failed))
    handle.wait.return_value = messages
    engine._update_tasks(timeout=0)
    handle.wait.return_value = []


@pytest.mark.parametrize("old_failed", [False, True], ids=["success", "ssd-failure"])
def test_reused_batch_id_after_unregister(monkeypatch, old_failed):
    engine = make_engine(monkeypatch)
    second = Mock()
    second.wait.return_value = []
    engine.transfer_handles.append(second)
    engine.required_completed_count = 2
    first = engine.transfer_handles[0]
    cpu = engine.cache_engine.cpu_cache_engine
    ssd = engine.cache_engine.ssd_cache_engine
    requests = [_tokens(2, seed=i) for i in range(4)]

    def launch(start):
        # DP 0 restarts its client-side counter at 0 on each registration.
        slots = []
        for tid in (0, 1):
            tokens = requests[start + tid]
            engine.put_match(tokens, dp_client_id=0, task_id=tid)
            slots.append(np.arange(tokens.size) + (start + tid) * tokens.size)
        assert engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=2) == [2]
        return engine.tasks[2]

    old = launch(0)
    engine.unregister_dp_client(0)
    new = launch(2)
    assert old.graph.graph_id != new.graph.graph_id

    _finish_handle(engine, first, old.graph)
    assert old.status == new.status == TaskStatus.RUNNING
    assert cpu.mempool.num_used_blocks == ssd.mempool.num_used_blocks == 8

    _finish_handle(engine, second, old.graph, failed=old_failed)
    assert old.status == (TaskStatus.FAILED if old_failed else TaskStatus.COMPLETED)
    assert engine.tasks[2] is new and new.status == TaskStatus.RUNNING
    assert engine.try_wait(2) == {}
    assert engine.graph_to_task == {new.graph.graph_id: 2}
    assert cpu.mempool.num_used_blocks == 8
    assert ssd.mempool.num_used_blocks == (4 if old_failed else 8)
    # Only the old batch can be visible. Its CPU writes survived even on SSD failure.
    for i, tokens in enumerate(requests):
        assert cpu.match(_seq(tokens)).num_matched_blocks == (2 if i < 2 else 0)
        assert ssd.match(_seq(tokens)).num_matched_blocks == (2 if i < 2 and not old_failed else 0)

    for handle in engine.transfer_handles:
        _finish_handle(engine, handle, new.graph)
    assert engine.try_wait(2)[2].status == KVResponseStatus.SUCCESS
    for tokens in requests[2:]:
        assert cpu.match(_seq(tokens)).num_matched_blocks == 2
        assert ssd.match(_seq(tokens)).num_matched_blocks == 2
    assert not engine.tasks and not engine.graph_to_task and not engine._detached_count
    _assert_no_locks(cpu)
    _assert_no_locks(ssd)
