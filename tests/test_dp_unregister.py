# SPDX-License-Identifier: Apache-2.0
"""DP unregister with a real cache planner and controlled transfer submission."""
import queue
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.kvtask import KVTaskEngine, TaskStatus
from flexkv.prefetch.runtime import QueuedTransferHandle
from test_cancel_task_rollback import TPB, _seq, _tokens

pytestmark = pytest.mark.unit


def make_engine(monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    handle = Mock()
    handle.wait.return_value = []
    monkeypatch.setattr("flexkv.kvtask.TransferManagerHandle", Mock(return_value=handle))
    model = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    config = CacheConfig(tokens_per_block=TPB, enable_ssd=True,
                         num_cpu_blocks=128, num_ssd_blocks=1024)
    return KVTaskEngine(model, config)


@pytest.fixture
def engine(monkeypatch):
    return make_engine(monkeypatch)


def test_unregister_reclaims_only_departing_dp_plans(engine):
    cpu = engine.cache_engine.cpu_cache_engine.mempool
    ssd = engine.cache_engine.ssd_cache_engine.mempool
    tokens = _tokens(4, 0)
    engine.put_match(tokens, dp_client_id=0, task_id=0)
    engine.put_match(_tokens(4, 1), dp_client_id=1, task_id=10_000_000)
    other = engine.tasks[10_000_000]
    assert cpu.num_used_blocks == ssd.num_used_blocks == 8

    engine.unregister_dp_client(0)
    assert engine.tasks == {other.task_id: other}
    assert engine.graph_to_task == {other.graph.graph_id: other.task_id}
    assert cpu.num_used_blocks == ssd.num_used_blocks == 4
    assert engine.cache_engine._ssd_inflight_blocks == 4

    # Reusing the ID and prefix must reserve a fresh SSD write.
    engine.put_match(tokens, dp_client_id=0, task_id=0)
    assert cpu.num_used_blocks == ssd.num_used_blocks == 8


def test_unregister_reclaims_unready_ssd_get_and_ready_put(engine):
    cpu = engine.cache_engine.cpu_cache_engine
    ssd = engine.cache_engine.ssd_cache_engine
    tokens = _tokens(2, 0)
    node = ssd.insert(_seq(tokens), ssd.take(2))
    engine.get_match(tokens, task_id=0)
    engine.put_match(_tokens(1, 1), task_id=1)
    engine.set_slot_mappings([1], [np.arange(TPB)])
    assert engine.tasks[0].status == TaskStatus.UNREADY and node.lock_cnt > 0
    assert engine.tasks[1].status == TaskStatus.READY
    assert (cpu.mempool.num_used_blocks, ssd.mempool.num_used_blocks) == (3, 3)

    engine.unregister_dp_client(0)
    assert not engine.tasks and not engine.graph_to_task
    assert node.lock_cnt == 0
    assert (cpu.mempool.num_used_blocks, ssd.mempool.num_used_blocks) == (0, 2)
    assert ssd.match(_seq(tokens)).num_matched_blocks == 2


def test_unregister_after_failed_get_merge(engine):
    ssd = engine.cache_engine.ssd_cache_engine
    inherited, ordinary = _tokens(1, 0), _tokens(1, 1)
    ssd.insert(_seq(inherited), ssd.take(1))
    node = ssd.insert(_seq(ordinary), ssd.take(1))
    engine.prefetch_async(inherited, dp_client_id=1, task_id=10)
    engine.get_match(inherited, task_id=0)
    engine.get_match(ordinary, task_id=1)
    assert engine._inherited_dependants[10] == [0]

    # Only one GET needs a disk read, so the merge fails before submission.
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    with pytest.raises(ValueError, match="cannot mix io_skipped"):
        engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=2)
    engine.unregister_dp_client(0)
    assert set(engine.tasks) == {10} and node.lock_cnt == 0
    assert not engine._inherited_dependants

    # Failure of the old parent must not fail a new task with its child's ID.
    engine.put_match(_tokens(1, 2), task_id=0)
    engine._fail_task(10)
    assert engine.tasks[0].status == TaskStatus.UNREADY


@pytest.mark.parametrize("other_dp, batch_id, error", [
    (0, 0, "Task ID 0 already exists"),
    (1, 2, "different DP clients"),
])
def test_batch_rejection_preserves_child_plans(engine, other_dp, batch_id, error):
    engine.put_match(_tokens(1, 0), dp_client_id=0, task_id=0)
    engine.put_match(_tokens(1, 1), dp_client_id=other_dp, task_id=1)
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    with pytest.raises(ValueError, match=error):
        engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=batch_id)
    assert all(engine.tasks[i].status == TaskStatus.UNREADY for i in (0, 1))
    engine.transfer_handles[0].submit_batch.assert_not_called()


def _full_outbox(original):
    # Exercise the real enqueue methods without starting a sender that can drain the queue.
    handle = QueuedTransferHandle.__new__(QueuedTransferHandle)
    handle.original = original
    handle.queue = queue.Queue(maxsize=1)
    handle.queue.put_nowait(None)
    return handle


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_unregister_after_full_outbox(engine, monkeypatch, batch):
    monkeypatch.setattr(engine, "transfer_handles", [_full_outbox(engine.transfer_handles[0])])
    with pytest.raises(queue.Full):
        if batch:
            for tid in (0, 1):
                engine.put_match(_tokens(1, tid), task_id=tid)
            engine.launch_tasks([0, 1], [np.arange(TPB), np.arange(TPB) + TPB], as_batch=True)
        else:
            engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)

    engine.unregister_dp_client(0)
    assert not engine.tasks and not engine.graph_to_task
    assert engine.cache_engine.cpu_cache_engine.mempool.num_used_blocks == 0
    assert engine.cache_engine.ssd_cache_engine.mempool.num_used_blocks == 0


@pytest.mark.parametrize("partial", [False, True], ids=["unknown", "partial"])
def test_uncertain_submission_retains_plan(engine, monkeypatch, partial):
    first = engine.transfer_handles[0]
    if partial:
        monkeypatch.setattr(engine, "transfer_handles", [first, _full_outbox(first)])
    else:
        first.submit.side_effect = RuntimeError
    with pytest.raises(queue.Full if partial else RuntimeError):
        engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)
    first.submit.assert_called_once()
    task = engine.tasks[0]
    engine.unregister_dp_client(0)
    key = (task.graph.graph_id,)
    assert engine.tasks == {key: task} and task.status == TaskStatus.RUNNING
    assert engine.cache_engine.cpu_cache_engine.mempool.num_used_blocks == 1
    engine._fail_task(key)  # Simulate the eventual transfer failure.
