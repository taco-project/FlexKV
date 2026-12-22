# SPDX-License-Identifier: Apache-2.0
"""DP unregister and batch admission with a real planner and no transport."""
import queue
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.common.request import KVResponseStatus
from flexkv.kvtask import KVTaskEngine, TaskStatus, TaskType
from flexkv.prefetch.runtime import QueuedTransferHandle
from flexkv.server.request import UnregisterDPClientRequest
from flexkv.server.server import KVServer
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
    server = KVServer.__new__(KVServer)
    server.client_manager = Mock()
    server.kv_task_engine = engine
    server._pending_waits = []
    server._prefetch_clients = {}
    cpu = engine.cache_engine.cpu_cache_engine.mempool
    ssd = engine.cache_engine.ssd_cache_engine.mempool
    engine.put_match(_tokens(4, 0), dp_client_id=0, task_id=0)
    engine.put_match(_tokens(4, 1), dp_client_id=1, task_id=10_000_000)
    other = engine.tasks[10_000_000]
    assert (cpu.num_free_blocks, ssd.num_free_blocks) == (120, 1016)

    server._handle_unregister_dp_client_request(UnregisterDPClientRequest(0))
    assert (cpu.num_free_blocks, ssd.num_free_blocks) == (124, 1020)
    assert engine.tasks == {other.task_id: other}
    assert engine.graph_to_task == {other.graph.graph_id: other.task_id}
    engine.unregister_dp_client(0)  # Repeating engine cleanup must not free DP 1's blocks.
    assert (cpu.num_free_blocks, ssd.num_free_blocks) == (124, 1020)
    assert engine.tasks == {other.task_id: other}
    engine.put_match(_tokens(4, 0), dp_client_id=0, task_id=0)
    assert (cpu.num_free_blocks, ssd.num_free_blocks) == (120, 1016)


def test_unregister_unlocks_ready_get(engine):
    cpu = engine.cache_engine.cpu_cache_engine
    tokens = _tokens(2, 0)
    node = cpu.insert(_seq(tokens), cpu.take(2))
    engine.get_match(tokens, dp_client_id=1, task_id=1)
    engine.set_slot_mappings([1], [np.arange(tokens.size)])
    assert engine.tasks[1].status == TaskStatus.READY and node.lock_cnt > 0

    for _ in range(2):
        engine.unregister_dp_client(1)
        assert node.lock_cnt == 0
        assert not engine.tasks and not engine.graph_to_task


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

    for _ in range(2):
        engine.unregister_dp_client(0)
        assert not engine.tasks and not engine.graph_to_task
        assert node.lock_cnt == 0
        assert (cpu.mempool.num_used_blocks, ssd.mempool.num_used_blocks) == (0, 2)
        assert ssd.match(_seq(tokens)).num_matched_blocks == 2


@pytest.mark.parametrize("merge", [False, True], ids=["unregister", "merge"])
def test_old_prefetch_failure_only_fails_remaining_dependants(engine, merge):
    ssd = engine.cache_engine.ssd_cache_engine
    tokens = _tokens(2, 0)
    ssd.insert(_seq(tokens), ssd.take(2))
    engine.prefetch_async(tokens, dp_client_id=1, task_id=10)
    parent = engine.tasks[10].callback
    engine.get_match(tokens, dp_client_id=0, task_id=0)
    engine.get_match(tokens, dp_client_id=1, task_id=11)
    assert engine._inherited_dependants[10] == [0, 11]

    if merge:
        engine.get_match(tokens, dp_client_id=0, task_id=1)
        slots = [np.arange(tokens.size) + i * tokens.size for i in (0, 1)]
        assert engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=2) == [2]
    else:
        engine.unregister_dp_client(0)
    assert engine._inherited_dependants[10] == [11]
    engine.put_match(_tokens(2, 1), dp_client_id=0, task_id=0)
    engine._fail_task(10)
    assert engine.tasks[0].status == TaskStatus.UNREADY
    assert engine.tasks[11].status == TaskStatus.FAILED
    if merge:
        # The launched batch still owns both GET references until it drains.
        assert not parent.consumed and engine.tasks[2].status == TaskStatus.RUNNING
        engine._fail_task(2)
    assert parent.consumed and not engine._inherited_dependants


@pytest.mark.parametrize("direct", [False, True], ids=["launch", "direct"])
@pytest.mark.parametrize("mixed_dp", [False, True], ids=["occupied", "mixed-dp"])
def test_batch_rejection_preserves_child_plans(engine, direct, mixed_dp):
    engine.put_async(_tokens(1, 2), np.arange(TPB), task_id=2)
    owner = engine.tasks[2]
    for tid in (0, 1):
        engine.put_match(_tokens(1, tid), dp_client_id=tid if mixed_dp else 0, task_id=tid)
    graphs = engine.graph_to_task.copy()
    slots = [np.arange(TPB) + i * TPB for i in (1, 2)]
    if direct:
        engine.set_slot_mappings([0, 1], slots)
    original = [engine.tasks[i].slot_mapping.copy() for i in (0, 1)]
    batch_id = 3 if mixed_dp else 2
    error = "different DP clients" if mixed_dp else "Task ID 2 already exists"

    with pytest.raises(ValueError, match=error):
        if direct:
            engine.merge_to_batch_kvtask(batch_id, [0, 1], TaskType.BATCH_PUT)
        else:
            engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=batch_id)
    assert engine.tasks[2] is owner and owner.status == TaskStatus.RUNNING
    for tid in (0, 1):
        assert engine.tasks[tid].status == (TaskStatus.READY if direct else TaskStatus.UNREADY)
        np.testing.assert_array_equal(engine.tasks[tid].slot_mapping, original[tid])
    assert engine.graph_to_task == graphs
    engine.transfer_handles[0].submit_batch.assert_not_called()


def test_auto_batch_id_skips_explicit_ids(engine):
    for tid in (0, 1, 2):
        engine.put_match(_tokens(1, tid), task_id=tid)
    other = engine.tasks[2]
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    assert engine.launch_tasks([0, 1], slots, as_batch=True) == [3]
    assert set(engine.tasks) == {2, 3}
    assert engine.tasks[2] is other and other.status == TaskStatus.UNREADY
    assert engine.tasks[3].status == TaskStatus.RUNNING
    assert engine.tasks[3].task_type == TaskType.BATCH_PUT


def test_nonmergeable_get_and_put_keep_individual_ids(engine):
    cpu = engine.cache_engine.cpu_cache_engine
    tokens = _tokens(1, 0)
    cpu.insert(_seq(tokens), cpu.take(1))
    engine.get_match(tokens, task_id=0)
    engine.put_match(_tokens(1, 1), task_id=1)
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    # No batch will be created, so the unused batch ID must not block launch.
    assert engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=0) == [0, 1]
    assert set(engine.tasks) == {0, 1}
    assert set(engine.graph_to_task.values()) == {0, 1}
    assert all(task.status == TaskStatus.RUNNING for task in engine.tasks.values())
    for tid in (0, 1):
        engine._mark_completed(tid)
        assert engine.try_wait(tid)[tid].status == KVResponseStatus.SUCCESS
    assert not engine.tasks and not engine.graph_to_task


def test_unregister_after_failed_get_merge(engine):
    cpu = engine.cache_engine.cpu_cache_engine.mempool
    ssd = engine.cache_engine.ssd_cache_engine
    inherited, ordinary = _tokens(1, 0), _tokens(1, 1)
    ssd.insert(_seq(inherited), ssd.take(1))
    node = ssd.insert(_seq(ordinary), ssd.take(1))
    engine.prefetch_async(inherited, dp_client_id=1, task_id=10)
    parent = engine.tasks[10]
    engine.get_match(inherited, task_id=0)
    engine.get_match(ordinary, task_id=1)
    assert engine._inherited_dependants[10] == [0]
    assert cpu.num_used_blocks == 2 and node.lock_cnt > 0

    # The inherited GET skips the disk read, while the ordinary GET needs it.
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    with pytest.raises(ValueError, match="cannot mix io_skipped"):
        engine.launch_tasks([0, 1], slots, as_batch=True, batch_id=2)
    engine.transfer_handles[0].submit.assert_called_once()  # Only the prefetch.
    engine.transfer_handles[0].submit_batch.assert_not_called()
    assert all(engine.tasks[i].status != TaskStatus.RUNNING for i in (0, 1))

    engine.unregister_dp_client(0)
    assert engine.tasks == {10: parent} and parent.status == TaskStatus.RUNNING
    assert engine.graph_to_task == {parent.graph.graph_id: 10}
    assert not engine._inherited_dependants and not engine.poll_detached_tasks()
    assert cpu.num_used_blocks == 1 and node.lock_cnt == 0
    engine._fail_task(10)
    assert cpu.num_used_blocks == 0


@pytest.mark.parametrize("duplicate", [True, False], ids=["duplicate", "already-running"])
def test_unregister_after_rejected_individual_launch(engine, duplicate):
    engine.put_match(_tokens(1, 0), task_id=0)
    remaining = {}
    if not duplicate:
        engine.put_async(_tokens(1, 1), np.arange(TPB) + TPB, dp_client_id=1, task_id=1)
        remaining[1] = engine.tasks[1]
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    error = "Duplicate task IDs" if duplicate else "cannot launch"
    with pytest.raises(ValueError, match=error):
        engine.launch_tasks([0, 0 if duplicate else 1], slots, as_batch=False)
    assert engine.transfer_handles[0].submit.call_count == len(remaining)
    engine.transfer_handles[0].submit_batch.assert_not_called()
    assert engine.tasks[0].status != TaskStatus.RUNNING

    engine.unregister_dp_client(0)
    assert engine.tasks == remaining
    assert all(task.status == TaskStatus.RUNNING for task in remaining.values())
    assert engine.graph_to_task == {task.graph.graph_id: tid for tid, task in remaining.items()}
    assert not engine.poll_detached_tasks()
    for tier in (engine.cache_engine.cpu_cache_engine, engine.cache_engine.ssd_cache_engine):
        assert tier.mempool.num_used_blocks == len(remaining)


def _full_outbox(original):
    # Use the real submit methods without starting a sender that could drain the queue.
    handle = QueuedTransferHandle.__new__(QueuedTransferHandle)
    handle.original = original
    handle.queue = queue.Queue(maxsize=1)
    handle.queue.put_nowait(None)
    return handle


@pytest.mark.parametrize("mode", ["single", "batch", "unmerged"])
def test_unregister_after_full_outbox(engine, monkeypatch, mode):
    monkeypatch.setattr(engine, "transfer_handles", [_full_outbox(engine.transfer_handles[0])])
    cpu = engine.cache_engine.cpu_cache_engine
    ssd = engine.cache_engine.ssd_cache_engine
    tokens = _tokens(1, 0)
    slots = [np.arange(TPB), np.arange(TPB) + TPB]
    if mode == "unmerged":
        node = cpu.insert(_seq(tokens), cpu.take(1))
        engine.get_match(tokens, task_id=0)
        assert node.lock_cnt > 0
    elif mode == "batch":
        engine.put_match(tokens, task_id=0)
    if mode != "single":
        engine.put_match(_tokens(1, 1), task_id=1)

    with pytest.raises(queue.Full):
        if mode == "single":
            engine.put_async(tokens, slots[0], task_id=0)
        else:
            engine.launch_tasks([0, 1], slots, as_batch=(mode == "batch"), batch_id=2)
    assert engine.tasks and all(task.status == TaskStatus.READY for task in engine.tasks.values())
    engine.unregister_dp_client(0)
    assert not engine.tasks and not engine.graph_to_task and not engine._detached_count
    assert ssd.mempool.num_used_blocks == 0
    assert cpu.mempool.num_used_blocks == (1 if mode == "unmerged" else 0)
    if mode == "unmerged":
        assert node.lock_cnt == 0
    engine.put_match(_tokens(1, 2), task_id=2 if mode == "batch" else 0)
    engine.unregister_dp_client(0)


@pytest.mark.parametrize("mode", ["unknown", "unwrapped", "partial"])
def test_uncertain_submission_retains_plan(engine, monkeypatch, mode):
    first = engine.transfer_handles[0]
    error = RuntimeError if mode == "unknown" else queue.Full
    if mode == "partial":
        monkeypatch.setattr(engine, "transfer_handles", [first, _full_outbox(first)])
    else:
        first.submit.side_effect = error
    with pytest.raises(error):
        if mode == "partial":
            engine.put_match(_tokens(1, 0), task_id=0)
            engine.launch_tasks([0], [np.arange(TPB)])
        else:
            engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)
    if mode == "partial":
        first.submit_batch.assert_called_once()
    task = engine.tasks[0]
    key = (task.graph.graph_id,)
    engine.unregister_dp_client(0)
    assert engine.tasks == {key: task} and task.status == TaskStatus.RUNNING
    assert engine.cache_engine.cpu_cache_engine.mempool.num_used_blocks == 1
    engine._fail_task(key)  # Simulate the eventual transfer failure.
