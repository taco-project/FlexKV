"""Receiver-local GPU replica op IDs must not alias parent IDs that crossed IPC (#326);
the scheduler loop, queues, dispatch and completion/failure routing are real."""
import itertools
import multiprocessing as mp
import os
import pickle
import queue
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from flexkv.common.pool import PoolId
from flexkv.common.transfer import (
    LayerwiseTransferOp, TransferOp, TransferOpGraph, TransferType, WorkerKey)
from flexkv.transfer import transfer_engine as module
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer.worker_op import (
    WorkerLayerwiseTransferOp, WorkerTransferOp, WorkerTransferResult)


def make_op(kind, blocks, pool=PoolId.FULL_KV):
    graph, ids = TransferOpGraph(), np.arange(blocks, dtype=np.int64)
    if kind == TransferType.LAYERWISE:
        op = LayerwiseTransferOp(graph.graph_id, ids, ids.copy())
    else:
        op = TransferOp(graph.graph_id, kind, ids, ids.copy(), pool_id=pool)
    graph.add_transfer_op(op)
    return graph, op


@pytest.fixture
def engine(monkeypatch):
    e = module.TransferEngine.__new__(module.TransferEngine)
    ctx = mp.get_context("spawn")
    e.task_queue, e.finished_ops_queue = ctx.Queue(), ctx.Queue()
    e.scheduler, e.completed_queue = TransferScheduler(), queue.Queue()
    e.shutdown_read_fd, e.shutdown_write_fd = os.pipe()
    e.op_id_to_op, e.op_id_to_nvtx_range, e._parked_skip_io = {}, {}, {}
    e._child_id_to_child, e._child_to_parent_op_id = {}, {}
    e._failed_graph_ids, e._failed_parent_op_ids, e._completed_op_keys = set(), set(), set()
    e.pin_buffer, e._running, e._num_layers_for_local_pp_stage = None, False, 1
    e.model_config = NS(token_size_in_bytes=16, num_layers=1)
    e.cache_config = NS(tokens_per_block=16)
    e.freed, thread = [], []
    monkeypatch.setattr(e, "shutdown", lambda: None)
    monkeypatch.setattr(e, "_emit_xfer_trace", lambda *args: None)
    monkeypatch.setattr(module, "register_op_to_buffer", lambda *args: None)
    monkeypatch.setattr(module, "free_op_from_buffer", lambda op, pool: e.freed.append(op.op_id))

    def run_scheduler():
        thread.append(threading.Thread(target=e._scheduler_loop, daemon=True))
        thread[0].start()

    e.run_scheduler = run_scheduler
    yield e
    if thread:
        e._running = False
        os.write(e.shutdown_write_fd, b"x")
        thread[0].join(timeout=3)
        assert not thread[0].is_alive()
    os.close(e.shutdown_read_fd)
    os.close(e.shutdown_write_fd)
    for q in (e.task_queue, e.finished_ops_queue):
        q.close()
        q.join_thread()


@pytest.mark.parametrize("kind,pool,siblings", [
    (TransferType.H2D, PoolId.FULL_KV, 1),
    (TransferType.D2H, PoolId.FULL_KV, 2),
    (TransferType.H2D, PoolId.SWA, 2),
    (TransferType.D2H, PoolId.SWA, 1),
    (TransferType.LAYERWISE, PoolId.FULL_KV, 2),
])
def test_replica_ids_are_disjoint_from_parents_before_serialization(
        engine, monkeypatch, kind, pool, siblings):
    # Sender and receiver counters can yield the same next value; a replica must
    # not collide even with a parent that arrives in a future graph.
    monkeypatch.setattr(TransferOp, "_op_id_counter", itertools.count(5))
    remote, parent = pickle.loads(pickle.dumps(
        (make_op(TransferType.H2REMOTE, 30)[1], make_op(kind, 127, pool)[1])))
    monkeypatch.setattr(TransferOp, "_op_id_counter", itertools.count(5))
    wire_type = WorkerLayerwiseTransferOp if kind == TransferType.LAYERWISE else WorkerTransferOp
    submitted = []

    def send(replica):
        submitted.append(pickle.loads(pickle.dumps(wire_type(replica))))
        assert submitted[-1].transfer_op_id == replica.op_id

    engine._workers.setdefault(pool, {})[kind] = {
        WorkerKey(0, pp): NS(submit_transfer=send) for pp in range(siblings)}
    for _ in range(2):
        engine._assign_op_to_worker(parent)
    ids = [op.transfer_op_id for op in submitted]
    assert len(set(ids)) == 2 * siblings and all(op_id < -1 for op_id in ids)
    assert (remote.op_id, parent.op_id) == (5, 6)
    assert remote.op_id not in engine._child_to_parent_op_id
    assert parent.op_id not in engine._child_to_parent_op_id
    assert all(engine._child_to_parent_op_id[op_id] == parent.op_id for op_id in ids)
    assert parent.pending_count == 2 * siblings


@pytest.mark.parametrize("first,failed", [
    ("remote", None), ("gpu", None), ("remote", "remote"), ("gpu", "remote"),
    ("remote", "gpu"), ("gpu", "gpu")])
def test_completion_and_failure_cannot_cross_parent_replica_namespaces(
        engine, monkeypatch, first, failed):
    monkeypatch.setattr(TransferOp, "_op_id_counter", itertools.count(5))
    (remote_graph, remote), (gpu_graph, gpu) = (
        make_op(TransferType.H2REMOTE, 30), make_op(TransferType.H2D, 127))
    assert (remote.op_id, gpu.op_id) == (5, 6)
    # The task queue pickles the graphs; the receiver counter has already issued five replicas.
    monkeypatch.setattr(TransferOp, "_op_id_counter", itertools.count(5))
    remote_sent, gpu_sent = queue.Queue(), queue.Queue()
    engine._workers[PoolId.FULL_KV] = {
        TransferType.H2REMOTE: NS(submit_transfer=lambda op: remote_sent.put(WorkerTransferOp(op))),
        TransferType.H2D: {WorkerKey(): NS(
            submit_transfer=lambda op: gpu_sent.put(WorkerTransferOp(op)))},
    }
    engine._running = True
    engine.run_scheduler()
    engine.task_queue.put([remote_graph, gpu_graph])
    wire = {"remote": remote_sent.get(timeout=3), "gpu": gpu_sent.get(timeout=3)}
    parents = {"remote": remote, "gpu": gpu}
    order = (first, "gpu" if first == "remote" else "remote")
    for count, side in enumerate(order, 1):
        bitmap = (True,) * len(parents[side].src_block_ids)
        op_id = wire[side].transfer_op_id
        payload = (op_id, False) if failed == side else WorkerTransferResult(op_id, bitmap)
        engine.finished_ops_queue.put(pickle.loads(pickle.dumps(payload)))
        messages = [engine.completed_queue.get(timeout=3)]
        if failed == side:
            assert messages[0].is_graph_failed()
        else:
            messages.append(engine.completed_queue.get(timeout=3))
            assert messages[0].op_id == parents[side].op_id >= 0
            assert messages[0].block_results == bitmap and messages[1].is_graph_completed()
        assert all(msg.graph_id == parents[side].graph_id for msg in messages)
        # Nothing from the other graph completes or frees before its own worker reports.
        assert engine.freed == [wire[s].transfer_op_id for s in order[:count]]
        assert engine.completed_queue.empty()
    assert not engine.op_id_to_op
    assert not engine._child_id_to_child and not engine._child_to_parent_op_id
