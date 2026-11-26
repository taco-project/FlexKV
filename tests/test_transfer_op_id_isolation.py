"""Exercise completion routing across spawn without GPU or storage transfers."""
import contextlib
import multiprocessing as mp
import os
import queue
import threading
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.flexkv_cpu_test_support import load_control_plane

# Spawned test workers do not load the pytest plugin.
load_control_plane()

from flexkv.common.transfer import (
    LayerwiseTransferOp,
    TransferOp,
    TransferOpGraph,
    TransferType,
    WorkerKey,
)
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer import trace
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.worker import WorkerHandle
from flexkv.transfer.worker_op import TransferWorkerError, WorkerTransferResult

pytestmark = pytest.mark.unit


class _SlotPool:
    """Track real register/free calls; do not allocate pinned memory."""

    def __init__(self):
        self.next_slot = 0
        self.live = set()

    def allocate_slot(self, _blocks, device_type_prefix):
        slot = self.next_slot
        self.next_slot += 1
        self.live.add(slot)
        return slot

    def free_slot(self, slot):
        self.live.remove(slot)  # Duplicate or premature frees fail the test.


class _Worker:
    # Exercise the actual worker wire conversion, including signed integer IDs.
    submit_transfer = WorkerHandle.submit_transfer

    def __init__(self, submissions):
        self.transfer_conn = SimpleNamespace(send=submissions.put)
        self._remote_sender = None


def _graph(kind, blocks, graph_id, *, swa=False):
    graph = TransferOpGraph.create_empty_graph()
    graph.set_graph_id(graph_id)
    ids = np.arange(blocks, dtype=np.int64)
    if kind == TransferType.LAYERWISE:
        op = LayerwiseTransferOp(
            graph_id=graph_id,
            src_block_ids_h2d=ids,
            dst_block_ids_h2d=ids.copy(),
            src_block_ids_disk2h=ids[:0],
            dst_block_ids_disk2h=ids[:0],
            swa_src_block_ids_h2d=ids[:1],
            swa_dst_block_ids_h2d=ids[:1],
        )
    else:
        op = TransferOp(graph_id=graph_id, transfer_type=kind,
                        src_block_ids=ids, dst_block_ids=ids.copy(), is_swa=swa)
    graph.add_transfer_op(op)
    return graph, op


@contextlib.contextmanager
def _engine(pp_size=1, *, process=None, trace_enabled=True):
    """Run the actual selector loop with controlled worker completions."""
    engine = TransferEngine.__new__(TransferEngine)
    engine.scheduler = TransferScheduler()
    ctx = mp.get_context('spawn')
    engine.task_queue = ctx.Queue()
    engine.finished_ops_queue = ctx.Queue()
    engine.completed_queue = queue.Queue()
    engine.shutdown_read_fd, engine.shutdown_write_fd = os.pipe()
    engine.op_id_to_op = {}
    engine.op_id_to_nvtx_range = {}
    engine._child_id_to_child = {}
    engine._child_to_parent_op_id = {}
    engine._next_replica_op_id = -2
    engine._failed_graph_ids = set()
    engine._failed_parent_op_ids = set()
    engine.pin_buffer = _SlotPool()
    engine.model_config = SimpleNamespace(token_size_in_bytes=16, num_layers=2)
    engine.cache_config = SimpleNamespace(tokens_per_block=16)
    engine._num_layers_for_local_pp_stage = 2
    submissions = queue.Queue()
    worker = _Worker(submissions)
    if process is not None:
        worker = WorkerHandle(0, worker.transfer_conn, process, None)
    siblings = {WorkerKey(pp_rank=i): worker for i in range(pp_size)}
    engine._worker_map = {
        TransferType.D2H: siblings, TransferType.H2D: siblings,
        TransferType.LAYERWISE: siblings,
        TransferType.H2REMOTE: worker, TransferType.REMOTE2H: worker,
    }
    engine._swa_worker_map = dict(engine._worker_map)
    engine._running = True
    thread = threading.Thread(target=engine._scheduler_loop, daemon=True)
    with patch('flexkv.transfer.transfer_engine.nvtx.start_range', return_value=None), \
         patch('flexkv.transfer.transfer_engine.nvtx.end_range'), \
         patch.object(trace, '_TRACE_ON', trace_enabled):
        thread.start()
        try:
            yield engine, submissions
            assert trace.inflight_value() == 0
            assert not trace._submit_ns
        finally:
            os.write(engine.shutdown_write_fd, b'x')
            thread.join(5)
            assert not thread.is_alive(), 'scheduler failed to stop'
            engine._running = False
            os.close(engine.shutdown_read_fd)
            os.close(engine.shutdown_write_fd)
            for q in [engine.task_queue, engine.finished_ops_queue]:
                q.close()
                q.join_thread()


def _messages(engine, count):
    return [engine.completed_queue.get(timeout=5) for _ in range(count)]


@pytest.mark.parametrize("hard_exit", [False, True])
def test_worker_loss_wakes_owner_and_quarantines_inflight_slots(hard_exit):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    process = ctx.Process(target=stop.wait, args=(30,))
    process.start()
    try:
        with _engine(process=process, trace_enabled=False) as (engine, submissions):
            graph, _ = _graph(TransferType.H2D, 2, 19)
            engine.submit_transfer_graph(graph)
            op = submissions.get(timeout=5)
            slots = {op.src_slot_id, op.dst_slot_id}
            assert slots <= engine.pin_buffer.live
            if hard_exit:
                process.terminate()
            else:
                engine.finished_ops_queue.put(TransferWorkerError("layerwise callback submission failed"))
            with pytest.raises(TransferWorkerError):
                engine.get_completed_graphs_and_ops(timeout=5)
            with pytest.raises(TransferWorkerError):
                engine.submit_transfer_graph(graph)
            with pytest.raises(TransferWorkerError):
                engine.get_completed_graphs_and_ops(timeout=0)
            assert slots <= engine.pin_buffer.live
            assert graph.graph_id in {op.graph_id for op in engine.op_id_to_op.values()}
    finally:
        stop.set()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()


def _assert_success(engine, op):
    messages = _messages(engine, 2)
    assert {m.graph_id for m in messages} == {op.graph_id}
    assert [m.op_id for m in messages] == [op.op_id, -1]
    assert messages[-1].is_graph_completed()
    return messages[0]


def _spawn_scenario(graphs, remote, remote_first, success, conn):
    try:
        # Received graph ops do not advance this process's constructor counter.
        assert TransferOp._next_op_id == 0
        with _engine() as (engine, submissions):
            engine.task_queue.put(graphs)
            sent = [submissions.get(timeout=5) for _ in range(9)]
            children = [op for op in sent if op.transfer_type == TransferType.D2H]
            assert len(children) == 8

            def finish_remote():
                payload = (WorkerTransferResult(remote.op_id, (True,))
                           if success else (remote.op_id, False, None))
                engine.finished_ops_queue.put(payload)
                if success:
                    assert _assert_success(engine, remote).block_results == (True,)
                else:
                    message = _messages(engine, 1)[0]
                    assert message.graph_id == remote.graph_id
                    assert message.is_graph_failed()

            def finish_children():
                for child in reversed(children):
                    parent = next(next(iter(g._op_map.values())) for g in graphs
                                  if g.graph_id == child.transfer_graph_id)
                    engine.finished_ops_queue.put(WorkerTransferResult(
                        child.transfer_op_id, (True,) * child.valid_block_num))
                    message = _assert_success(engine, parent)
                    assert all(message.block_results)

            if remote_first:
                finish_remote()
                # Remote completion must not release any in-flight child slots.
                for child in children:
                    assert child.src_slot_id in engine.pin_buffer.live
                    assert child.dst_slot_id in engine.pin_buffer.live
                    assert engine._child_id_to_child[child.transfer_op_id].block_results is None
                finish_children()
            else:
                finish_children()
                assert remote.op_id in engine.op_id_to_op
                finish_remote()

            assert not engine.pin_buffer.live
            assert not engine.op_id_to_op
            assert not engine._child_id_to_child
            assert not engine._child_to_parent_op_id
            assert engine.completed_queue.empty()
        conn.send({'ok': True})
    except BaseException:
        conn.send({'ok': False, 'traceback': traceback.format_exc()})
    finally:
        conn.close()


@pytest.mark.parametrize('kind', [TransferType.H2REMOTE, TransferType.REMOTE2H])
@pytest.mark.parametrize('blocks', [1, 1563], ids=['equal-size', 'different-size'])
@pytest.mark.parametrize('remote_first', [True, False], ids=['remote-first', 'children-first'])
@pytest.mark.parametrize('success', [True, False], ids=['success', 'failure'])
def test_spawn_routes_remote_and_replica_completions(
    monkeypatch, kind, blocks, remote_first, success,
):
    monkeypatch.setattr(TransferOp, '_next_op_id', 0)
    graphs = [_graph(TransferType.D2H, blocks, 330 + i)[0] for i in range(7)]
    remote_graph, remote = _graph(kind, 1, 314)
    assert remote.op_id == 7
    graphs.extend([remote_graph, _graph(TransferType.D2H, blocks, 338)[0]])
    ctx = mp.get_context('spawn')
    recv, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_spawn_scenario,
                          args=(graphs, remote, remote_first, success, send))
    process.start()
    send.close()
    try:
        assert recv.poll(30), 'spawn scenario timed out'
        result = recv.recv()
        process.join(5)
        assert process.exitcode == 0
        assert result['ok'], result.get('traceback')
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        recv.close()


@pytest.mark.parametrize('kind,swa', [
    (TransferType.D2H, False), (TransferType.H2D, False),
    (TransferType.D2H, True), (TransferType.H2D, True),
    (TransferType.LAYERWISE, False),
])
@pytest.mark.parametrize('fail_first', [False, True])
def test_pp_replicas_drain_before_parent_and_do_not_reuse_ids(kind, swa, fail_first):
    with _engine(pp_size=2) as (engine, submissions):
        seen_ids = set()
        for graph_id in [401, 402]:
            graph, parent = _graph(kind, 2, graph_id, swa=swa)
            engine.task_queue.put(graph)
            children = [submissions.get(timeout=5) for _ in range(2)]
            ids = {child.transfer_op_id for child in children}
            assert len(ids) == 2 and all(i < -1 for i in ids)
            assert ids.isdisjoint(seen_ids)
            seen_ids.update(ids)
            for child in children:
                if kind == TransferType.LAYERWISE:
                    np.testing.assert_array_equal(child.swa_src_block_ids_h2d, [0])
            first, last = children[::-1]
            engine.finished_ops_queue.put((first.transfer_op_id, not fail_first, None))
            # A FIFO completion for an unrelated graph provides a barrier after
            # the first replica, without sleeps or copying scheduler logic.
            barrier, barrier_op = _graph(TransferType.H2REMOTE, 1, 500 + graph_id)
            engine.task_queue.put(barrier)
            barrier_wire = submissions.get(timeout=5)
            engine.finished_ops_queue.put(barrier_wire.transfer_op_id)  # legacy success
            _assert_success(engine, barrier_op)
            assert parent.op_id in engine.op_id_to_op
            assert engine.op_id_to_op[parent.op_id].pending_count == 1
            remaining = engine._child_id_to_child[last.transfer_op_id]
            if kind != TransferType.LAYERWISE:
                assert remaining.src_slot_id in engine.pin_buffer.live
                assert remaining.dst_slot_id in engine.pin_buffer.live
            assert engine.completed_queue.empty()
            engine.finished_ops_queue.put(last.transfer_op_id)
            if fail_first:
                message = _messages(engine, 1)[0]
                assert message.graph_id == graph_id and message.is_graph_failed()
            else:
                _assert_success(engine, parent)
            assert not engine.pin_buffer.live
            assert not engine.op_id_to_op
            assert not engine._child_id_to_child
