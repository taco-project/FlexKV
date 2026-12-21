"""TransferEngine dispatch accounting and failure paths on a bare engine: a failed
or dead worker fails its graph once in-flight ops drain, instead of hanging it."""
import queue
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from flexkv.common.config import LayerGroupSpec, ModelConfig, RankInfo
from flexkv.common.pool import PoolId
from flexkv.common.transfer import (LayerwiseTransferOp, TransferOp, TransferOpGraph,
                                    TransferType, WorkerKey)
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer.transfer_engine import TransferEngine


def _engine(workers=None, n_layer_groups=1):
    engine = object.__new__(TransferEngine)
    engine._worker_map = dict(workers or {})
    engine.op_id_to_op, engine.op_id_to_nvtx_range = {}, {}
    engine._child_id_to_child, engine._child_to_parent_op_id = {}, {}
    engine._failed_graph_ids, engine._failed_parent_op_ids = set(), set()
    engine._dead_workers, engine._op_worker = set(), {}
    engine.completed_queue = queue.Queue()
    engine.pin_buffer = MagicMock()
    engine.scheduler = TransferScheduler()
    engine.cache_config = MagicMock(tokens_per_block=16)
    engine.model_config = ModelConfig(num_layers=2, num_kv_heads=1, head_size=1, kv_dim=1)
    engine.model_config.layer_groups = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=1, layer_indices=[0, 1])
        for _ in range(n_layer_groups)]
    engine.rank_info = RankInfo(model_config=engine.model_config)
    engine._num_layers_for_local_pp_stage = 2
    return engine


def _op(dp_client_id=0, graph_id=0, pool_id=PoolId.FULL_KV, kind=TransferType.D2H):
    return TransferOp(graph_id=graph_id, transfer_type=kind, pool_id=pool_id,
                      src_block_ids=np.array([0, 1], dtype=np.int64),
                      dst_block_ids=np.array([2, 3], dtype=np.int64),
                      dp_client_id=dp_client_id)


def _dispatch(engine, op):
    engine.op_id_to_op[op.op_id] = op
    with patch("flexkv.transfer.transfer_engine.register_op_to_buffer"), \
            patch("nvtx.start_range", return_value=MagicMock()):
        engine._assign_op_to_worker(op)


def test_finalize_op_frees_buffer_notifies_and_untracks():
    engine = _engine({TransferType.D2H: MagicMock(name="singleton")})
    op, finished = _op(), []
    engine.op_id_to_op[op.op_id] = op
    with patch("flexkv.transfer.transfer_engine.free_op_from_buffer") as free:
        engine._finalize_op(op, finished)
        free.assert_called_once_with(op, engine.pin_buffer)
        message = engine.completed_queue.get_nowait()
        assert (message.graph_id, message.op_id) == (op.graph_id, op.op_id)
        assert finished == [op] and op.op_id not in engine.op_id_to_op
        with pytest.raises(KeyError):  # never finalized twice
            engine._finalize_op(op, finished)


def test_dispatch_routes_replica_to_exact_dp_client_only():
    keys = [0, 1, 4, 11]
    workers = {WorkerKey(dp_client_id=k, pp_rank=0): MagicMock() for k in keys}
    engine = _engine({TransferType.D2H: workers})
    for k in keys:
        op = _op(dp_client_id=k)
        _dispatch(engine, op)
        for key, worker in workers.items():
            assert worker.submit_transfer.call_count == int(key.dp_client_id == k)
        replica = workers[WorkerKey(dp_client_id=k, pp_rank=0)].submit_transfer.call_args[0][0]
        assert replica is not op and replica.dp_client_id == k
        assert engine._child_to_parent_op_id[replica.op_id] == op.op_id
        for worker in workers.values():
            worker.submit_transfer.reset_mock()
    with pytest.raises(ValueError):  # never a silent fallback to dp_client_id 0
        _dispatch(engine, _op(dp_client_id=99))


@pytest.mark.parametrize("siblings,groups", [(1, 1), (2, 3), (3, 2), (None, 3)])
def test_pending_count_counts_pp_replicas_not_layer_groups(siblings, groups):
    if siblings is None:  # singleton worker: the parent itself is submitted
        workers = {"main": MagicMock()}
        entry = workers["main"]
    else:
        workers = entry = {WorkerKey(dp_client_id=0, pp_rank=pp): MagicMock()
                           for pp in range(siblings)}
    engine = _engine({TransferType.D2H: entry}, n_layer_groups=groups)
    op = _op()
    assert op.pending_count == 0
    _dispatch(engine, op)
    submitted = sum(w.submit_transfer.call_count for w in workers.values())
    assert submitted == op.pending_count == (siblings or 1)


def test_layerwise_op_submits_one_replica_per_sibling():
    worker = MagicMock()
    engine = _engine({TransferType.LAYERWISE: {WorkerKey(dp_client_id=0, pp_rank=0): worker}})
    op = LayerwiseTransferOp(graph_id=0, dp_client_id=0,
                             src_block_ids_h2d=np.array([0, 1], dtype=np.int64),
                             dst_block_ids_h2d=np.array([2, 3], dtype=np.int64))
    _dispatch(engine, op)
    assert op.pending_count == 1 and worker.submit_transfer.call_count == 1
    replica = worker.submit_transfer.call_args[0][0]
    assert isinstance(replica, LayerwiseTransferOp) and replica is not op
    assert replica.counter_id == op.counter_id
    np.testing.assert_array_equal(replica.dst_block_ids_h2d, op.dst_block_ids_h2d)
    assert engine._child_to_parent_op_id[replica.op_id] == op.op_id


def test_dispatch_never_crosses_pools():
    # Two pools are two slot-id spaces: an SWA op on the full-KV worker would
    # read the wrong pool silently, so a missing registration raises.
    shared = object()
    engine = _engine({TransferType.H2D: shared, TransferType.D2H: shared})
    assert engine._worker_entry_for(_op(kind=TransferType.H2D)) is shared
    with pytest.raises(ValueError, match="SWA"):
        engine._worker_entry_for(_op(kind=TransferType.H2D, pool_id=PoolId.SWA))
    engine._workers[PoolId.SWA] = {TransferType.D2H: shared}
    assert engine._worker_entry_for(_op(pool_id=PoolId.SWA)) is shared


def _chain(engine, num_ops, in_flight=0):
    graph = TransferOpGraph.create_empty_graph()
    ops = [_op(graph_id=graph.graph_id) for _ in range(num_ops)]
    for i, op in enumerate(ops):
        graph.add_transfer_op(op)
        if i:
            graph.add_dependency(op.op_id, ops[i - 1].op_id)
    engine.scheduler.add_transfer_graph(graph)
    engine.scheduler.schedule([])
    for op in ops[:in_flight]:
        op.pending_count = 1
        engine.op_id_to_op[op.op_id] = op
    return graph, ops


def test_failed_op_fails_graph_only_after_siblings_drain():
    engine = _engine()
    engine._handle_failed_op(987654)  # unknown id is harmless
    assert not engine._failed_graph_ids
    graph, ops = _chain(engine, 3, in_flight=2)
    engine._handle_failed_op(ops[0].op_id)
    assert graph.graph_id in engine._failed_graph_ids
    assert ops[0].op_id not in engine.op_id_to_op
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.empty()  # ops[1] still in flight
    del engine.op_id_to_op[ops[1].op_id]
    engine._emit_drained_graph_failures()
    message = engine.completed_queue.get_nowait()
    assert message.is_graph_failed() and message.graph_id == graph.graph_id
    assert not engine._failed_graph_ids


def test_failed_replica_discards_parent_without_completion():
    engine = _engine()
    graph, (parent,) = _chain(engine, 1, in_flight=1)
    parent.pending_count = 2  # two PP replicas
    child = _op(graph_id=graph.graph_id)
    engine._child_to_parent_op_id[child.op_id] = parent.op_id
    engine._child_id_to_child[child.op_id] = child
    engine._handle_failed_op(child.op_id)
    assert parent.op_id in engine.op_id_to_op and parent.op_id in engine._failed_parent_op_ids
    parent.pending_count -= 1  # the other replica completes
    engine._finalize_or_discard(parent, finished_ops=[])
    assert parent.op_id not in engine.op_id_to_op
    assert parent.op_id not in engine._failed_parent_op_ids
    assert engine.completed_queue.empty(), "a discarded op must not report completion"
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.get_nowait().is_graph_failed()


def test_dead_or_unreachable_worker_fails_its_ops():
    engine = _engine()
    graph, ops = _chain(engine, 3, in_flight=1)
    dying = MagicMock(worker_id=9)
    dying.process.is_alive.return_value = True
    engine._submit_to(dying, ops[0])
    dying.submit_transfer.assert_called_once_with(ops[0])
    dying.process.is_alive.return_value = False  # native crash with the op in flight
    engine._fail_ops_of_dead_workers()
    assert graph.graph_id in engine._failed_graph_ids and not engine._op_worker
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.get_nowait().is_graph_failed()

    broken = MagicMock(worker_id=9)
    broken.submit_transfer.side_effect = BrokenPipeError(32, "Broken pipe")
    graph2, ops2 = _chain(engine, 2, in_flight=2)
    for op in ops2:
        engine._submit_to(broken, op)
    assert graph2.graph_id in engine._failed_graph_ids
    assert id(broken) in engine._dead_workers and not engine._op_worker
