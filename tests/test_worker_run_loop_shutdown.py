"""Worker run-loop shutdown/EOF regression tests.

The first-op batching regression is already fixed on upstream main. These tests
cover the two remaining edges: an EOF while draining must not discard the
already-received batch, and a drained shutdown sentinel must not call subclass
shutdown before ``_worker_process`` performs its single cleanup in ``finally``.
"""

import types
from unittest.mock import Mock

import numpy as np
import pytest


pytestmark = pytest.mark.unit
pytest.importorskip("flexkv.c_ext", reason="requires compiled c_ext")


class _FakeQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


class _FakeOp:
    def __init__(self, op_id):
        from flexkv.common.transfer import TransferType

        self.transfer_op_id = op_id
        self.transfer_graph_id = 0
        self.transfer_type = TransferType.H2D
        self.valid_block_num = 1


class _EOFAfterDrainPipe:
    def __init__(self, items):
        self.items = list(items)

    def poll(self, timeout=0):
        if self.items:
            return True
        if timeout == 0:
            return True
        raise EOFError

    def recv(self):
        if self.items:
            return self.items.pop(0)
        raise EOFError


class _SentinelPipe:
    def __init__(self, items):
        self.items = list(items)

    def poll(self, timeout=0):
        if self.items:
            return True
        if timeout and timeout > 0:
            raise EOFError
        return False

    def recv(self):
        return self.items.pop(0)


def _worker(pipe, monkeypatch):
    from flexkv.transfer import worker as worker_module

    monkeypatch.setattr(
        worker_module.trace,
        "build_worker_metrics",
        lambda *_args, **_kwargs: {"test": True},
    )
    launched = []
    shutdowns = []
    instance = types.SimpleNamespace(
        worker_id=0,
        transfer_conn=pipe,
        finished_ops_queue=_FakeQueue(),
        kv_dim=2,
        _bytes_per_block=1,
        launch_transfer=lambda op: launched.append(op.transfer_op_id) or True,
        shutdown=lambda: shutdowns.append(True),
    )
    instance.run = types.MethodType(
        worker_module.TransferWorkerBase.run, instance)
    return instance, launched, shutdowns


def test_eof_during_drain_runs_received_batch(monkeypatch):
    worker, launched, shutdowns = _worker(
        _EOFAfterDrainPipe([_FakeOp(1), _FakeOp(2)]), monkeypatch)

    worker.run()

    assert launched == [1, 2]
    assert [item[0] for item in worker.finished_ops_queue.items] == [1, 2]
    assert shutdowns == []


def test_drained_sentinel_defers_shutdown_to_worker_process(monkeypatch):
    worker, launched, shutdowns = _worker(
        _SentinelPipe([_FakeOp(1), _FakeOp(2), None]), monkeypatch)

    worker.run()

    assert launched == [1, 2]
    assert [item[0] for item in worker.finished_ops_queue.items] == [1, 2]
    assert shutdowns == []


def _d2h_op(src, dst):
    from flexkv.common.transfer import TransferOp, TransferType
    from flexkv.transfer.worker_op import WorkerTransferOp

    return WorkerTransferOp(TransferOp(
        7, TransferType.D2H, np.array(src), np.array(dst), valid_block_num=len(src),
    ))


@pytest.mark.parametrize("success", [False, True])
def test_batched_classic_d2h_reports_each_original_operation(monkeypatch, success):
    from flexkv.transfer import worker as worker_module

    first = _d2h_op([9, 2], [3, 8])
    second = _d2h_op([2], [7])
    worker, _, _ = _worker(_SentinelPipe([first, second, None]), monkeypatch)
    cls = worker_module.tpGPUCPUTransferWorker
    worker._batch_classic_d2h = True
    worker._merge_ready_d2h = types.MethodType(cls._merge_ready_d2h, worker)
    worker._make_d2h_batch = types.MethodType(cls._make_d2h_batch, worker)
    worker.get_transfer_block_ids = types.MethodType(cls.get_transfer_block_ids, worker)
    launched = []
    worker.launch_transfer = lambda op: launched.append(op) or success

    worker.run()

    merged, = launched
    assert list(merged.src_block_ids) == [9, 2, 2]
    assert list(merged.dst_block_ids) == [3, 8, 7]
    assert [(op_id, ok) for op_id, ok, _ in worker.finished_ops_queue.items] == [
        (first.transfer_op_id, success), (second.transfer_op_id, success),
    ]


def test_batched_classic_d2h_keeps_aliases_and_fifo_barriers(monkeypatch):
    from flexkv.transfer import worker as worker_module

    first, second = _d2h_op([8], [4]), _d2h_op([3], [4])
    barrier = {"type": "control"}
    third, fourth = _d2h_op([7], [4]), _d2h_op([0], [5])
    worker, _, _ = _worker(_SentinelPipe([]), monkeypatch)
    cls = worker_module.tpGPUCPUTransferWorker
    worker._make_d2h_batch = types.MethodType(cls._make_d2h_batch, worker)
    worker.get_transfer_block_ids = types.MethodType(cls.get_transfer_block_ids, worker)

    left, right, control, merged = cls._merge_ready_d2h(
        worker, [first, second, barrier, third, fourth],
    )

    assert left is first and right is second and control is barrier
    assert merged._d2h_members == [third, fourth]


def test_undrained_batched_d2h_reports_fatal_without_completing_members(monkeypatch):
    import torch
    from flexkv.transfer.worker import tpGPUCPUTransferWorker
    from flexkv.transfer.worker_op import TransferWorkerError

    worker = tpGPUCPUTransferWorker.__new__(tpGPUCPUTransferWorker)
    worker.worker_id = 0
    worker.kv_dim = 1
    worker.transfer_conn = _SentinelPipe([_d2h_op([0], [2]), _d2h_op([1], [3]), None])
    worker.finished_ops_queue = _FakeQueue()
    worker.tp_group_transfer_groups = [{}]
    worker._batch_classic_d2h = worker._stage_shared_block_ids = True
    worker._transfer_impl = Mock(side_effect=RuntimeError("copy failed"))
    worker._drain_cuda_bounded = Mock(return_value=False)
    allocate = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    with pytest.raises(SystemExit, match="drain"):
        worker.run()
    worker._transfer_impl.assert_called_once()
    worker._drain_cuda_bounded.assert_called_once()
    fatal, = worker.finished_ops_queue.items
    assert isinstance(fatal, TransferWorkerError)
