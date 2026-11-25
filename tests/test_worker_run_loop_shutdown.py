"""Worker run-loop shutdown/EOF regression tests.

The first-op batching regression is already fixed on upstream main. These tests
cover the two remaining edges: an EOF while draining must not discard the
already-received batch, and a drained shutdown sentinel must not call subclass
shutdown before ``_worker_process`` performs its single cleanup in ``finally``.
"""

from unittest.mock import Mock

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
    class Worker(worker_module.TransferWorkerBase):
        def __init__(self):
            self.worker_id = 0
            self.transfer_conn = pipe
            self.finished_ops_queue = _FakeQueue()

        def launch_transfer(self, transfer_op):
            launched.append(transfer_op.transfer_op_id)
            return True

        def _transfer_impl(self, *args, **kwargs):
            raise AssertionError("The run-loop test does not submit transfers")

        def shutdown(self):
            shutdowns.append(True)

    return Worker(), launched, shutdowns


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


@pytest.mark.parametrize("has_failure_pipe", [False, True])
def test_layerwise_submit_failure_wakes_owner_without_completing_op(monkeypatch, has_failure_pipe):
    from flexkv.common.transfer import TransferType
    from flexkv.transfer.worker_op import TransferWorkerError

    op = _FakeOp(17)
    op.transfer_type = TransferType.LAYERWISE
    op.src_block_ids_h2d = [0]
    worker, _, _ = _worker(_SentinelPipe([op, None]), monkeypatch)
    worker.launch_transfer = Mock(side_effect=RuntimeError("callback submission failed"))
    if has_failure_pipe:
        worker._layer_failure_writer = Mock()

    with pytest.raises(SystemExit, match="callback submission failed"):
        worker.run()

    if has_failure_pipe:
        worker._layer_failure_writer.close.assert_called_once_with()
    fatal, = worker.finished_ops_queue.items
    assert isinstance(fatal, TransferWorkerError)
    assert "callback submission failed" in str(fatal)
