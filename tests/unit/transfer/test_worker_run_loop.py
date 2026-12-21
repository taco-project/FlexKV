"""TransferWorkerBase.run edges (b64d82f): an EOF while draining must not drop
the batch already received, and a drained shutdown sentinel must not call the
subclass shutdown -- _worker_process does that once, in its finally."""
import types

from flexkv.common.transfer import TransferType
from flexkv.transfer.workers import runtime


class _Pipe:
    """Hands out ``items``; once empty a blocking poll raises EOF, and a
    non-blocking one reports data (that recv then fails on) or nothing."""

    def __init__(self, items, eof_on_nonblocking_poll):
        self.items = list(items)
        self.eof_now = eof_on_nonblocking_poll

    def poll(self, timeout=0):
        if self.items:
            return True
        if not timeout:
            return self.eof_now
        raise EOFError

    def recv(self):
        if not self.items:
            raise EOFError
        return self.items.pop(0)


def _op(op_id):
    return types.SimpleNamespace(transfer_op_id=op_id, transfer_graph_id=0,
                                 transfer_type=TransferType.H2D, valid_block_num=1)


def _run(monkeypatch, items, eof_on_nonblocking_poll):
    monkeypatch.setattr(runtime.trace, "build_worker_metrics", lambda *a, **k: {"m": 1})
    launched, shutdowns, finished = [], [], []
    worker = types.SimpleNamespace(
        worker_id=0, transfer_conn=_Pipe(items, eof_on_nonblocking_poll),
        finished_ops_queue=types.SimpleNamespace(put=finished.append), kv_dim=2,
        _trace_bytes_per_block=lambda: 1,
        launch_transfer=lambda op: launched.append(op.transfer_op_id) or True,
        shutdown=lambda: shutdowns.append(True))
    runtime.TransferWorkerBase.run(worker)
    return launched, shutdowns, finished


def test_eof_during_drain_runs_received_batch(monkeypatch):
    launched, shutdowns, finished = _run(monkeypatch, [_op(1), _op(2)], True)
    assert launched == [1, 2]
    assert finished == [(1, True, {"m": 1}), (2, True, {"m": 1})]
    assert shutdowns == []


def test_drained_sentinel_defers_shutdown_to_worker_process(monkeypatch):
    launched, shutdowns, finished = _run(monkeypatch, [_op(1), _op(2), None], False)
    assert launched == [1, 2]
    assert finished == [(1, True, {"m": 1}), (2, True, {"m": 1})]
    assert shutdowns == []
