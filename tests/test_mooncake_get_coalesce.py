"""Mooncake KV ops drained together share one batch_get."""

from types import SimpleNamespace as NS

from flexkv.common.transfer import TransferType
from flexkv.transfer.worker import iter_mooncake_transfer_items


def _op(transfer_type, hashes, swa=None):
    return NS(
        transfer_type=transfer_type,
        mooncake_store_block_hashes=hashes,
        mooncake_store_swa_block_hashes=swa,
    )


def test_consecutive_remote_reads_merge_and_writes_stay_separate():
    read_a = _op(TransferType.REMOTE2H, ["a"])
    read_b = _op(TransferType.REMOTE2H, ["b"])
    write = _op(TransferType.H2REMOTE, ["c"])
    swa = _op(TransferType.REMOTE2H, None, swa=["tail"])
    control = {"type": "control"}
    items = iter_mooncake_transfer_items(
        [read_a, read_b, write, swa, control, read_a], merge_kv=True
    )
    assert items[0] == [read_a, read_b]
    assert items[1] is write
    assert items[2] is swa
    assert items[3] is control
    assert items[4] is read_a


def test_preprocess_failure_reports_every_dequeued_op():
    from flexkv.transfer.worker import MooncakeStoreTransferWorker

    ops = [
        NS(transfer_op_id=i, src_block_ids=[i], transfer_type=TransferType.REMOTE2H)
        for i in range(3)
    ]
    emitted = []

    def preprocess(op):
        if op.transfer_op_id == 1:
            raise RuntimeError("preprocess failed")
        return [1], [4], ["k"]

    worker = NS(
        _preprocess_kv=preprocess,
        _transfer_impl=lambda *args: (_ for _ in ()).throw(AssertionError("no transfer")),
        _emit_transfer_result=lambda op, status, start: emitted.append(
            (op.transfer_op_id, status.block_results)
        ),
    )
    MooncakeStoreTransferWorker._run_merged_mooncake_kv(worker, ops)
    assert [item[0] for item in emitted] == [0, 1, 2]
    assert [item[1] for item in emitted] == [(False,), (False,), (False,)]


def test_swa_worker_does_not_merge_kv_ops():
    read_a = _op(TransferType.REMOTE2H, ["a"])
    read_b = _op(TransferType.REMOTE2H, ["b"])
    items = iter_mooncake_transfer_items([read_a, read_b], merge_kv=False)
    assert items == [read_a, read_b]
