"""Mooncake KV ops drained together share one batch_get."""

from types import SimpleNamespace as NS

import pytest

from flexkv.common.transfer import TransferType
from flexkv.transfer.worker import iter_mooncake_transfer_items


def _op(transfer_type, hashes, swa=None, **kwargs):
    return NS(
        transfer_type=transfer_type,
        mooncake_store_block_hashes=hashes,
        mooncake_store_swa_block_hashes=swa,
        **kwargs,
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


def test_disjoint_interleaved_mooncake_kv_groups_reads_first():
    puts = [_op(TransferType.H2REMOTE, [i], src_block_ids=[i]) for i in (1, 2)]
    gets = [_op(TransferType.REMOTE2H, [i], dst_block_ids=[i]) for i in (3, 4)]
    batch = [puts[0], gets[0], puts[1], gets[1]]
    assert iter_mooncake_transfer_items(batch, merge_kv=True) == [gets, puts]


@pytest.mark.parametrize(
    "fence",
    [
        {"type": "control"},
        _op(TransferType.REMOTE2H, ["swa-kv"], swa=["tail"]),
        _op(TransferType.REMOTE2H, None),
    ],
)
def test_mooncake_read_priority_stops_at_ordering_fences(fence):
    put_a = _op(TransferType.H2REMOTE, ["a"])
    get_a = _op(TransferType.REMOTE2H, ["b"])
    put_b = _op(TransferType.H2REMOTE, ["c"])
    get_b = _op(TransferType.REMOTE2H, ["d"])
    batch = [put_a, get_a, fence, put_b, get_b]
    assert iter_mooncake_transfer_items(batch, merge_kv=True) == [
        get_a, put_a, fence, get_b, put_b,
    ]


@pytest.mark.parametrize("get_hash, destination", [("a", 2), ("b", 1)])
def test_mooncake_read_priority_preserves_overlapping_key_or_local_buffer(get_hash, destination):
    put = _op(TransferType.H2REMOTE, ["a"], src_block_ids=[1])
    get = _op(TransferType.REMOTE2H, [get_hash], dst_block_ids=[destination])
    assert iter_mooncake_transfer_items([put, get], merge_kv=True) == [put, get]
    other_put = _op(TransferType.H2REMOTE, ["c"], src_block_ids=[3])
    assert iter_mooncake_transfer_items([put, other_put, get], merge_kv=True) == [
        [put, other_put], get,
    ]
