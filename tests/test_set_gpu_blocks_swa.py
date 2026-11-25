"""set_gpu_blocks must not overwrite SWA ops with main-KV slot_mapping slices."""
import numpy as np
import pytest

from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType


def test_full_gpu_rebinding_retains_prepopulated_swa_h2d():
    graph = TransferOpGraph()
    main_h2d = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([10, 11], dtype=np.int64),
        dst_block_ids=np.array([0, 0], dtype=np.int64),
    )
    swa_h2d = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([200], dtype=np.int64),
        dst_block_ids=np.array([42], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(main_h2d)
    graph.add_transfer_op(swa_h2d)

    # Main KV slots 100..104; only first two used for main H2D.
    graph.set_gpu_blocks(np.array([100, 101, 102, 103, 104], dtype=np.int64))

    assert np.array_equal(main_h2d.dst_block_ids, np.array([100, 101], dtype=np.int64))
    # SWA dst must stay as built in the graph, not gpu_blocks[:1] == 100.
    assert np.array_equal(swa_h2d.dst_block_ids, np.array([42], dtype=np.int64))

    graph.set_full_gpu_blocks(np.array([110, 111], dtype=np.int64))
    assert main_h2d.dst_block_ids.tolist() == [110, 111]
    assert swa_h2d.dst_block_ids.tolist() == [42]


@pytest.mark.parametrize("transfer_type", [TransferType.H2D, TransferType.D2H])
@pytest.mark.parametrize("bind_swa", [False, True], ids=["placeholder", "two-step"])
def test_full_mapping_preserves_placeholder_until_explicit_swa_bind(transfer_type, bind_swa):
    graph = TransferOpGraph()
    gpu_attr, host_attr = ("dst_block_ids", "src_block_ids") if transfer_type == TransferType.H2D else (
        "src_block_ids", "dst_block_ids")
    for is_swa, host in [(False, 10), (True, 200)]:
        graph.add_transfer_op(TransferOp(
            graph_id=graph.graph_id,
            transfer_type=transfer_type,
            is_swa=is_swa,
            **{gpu_attr: np.array([0], dtype=np.int64), host_attr: np.array([host], dtype=np.int64)},
        ))
    full, swa = graph._op_map.values()

    graph.set_gpu_blocks(np.array([100], dtype=np.int64))
    assert getattr(full, gpu_attr).tolist() == [100]
    assert getattr(swa, gpu_attr).tolist() == [0]
    if bind_swa:
        graph.set_swa_gpu_blocks(np.array([9], dtype=np.int64))
        assert getattr(swa, gpu_attr).tolist() == [9]
    assert getattr(full, gpu_attr).tolist() == [100]
    assert getattr(swa, host_attr).tolist() == [200]


def test_clear_gpu_blocks_skips_swa_d2h():
    graph = TransferOpGraph()
    main_d2h = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.D2H,
        src_block_ids=np.array([50, 51], dtype=np.int64),
        dst_block_ids=np.array([10, 11], dtype=np.int64),
    )
    swa_d2h = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.D2H,
        src_block_ids=np.array([77], dtype=np.int64),
        dst_block_ids=np.array([200], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(main_d2h)
    graph.add_transfer_op(swa_d2h)

    graph.clear_gpu_blocks()

    assert main_d2h.src_block_ids.size == 0
    assert main_d2h.dst_block_ids.size == 0
    assert np.array_equal(swa_d2h.src_block_ids, np.array([77], dtype=np.int64))
    assert np.array_equal(swa_d2h.dst_block_ids, np.array([200], dtype=np.int64))


def test_set_gpu_blocks_can_fill_swa_when_explicit_mapping_provided():
    graph = TransferOpGraph()
    main_h2d = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([10, 11], dtype=np.int64),
        dst_block_ids=np.array([0, 0], dtype=np.int64),
    )
    swa_h2d = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([200, 201], dtype=np.int64),
        dst_block_ids=np.array([42, 43], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(main_h2d)
    graph.add_transfer_op(swa_h2d)

    graph.set_gpu_blocks(
        np.array([100, 101, 102, 103], dtype=np.int64),
        np.array([900, 901], dtype=np.int64),
    )

    assert np.array_equal(main_h2d.dst_block_ids, np.array([100, 101], dtype=np.int64))
    assert np.array_equal(swa_h2d.dst_block_ids, np.array([900, 901], dtype=np.int64))


def test_set_gpu_blocks_explicit_swa_mapping_consumes_per_op():
    graph = TransferOpGraph()
    first = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([10], dtype=np.int64),
        dst_block_ids=np.array([0], dtype=np.int64),
        is_swa=True,
    )
    second = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([11], dtype=np.int64),
        dst_block_ids=np.array([0], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(first)
    graph.add_transfer_op(second)

    graph.set_gpu_blocks(
        np.array([], dtype=np.int64),
        np.array([900, 901], dtype=np.int64),
    )

    assert np.array_equal(first.dst_block_ids, np.array([900], dtype=np.int64))
    assert np.array_equal(second.dst_block_ids, np.array([901], dtype=np.int64))


def test_set_swa_gpu_blocks_consumes_per_op():
    graph = TransferOpGraph()
    first = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.H2D,
        src_block_ids=np.array([10], dtype=np.int64),
        dst_block_ids=np.array([0], dtype=np.int64),
        is_swa=True,
    )
    second = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.D2H,
        src_block_ids=np.array([0], dtype=np.int64),
        dst_block_ids=np.array([11], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(first)
    graph.add_transfer_op(second)

    graph.set_swa_gpu_blocks(np.array([900, 901], dtype=np.int64))

    assert np.array_equal(first.dst_block_ids, np.array([900], dtype=np.int64))
    assert np.array_equal(second.src_block_ids, np.array([901], dtype=np.int64))


@pytest.mark.parametrize("swa_blocks", [None, [], [900, 901, 902]])
def test_gpu_binding_rejects_missing_or_inexact_swa_mapping(swa_blocks):
    graph = TransferOpGraph()
    op = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.D2H,
        src_block_ids=np.array([0, 0], dtype=np.int64),
        dst_block_ids=np.array([10, 11], dtype=np.int64),
        is_swa=True,
    )
    graph.add_transfer_op(op)
    if swa_blocks is None:
        with pytest.raises(ValueError, match="SWA GPU blocks are required"):
            graph.set_swa_gpu_blocks(None)
    else:
        mapping = np.asarray(swa_blocks, dtype=np.int64)
        with pytest.raises(ValueError, match="SWA GPU block count mismatch"):
            graph.set_gpu_blocks(np.empty(0, dtype=np.int64), mapping)
        with pytest.raises(ValueError, match="SWA GPU block count mismatch"):
            graph.set_swa_gpu_blocks(mapping)
    assert op.src_block_ids.tolist() == [0, 0]
