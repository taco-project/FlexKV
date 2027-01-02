"""Native GDS must address one group's bytes within a TP rank's SSD slot."""

from unittest.mock import Mock

import pytest
import torch

from flexkv.common import storage
from flexkv.common.config import LayerGroupSpec
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferType
from flexkv.transfer.workers import gds

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("direction", [TransferType.DISK2D, TransferType.D2DISK])
@pytest.mark.parametrize(
    "ranks,heads,grouped,alignment,expected_block",
    [
        (1, 1, True, 1, 615168),  # Main + compressed indexer, no padding.
        (2, 1, True, 4096, 618496),  # Shared MLA.
        (2, 2, True, 4096, 1232896),  # Two sharded slots, padded as one block.
        (2, 2, False, 4096, 1179648),  # One typed identity group.
    ],
)
def test_gds_group_ranges(monkeypatch, direction, ranks, heads, grouped, alignment, expected_block):
    # Both groups have one local head, even in the sharded case.
    groups = [
        LayerGroupSpec(8, 1, 576, list(range(8)), dtype=torch.bfloat16),
        LayerGroupSpec(3, 1, 8448, [0, 3, 7], dtype=torch.uint8, compress_ratio=64),
    ]
    if not grouped:
        # A single identity group can use a typed SSD layout with element strides.
        groups = groups[:1]
    monkeypatch.setattr(storage, "HOST_BLOCK_ALIGN", alignment)
    layout = KVCacheLayout(
        KVCacheLayoutType.BLOCKFIRST, 8, 16, 64, heads, 576, kv_dim=1,
        num_kv_heads=heads, layer_groups=groups if grouped else None, tp_size=heads,
    )
    # Exercise the real region compiler and worker without CUDA or cuFile.
    transfers = [Mock() for _ in groups]
    monkeypatch.setattr(gds, "TPGDSTransferThreadGroup", Mock(side_effect=transfers))
    worker = gds.GDSTransferWorker.__new__(gds.GDSTransferWorker)
    worker.num_gpus = worker.tp_group_size = ranks
    worker.has_multi_group = True
    worker.kv_dim, worker.num_kv_heads = 1, heads
    worker.dtype = torch.uint8 if grouped else torch.bfloat16
    worker.num_blocks_per_file = 16
    worker.gpu_blocks = [[torch.empty(1)] for _ in range(ranks)]
    gpu_layouts = [
        [KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, g.num_layers, 2,
                       64 // g.compress_ratio, 1, g.head_size, kv_dim=1, num_kv_heads=heads)] * ranks
        for g in groups
    ]
    handles = [[[Mock()] for _ in range(ranks)] for _ in groups]
    for group in handles:
        for rank, (handle,) in enumerate(group):
            handle.get_tensor.return_value = worker.gpu_blocks[rank][0]
    worker._init_multi_group_gds(gpu_layouts[0], layout, groups, handles, gpu_layouts, {0: ["unused"]})

    gpu_ids, ssd_ids = torch.tensor([0, 1]), torch.tensor([7, 9])
    read = direction == TransferType.DISK2D
    src, dst = (ssd_ids, gpu_ids) if read else (gpu_ids, ssd_ids)
    worker._transfer_impl(src, dst, direction)

    # Each group occupies its own span. Neither transfer includes rank padding.
    expected = [(8, 64 * 576 * 2, 0), (3, 8448, 589824)]
    rank_stride = expected_block // ranks if heads > 1 else expected_block
    for i, transfer in enumerate(transfers):
        layers, chunk, offset = expected[i]
        transfer.tp_group_transfer.assert_called_once_with(
            gpu_ids, ssd_ids, chunk, chunk, expected_block, rank_stride,
            16, read, 0, layers, 1, heads,
            ssd_group_offset_in_bytes=offset,
            ssd_group_size_in_bytes=layers * chunk,
        )
