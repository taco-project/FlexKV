"""Optional cuFile regression for a group between two untouched SSD ranges."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from flexkv.transfer.workers.gds import TPGDSTransferThreadGroup

pytestmark = pytest.mark.e2e


def test_gds_group_io():
    root = os.getenv("FLEXKV_TEST_SSD_CACHE_DIRS", "").split(";")[0].strip()
    if not root or TPGDSTransferThreadGroup is None or not torch.cuda.is_available():
        pytest.skip("requires FLEXKV_TEST_SSD_CACHE_DIRS, GDS and CUDA")

    # Block 1 has a 4 KiB prefix, our two 4 KiB layers, and 4 KiB of padding.
    page = 4096
    block = 4 * page
    start = block + page
    with TemporaryDirectory(dir=root) as directory:
        path = Path(directory) / "groups.bin"
        expected = bytearray(b"\x55" * (3 * block))
        expected[start : start + 2 * page] = b"\x22" * (2 * page)
        path.write_bytes(expected)
        gpu = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        group = TPGDSTransferThreadGroup(
            num_gpus=1,
            gpu_block_ptrs_flat=[gpu.data_ptr()],
            num_tensors_per_gpu=1,
            ssd_files={0: [str(path)]},
            num_layers=2,
            gpu_kv_strides_in_bytes=[page],
            gpu_block_strides_in_bytes=[2 * page],
            gpu_layer_strides_in_bytes=[page],
            gpu_chunk_sizes_in_bytes=[page],
            gpu_device_ids=[gpu.device.index],
        )

        def transfer(thread_group, read, offset=page):
            thread_group.tp_group_transfer(
                gpu_block_id_tensor=torch.tensor([0]),
                ssd_block_id_tensor=torch.tensor([1]),
                ssd_layer_stride_in_bytes=page,
                ssd_kv_stride_in_bytes=page,
                ssd_block_stride_in_bytes=block,
                ssd_tp_stride_in_bytes=block,
                num_blocks_per_file=3,
                is_read=read,
                layer_id=0,
                layer_granularity=2,
                kv_dim=1,
                ssd_group_offset_in_bytes=offset,
                ssd_group_size_in_bytes=2 * page,
            )

        transfer(group, True)
        assert (gpu == 0x22).all().item()
        gpu.fill_(0x33)
        torch.cuda.synchronize()
        transfer(group, False)
        expected[start : start + 2 * page] = b"\x33" * (2 * page)
        with pytest.raises(ValueError, match="rank slot"):
            transfer(group, False, offset=3 * page)
        del group
        assert path.read_bytes() == expected
