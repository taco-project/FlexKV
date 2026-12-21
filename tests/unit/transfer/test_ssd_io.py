"""SSD tier I/O: file reservation (#341), contiguous-run planning and real
pread through SSDIOCTX (#309)."""
import os

import numpy as np
import pytest
import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.storage.allocator import SSDAllocator
from flexkv.transfer.ssd_runs import partition_contiguous_ssd_runs_np


def test_ssd_file_is_reserved_and_reused(tmp_path):
    path, size = str(tmp_path / "flexkv_ssd_cache_0_0.bin"), 8 << 20
    SSDAllocator._create_file(path, size)
    st = os.stat(path)
    assert st.st_size == size and st.st_blocks * 512 >= size  # not sparse
    with open(path, "r+b") as f:
        f.seek(size // 2)
        f.write(b"kept")
    SSDAllocator._create_file(path, size)  # restart, same size: content kept
    with open(path, "rb") as f:
        f.seek(size // 2)
        assert f.read(4) == b"kept"
    SSDAllocator._create_file(path, 2 * size)
    st = os.stat(path)
    assert st.st_size == 2 * size and st.st_blocks * 512 >= 2 * size


@pytest.mark.parametrize("ssd,cpu,files,expected_ssd,expected_cpu", [
    ((), (), 1, [], []),
    ((7,), (3,), 1, [[7]], [[3]]),
    (tuple(range(64)) + tuple(range(100, 164)), tuple(range(64)) + tuple(range(200, 264)), 1,
     [list(range(64)), list(range(100, 164))], [list(range(64)), list(range(200, 264))]),
    ((0, 100, 1, 101, 2, 102), (10, 20, 11, 21, 12, 22), 1,
     [[0, 1, 2], [100, 101, 102]], [[10, 11, 12], [20, 21, 22]]),
    ((0, 1, 2, 10, 11), (0, 1, 2, 3, 4), 1, [[0, 1, 2], [10, 11]], [[0, 1, 2], [3, 4]]),
    ((0, 1, 2, 4), (10, 11, 12, 13), 2, [[0, 2, 4], [1]], [[10, 12, 13], [11]]),
], ids=["empty", "single", "two-users", "interleaved", "gap", "two-files"])
def test_partition_contiguous_ssd_runs(ssd, cpu, files, expected_ssd, expected_cpu):
    runs = partition_contiguous_ssd_runs_np(ssd, cpu, files)
    assert [s.tolist() for _, s in runs] == expected_ssd
    assert [c.tolist() for c, _ in runs] == expected_cpu


def test_partition_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        partition_contiguous_ssd_runs_np(np.arange(2), np.arange(1))


def _worker(path, layout, cpu, num_kv_heads=1, tp_group_size=1):
    c_ext = pytest.importorskip("flexkv.c_ext")
    from flexkv.transfer.workers.cpu_ssd import CPUSSDDiskTransferWorker

    worker = CPUSSDDiskTransferWorker.__new__(CPUSSDDiskTransferWorker)
    worker.ioctx = c_ext.SSDIOCTX({0: [str(path)]}, 1, 512, 0)
    worker.cpu_layer_ptrs = torch.tensor([cpu.data_ptr()])
    worker.has_multi_group = False
    worker.cpu_layout_type = layout.type
    worker.num_layers = layout.num_layer
    worker.num_kv_heads = num_kv_heads
    worker.tp_group_size = tp_group_size
    worker.kv_dim = layout.kv_dim
    worker.num_blocks_per_file = layout.num_block
    worker.round_robin = 1
    worker.cpu_layer_stride_in_bytes = worker.ssd_layer_stride_in_bytes = layout.get_layer_stride()
    worker.cpu_kv_stride_in_bytes = worker.ssd_kv_stride_in_bytes = layout.get_kv_stride()
    worker.chunk_size_in_bytes = layout.get_chunk_size()
    worker.block_stride_in_bytes = layout.get_block_stride()
    return worker


@pytest.mark.parametrize("tp,heads,kv_dim,span", [
    (1, 1, 1, (0, 4)), (2, 8, 2, (1, 3)), (4, 8, 1, (0, 1)), (4, 1, 2, (1, 3)),
])
def test_blockfirst_layer_restore_touches_only_requested_bytes(tmp_path, tp, heads, kv_dim, span):
    num_blocks, num_layers = 6, 4
    ranks = tp if heads > 1 else 1
    layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=num_layers,
                           num_block=num_blocks, tokens_per_block=4, num_head=heads,
                           head_size=16, kv_dim=kv_dim, num_kv_heads=heads)
    shape = (num_blocks, ranks, num_layers, kv_dim, 4, heads // ranks, 16)
    source = torch.arange(num_blocks * ranks * num_layers * kv_dim, dtype=torch.uint8)
    source = source.reshape(*shape[:4], 1, 1, 1).expand(shape).contiguous()
    destination = torch.full(shape, 255, dtype=torch.uint8)
    path = tmp_path / "cache.bin"
    path.write_bytes(source.numpy().tobytes())
    worker = _worker(path, layout, destination, heads, tp)
    src_ids, dst_ids = torch.tensor([4, 1]), torch.tensor([2, 5])
    start, end = span
    expected = destination.clone()
    expected[dst_ids, :, start:end] = source[src_ids, :, start:end]
    worker._issue_ssd_transfer(dst_ids, src_ids, True, start, end, num_threads=1)
    assert torch.equal(destination, expected)
