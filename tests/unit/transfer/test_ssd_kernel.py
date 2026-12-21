"""transfer_kv_blocks_ssd byte correctness, CPU <-> SSD file (no GPU).

Write CPU blocks ``src`` to SSD blocks ``ssd``, zero the CPU, read the SSD
blocks back into different CPU blocks ``dst``: every (layer, kv) chunk must
land intact, for both CPU layouts, both I/O engines (threads / io_uring) and
both I/O strategies (FLEXKV_SSD_IO_OPT off = fragmented, on = bf one-shot /
lf layer-major).  Cases are a pairwise cover, not the full product.
"""
import os

import pytest
import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType

c_ext = pytest.importorskip("flexkv.c_ext")

DTYPE = torch.float16
ES = DTYPE.itemsize
# (layers, blocks, tokens_per_block, kv heads, head_dim, kv_dim)
SHAPES = {"mla": (4, 8, 16, 1, 512, 1), "mla-kvsep": (16, 16, 16, 1, 512, 2),
          "mha": (16, 16, 16, 8, 128, 2), "mha-packed": (4, 8, 16, 8, 128, 1),
          "tpb1": (2, 4, 1, 8, 128, 2)}
CASES = [  # shape, layout, threads, io_opt, iouring entries, remap
    ("mla", "LAYERFIRST", 1, False, 0, False),
    ("mla", "BLOCKFIRST", 4, True, 512, True),
    ("mla-kvsep", "LAYERFIRST", 4, True, 0, True),
    ("mla-kvsep", "BLOCKFIRST", 1, False, 512, False),
    ("mha", "LAYERFIRST", 4, False, 512, True),
    ("mha", "BLOCKFIRST", 1, True, 0, True),
    ("mha-packed", "LAYERFIRST", 1, True, 512, False),
    ("mha-packed", "BLOCKFIRST", 4, False, 0, True),
    ("tpb1", "LAYERFIRST", 4, True, 512, True),
    ("tpb1", "BLOCKFIRST", 1, False, 0, False),
]


def _host(numel, hugepage):
    if not hugepage:
        return torch.zeros(numel, dtype=DTYPE)
    from flexkv.storage.allocator import DEFAULT_HUGE_PAGE_SIZE, alloc_hugepage_tensor
    try:
        return alloc_hugepage_tensor(numel, DTYPE, DEFAULT_HUGE_PAGE_SIZE).zero_()
    except Exception as e:  # no hugepages reserved on this host
        pytest.skip(f"hugepage allocation failed: {e}")


def _roundtrip(tmp_path, shape, layout_name, threads, io_opt, iouring, remap, hugepage=False):
    layers, blocks, tpb, heads, dim, kv_dim = SHAPES[shape]
    layout = KVCacheLayout(type=KVCacheLayoutType[layout_name], num_layer=layers,
                           num_block=blocks, tokens_per_block=tpb, num_head=heads,
                           head_size=dim, kv_dim=kv_dim, num_kv_heads=heads)
    flat = _host(layout.get_total_elements(), hugepage)
    cpu = flat.view(tuple(layout.kv_shape))
    cpu.view(torch.int16).copy_(torch.randint(-2**15, 2**15 - 1, cpu.shape, dtype=torch.int16))
    orig = cpu.clone()
    path = tmp_path / "ssd.bin"
    with open(path, "wb") as f:
        os.truncate(f.fileno(), layout.get_total_elements() * ES)
    gen = torch.Generator().manual_seed(0)
    if remap:
        src, ssd, dst = (torch.randperm(blocks, generator=gen)[:blocks // 2] for _ in range(3))
    else:
        src = ssd = dst = torch.arange(blocks)
    kw = dict(ioctx=c_ext.SSDIOCTX({0: [str(path)]}, 1, iouring, 0),
              cpu_layer_id_list=torch.arange(layers, dtype=torch.int32),
              cpu_tensor_ptr=cpu.data_ptr(), ssd_block_ids=ssd,
              cpu_layer_stride_in_bytes=layout.get_layer_stride() * ES,
              cpu_kv_stride_in_bytes=layout.get_kv_stride() * ES,
              ssd_layer_stride_in_bytes=layout.get_layer_stride() * ES,
              ssd_kv_stride_in_bytes=layout.get_kv_stride() * ES,
              chunk_size_in_bytes=layout.get_chunk_size() * ES,
              block_stride_in_bytes=layout.get_block_stride() * ES,
              num_blocks_per_file=blocks, round_robin=1, num_threads_per_device=threads,
              kv_dim=kv_dim, ssd_io_opt=io_opt)
    c_ext.transfer_kv_blocks_ssd(cpu_block_ids=src, is_read=False, **kw)
    cpu.zero_()
    c_ext.transfer_kv_blocks_ssd(cpu_block_ids=dst, is_read=True, **kw)

    def block(t, i):  # every (layer, kv) chunk of block i
        return t[:, :, i] if layout_name == "LAYERFIRST" else t[i]
    for s, d in zip(src.tolist(), dst.tolist()):
        assert torch.equal(block(cpu, d).view(torch.int16), block(orig, s).view(torch.int16))
    if hugepage:
        from flexkv.storage.allocator import free_hugepage_tensor
        free_hugepage_tensor(flat)


@pytest.mark.parametrize("shape,layout,threads,io_opt,iouring,remap", CASES)
def test_ssd_roundtrip(tmp_path, shape, layout, threads, io_opt, iouring, remap):
    _roundtrip(tmp_path, shape, layout, threads, io_opt, iouring, remap)


def test_ssd_read_into_hugepage_host_buffer(tmp_path):
    _roundtrip(tmp_path, "mha", "LAYERFIRST", 1, False, 0, True, hugepage=True)
