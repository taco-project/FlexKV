"""ROCm H2D rectangles must respect strided views and host-register boundaries."""
import os
import pytest
import torch

from flexkv import c_ext
from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister

pytestmark = pytest.mark.skipif(not torch.version.hip, reason='requires ROCm')


@pytest.mark.parametrize('kv_dim', [1, 2])
@pytest.mark.parametrize('chunk_gib', ['0', '0.001'])
@pytest.mark.parametrize('fragmented', [False, True])
def test_h2d_rectangles_preserve_bytes_and_untouched_blocks(monkeypatch, kv_dim, chunk_gib, fragmented):
    monkeypatch.setenv('FLEXKV_CUDAHOST_CHUNK_SIZE_GB', chunk_gib)
    torch.cuda.set_device(0)
    blocks, layers, width, pitch, view_offset = 18, 2, 256, 196608, 128
    cpu = (torch.arange(blocks * pitch, dtype=torch.int64) % 251).to(torch.uint8)
    original = cpu.clone()
    gpu = [torch.zeros(kv_dim * blocks * width, dtype=torch.uint8, device='cuda')
           for _ in range(layers)]
    pointers = torch.tensor([t.data_ptr() for t in gpu], dtype=torch.int64, pin_memory=True)
    # Sixteen discontinuities exceed the default segment threshold (8), so
    # the fragmented case exercises the classic fallback under the same opt-in.
    src_ids = list(range(1, 17)) if fragmented else [1, 2, 3, 4, 5, 6, 11, 12]
    dst_ids = list(range(1, 17, 2)) + list(range(2, 17, 2)) if fragmented else [2, 3, 4, 5, 6, 7, 13, 14]
    src = torch.tensor(src_ids, dtype=torch.int64, pin_memory=True)
    dst = torch.tensor(dst_ids, dtype=torch.int64, pin_memory=True)
    cudaHostRegister(cpu, align_bytes=pitch)
    try:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            c_ext.transfer_kv_blocks(
                gpu_block_id_tensor=dst, gpu_tensor_ptrs_tensor=pointers,
                gpu_kv_stride_in_bytes=blocks * width, gpu_block_stride_in_bytes=width,
                gpu_layer_stride_in_bytes=kv_dim * blocks * width,
                cpu_block_id_tensor=src, cpu_tensor=cpu[view_offset:].view(torch.int64),
                cpu_kv_stride_in_bytes=width, cpu_layer_stride_in_bytes=kv_dim * width,
                cpu_block_stride_in_bytes=pitch, chunk_size_in_bytes=width,
                start_layer_id=0, num_layers=layers, kv_dim=kv_dim,
                num_kv_heads=1, gpu_block_type=0, is_host_to_device=True,
                use_ce_transfer=True, ce_path_opt=True, ce_enable_memcpy2d=True,
                is_blockfirst=True, sync=False)
            finished = torch.cuda.Event()
            finished.record()
        finished.synchronize()
        for layer, tensor in enumerate(gpu):
            expected = torch.zeros((kv_dim, blocks, width), dtype=torch.uint8)
            for source, target in zip(src.tolist(), dst.tolist()):
                for kv in range(kv_dim):
                    begin = source * pitch + view_offset + (layer * kv_dim + kv) * width
                    expected[kv, target].copy_(original[begin:begin + width])
            assert torch.equal(tensor.cpu().reshape_as(expected), expected)
        assert torch.equal(cpu, original)
    finally:
        torch.cuda.synchronize()
        cudaHostUnregister(cpu)


@pytest.mark.skipif(os.getenv('FLEXKV_TEST_LARGE_HOST_POOL') != '1',
                    reason='explicitly enable a 2 GiB host registration test')
def test_rectangle_pool_extent_exceeds_signed_int32(monkeypatch):
    # Small copies from a large registered pool caught a hipify-induced int64
    # truncation that cannot be exposed by small-buffer round trips.
    monkeypatch.setenv('FLEXKV_CUDAHOST_CHUNK_SIZE_GB', '0.125')
    torch.cuda.set_device(0)
    pitch, width = 65536, 128
    cpu = torch.empty((1 << 31) + pitch, dtype=torch.uint8)
    cpu[:width].fill_(17)
    cpu[pitch:pitch + width].fill_(29)
    gpu = torch.zeros((2, width), dtype=torch.uint8, device='cuda')
    pointers = torch.tensor([gpu.data_ptr()], dtype=torch.int64, pin_memory=True)
    ids = torch.tensor([0, 1], dtype=torch.int64, pin_memory=True)
    cudaHostRegister(cpu, align_bytes=pitch)
    try:
        c_ext.transfer_kv_blocks(
            gpu_block_id_tensor=ids, gpu_tensor_ptrs_tensor=pointers,
            gpu_kv_stride_in_bytes=width, gpu_block_stride_in_bytes=width,
            gpu_layer_stride_in_bytes=2 * width, cpu_block_id_tensor=ids,
            cpu_tensor=cpu.view(torch.int64), cpu_kv_stride_in_bytes=width,
            cpu_layer_stride_in_bytes=width, cpu_block_stride_in_bytes=pitch,
            chunk_size_in_bytes=width, start_layer_id=0, num_layers=1, kv_dim=1,
            gpu_block_type=0, is_host_to_device=True, use_ce_transfer=True,
            ce_path_opt=True, ce_enable_memcpy2d=True, is_blockfirst=True, sync=True)
        actual = gpu.cpu()
        assert torch.all(actual[0] == 17) and torch.all(actual[1] == 29)
    finally:
        torch.cuda.synchronize()
        cudaHostUnregister(cpu)
