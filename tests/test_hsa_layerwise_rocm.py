"""ROCm byte/visibility/lifecycle tests for the integrated HSA backend."""
import os
import threading

import pytest
import torch

from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister
from flexkv.transfer.hsa_layerwise import HsaLayerwiseBackend

pytestmark = pytest.mark.skipif(not torch.version.hip, reason='requires ROCm')


def make_backend(monkeypatch, ranks, chunk_gib):
    monkeypatch.setenv('FLEXKV_CUDAHOST_CHUNK_SIZE_GB', chunk_gib)
    blocks, layers, stride = 24, 6, 65536
    host = (torch.arange(blocks * stride, dtype=torch.int64) % 251).to(torch.uint8)
    widths, offsets = [128, 64], [256, 4096]
    gpu = []
    for gi, width in enumerate(widths):
        gpu.append([[torch.full((blocks * width if li % ranks == rank else 0,), 37,
                                dtype=torch.uint8, device=f'cuda:{rank}')
                     for li in range(layers)] for rank in range(ranks)])
    for rank in range(ranks):
        torch.cuda.synchronize(rank)
    tables = dict(gpu_blocks_per_group_tensors=gpu,
        group_num_layers=[layers] * 2,
        layer_members=[[(0, li), (1, li)] for li in range(layers)],
        group_gpu_chunk_sizes=[w for w in widths for _ in range(ranks)],
        group_gpu_block_strides=[w for w in widths for _ in range(ranks)],
        group_cpu_block_strides=[stride] * 2,
        group_cpu_offset_bytes=offsets, group_h2d_cpu_layer_strides=[128, 64])
    # Two independently owned counters catch stale completion/signal reuse.
    fds = [os.eventfd(0, os.EFD_NONBLOCK | os.EFD_SEMAPHORE)
           for _ in range(2 * ranks * layers)]
    torch.cuda.set_device(0)
    cudaHostRegister(host, align_bytes=stride)
    backend = HsaLayerwiseBackend(host, tables, torch.tensor(fds, dtype=torch.int32),
        ranks, layers, segment_threshold=8, timeout_ms=30000)
    return backend, host, gpu, fds, widths, offsets, blocks, layers, stride


@pytest.mark.parametrize('ranks', [1, 4])
@pytest.mark.parametrize('chunk_gib', ['0', '0.0009765625'])
def test_hsa_multi_group_bytes_layer_visibility_and_counter_reuse(monkeypatch, ranks, chunk_gib):
    if torch.cuda.device_count() < ranks:
        pytest.skip('not enough visible GPUs')
    b, host, gpu, fds, widths, offsets, blocks, layers, stride = make_backend(monkeypatch, ranks, chunk_gib)
    original = host.clone()
    src = torch.tensor(list(range(1, 20)), dtype=torch.int64)
    dst = torch.tensor(list(range(3, 22)), dtype=torch.int64)
    try:
        # Five repeated operations alternate counters and reuse native signals.
        for iteration in range(5):
            # Different bytes each time expose stale signals/notifications.
            host.add_(1)
            original = host.clone()
            counter = iteration % 2
            errors = []
            def consume():
                try:
                    import select
                    for layer in range(layers):
                        for rank in range(ranks):
                            fd = fds[(counter * ranks + rank) * layers + layer]
                            assert select.select([fd], [], [], 10)[0]
                            assert os.eventfd_read(fd) == 1
                        # Read as soon as this layer's eventfd arrives, while
                        # later layers may still be copying. No HSA-wide sync.
                        for gi, width in enumerate(widths):
                            rank = layer % ranks
                            actual = gpu[gi][rank][layer].cpu().reshape(blocks, width)
                            expected = torch.full_like(actual, 37)
                            for s, d in zip(src.tolist(), dst.tolist()):
                                start = offsets[gi] + layer * width + s * stride
                                expected[d] = original[start:start + width]
                            assert torch.equal(actual, expected)
                except BaseException as e:
                    errors.append(e)
            reader = threading.Thread(target=consume)
            reader.start()
            assert b.transfer(src, dst, counter)
            reader.join(timeout=15)
            assert not reader.is_alive() and not errors, errors
            assert b.last_result['backend'] == 'hsa_layerwise'
            assert b.last_result['bytes'] == src.numel() * layers * sum(widths)
            assert all(b.last_result['ready_ns'])
            for fd in fds:
                with pytest.raises(BlockingIOError):
                    os.eventfd_read(fd)
            assert torch.equal(host, original)
        assert torch.equal(host, original)
        b.cancel_current()  # idle cancellation cannot poison a later request
        assert b.transfer(src, dst, 0)
    finally:
        b.close()
        b.close()  # idempotent; explicit HSA drain before host unregister
        cudaHostUnregister(host)
        for fd in fds:
            os.close(fd)
    with pytest.raises(RuntimeError, match='closed'):
        b.native.run([(1, 1, 64, 64, 64, 1, 0, 0)], [-1] * ranks, 1, 100)


def test_hsa_fragmentation_and_bad_ids_never_submit(monkeypatch):
    b, host, gpu, fds, *_ = make_backend(monkeypatch, 1, '0')
    try:
        src = torch.arange(18, dtype=torch.int64)
        dst = torch.tensor(list(range(0, 18, 2)) + list(range(1, 18, 2)), dtype=torch.int64)
        assert not b.transfer(src, dst, 0)
        assert b.last_result['reason'] == 'fragmentation_threshold'
        with pytest.raises(ValueError, match='allocation'):
            b.transfer(torch.tensor([24]), torch.tensor([0]), 0)
        with pytest.raises(ValueError, match='counter_id'):
            b.transfer(torch.tensor([0]), torch.tensor([0]), 2)
        for group in gpu:
            for row in group:
                for t in row:
                    assert torch.all(t == 37)
        for fd in fds:
            with pytest.raises(BlockingIOError): os.eventfd_read(fd)
    finally:
        b.close()
        cudaHostUnregister(host)
        for fd in fds: os.close(fd)
