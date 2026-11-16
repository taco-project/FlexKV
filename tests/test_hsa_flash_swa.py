"""Flash CP sharding and independent SWA plans share one layer completion fence."""
import os
import select
import threading

import pytest
import torch

from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister
from flexkv.transfer.hsa_layerwise import HsaLayerwiseBackend

pytestmark = pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(),
                                reason='requires an accessible ROCm GPU')


def make_pool(ranks, layers, blocks, widths, *, layer_first=False):
    rank_stride = 16384
    block_stride = rank_stride * ranks
    offsets = [i * 4096 for i in range(len(widths))]
    if layer_first:
        assert len(widths) == 1
        rank_stride = widths[0]
        block_stride = ranks * widths[0]
    layer_strides = [blocks * block_stride if layer_first else width for width in widths]
    size = blocks * block_stride * (layers if layer_first else 1)
    host = (torch.arange(size, dtype=torch.int64) % 251).to(torch.uint8)
    gpu = [[[torch.full((blocks, width), 0xA5, dtype=torch.uint8, device=f'cuda:{rank}')
             for _ in range(layers)] for rank in range(ranks)] for width in widths]
    tables = dict(gpu_blocks_per_group_tensors=gpu,
        group_num_layers=[layers] * len(widths),
        layer_members=[[(gi, li) for gi in range(len(widths))] for li in range(layers)],
        group_gpu_chunk_sizes=[w for w in widths for _ in range(ranks)],
        group_gpu_block_strides=[w for w in widths for _ in range(ranks)],
        group_cpu_block_strides=[block_stride] * len(widths),
        group_cpu_tp_strides=[rank_stride] * len(widths),
        group_cpu_offset_bytes=offsets, group_h2d_cpu_layer_strides=layer_strides)
    for rank in range(ranks):
        torch.cuda.synchronize(rank)
    cudaHostRegister(host, align_bytes=block_stride)
    return host, gpu, tables


@pytest.mark.parametrize('ranks', [1, 4])
@pytest.mark.parametrize('swa_multi_group', [False, True])
@pytest.mark.parametrize('main_segments', [2, 32])
def test_hsa_cp_shards_main_indexer_and_swa_visible_at_each_layer(monkeypatch, ranks, swa_multi_group, main_segments):
    if torch.cuda.device_count() < ranks:
        pytest.skip('not enough GPUs')
    monkeypatch.setenv('FLEXKV_CUDAHOST_CHUNK_SIZE_GB', '0.0009765625')
    layers, blocks = 6, 12 if main_segments == 2 else 80
    main = make_pool(ranks, layers, blocks, [128, 64, 16])
    swa = make_pool(ranks, layers, blocks, [64, 16] if swa_multi_group else [64],
                    layer_first=not swa_multi_group)
    fds = [os.eventfd(0, os.EFD_NONBLOCK | os.EFD_SEMAPHORE) for _ in range(2 * ranks * layers)]
    backend = HsaLayerwiseBackend(main[0], main[2], torch.tensor(fds, dtype=torch.int32),
        ranks, layers, segment_threshold=max(8, main_segments), timeout_ms=30000,
        kv_shared_across_ranks_mode='sharded', swa_pool=(swa[0], swa[2]))
    src, dst = (torch.tensor([1, 2, 4]), torch.tensor([2, 3, 6])) if main_segments == 2 else (
        torch.arange(1, 65, 2), torch.arange(2, 66, 2))
    swa_src, swa_dst = torch.tensor([3]), torch.tensor([7])
    try:
        for counter in [0, 1, 0]:
            # Host rank padding deliberately contains different bytes. Match
            # single-head CE semantics: every CP rank reads the canonical view;
            # a mistaken rank offset must fail even if local rank 0 passes.
            main[0].add_(1)
            swa[0].add_(2)
            errors = []
            def consume(counter=counter, errors=errors):
                try:
                    for layer in range(layers):
                        for rank in range(ranks):
                            fd = fds[(counter * ranks + rank) * layers + layer]
                            assert select.select([fd], [], [], 10)[0]
                            assert os.eventfd_read(fd) == 1
                        for pool, source, destination in [(main, src, dst), (swa, swa_src, swa_dst)]:
                            host, groups, tables = pool
                            for gi, tensors in enumerate(groups):
                                width = tables['group_gpu_chunk_sizes'][gi * ranks]
                                for rank in range(ranks):
                                    expected = torch.full((blocks, width), 0xA5, dtype=torch.uint8)
                                    for s, d in zip(source.tolist(), destination.tolist()):
                                        start = (tables['group_cpu_offset_bytes'][gi]
                                            # Single-head CP reads canonical rank-0 CPU bytes.
                                            + layer * tables['group_h2d_cpu_layer_strides'][gi]
                                            + s * tables['group_cpu_block_strides'][gi])
                                        expected[d] = host[start:start + width]
                                    assert torch.equal(tensors[rank][layer].cpu(), expected)
                except BaseException as error:
                    errors.append(error)
            reader = threading.Thread(target=consume)
            reader.start()
            assert backend.transfer(src, dst, counter, swa_src=swa_src, swa_dst=swa_dst)
            reader.join(timeout=15)
            assert not reader.is_alive() and not errors, errors
            assert backend.last_result['backend'] == 'hsa_layerwise'
            for fd in fds:
                with pytest.raises(BlockingIOError):
                    os.eventfd_read(fd)
    finally:
        backend.close()
        for pool in [main, swa]:
            cudaHostUnregister(pool[0])
        for fd in fds:
            os.close(fd)


def test_hsa_validates_entire_swa_plan_before_submitting_main(monkeypatch):
    monkeypatch.setenv('FLEXKV_CUDAHOST_CHUNK_SIZE_GB', '0')
    main = make_pool(1, 2, 8, [128])
    swa = make_pool(1, 2, 8, [64], layer_first=True)
    backend = HsaLayerwiseBackend(main[0], main[2], torch.empty(0, dtype=torch.int32),
        1, 2, segment_threshold=1, timeout_ms=30000,
        kv_shared_across_ranks_mode='sharded', swa_pool=(swa[0], swa[2]))
    try:
        # Main is a supported single rectangle, but fragmented SWA falls back.
        assert not backend.transfer(torch.tensor([1]), torch.tensor([2]), 0,
            swa_src=torch.tensor([1, 3]), swa_dst=torch.tensor([2, 4]))
        assert backend.last_result['backend'] == 'hip_layerwise'
        for pool in [main, swa]:
            for tensor in pool[1][0][0]:
                assert bool((tensor == 0xA5).all())
    finally:
        backend.close()
        for pool in [main, swa]:
            cudaHostUnregister(pool[0])
