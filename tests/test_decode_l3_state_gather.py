"""Joint STATE byte layout, exact checkpoint boundaries and native publication."""

import hashlib
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.external.mooncake_store_keys import PoolKind, build_keys_batch
from flexkv.integration.sglang.decode_l3_writer import (
    TAIL_PACK_MAX_FULL,
    ChunkTransfer,
    DecodeL3Writer,
    Transfer,
    _ChunkItem,
)
from flexkv.integration.sglang.dsv41_decode_l3_common import PAGE, TILE_BYTES, PageLayout

pytestmark = pytest.mark.unit


def _buffers(device):
    def rows(n, width):
        return torch.arange(n * width, device=device).view(n, width).byte()

    # Conv Q/K/V are independently sharded; draft K/V use different capacities.
    conv, k, v = rows(5, 12), rows(13, TILE_BYTES + 3), rows(12, 7)
    segments = [(conv, 0, src, i * 2, 2) for i, src in enumerate((0, 4, 8, 2, 6, 10))]
    dst = 12
    for col in range(1, 9):
        for buf in (k, v):
            segments.append((buf, col, 0, dst, buf.shape[1]))
            dst += buf.shape[1]
    return segments, conv, k, v


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_state_gather_wrap_short_and_per_object_flags(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm Triton")
    segments, conv, k, v = _buffers(device)
    layout = PageLayout.from_segments(segments)
    ids = [[4, 8, 9, 10, 11, 1, 2, 3, 4], [1, 11, 1, 0, 0, 0, 0, 0, 0]]
    rows = torch.tensor(ids, device=device)
    dst = torch.full((2, layout.size), 0xFF, dtype=torch.uint8, device=device)
    flags = torch.full((3,), 17, dtype=torch.uint8, device=device)
    layout.gather(rows, dst, flags)
    assert flags.tolist() == [1, 1, 17]
    expected = []
    for slot, *pages in ids:
        shards = conv[slot].view(3, 2, 2).transpose(0, 1).reshape(-1)
        empty = k.new_zeros(k.shape[1] + v.shape[1])
        pairs = [torch.cat((k[p], v[p])) if p else empty for p in pages]
        expected.append(torch.cat([shards, *pairs]))
    assert torch.equal(dst, torch.stack(expected))
    assert layout.reference(rows) == [hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in expected]
    rows[0, 8], rows[1, 0] = 12, 5
    layout.gather(rows, dst, flags)
    assert flags.tolist() == [0, 0, 17]
    with pytest.raises(ValueError):
        layout.gather(rows.flatten(), dst, flags)

    # The same gather keeps FULL/SWA on the original one-dimensional path.
    full = PageLayout([{"buffers": [conv, v]}])
    full_dst = torch.empty((2, full.size), dtype=torch.uint8, device=device)
    full.gather(torch.tensor([1, 4], device=device), full_dst, flags)
    assert torch.equal(full_dst, torch.cat([conv[[1, 4]], v[[1, 4]]], dim=1))
    assert flags.tolist() == [1, 1, 17]


def test_state_segments_reject_missing_columns_gaps_overlaps_and_bad_slices():
    segments, conv, *_ = _buffers("cpu")
    with pytest.raises(ValueError):
        PageLayout.from_segments(segments[:-2])
    for bad in ((conv, 0, 11, 0, 2), (conv, 0, 0, 1, 2), (conv, 0, 0, 0, 3),
                (conv[:, ::2], 0, 0, 0, 2), (conv, 9, 0, 0, 2)):
        with pytest.raises(ValueError):
            PageLayout.from_segments([bad, *segments[1:]])


def test_joint_prewarm_shapes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    instance = DecodeL3Writer.__new__(DecodeL3Writer)
    instance.gather_stream = Mock()
    instance.device = "cpu"
    instance.gpu = torch.empty((1, 32), dtype=torch.uint8)
    instance.gpu_valid = torch.empty((1, 2), dtype=torch.uint8)
    instance.full, instance.swa = Mock(size=4), Mock(size=28)
    instance.tail_kind = PoolKind.MAMBA
    instance._prewarm_kernels()
    assert instance.full.gather.call_args.args[0].shape == (1,)
    rows, _, flag = instance.swa.gather.call_args.args
    assert rows.shape == (1, 9) and rows.dtype == torch.int64 and flag.shape == (1,)


@pytest.fixture
def writer(mooncake_sdk, cpu_writer):
    segments, conv, *_ = _buffers("cpu")
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(disaggregation_ib_device="nic0"), is_hybrid_ssm=True, page_size=PAGE,
        disaggregation_mode=SimpleNamespace(value="decode"), forward_stream=None,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(PAGE, 5 * PAGE).view(1, -1)),
        token_to_kv_pool_allocator=SimpleNamespace(translate_kv_indices_for_transfer=lambda ids: ids),
    )
    instance = DecodeL3Writer(
        scheduler, None, full=PageLayout([{"buffers": [conv]}]), state=PageLayout.from_segments(segments),
        namespace="model", layout_version="custom", slots=1, pages_per_step=1,
    )
    instance.max_valid_flags = 2 * TAIL_PACK_MAX_FULL  # The CPU staging fixture omits the slot header.
    instance._execute_capture_chunk = Mock()
    try:
        yield instance
    finally:
        instance.close()


def _request():
    return SimpleNamespace(
        origin_input_ids=list(range(PAGE)), output_ids=list(range(PAGE, 4 * PAGE + 1)),
        finished_len=None, owned_kv_len=lambda: 4 * PAGE, kv=SimpleNamespace(req_pool_idx=0),
    )


def test_invalid_state_does_not_advance_prefix(writer):
    req = _request()
    writer.begin_step()
    for invalid in (None, (1, 1), (1, 1, 1), (1, 0, 2), (1, 1, -1), (1, 2, 12),
                    (5, 1, 2), (0, 1, 2), (1, 2, 3, 4), (1, 2, 3.5), (True, 1, 2)):
        writer.checkpoint(req, end=2 * PAGE, state_rows=invalid)
    writer.checkpoint(req, end=2 * PAGE + 1, state_rows=(1, 2, 3))
    req.finished_len = PAGE - 1
    writer.checkpoint(req, end=2 * PAGE, state_rows=(1, 2, 3))
    writer.finish_step()
    assert not hasattr(req, "_decode_l3_prefix")
    writer._execute_capture_chunk.assert_not_called()
    assert writer.free.qsize() == 1


def test_oversized_joint_pair_flushes_before_slot_exhaustion(writer):
    writer.begin_step()
    first, second = _request(), _request()
    for req in (first, second):
        writer.checkpoint(req, end=2 * PAGE, state_rows=(1, 3, 4))
    writer.finish_step()
    writer._execute_capture_chunk.assert_called_once()
    (item,) = writer._execute_capture_chunk.call_args.args[0]
    assert item.req is first and item.swa
    assert second._decode_l3_prefix.pages == 1
    assert writer.stats["deferred_backpressure"] == 1


@pytest.mark.parametrize("chunked", [False, True])
def test_joint_checkpoint_exact_end_scope_and_keys(writer, chunked):
    req = _request()
    scope = ['["sglang-cache-v1","","tenant"]'] if chunked else None
    writer.begin_step()
    writer.checkpoint(req, end=3 * PAGE, state_rows=(4, 11, 1, 2), namespace=scope)
    writer.finish_step()
    writer.finish_step()
    writer._execute_capture_chunk.assert_called_once()
    (item,) = writer._execute_capture_chunk.call_args.args[0]
    assert item.rows.tolist() == [2, 3]  # Prompt seeded, tail exempt from the one-page budget.
    assert item.swa and item.tail.tolist() == [[4, 11, 1, 2, 0, 0, 0, 0, 0]]
    assert item.prefix.pages == 3
    hashes = SequenceMeta(np.arange(3 * PAGE, dtype=np.int64), PAGE, ["model", *(scope or [])]).block_hashes
    assert hashes.shape == (3, 2) and hashes.itemsize == 8
    if chunked:
        writer.valid_pages = torch.ones((1, 3), dtype=torch.uint8)
        entry = _ChunkItem(item.prefix, item.tokens, 2, True, 0, 2 * writer.full.size, 0, 2, None)
        job = ChunkTransfer(item.slot, [entry], time.monotonic())
    else:
        job = Transfer(item.slot, item.prefix, item.tokens, 2, True, None, time.monotonic())
    puts = []
    writer._put = lambda objects: puts.append([key for key, _, _ in objects])
    writer._publish([job])
    assert puts == [
        build_keys_batch(hashes[1:], PoolKind.KV, layout_version="custom"),
        build_keys_batch(hashes[-1:], PoolKind.MAMBA, layout_version="custom"),
    ]
    assert writer.stats["state_pages"] == 1
