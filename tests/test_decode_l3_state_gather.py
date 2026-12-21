"""Joint STATE byte layout, exact checkpoint boundaries and native publication."""

import ctypes
import hashlib
import json
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.external.mooncake_store_keys import PoolKind, build_keys_batch
from flexkv.integration.sglang import decode_l3_writer as writer_module
from flexkv.integration.sglang.decode_l3_writer import (
    DecodeL3Writer,
    Tail,
    WriterBinding,
    WriterSettings,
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
    layout = PageLayout.from_segments(segments, num_index_columns=9)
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
        PageLayout.from_segments(segments[:-2], num_index_columns=9)
    for bad in ((conv, 0, 11, 0, 2), (conv, 0, 0, 1, 2), (conv, 0, 0, 0, 3),
                (conv[:, ::2], 0, 0, 0, 2), (conv, 9, 0, 0, 2)):
        with pytest.raises(ValueError):
            PageLayout.from_segments([bad, *segments[1:]], num_index_columns=9)


def test_joint_prewarm_shapes(monkeypatch):
    producer = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: producer)

    def enter_gather_stream(stream):
        stream.wait_stream.assert_called_once_with(producer)
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "stream", enter_gather_stream)
    instance = DecodeL3Writer.__new__(DecodeL3Writer)
    instance.gather_stream = Mock()
    instance.device = "cpu"
    instance.gpu = torch.empty((1, 32), dtype=torch.uint8)
    instance.gpu_valid = torch.empty((1, 2), dtype=torch.uint8)
    instance.full = Mock(size=4)
    instance.tail = Tail(PoolKind.MAMBA, Mock(size=28, row_limits=(5,) * 9))
    instance._prewarm_kernels()
    assert instance.full.gather.call_args.args[0].shape == (1,)
    rows, _, flag = instance.tail.layout.gather.call_args.args
    assert rows.shape == (1, 9) and rows.dtype == torch.int64 and flag.shape == (1,)


def _binding(device="cpu"):
    def marked(n, width, base):
        return torch.arange(base, base + n, device=device, dtype=torch.uint8)[:, None].expand(n, width).contiguous()

    # Independent KV and Index-K markers. Two 104-byte STATEs cannot share a slot.
    full = PageLayout([{"buffers": [marked(41, 2, 0), marked(41, 2, 64)]}])
    kda, draft = marked(5, 8, 128), marked(12, 12, 192)
    segments = [(kda, 0, 0, 0, 8)] + [(draft, i + 1, 0, 8 + 12 * i, 12) for i in range(8)]
    state = PageLayout.from_segments(segments, num_index_columns=9)
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(disaggregation_ib_device="nic0"), is_hybrid_ssm=True, page_size=PAGE,
        disaggregation_mode=SimpleNamespace(value="decode"), forward_stream=torch.cuda.Stream(device=device),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(PAGE, 41 * PAGE, device=device).view(1, -1)),
        token_to_kv_pool_allocator=SimpleNamespace(translate_kv_indices_for_transfer=lambda ids: ids),
    )
    return scheduler, WriterBinding(full, Tail(PoolKind.MAMBA, state), "model", "custom")


class _Store:
    """Read actual PUT pointers while the registered slot is still owned."""

    def __init__(self, cfg):
        self.data, self.calls, self.fail = {}, [], set()

    def register_buffer(self, storage):
        self._registered_buffers = {storage.data_ptr(): storage.nbytes}

    def unregister_buffer(self, storage):
        del self._registered_buffers[storage.data_ptr()]

    def shutdown_get_workers(self):
        pass

    def batch_put(self, keys, ptrs, sizes):
        self.calls.append(keys)
        (base, capacity), = self._registered_buffers.items()
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            assert base <= ptr < ptr + size <= base + capacity
            if key not in self.fail:
                self.data[key] = ctypes.string_at(ptr, size)
        return [key not in self.fail for key in keys]


@pytest.fixture
def make_writer(monkeypatch):
    monkeypatch.setattr(writer_module, "_load_store_config_and_settings", lambda *_: (None, {}))
    monkeypatch.setattr(writer_module, "MooncakeStoreClient", _Store)
    with ExitStack() as stack:
        def make(device="cpu", slots=2, gpu_slots=1, budget=8, **kwargs):
            scheduler, binding = _binding(device)
            writer = DecodeL3Writer.from_binding(
                scheduler, binding, WriterSettings(slots, gpu_slots, budget), **kwargs
            )
            writer.max_retries = 0
            stack.callback(writer.close)
            return writer
        yield make


@pytest.fixture
def cpu(monkeypatch, make_writer):
    # Run the real planner, gather, header/payload copy and enqueue on CPU.
    # Only CUDA primitives and the asynchronous consumer are replaced.
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: empty(*a, **dict(kw, pin_memory=False)))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: Mock())
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(DecodeL3Writer, "_write", lambda self: None)
    return make_writer


@pytest.mark.parametrize("requested,actual", [(0, 1), (2, 2), (4, 3)])
def test_bound_gpu_slots_clamped_before_allocation(cpu, requested, actual):
    writer = cpu(slots=3, gpu_slots=requested)
    assert writer.gpu_storage.shape[0] == writer.snapshot()["gpu_buffer_slots"] == actual


def test_binding_rejected_before_allocation(cpu, monkeypatch):
    scheduler, binding = _binding()
    settings = WriterSettings(2, 1, 8)
    initialize = Mock()
    monkeypatch.setattr(DecodeL3Writer, "_initialize", initialize)
    for bad in (replace(binding, full=None), replace(binding, tail=None),
                replace(binding, tail=Tail(PoolKind.SWA, binding.tail.layout))):
        with pytest.raises(ValueError):
            DecodeL3Writer.from_binding(scheduler, bad, settings)
    for bad in (replace(settings, slots=0), replace(settings, slots=True), replace(settings, gpu_slots=None)):
        with pytest.raises(ValueError):
            DecodeL3Writer.from_binding(scheduler, binding, bad)
    binding.tail.layout.ptrs = torch.empty(1, device="meta")
    with pytest.raises(ValueError):
        DecodeL3Writer.from_binding(scheduler, binding, settings)
    initialize.assert_not_called()


def _request(pages=3, *, done=False, offset=0):
    length = pages * PAGE + offset
    req = SimpleNamespace(
        origin_input_ids=list(range(PAGE)), output_ids=list(range(PAGE, length + 1)),
        finished_len=None, owned_kv_len=lambda: length, kv=SimpleNamespace(req_pool_idx=0), done=done,
    )
    req.finished = lambda: req.done
    return req


def _keys(pages=3, scope=()):
    hashes = SequenceMeta(np.arange(pages * PAGE, dtype=np.int64), PAGE, ["model", *scope]).block_hashes
    full = build_keys_batch(hashes[1:], PoolKind.KV, layout_version="custom")
    state, = build_keys_batch(hashes[-1:], PoolKind.MAMBA, layout_version="custom")
    return full, state


def _step(writer, req, pages=3, rows=None, scope=None):
    writer.begin_step()
    writer.checkpoint(req, end=pages * PAGE, state_rows=rows, namespace=scope)
    writer.finish_step()
    return writer.pending.get_nowait()


def test_invalid_boundary_and_scope_change(cpu):
    writer, req = cpu(), _request()
    for end in (None, PAGE, 2 * PAGE + 1, 4 * PAGE, 2.0 * PAGE):
        writer.checkpoint(req, end=end)
    req.finished_len = PAGE - 1
    writer.checkpoint(req, end=2 * PAGE)
    assert not hasattr(req, "_decode_l3_prefix")
    req.finished_len = None
    scope = ["A"]
    writer._publish([_step(writer, req, 2, scope=scope)])
    scope[0] = "B"
    req.done = True
    writer.checkpoint(req, end=3 * PAGE, state_rows=(1, 2, 3, 4), namespace=scope)
    assert not req._decode_l3_recording and req._decode_l3_prefix.pages == 2
    assert writer.pending.empty() and writer.free.qsize() == 2


@pytest.mark.parametrize("attr,value", [
    ("is_retracted", True), ("retraction_count", 1), ("discard_output_reason", "cancelled"),
])
def test_released_or_cancelled_request_stops_recording(cpu, attr, value):
    writer, req = cpu(), _request(done=True)
    setattr(req, attr, value)
    writer.checkpoint(req, end=3 * PAGE, state_rows=(1, 1, 2, 3))
    assert not req._decode_l3_recording and not hasattr(req, "_decode_l3_prefix")
    assert writer.pending.empty() and writer.free.qsize() == 2


@pytest.mark.parametrize("invalid", [
    None, (1, 1), (1, 1, 1), (1, 0, 2), (1, 1, -1), (1, 2, 12), (5, 1, 2),
    (0, 1, 2), (1, 2, 3, 4), (1, 2, 3.5), (True, 1, 2),
])
def test_invalid_state_never_blocks_full_or_allocates_empty_job(cpu, invalid):
    writer = cpu()
    for already_full in (False, True):
        req = _request(2)
        if already_full:
            writer._publish([_step(writer, req, 2)])
        req.done = True
        writer.checkpoint(req, end=2 * PAGE, state_rows=invalid)
        if not already_full:
            writer._publish([writer.pending.get_nowait()])
        assert writer.pending.empty() and writer.free.qsize() == 2
        assert req._decode_l3_prefix.pages == 2 and not req._decode_l3_prefix.broken
    assert writer.stats["invalid_state_skips"] == 2 * int(invalid is not None)
    assert writer.client.calls == [_keys(2)[0]] * 2


@pytest.mark.parametrize("budget,first_step", [(0, (7, 7)), (1, (2, 1)), (8, (7, 3))])
def test_live_budget_shared_retry_and_finish_exemption(cpu, budget, first_step):
    writer, a, b = cpu(budget=budget), _request(7), _request(7)
    writer.tail.layout.gather = Mock(wraps=writer.tail.layout.gather)
    writer.begin_step()
    for req in (a, b):
        writer.checkpoint(req, end=7 * PAGE, state_rows=(1, *range(1, 8)))
    assert (a._decode_l3_prefix.pages, b._decode_l3_prefix.pages) == first_step
    writer.finish_step()
    writer._publish([writer.pending.get_nowait()])
    writer.tail.layout.gather.assert_not_called()
    if budget == 1:
        writer._publish([_step(writer, b, 7)])
        assert b._decode_l3_prefix.pages == 2
    b.done = True
    writer._publish([_step(writer, b, 7, (1, *range(1, 8)))])
    assert writer._remaining_pages == budget
    assert b._decode_l3_prefix.pages == 7 and writer.stats["state_pages"] == 1
    assert writer.tail.layout.gather.call_count == 1


def test_two_states_split_capacity_and_invalid_tail_is_local(cpu):
    writer = cpu()
    writer.host_storage.fill_(0xEE)
    writer.gpu_storage.fill_(0x55)
    a, b = _request(done=True), _request(done=True)
    writer.begin_step()
    for req, scope in ((a, ["A"]), (b, ["B"])):
        writer.checkpoint(req, end=3 * PAGE, state_rows=(1, 1, 2, 3), namespace=scope)
    writer.finish_step()
    first, second = writer.pending.get_nowait(), writer.pending.get_nowait()
    assert first.slot != second.slot and writer.stats["capture_capacity_splits"] == 1
    item, = first.items
    assert (item.full_off, item.tail_off, item.valid_off, item.tail_valid_idx) == (0, 8, 0, 2)
    assert writer.host[first.slot, 111:113].tolist() == [0, 0xEE]
    assert writer.valid_pages[first.slot, :3].tolist() == [1, 1, 1]
    writer.valid_pages[first.slot, 2] = 0
    writer._publish([first, second])
    keys_a, _ = _keys(scope=["A"])
    keys_b, state_b = _keys(scope=["B"])
    assert writer.client.calls == [keys_a + keys_b, [state_b]]
    assert writer.client.data[keys_a[0]] == bytes([2, 2, 66, 66])
    assert writer.client.data[keys_b[1]] == bytes([3, 3, 67, 67])
    assert writer.client.data[state_b] == bytes([129]) * 8 + b"".join(
        bytes([192 + p]) * 12 for p in (1, 2, 3)
    ) + bytes(60)
    assert writer.stats["invalid_state_skips"] == 1 and not a._decode_l3_prefix.broken
    assert writer.free.qsize() == 2


def test_state_only_mixed_with_another_full(cpu):
    writer, a, b = cpu(), _request(), _request()
    writer._publish([_step(writer, a)])
    a.done = True
    writer.begin_step()
    writer.checkpoint(a, end=3 * PAGE, state_rows=(1, 1, 2, 3))
    writer.checkpoint(b, end=3 * PAGE, namespace=["B"])
    writer.finish_step()
    job = writer.pending.get_nowait()
    state, full = job.items
    assert (state.pages, state.end_page, state.tail_off, state.tail_valid_idx) == (0, 3, 8, 2)
    assert (full.pages, full.full_off, full.valid_off, full.tail_off) == (2, 0, 0, -1)
    writer._publish([job])
    assert writer.client.calls == [_keys()[0], _keys(scope=["B"])[0], [_keys()[1]]]


@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize("failure", [None, "partial", "invalid_full", "state"])
def test_fifo_state_only_depends_on_exact_full_receipt(cpu, same_batch, failure, monkeypatch):
    writer, req = cpu(), _request(offset=255)
    keys, state = _keys()
    first = _step(writer, req)
    prefix = req._decode_l3_prefix
    assert prefix.pages == 3 and prefix.acked_hash is None
    if failure == "partial":
        writer.client.fail.add(keys[0])
    elif failure == "invalid_full":
        writer.valid_pages[first.slot, 0] = 0
    elif failure == "state":
        writer.client.fail.add(state)
    req.done = True
    writer._translate_pages_now = Mock(side_effect=AssertionError("STATE-only read FULL"))
    writer.full.gather = Mock(side_effect=AssertionError("STATE-only gathered FULL"))
    second = _step(writer, req, rows=(1, 1, 2, 3))
    writer.checkpoint(req, end=3 * PAGE, state_rows=(1, 1, 2, 3))
    assert writer.pending.empty()
    item, = second.items
    assert not item.tokens and (item.pages, item.tail_off, item.tail_valid_idx) == (0, 0, 0)
    if same_batch:
        writer._publish([first, second])
    else:
        writer._publish([first])
        monkeypatch.setattr(writer_module, "gen_hashes", Mock(side_effect=AssertionError("rehash")))
        writer._publish([second])
    assert writer.free.qsize() == 2 and writer.stats["pending"] == 0
    assert prefix.broken == (failure in ("invalid_full", "partial"))
    assert prefix.acked_page == (0 if prefix.broken else 3)
    assert writer.client.calls == ([] if failure == "invalid_full" else [keys] if prefix.broken else [keys, [state]])
    assert (state in writer.client.data) == (failure is None)


def test_mismatched_acked_page_rejects_state_only(cpu):
    writer, req = cpu(), _request()
    writer._publish([_step(writer, req)])
    req.done = True
    job = _step(writer, req, rows=(1, 1, 2, 3))
    req._decode_l3_prefix.acked_page = 2
    writer._publish([job])
    assert writer.client.calls == [_keys()[0]]


def test_state_only_audits_acknowledged_boundary_once(cpu, tmp_path):
    writer, req = cpu(audit_dir=tmp_path), _request()
    writer._publish([_step(writer, req)])
    req.done = True
    writer._publish([_step(writer, req, rows=(1, 1, 2, 3))])
    lines = [json.loads(line) for line in writer.audit.read_text().splitlines()]
    assert lines == [
        {"key": key, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for key, payload in writer.client.data.items()
    ]
    assert [line["size"] for line in lines] == [4, 4, 104]


def test_backpressure_retry_then_finish_without_enough_slots(cpu):
    writer, req = cpu(slots=1, budget=0), _request(40)
    busy = _step(writer, _request())
    writer.begin_step()
    writer.checkpoint(req, end=20 * PAGE)
    writer.finish_step()
    assert req._decode_l3_prefix.pages == 1 and writer.stats["deferred_backpressure"] == 1
    writer._publish([busy])
    writer._publish([_step(writer, req, 20)])
    assert req._decode_l3_prefix.pages == 20
    req.done = True
    last = _step(writer, req, 40, (1, *range(1, 9)))
    writer._publish([last])
    assert req._decode_l3_prefix.pages == 36 and writer.stats["dropped_backpressure"] == 1
    assert not writer.stats["state_pages"] and writer.free.qsize() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm Triton")
@pytest.mark.parametrize("state_only", [False, True])
def test_gpu_gather_d2h_store_and_immediate_source_reuse(make_writer, state_only):
    writer = make_writer(device="cuda")
    req, scope = _request(offset=1), ["tenant"]
    if state_only:
        writer.begin_step()
        writer.checkpoint(req, end=3 * PAGE, namespace=scope)
        writer.finish_step()
    req.done = True
    writer.begin_step()
    writer.checkpoint(req, end=3 * PAGE, namespace=scope, state_rows=(4, 11, 1, 2))
    writer.finish_step()
    # No CPU wait between gather submission and either source pool's reuse.
    with torch.cuda.stream(writer.forward):
        for buf in writer.full.buffers:
            buf.zero_()
        for buf in writer.tail.layout.buffers:
            buf.zero_()
    writer.close()
    writer.forward.synchronize()
    keys, state = _keys(scope=scope)
    assert writer.client.calls == [keys, [state]]
    assert writer.client.data == {
        keys[0]: bytes([2, 2, 66, 66]),
        keys[1]: bytes([3, 3, 67, 67]),
        state: bytes([132]) * 8 + b"".join(bytes([192 + p]) * 12 for p in (11, 1, 2)) + bytes(60),
    }
    assert writer.stats["ack_bytes"] == 112 and writer.free.qsize() == writer.slots
