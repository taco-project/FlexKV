"""Shared CPU fixtures and helpers for Decode L3 tests."""

import ctypes
import json
import sys
import time
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def pool(prefill, device="cpu"):
    from flexkv.integration.sglang.dsv41_decode_l3_common import PAGE

    target = SimpleNamespace(
        page_size=256,
        request_window=object() if prefill else None,
        swa_kv_pool=None if prefill else object(),
        sources_by_ratio={1: [12, 21], 2: [4]},
        kv_pools={},
        index_pools={},
    )
    generator = torch.Generator().manual_seed(1234)
    for ratio, layers in target.sources_by_ratio.items():
        logical = PAGE // ratio

        def rows(n, width):
            if prefill:
                return torch.randint(0, 256, (n, width), generator=generator, dtype=torch.uint8).to(device)
            return torch.full((n, width), 0xCC, dtype=torch.uint8, device=device)

        target.kv_pools[ratio] = SimpleNamespace(page_size=logical, kv_buffer=[rows(12, logical * 3) for _ in layers])
        pieces = [rows(12 * logical // 64, 64 * w) for w in (4, 1) for _ in layers]
        target.index_pools[ratio] = SimpleNamespace(
            page_size=64, uses_aiter_fp4_layout=True, contiguous_page_row_buffers=lambda buffers=pieces: buffers
        )
    return target


def until(fn):
    deadline = time.monotonic() + 3
    while not fn():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def staged_page(slot, prefix):
    from flexkv.integration.sglang.decode_l3_writer import _StagedCapture
    from flexkv.integration.sglang.dsv41_decode_l3_common import PAGE

    return _StagedCapture(prefix, torch.tensor([1]), None, 1, array("q", range(PAGE)), slot)


def chunk_transfer(writer, capture):
    """Plan one DSV capture with the same offsets and validity indices as the GPU path."""
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    tail_size = writer.tail.layout.size if writer.tail is not None else 0
    items, size = writer_module._plan_chunk([capture], writer.full.size, tail_size)
    assert size == capture.count * writer.full.size + (tail_size if capture.tail_rows is not None else 0)
    return writer_module.ChunkTransfer(capture.slot, items, writer_module.time.monotonic())


def gather_and_publish(writer, captures, *, copy_done):
    """Replace CUDA submission with CPU gather, including the per-page validity bytes."""
    (capture,) = captures
    job = chunk_transfer(writer, capture)
    dst, valid = writer.host[job.slot], writer.valid_pages[job.slot]
    n = capture.count
    writer.full.gather(capture.rows, dst, valid[:n])
    if capture.tail_rows is not None:
        writer.tail.layout.gather(capture.tail_rows, dst[n * writer.full.size :], valid[n : n + 1])
    writer._publish([job])


@pytest.fixture
def mooncake_sdk(monkeypatch):
    """Fake the native SDK boundary, keeping the real client and buffer lifetimes."""
    from flexkv.external import mooncake_store_utils
    from flexkv.external.mooncake_store_utils import MooncakeStoreClient

    class Store:
        instances = []
        setup = Mock(return_value=0)

        def __init__(self):
            self.instances.append(self)
            self.buffers = {}
            self.data = {}

        def register_buffer(self, ptr, size):
            assert ptr not in self.buffers
            self.buffers[ptr] = size
            return 0

        def unregister_buffer(self, ptr):
            del self.buffers[ptr]
            return 0

        def batch_is_exist(self, keys):
            return [int(key in self.data) for key in keys]

        def batch_put_from(self, keys, ptrs, sizes):
            for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
                assert size <= self.buffers[ptr]
                self.data[key] = ctypes.string_at(ptr, size)
            return [0] * len(keys)

        def batch_get_into(self, keys, ptrs, sizes):
            for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
                assert len(self.data[key]) == size <= self.buffers[ptr]
                ctypes.memmove(ptr, self.data[key], size)
            return sizes

    monkeypatch.setitem(sys.modules, "mooncake.store", SimpleNamespace(MooncakeDistributedStore=Store))
    monkeypatch.delenv("MC_STORE_CLUSTER_ID", raising=False)
    monkeypatch.delenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", raising=False)
    mooncake_store_utils._reset_shared_mooncake_stores_for_test()
    monkeypatch.setattr(MooncakeStoreClient, "check_server", Mock())
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", Mock())
    yield Store
    mooncake_store_utils._reset_shared_mooncake_stores_for_test()


@pytest.fixture
def cpu_writer(monkeypatch, tmp_path):
    from flexkv.external.mooncake_store_utils import MooncakeStoreConfig
    from flexkv.integration.sglang import DecodeL3Writer
    from flexkv.integration.sglang.dsv41_decode_l3_common import PAGE

    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps(vars(MooncakeStoreConfig(master_addr="etcd://master:2379", global_segment_size=0))))
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    args = SimpleNamespace(pp_size=1, attn_cp_size=1, enable_dp_attention=True, tp_size=1, dp_size=1,
                           model_path="flash", revision="v1")
    scheduler = SimpleNamespace(
        server_args=args, disaggregation_mode=SimpleNamespace(value="decode"), page_size=PAGE,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.empty(1)), token_to_kv_pool_allocator=None,
        forward_stream=None, tp_worker=SimpleNamespace(model_runner=SimpleNamespace(token_to_kv_pool=pool(False))),
    )
    envs = Mock()
    for name, value in {
        "EXPORT_SWA": False, "SLOTS": 1, "GPU_STAGING_SLOTS": 1, "MAX_RETRIES": 0,
        "PROBE_TIMEOUT_MS": 50, "FINISH_WAIT_MS": 0, "BACKFILL_PROMPT": True,
        "PAGES_PER_STEP": 0, "AUDIT_DIR": None, "BLOCK_ON_BACKPRESSURE": False,
    }.items():
        getattr(envs, f"SGLANG_DSV41_DECODE_L3_{name}").get.return_value = value

    def cpu_staging(writer):
        writer.host_storage = torch.full((writer.capacity,), 37, dtype=torch.uint8)
        writer.gpu_storage = torch.empty_like(writer.host_storage)
        writer.host = writer.host_storage.view(1, -1)
        writer.valid_pages = torch.ones((1, 1), dtype=torch.uint8)
        writer.events = [Mock()]

    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(DecodeL3Writer, "_allocate_staging", cpu_staging)
    monkeypatch.setattr(DecodeL3Writer, "_prewarm_kernels", lambda self: None)

    def make(**model_args):
        for name, value in model_args.items():
            setattr(args, name, value)
        return DecodeL3Writer(scheduler, envs=envs, resolved_dtype="fp8_e4m3",
                              strip_thinking_cache=False, rank=0, ib_device="nic0")

    return make
