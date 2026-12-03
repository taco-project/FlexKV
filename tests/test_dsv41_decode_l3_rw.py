"""Byte-level Store and allocator ownership contracts, without an SGLang runtime."""

import ctypes
import fcntl
import json
import queue
import re
import subprocess
import sys
import threading
import time
from array import array
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import xxhash

from flexkv.common.block import SequenceMeta
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.integration.sglang import (
    DecodeL3Reader,
    DecodeL3Writer,
    PageLayout,
    PullSettings,
    inspect_multimodal_l3_request,
    is_multimodal_l3_compatible,
    try_compute_full_cache_namespace,
)
from flexkv.integration.sglang.decode_l3_cost_model import DecodeL3CostModel
from flexkv.integration.sglang.decode_l3_writer import Transfer
from flexkv.integration.sglang.dsv41_decode_l3_common import (
    MM_PAD_MAX_VALUE,
    MM_PAD_SHIFT_VALUE,
    PAGE,
    _load_store_config_and_settings,
    _target_full_groups,
    cache_namespace,
    namespace_hasher,
)


class MemoryStore(MooncakeStoreClient):
    """Exercise the SDK wrapper's real result-length and short-read validation."""

    def __init__(self):
        self._get_lock = threading.Lock()
        self._get_closed = False
        self._get_executor = None
        self._config = MooncakeStoreConfig(global_segment_size=0)
        self._is_setup = True
        self._bw_limit_bps = 0
        self.data = {}
        self.waves = []
        self.registered = None
        self.before_get = lambda: None

    def register_buffer(self, tensor_or_ptr, size: int = 0):
        assert self.registered is None
        if isinstance(tensor_or_ptr, torch.Tensor):
            self.registered = (tensor_or_ptr.data_ptr(), tensor_or_ptr.nbytes)
        else:
            self.registered = (int(tensor_or_ptr), int(size))

    def unregister_buffer(self, buffer_or_ptr):
        ptr = (
            buffer_or_ptr.data_ptr()
            if isinstance(buffer_or_ptr, torch.Tensor)
            else int(buffer_or_ptr)
        )
        assert self.registered is not None and self.registered[0] == ptr
        self.registered = None

    def zero_copy_get_impl(self, keys_strs, buffer_ptrs, buffer_sizes):
        self.waves.append(list(keys_strs))
        self.before_get()
        result = []
        assert self.registered is not None
        base, capacity = self.registered
        for key, ptr, size in zip(keys_strs, buffer_ptrs, buffer_sizes, strict=True):
            assert base <= ptr and ptr + size <= base + capacity
            data = self.data.get(key, b"")
            ctypes.memmove(ptr, data, min(size, len(data)))
            result.append(len(data) if data else -1)
        return result

    def batch_put(self, key_strs, buffer_ptrs, buffer_sizes):
        self.data.update(
            (k, ctypes.string_at(p, s))
            for k, p, s in zip(key_strs, buffer_ptrs, buffer_sizes, strict=True)
        )
        return [True] * len(key_strs)


def pool(prefill, device="cpu"):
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


class Case:
    def __init__(self, tmp_path, *, device="cpu", **options):
        self.src, self.dst = pool(True, device), pool(False, device)
        self.source = PageLayout.full(_target_full_groups(self.src))
        self.target = PageLayout.full(_target_full_groups(self.dst))
        self.args = SimpleNamespace(model_path="flash", revision="v1")
        self.ns = try_compute_full_cache_namespace(self.src, "fp8_e4m3", self.args)
        self.tokens = np.arange(PAGE * 7, dtype=np.int64)
        self.store = MemoryStore()
        settings = replace(
            PullSettings(),
            **(dict(slot_bytes=7 * self.target.size, pod_lock_dir=str(tmp_path), wave_pages=2) | options),
        )
        self.reader = DecodeL3Reader(
            self.target, self.ns, self.store._config, settings, client_factory=lambda cfg: self.store
        )

    def seed(self, namespace=None, salt="tenant"):
        ns = cache_namespace(namespace or self.ns, "model", salt)
        hashes = SequenceMeta(self.tokens, PAGE, ns).block_hashes
        keys = [build_key(int(h), PoolKind.KV) for h in hashes]
        # Independent XXH64 oracle, including the namespace's int64 byte expansion.
        h = xxhash.xxh64(np.frombuffer("\x00".join(ns).encode(), dtype=np.uint8).astype(np.int64))
        for page in range(7):
            h.update(self.tokens[page * PAGE : (page + 1) * PAGE])
            assert int(hashes[page]) == h.intdigest()
        dev = self.source.buffers[0].device
        src_pages = torch.tensor([8, 2, 5, 1, 6, 7, 4], device=dev)
        packed = torch.empty((7, self.source.size), device=dev, dtype=torch.uint8)
        self.source.gather(src_pages, packed)
        packed = packed.cpu()
        assert self.store.batch_put(keys, [row.data_ptr() for row in packed], [self.source.size] * 7) == [True] * 7
        return keys

    def submit(self, key, start=0, end=7):
        return self.reader.submit_prefetch(*key, self.tokens, start, end, extra_key="model", cache_salt="tenant")

    def wait_get(self, key):
        with self.reader.condition:
            assert self.reader.condition.wait_for(lambda: self.reader.attempts[key].get_done, 3)


@pytest.fixture
def cases(tmp_path):
    created = []

    def make(**options):
        case = Case(tmp_path, **options)
        created.append(case)
        return case

    yield make
    for case in created:
        case.reader.close()


def until(fn):
    deadline = time.monotonic() + 3
    while not fn():
        assert time.monotonic() < deadline
        time.sleep(0.001)


@pytest.mark.parametrize("backend", ["ce", "triton"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA/ROCm for native copy engine and Triton"
            ),
        ),
    ],
)
def test_full_page_roundtrip(cases, backend, device):
    c = cases(scatter_backend=backend, device=device)
    assert re.fullmatch(r"sglang-full-cache-v1:[0-9a-f]{16}", c.ns)
    assert c.ns == try_compute_full_cache_namespace(c.dst, "fp8_e4m3", c.args)
    assert c.source.offsets == c.target.offsets
    groups = _target_full_groups(c.src)
    assert [g["name"] for g in groups] == [
        "c1",
        "c2",
        "c1_indexer_payload",
        "c1_indexer_scale",
        "c2_indexer_payload",
        "c2_indexer_scale",
    ]
    keys = c.seed()
    k = (41, 2)
    assert c.submit(k, 1, 6)
    c.wait_get(k)
    assert c.store.waves == [keys[1:3], keys[3:5], keys[5:6]]
    assert c.reader.ready_end(*k, 0, 6) == 0
    assert c.reader.ready_end(*k, 2, 6) == 6
    dst = [9, 10, 3, 7]
    fence = c.reader.allocation_fence(*k, torch.cuda.current_stream() if device == "cuda" else None)
    assert c.reader.commit_h2d(*k, 2, dst, fence_event=fence)
    until(lambda: c.reader.poll_h2d(*k) == "READY")
    c.reader.finish(*k, torch.cuda.current_stream() if device == "cuda" else None)
    # Compare original physical FP4 subpages, independently of PageLayout's packed views.
    for ratio in (1, 2):
        for src, out in zip(c.src.kv_pools[ratio].kv_buffer, c.dst.kv_pools[ratio].kv_buffer, strict=True):
            assert torch.equal(out[dst], src[[5, 1, 6, 7]])
            assert (out[[0, 1, 2, 4, 5, 6, 8, 11]] == 0xCC).all()
        subpages = PAGE // ratio // 64
        for src, out in zip(
            c.src.index_pools[ratio].contiguous_page_row_buffers(),
            c.dst.index_pools[ratio].contiguous_page_row_buffers(),
            strict=True,
        ):
            for d, source in zip(dst, [5, 1, 6, 7], strict=True):
                assert torch.equal(
                    out[d * subpages : (d + 1) * subpages], src[source * subpages : (source + 1) * subpages]
                )
    assert c.reader.snapshot()["adopted_bytes"] == c.source.size * 4


@pytest.mark.parametrize("short", [False, True])
def test_hole_truncates_even_if_later_page_arrives(cases, short):
    c = cases(wave_pages=4)
    keys = c.seed()
    if short:
        c.store.data[keys[2]] = c.store.data[keys[2]][:-1]
    else:
        del c.store.data[keys[2]]
    assert c.submit((7, 1), 1)
    c.wait_get((7, 1))
    assert c.reader.ready_end(7, 1, 1, 7) == 2
    assert c.reader.ready_end(7, 1, 3, 7) == 3
    assert not c.reader.commit_h2d(7, 1, 1, [1, 2])
    assert c.store.waves == [keys[1:5]]


def test_compat_namespace_retries_only_unverified_suffix(cases):
    c = cases(compatible_namespaces=("older-compatible-layout",))
    primary = c.seed()
    alternate = c.seed("older-compatible-layout")
    del c.store.data[primary[2]]
    assert c.submit((2, 2), 1, 4)
    c.wait_get((2, 2))
    assert c.reader.ready_end(2, 2, 1, 4) == 4
    assert c.store.waves == [primary[1:3], alternate[2:4]]


def test_cancelled_primary_wave_does_not_count_as_a_namespace_miss(cases):
    c = cases(cost_model=True, pd_rdma_bw_mbps=1, compatible_namespaces=("legacy",))
    legacy = c.seed("legacy")
    entered, release = threading.Event(), threading.Event()

    def block_primary():
        entered.set()
        assert release.wait(3)

    c.store.before_get = block_primary
    initial = c.reader.snapshot()["cost_model"]
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        c.reader.cancel_prefetch(1, 1)
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    after_cancel = c.reader.snapshot()["cost_model"]
    assert after_cancel["zero_hit_streak"] == initial["zero_hit_streak"]
    assert after_cancel["ewma_hit_rate"] == initial["ewma_hit_rate"]
    assert len(c.store.waves) == 1

    assert c.submit((1, 2))
    c.wait_get((1, 2))
    assert c.reader.ready_end(1, 2, 0, 7) == 7
    assert c.store.waves[0] == c.store.waves[1]
    assert [key for wave in c.store.waves[2:] for key in wave] == legacy


def test_cancel_waits_for_both_dma_lanes_and_frozen_prefix(cases):
    c = cases(host_slots=1)
    c.seed()
    entered, release = threading.Event(), threading.Event()

    def slow_second_wave():
        if len(c.store.waves) == 2:
            entered.set()
            assert release.wait(3)

    c.store.before_get = slow_second_wave
    k = (33, 1)
    assert c.submit(k)
    assert entered.wait(3)
    assert c.reader.ready_end(*k, 0, 7) == 2
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    assert c.reader.commit_h2d(*k, 0, [1, 2])
    until(lambda: c.reader.attempts[k].event_recorded)
    assert not c.reader.cancel_and_poll_quiescent(*k)
    assert not c.submit((33, 2))
    release.set()
    c.wait_get(k)
    assert not c.reader.cancel_and_poll_quiescent(*k)
    assert not c.submit((33, 2))
    done.set()
    assert c.reader.cancel_and_poll_quiescent(*k)
    assert c.submit((33, 2))
    assert len(c.store.waves) >= 2


def test_prefetch_cancel_holds_registration_and_slot(cases):
    c = cases(host_slots=1, wait_budget_s=0.01)
    req = SimpleNamespace(origin_input_ids=array("q", c.tokens))
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert release.wait(3)

    c.store.before_get = slow
    try:
        assert c.reader.submit_prefetch(1, 1, req.origin_input_ids, 0, 7) and entered.wait(2)
        assert c.reader.ready_end(1, 1, 0, 7, 0) == 0
        assert c.reader.ready_end(1, 1, 0, 7) == 0
        assert not c.reader.cancel_and_poll_quiescent(1, 1)
        assert not c.submit((1, 2))
        del req.origin_input_ids[-2:]
        req.origin_input_ids.extend([1, 2, 3, 4])
        assert len(req.origin_input_ids) == 7 * PAGE + 2
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    assert c.reader.cancel_and_poll_quiescent(1, 1)


def test_rank_and_process_shared_pod_limit(cases):
    c = cases(max_inflight=1, pod_max_inflight=1)
    c.seed()
    for key in ((1, 1), (2, 1)):
        assert c.submit(key)
        c.wait_get(key)
    assert c.reader.commit_h2d(1, 1, 0, [1])
    assert not c.reader.commit_h2d(2, 1, 0, [2])
    probe = """import fcntl, sys
with open(sys.argv[1], 'a') as f:
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit(17)
"""
    cmd = [sys.executable, "-c", probe, str(c.reader.pod_paths[0])]
    assert subprocess.run(cmd).returncode == 17
    peer = cases(max_inflight=2, pod_max_inflight=1)
    peer.seed()
    assert peer.submit((4, 1))
    peer.wait_get((4, 1))
    assert not peer.reader.commit_h2d(4, 1, 0, [4])
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    c.reader.finish(1, 1, None)
    assert subprocess.run(cmd).returncode == 0
    assert peer.reader.commit_h2d(4, 1, 0, [4])
    assert peer.reader.snapshot()["skip_pod_limit"] == c.reader.snapshot()["skip_rank_limit"] == 1


@pytest.mark.parametrize("results,threshold,window", [([False] * 3, 3, 8), ([False, True, False, True], 4, 4)])
def test_error_circuit_cooldown_and_hot_switch(cases, results, threshold, window):
    c = cases(failure_threshold=threshold, window_size=window, cooldown_s=0.04)

    def fail():
        raise OSError("injected GET transport error")

    for attempt, ok in enumerate(results):
        c.store.before_get = (lambda: None) if ok else fail
        assert c.submit((8, attempt), 0, 1)
        c.wait_get((8, attempt))
        assert c.reader.cancel_and_poll_quiescent(8, attempt)
    assert c.reader.snapshot()["breaker_trips"] == 1
    assert not c.submit((8, 9))
    until(c.reader.accepting)
    assert c.reader.set_enabled(False) and not c.submit((8, 10))
    assert c.reader.set_enabled(True)
    c.reader.quarantine()
    assert not c.reader.set_enabled(True) and not c.submit((8, 11))


def test_pre_submission_bandwidth_and_deadline(cases):
    c = cases(bw_limit_mbps=1.0, wave_pages=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    assert len(c.store.waves) == 7
    assert c.reader.snapshot()["get_bandwidth_waits"] > 0
    assert c.reader.ready_end(1, 1, 0, 7) == 7
    assert c.reader.commit_h2d(1, 1, 0, list(range(1, 8)))
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    late = cases(prefetch_timeout_s=0.01)
    late.seed()
    late.store.before_get = lambda: time.sleep(0.025)
    assert late.submit((3, 2))
    late.wait_get((3, 2))
    assert late.reader.ready_end(3, 2, 0, 7) == 0


def test_rank_nic_map_applies_to_zero_segment_configs(tmp_path, monkeypatch):
    values = {str(i): f"ionic_{7 - i}" for i in range(8)}
    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps(vars(MooncakeStoreConfig(global_segment_size=1952, device_name="ionic_0"))))
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(cfg))
    mapping = tmp_path / "rdma.json"
    mapping.write_text(json.dumps(values))
    for spec in [values, json.dumps(values), str(mapping)]:
        for i in range(8):
            config, _ = _load_store_config_and_settings(i, spec)
            assert config.global_segment_size == 0 and config.device_name == values[str(i)]
    monkeypatch.chdir(tmp_path)
    assert _load_store_config_and_settings(7, "ionic_0,ionic_1")[0].device_name == "ionic_0,ionic_1"
    monkeypatch.delenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH")
    monkeypatch.setenv("MOONCAKE_MASTER", "master:50051")
    monkeypatch.setenv("MOONCAKE_DEVICE_MAP", str(mapping))
    assert _load_store_config_and_settings(6)[0].device_name == "ionic_1"
    assert _load_store_config_and_settings(6, "ionic_0")[0].device_name == "ionic_0"
    with pytest.raises(ValueError):
        _load_store_config_and_settings(6, {"0": "ionic_0"})
    monkeypatch.delenv("MOONCAKE_DEVICE_MAP")
    monkeypatch.setenv("MOONCAKE_DEVICE", "ionic_3")
    assert _load_store_config_and_settings(6)[0].device_name == "ionic_3"


def test_pitched_dma_coalesces_adjacent_rows_with_blockfirst_pitch(cases):
    c = cases()
    c.seed()
    scatter = c.reader.scatter
    calls = []

    def memcpy2d(dst, dpitch, src, spitch, width, height, kind, stream):
        assert (kind, stream) == (1, 17)
        calls.append((dpitch, spitch, width, height))
        for row in range(height):
            ctypes.memmove(dst + row * dpitch, src + row * spitch, width)
        return 0

    scatter.stream = SimpleNamespace(cuda_stream=17)
    scatter.memcpy = memcpy2d
    packed = torch.stack([torch.tensor(list(v), dtype=torch.uint8) for v in c.store.data.values()])
    scatter._copy_ce(packed[:5], [3, 4, 5, 8, 9])
    assert calls == [(entry.width, c.target.size, entry.width, n) for n in (3, 2) for entry in c.target.entries]
    for index, row in enumerate([3, 4, 5, 8, 9]):
        for entry in c.target.entries:
            assert torch.equal(entry.buffer[row], packed[index, entry.offset : entry.offset + entry.width])


def test_partial_h2d_failure_reclaims_local_slot_after_event(cases):
    c = cases(host_slots=1)
    c.seed()
    k = (71, 1)
    assert c.submit(k, 1, 3)
    c.wait_get(k)
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)

    def fail_after_first_row(source, pages):
        c.target.entries[0].buffer[pages[0]].copy_(source[0, : c.target.entries[0].width])
        raise RuntimeError("injected after first copy")

    c.reader.scatter._copy_ce = fail_after_first_row
    assert c.reader.commit_h2d(*k, 1, [7, 8])
    until(lambda: c.reader.poll_h2d(*k) == "FAILED")
    assert c.reader.snapshot()["h2d_errors"] == 1
    assert not c.reader.cancel_and_poll_quiescent(*k)
    done.set()
    until(lambda: c.reader.cancel_and_poll_quiescent(*k))
    assert c.reader.snapshot()["active_h2d"] == 0
    assert c.reader.cancel_and_poll_quiescent(*k)
    assert c.submit((71, 2))


def test_hot_disable_keeps_committed_copy_and_positive_wait_budget(cases):
    c = cases(wait_budget_s=1)
    c.seed()
    release = threading.Event()
    c.store.before_get = lambda: release.wait(2)
    key = (19, 1)
    assert c.submit(key, 1, 2)
    timer = threading.Timer(0.01, release.set)
    timer.start()
    try:
        assert c.reader.ready_end(*key, 1, 2) == 2
    finally:
        timer.join()
    assert c.reader.commit_h2d(*key, 1, [5])
    c.reader.set_enabled(False)
    assert not c.submit((19, 2))
    until(lambda: c.reader.poll_h2d(*key) == "READY")
    c.reader.finish(*key, None)
    assert c.reader.snapshot()["active_h2d"] == 0
    c.reader.set_enabled(True)
    assert c.submit((19, 2))


def test_stuck_copy_fails_but_timeout_cannot_prove_drain(cases):
    c = cases(h2d_timeout_s=0, host_slots=1)
    c.seed()
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    assert c.submit((1, 1), 0, 1)
    c.wait_get((1, 1))
    assert c.reader.commit_h2d(1, 1, 0, [1])
    assert c.reader.poll_h2d(1, 1) == "FAILED"
    assert not c.reader.cancel_and_poll_quiescent(1, 1)
    assert not c.submit((2, 1))
    done.set()
    until(lambda: c.reader.cancel_and_poll_quiescent(1, 1))
    assert c.reader.snapshot()["h2d_timeouts"] == 1


def test_raw_fallback_preserves_tenant_salt(cases):
    c = cases(compatible_namespaces=(None,))
    raw_scoped = SequenceMeta(c.tokens, PAGE, cache_namespace(None, "model", "tenant")).block_hashes
    c.store.data[build_key(int(raw_scoped[0]), PoolKind.KV)] = bytes(c.source.size)
    for attempt, salt, expected in ((1, "tenant", 1), (2, "other", 0)):
        assert c.reader.submit_prefetch(8, attempt, c.tokens, 0, 1, extra_key="model", cache_salt=salt)
        c.wait_get((8, attempt))
        assert c.reader.ready_end(8, attempt, 0, 1) == expected
        assert c.reader.cancel_and_poll_quiescent(8, attempt)


def test_page_entries_match_prefill_connectors_registered_rows(cases):
    from test_dsv41_layer_groups import _connector_for_resolve

    c = cases()
    connector = _connector_for_resolve(swa_multi_group=0)
    c.src.compression_ratios = [1] * 40
    for p in c.src.kv_pools.values():
        p.get_bytes_per_token = lambda: 3
    connector._resolve_kv_buffers(c.src)
    registered = [
        (g["ratio"], layer, g["name"], raw.data_ptr(), raw[0].nbytes)
        for g in connector._dsv4_layer_groups
        for layer, raw in zip(g["layer_ids"], g["buffers"], strict=True)
    ]
    assert registered == [(e.ratio, e.source_layer_id, e.component, e.base, e.width) for e in c.source.entries]


@pytest.mark.parametrize("prefix", [0, 3])
def test_repeated_cold_or_partial_misses_keep_breaker_closed(cases, prefix):
    c = cases(failure_threshold=2, window_size=2)
    keys = c.seed()
    del c.store.data[keys[prefix]]
    for i in range(5):
        assert c.submit((3, i))
        c.wait_get((3, i))
        assert c.reader.ready_end(3, i, 0, 7) == prefix
        c.reader.cancel_prefetch(3, i)
    stats = c.reader.snapshot()
    assert stats["store_partial_hits" if prefix else "store_misses"] == 5
    assert stats["breaker_trips"] == stats["store_errors"] == 0


def test_store_failure_preserves_preceding_wave_and_breaks_only_new_attempts(cases):
    c = cases(failure_threshold=1)
    c.seed()

    def fail_second_wave():
        if len(c.store.waves) == 2:
            raise TimeoutError("SDK timeout")

    c.store.before_get = fail_second_wave
    assert c.submit((5, 1))
    c.wait_get((5, 1))
    assert not c.submit((5, 2))
    assert c.reader.ready_end(5, 1, 0, 7) == 2
    assert c.reader.commit_h2d(5, 1, 0, [2, 3])
    until(lambda: c.reader.poll_h2d(5, 1) == "READY")
    c.reader.finish(5, 1, None)


@pytest.mark.parametrize("failure", ["scatter", "wave", "timeout"])
def test_repeated_copy_failures_trip_breaker_despite_healthy_gets(cases, failure):
    c = cases(failure_threshold=2, wave_pages=1)
    c.seed()
    events = c.reader.scatter.events
    if failure == "scatter":

        def fail(src, dst):
            raise RuntimeError("CE failed")

        c.reader.scatter._copy_ce = fail
    elif failure == "wave":
        c.reader._admit_copy_wave = lambda job, n: next(waves)
    for i in range(2):
        key = (6, i)
        assert c.submit(key, 0, 2)
        c.wait_get(key)
        slot = c.reader.attempts[key].slot
        waves = iter([True, False])
        done = threading.Event()
        if failure == "timeout":
            events[slot] = SimpleNamespace(query=done.is_set)
        assert c.reader.commit_h2d(*key, 0, [4, 5])
        c.reader.copy_worker.submit(lambda: None).result(timeout=3)
        if failure == "timeout":
            c.reader.attempts[key].h2d_deadline = time.monotonic()
        if failure == "wave":
            assert (c.target.entries[0].buffer[5] == 0xCC).all()
        assert c.reader.poll_h2d(*key) == c.reader.poll_h2d(*key) == "FAILED"
        assert c.reader.attempts[key].copy_failed
        done.set()
        assert c.reader.cancel_and_poll_quiescent(*key)
    stats = c.reader.snapshot()
    assert stats["h2d_errors"] + stats["h2d_timeouts"] == 2
    assert stats["breaker_trips"] == 1 and not c.submit((6, 2))


@pytest.mark.parametrize("cancel", [True, False])
def test_bandwidth_wait_obeys_deadline_and_cancel(cases, cancel):
    c = cases(wave_pages=1, bw_limit_mbps=1e-6, prefetch_timeout_s=30 if cancel else 0.05)
    c.seed()
    assert c.submit((8, 1))
    until(lambda: c.reader.snapshot().get("get_bandwidth_waits", 0))
    if cancel:
        c.reader.cancel_prefetch(8, 1)
        until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    else:
        c.wait_get((8, 1))
        assert c.reader.ready_end(8, 1, 0, 7) == 1
    assert c.reader.snapshot()["store_errors"] == int(not cancel)
    assert len(c.store.waves) == 1


def test_local_reaping_releases_live_flock_without_remote_ack(cases):
    c = cases(host_slots=1, pod_max_inflight=1)
    c.seed()
    peer = cases(host_slots=1, pod_max_inflight=1)
    peer.seed()
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    for owner in (c, peer):
        assert owner.submit((1, 1), 0, 1)
        owner.wait_get((1, 1))
    assert c.reader.commit_h2d(1, 1, 0, [1])
    c.reader.copy_worker.submit(lambda: None).result(timeout=3)
    assert not c.reader.cancel_and_poll_quiescent(1, 1)
    c.reader.quarantine(1)
    assert not peer.reader.commit_h2d(1, 1, 0, [2])
    done.set()
    c.reader.poll_local_resources()
    assert c.reader.snapshot()["active_attempts"] == c.reader.snapshot()["active_h2d"] == 0
    assert c.reader.free == [0]
    assert peer.reader.commit_h2d(1, 1, 0, [2])


def test_wedged_sdk_timeout_and_bounded_close_hold_arena(cases):
    c = cases(host_slots=1, prefetch_timeout_s=2, failure_threshold=1)
    release = threading.Event()
    c.store.before_get = lambda: release.wait()
    try:
        assert c.submit((1, 1))
        until(lambda: bool(c.store.waves))
        c.reader.attempts[1, 1].deadline = time.monotonic()
        c.reader.poll_local_resources()
        assert c.reader.snapshot()["breaker_trips"] == 1
        c.reader.cancel_prefetch(1, 1)
        closed = threading.Event()
        threading.Thread(target=lambda: (c.reader.close(), closed.set())).start()
        assert closed.wait(2)
        assert c.store.registered is not None
    finally:
        release.set()
    until(lambda: c.store.registered is None)
    assert c.reader.snapshot()["store_errors"] == 1


def test_wave_size_cannot_exceed_host_slot(cases):
    with pytest.raises(ValueError, match="wave_pages"):
        cases(wave_pages=8)


def test_checkpoint_replacement_rotates_full_and_draft_keys(tmp_path, monkeypatch):
    import os
    from test_sglang_draft_cache import mla, plan

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "memo"))
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"flash"}')
    weights = path / "part.safetensors"
    weights.write_bytes(b"version a")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": weights.name}}))
    args = SimpleNamespace(model_path=str(path), revision="constant")
    target = pool(False)

    def fingerprints():
        return (
            try_compute_full_cache_namespace(target, "fp8_e4m3", args),
            plan(mla(2), mla(1), vars(args)).fingerprint,
            plan(mla(2), mla(1), {"speculative_draft_model_path": str(path)}).fingerprint,
        )

    before = fingerprints()
    assert before == fingerprints()
    stamp = weights.stat()
    weights.write_bytes(b"version b")
    os.utime(weights, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert all(a != b for a, b in zip(before, fingerprints(), strict=True))
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "release-A")
    first, *unused = fingerprints()
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "release-B")
    assert first != fingerprints()[0]


def test_weight_fingerprint_hashes_all_medium_shard_bytes(tmp_path):
    from flexkv.integration.sglang.weights_identity import _sha256

    shard = tmp_path / "part.bin"
    with shard.open("wb") as output:
        output.truncate(32 << 20)
    before = _sha256(shard)
    with shard.open("r+b") as output:
        output.seek(16 << 20)
        output.write(b"x")
    assert _sha256(shard) != before


def test_large_safetensors_hashes_header_outside_sample_windows(tmp_path):
    from flexkv.integration.sglang.weights_identity import _sha256

    shard = tmp_path / "part.safetensors"
    header_len = 4 << 20
    with shard.open("wb") as output:
        output.write(header_len.to_bytes(8, "little"))
        output.write(b'{"__metadata__":{"revision":"a"}}'.ljust(header_len, b" "))
        output.truncate(80 << 20)
    before = _sha256(shard)
    with shard.open("r+b") as output:
        output.seek(3 << 19)
        output.write(b"\t")
    assert _sha256(shard) != before


def test_weight_fingerprint_ignores_memo_from_old_sampling_scheme(tmp_path, monkeypatch):
    import hashlib
    import os

    from flexkv.integration.sglang.weights_identity import _sha256, _shard_digest

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    shard = tmp_path / "part.bin"
    shard.write_bytes(b"weights")
    stat = shard.stat()
    memo_dir = tmp_path / "flexkv/weight-digests"
    memo_dir.mkdir(parents=True)
    memo = memo_dir / hashlib.sha256(os.fsencode(shard)).hexdigest()
    old_signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    memo.write_text(json.dumps([old_signature, "0" * 64]))
    assert _shard_digest(shard) == _sha256(shard)


@pytest.mark.parametrize("native", [True, False])
def test_ce_self_test_uses_pitched_scratch_and_untimed_event(monkeypatch, native):
    from unittest.mock import Mock
    from flexkv.integration.sglang import dsv41_decode_l3_scatter as scatter
    from contextlib import nullcontext

    stream = Mock(cuda_stream=17)
    events = []

    def event(**kwargs):
        assert not kwargs.get("enable_timing", False)
        result = Mock()
        events.append(result)
        return result

    def pitched(dst, dpitch, src, spitch, width, height, kind, handle):
        assert (dpitch, spitch, width, height, kind, handle) == (4, 8, 4, 2, 1, 17)
        for i in range(height):
            ctypes.memmove(dst + i * dpitch, src + i * spitch, width)
        return 0

    memcpy = Mock(side_effect=pitched)
    monkeypatch.setattr(scatter, "_memcpy2d", lambda: memcpy if native else None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    factory = Mock(return_value=stream)
    monkeypatch.setattr(torch.cuda, "stream_priority_range", lambda: (2, -1), raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    monkeypatch.setattr(torch.cuda, "Event", event)
    arange, empty = torch.arange, torch.empty
    monkeypatch.setattr(torch, "arange", lambda n, dtype, pin_memory: arange(n, dtype=dtype))
    monkeypatch.setattr(torch, "empty", lambda shape, dtype, device: empty(shape, dtype=dtype))
    device = torch.device("cuda:0")
    layout = SimpleNamespace(buffers=[SimpleNamespace(device=device)])
    engine = scatter.PageScatter(layout, "ce", 2, 1, 2)
    factory.assert_called_once_with(device=device, priority=2)
    assert engine.copy_method == ("ce_memcpy2d" if native else "ce_torch_copy")
    assert memcpy.call_count == int(native)
    for gate in events:
        gate.record.assert_called_once_with(stream)
    stream.synchronize.assert_called_once()


def test_legacy_alias_cannot_read_old_generation(cases, tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "new-generation")
    c = cases(compatible_namespaces=("legacy-layout", None))
    primary = c.seed()
    c.store.data.clear()
    c.seed("legacy-layout")
    assert c.submit((2, 1), 0, 1)
    c.wait_get((2, 1))
    assert c.reader.ready_end(2, 1, 0, 1) == 0
    c.reader.cancel_prefetch(2, 1)
    qualified = "legacy-layout:weights:" + c.ns.split(":weights:")[1]
    c.seed(qualified)
    assert c.submit((2, 2), 0, 1)
    c.wait_get((2, 2))
    assert c.reader.ready_end(2, 2, 0, 1) == 1
    assert primary[0] not in c.store.data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm Triton")
def test_native_scatter_masks_each_components_capacity():
    from flexkv.integration.sglang.dsv41_decode_l3_scatter import PageScatter

    a = torch.zeros((2, 8), dtype=torch.uint8, device="cuda")
    b = torch.zeros((4, 8), dtype=torch.uint8, device="cuda")
    layout = PageLayout([{"buffers": [a, b]}])
    scatter = PageScatter(layout, "triton", 1, 1, 1)
    with scatter.context():
        scatter._scatter_wave(torch.full_like(scatter.stage, 37), scatter.rows.fill_(2))
    scatter.stream.synchronize()
    assert a.count_nonzero() == 0 and b[2].eq(37).all()


def test_wait_budget_expires_across_nonblocking_scheduler_ticks(cases):
    c = cases(wait_budget_s=0.025)
    release = threading.Event()
    c.store.before_get = lambda: release.wait(2)
    try:
        assert c.submit((4, 1))
        assert c.reader.should_wait_for_prefetch(4, 1)
        until(lambda: not c.reader.should_wait_for_prefetch(4, 1))
        assert not c.reader.attempts[4, 1].get_done
        assert c.reader.ready_end(4, 1, 0, 7, wait_budget_s=0) == 0
    finally:
        release.set()


def test_mounted_checkout_can_load_only_native_extension_from_wheel(tmp_path):
    import os
    import shlex
    import shutil
    import sysconfig
    from pathlib import Path

    # Model an unbuilt checkout even when the test host itself has a local c_ext.
    source = tmp_path / "checkout"
    (source / "flexkv").mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "flexkv/__init__.py", source / "flexkv/__init__.py")
    dist = tmp_path / "flexkv-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: flexkv\nVersion: 1.0\n")
    package = tmp_path / "flexkv"
    package.mkdir()
    (package / "__init__.py").write_text('raise AssertionError("stale wheel Python loaded")')
    c_file = tmp_path / "stub.c"
    c_file.write_text(
        "#include <Python.h>\n"
        'static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "c_ext", NULL, -1, NULL};\n'
        "PyMODINIT_FUNC PyInit_c_ext(void) { return PyModule_Create(&module); }\n"
    )
    binary = package / ("c_ext" + sysconfig.get_config_var("EXT_SUFFIX"))
    linker = shlex.split(sysconfig.get_config_var("LDSHARED") or "")
    include = Path(sysconfig.get_path("include"))
    if not linker or not shutil.which(linker[0]) or not (include / "Python.h").is_file():
        pytest.skip("Python extension compiler unavailable")
    subprocess.run([*linker, "-fPIC", "-I", str(include), str(c_file), "-o", str(binary)], check=True)
    env = dict(os.environ, FLEXKV_ROOT=str(source), PYTHONPATH=os.pathsep.join(map(str, (source, tmp_path))))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import flexkv, sys; from pathlib import Path; from flexkv import c_ext; "
            "assert Path(flexkv.__file__).resolve().parent.parent == Path(sys.argv[1]); "
            "assert Path(c_ext.__file__) == Path(sys.argv[2]); "
            "assert sys.modules['flexkv.c_ext'] is c_ext",
            str(source),
            str(binary),
        ],
        cwd=source,
        env=env,
        check=True,
    )


@pytest.mark.parametrize("limit_mbps", [0.0, 0.5])
def test_130k_tokens_adopt_all_507_pages_across_32_waves(tmp_path, limit_mbps):
    tokens = np.arange(130_000, dtype=np.int64)
    pages = len(tokens) // PAGE
    store = MemoryStore()
    ns = "sglang-full-cache-v1:test"
    width = 128
    dest = torch.zeros((pages + 1, width), dtype=torch.uint8)
    layout = PageLayout([{"buffers": [dest]}])
    settings = PullSettings(slot_bytes=pages * width, pod_lock_dir=str(tmp_path), bw_limit_mbps=limit_mbps)
    hashes = SequenceMeta(tokens, PAGE, cache_namespace(ns)).block_hashes
    for i, h in enumerate(hashes):
        store.data[build_key(int(h), PoolKind.KV)] = bytes([i % 251]) * width
    reader = DecodeL3Reader(layout, ns, store._config, settings, client_factory=lambda _: store)
    try:
        assert reader.submit_prefetch(1, 1, tokens, 0, pages)
        until(lambda: reader.attempts[1, 1].get_done)
        assert len(store.waves) == 32 and reader.ready_end(1, 1, 0, pages) == 507
        assert reader.commit_h2d(1, 1, 0, list(range(1, pages + 1)))
        until(lambda: reader.poll_h2d(1, 1) == "READY")
        reader.finish(1, 1, None)
        assert dest[1:, 0].tolist() == [i % 251 for i in range(pages)]
        assert reader.snapshot()["adopted_pages"] == 507
    finally:
        reader.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm Triton")
def test_native_gather_scatter_offsets_cross_signed_32_bit_boundary():
    from flexkv.integration.sglang.dsv41_decode_l3_kernels import _gather_rows, _scatter_rows

    stride = 1 << 30
    if torch.cuda.mem_get_info()[0] < 3 << 30:
        pytest.skip("requires 3 GiB free for the 2 GiB addressing boundary")
    # Three one-byte rows at offsets 0, 2^30 and 2^31. The rest is never touched.
    stage = torch.empty(2 * stride + 1, dtype=torch.uint8, device="cuda")
    buf = torch.tensor([[0], [19], [37], [71]], dtype=torch.uint8, device="cuda")
    layout = PageLayout([{"buffers": [buf]}])
    rows = torch.arange(1, 4, device="cuda", dtype=torch.int64)
    _gather_rows[(1, 3)](rows, layout.ptrs, layout.capacities, layout.tile_map, stage, rows, 4, stride, 1, False)
    assert stage[::stride].tolist() == [19, 37, 71]
    buf.zero_()
    _scatter_rows[(1, 3)](rows, layout.ptrs, layout.capacities, layout.tile_map, stage, stride, 1)
    assert buf.flatten().tolist() == [0, 19, 37, 71]


def test_finished_h2d_releases_gpu_even_with_outstanding_host_get(cases):
    c = cases(host_slots=1, pod_max_inflight=1)
    release = threading.Event()
    second = threading.Event()

    def slow_wave():
        if len(c.store.waves) == 2:
            second.set()
            release.wait()

    c.store.before_get = slow_wave
    c.seed()
    try:
        assert c.submit((4, 7))
        assert second.wait(3)
        assert c.reader.commit_h2d(4, 7, 0, [1, 2])
        until(lambda: c.reader.poll_h2d(4, 7) == "READY")
        assert c.reader.cancel_and_poll_quiescent(4, 7, gpu_only=True)
        assert not c.reader.cancel_and_poll_quiescent(4, 7)
        assert not c.reader.has_free_slot_and_accepting()
    finally:
        release.set()
    until(c.reader.has_free_slot_and_accepting)
    assert c.reader.snapshot()["active_h2d"] == 0


def test_decoupled_get_wave_pages_and_full_prefix_wait_budget(cases):
    c = cases(wave_pages=2, get_wave_pages=4, wait_budget_s=0.5)
    c.seed()
    wave1_done, release_wave2 = threading.Event(), threading.Event()

    def gate_second_wave():
        if len(c.store.waves) == 2:
            wave1_done.set()
            assert release_wave2.wait(3)

    c.store.before_get = gate_second_wave
    try:
        assert c.submit((9, 1))
        assert wave1_done.wait(2)
        until(lambda: c.reader.attempts[9, 1].ready == 4)
        # Wave 1 is staged (ready=4 > start=0), but wave 2 (pages 4..7) is still
        # in flight within wait_budget_s: scheduler ticks must keep waiting for get_done.
        assert c.reader.should_wait_for_prefetch(9, 1)
    finally:
        release_wave2.set()
    until(lambda: not c.reader.should_wait_for_prefetch(9, 1))
    assert c.reader.attempts[9, 1].get_done
    assert [len(w) for w in c.store.waves] == [4, 3]
    assert c.reader.ready_end(9, 1, 0, 7, wait_budget_s=0) == 7
    assert c.reader.commit_h2d(9, 1, 0, list(range(1, 8)))
    until(lambda: c.reader.poll_h2d(9, 1) == "READY")
    c.reader.finish(9, 1, None)
    snap = c.reader.snapshot()
    assert snap["adopted_pages"] == 7
    assert snap["get_wave_pages"] == 4 and snap["h2d_wave_pages"] == 2


def image_request(tokens, *images):
    ids = array("q", tokens)
    items = []
    for pad, offsets in images:
        items.append(SimpleNamespace(modality="IMAGE", pad_value=pad, offsets=offsets))
        for start, end in offsets:
            ids[start : end + 1] = array("q", [pad]) * (end - start + 1)
    return SimpleNamespace(origin_input_ids=ids, multimodal_inputs=SimpleNamespace(mm_items=items))


@pytest.mark.parametrize("cap,expected", [(None, 14), (-1, 0), (3, 1), (10, 4), (100, 14)])
def test_multimodal_inclusive_spans_and_prefix_cap(cap, expected):
    req = image_request(range(32), (MM_PAD_MAX_VALUE, [(25, 27), (8, 16)]), (MM_PAD_SHIFT_VALUE, [(2, 3)]))
    req.multimodal_inputs.mm_items[0].modality = SimpleNamespace(name="IMAGE")
    assert inspect_multimodal_l3_request(req, max_token_len=cap) == (True, expected, 14)
    assert is_multimodal_l3_compatible(req)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("modality", "AUDIO"),
        ("modality", SimpleNamespace(name="VIDEO")),
        ("modality", None),
        ("pad_value", None),
        ("pad_value", True),
        ("pad_value", 1e6),
        ("pad_value", MM_PAD_SHIFT_VALUE - 1),
        ("pad_value", MM_PAD_MAX_VALUE + 1),
        ("offsets", []),
        ("offsets", object()),
        ("offsets", [None]),
        ("offsets", [(1,)]),
        ("offsets", [(True, 2)]),
        ("offsets", [(0, 2.0)]),
        ("offsets", [(4, 2)]),
        ("offsets", [(-1, 2)]),
        ("offsets", [(2, 16)]),
        ("offsets", [(2, 4), (4, 6)]),
    ],
)
def test_invalid_image_item_is_ineligible(attribute, value):
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    setattr(req.multimodal_inputs.mm_items[0], attribute, value)
    assert inspect_multimodal_l3_request(req) == (False, 0, 0)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("multimodal_inputs", object()),
        ("multimodal_inputs", SimpleNamespace(mm_items=object())),
        ("multimodal_inputs", SimpleNamespace(mm_items=[None])),
        ("mm_features", [object()]),
        ("mm_features", torch.zeros(2)),
        ("origin_input_ids", None),
        ("origin_input_ids", array("q")),
    ],
)
def test_invalid_mm_envelope(attribute, value):
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    setattr(req, attribute, value)
    assert not is_multimodal_l3_compatible(req)


@pytest.mark.parametrize("bad_position", [6, 7, 9])
def test_validate_entire_pad_even_beyond_candidate(bad_position):
    req = image_request(range(12), (MM_PAD_SHIFT_VALUE, [(6, 9)]))
    req.origin_input_ids[bad_position] = 4
    assert inspect_multimodal_l3_request(req, max_token_len=3) == (False, 0, 0)


def test_empty_mm_and_mrope():
    req = SimpleNamespace(mm_features=torch.empty(0))
    assert inspect_multimodal_l3_request(req) == (True, 0, 0)
    req.multimodal_inputs = SimpleNamespace(mm_items=())
    assert inspect_multimodal_l3_request(req) == (True, 0, 0)
    for attr in ("mrope_positions", "mrope_position_delta"):
        setattr(req.multimodal_inputs, attr, torch.tensor(0))
        assert not is_multimodal_l3_compatible(req)
        delattr(req.multimodal_inputs, attr)


def test_session_mm_compatibility_is_rechecked_after_in_place_merge():
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    req.session = object()
    compatible = DecodeL3Writer._is_multimodal_compatible
    assert compatible(req)
    items = req.multimodal_inputs.mm_items
    new_item = SimpleNamespace(modality="IMAGE", pad_value=MM_PAD_MAX_VALUE, offsets=[(10, 11)])
    items.append(new_item)
    assert not compatible(req)
    req.origin_input_ids[10:12] = array("q", [new_item.pad_value]) * 2
    new_item.offsets[0] = (10, 10)
    assert compatible(req)
    new_item.pad_value = MM_PAD_SHIFT_VALUE
    assert not compatible(req)


@pytest.mark.parametrize("session", [None, object()])
def test_writer_hashes_prompt_snapshot_without_locking_request_array(session):
    prompt = array("q", range(PAGE + 3))
    expected = np.array(prompt[:PAGE], dtype=np.int64, copy=True)
    req = SimpleNamespace(
        session=session,
        origin_input_ids=prompt,
        output_ids=array("q", range(PAGE - 2)),
        owned_kv_len=lambda: 2 * PAGE,
        skip_radix_cache_insert=False,
        finished_len=None,
        input_embeds=None,
        beam_group=None,
        kv_rotation_base=0,
        kv=SimpleNamespace(req_pool_idx=0),
        extra_key=None,
        cache_salt=None,
    )
    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.enabled, writer.backfill_prompt = True, False
    writer.cache_format_namespace = "writer-seed"
    writer._emit_range = Mock()
    writer.checkpoint(req)
    writer._emit_range.assert_called_once()
    state = req._decode_l3_prefix
    assert state.prompt_seed_len == PAGE
    oracle = namespace_hasher(state.namespace)
    oracle.update(expected)
    if session is not None:
        del prompt[PAGE - 4 :]
        prompt.extend([-1] * 7)
    hasher = namespace_hasher(state.namespace)

    def update(seed):
        assert state.prompt_seed_src is None
        del prompt[-2:]
        prompt.extend([1, 2, 3, 4])
        hasher.update(seed)

    writer._hasher = lambda namespace: SimpleNamespace(update=update, digest=hasher.digest)
    assert writer._ensure_hasher(state).digest() == oracle.digest()
    assert state.prompt_seed_len == 0


@pytest.mark.parametrize("backfill", [False, True])
def test_image_prefill_reader_writer_keys_and_full_payload(cases, monkeypatch, backfill):
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    c = cases()
    prompt = 5 * PAGE
    req = image_request(c.tokens[:prompt], (MM_PAD_SHIFT_VALUE, [(250, 270)]), (MM_PAD_MAX_VALUE, [(911, 1200)]))
    c.tokens[:prompt] = req.origin_input_ids
    keys = c.seed()
    reference = c.store.data.copy()
    assert c.reader.submit_prefetch(
        5, 1, req.origin_input_ids, 0, 5, extra_key="model", cache_salt="tenant", mm_candidate_tokens=311
    )
    c.wait_get((5, 1))
    assert c.reader.commit_h2d(5, 1, 0, [1, 2, 3, 4, 5])
    until(lambda: c.reader.poll_h2d(5, 1) == "READY")
    c.reader.finish(5, 1, None)
    assert c.reader.snapshot()["mm_prefetch_attempts"] == 1
    # Supply reference KV for two newly generated pages after the restored prompt.
    for src, dst in zip(c.source.buffers, c.target.buffers, strict=True):
        dst[6:8] = src[[7, 4]]
    c.store.data = {} if backfill else {k: reference[k] for k in keys[:5]}

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.backfill_prompt, writer.export_swa = backfill, False
    writer.cache_format_namespace, writer.client = c.ns, c.store
    writer.full, writer.swa = c.target, None
    writer.lock, writer.stats, writer.free = threading.Lock(), Counter(), queue.Queue()
    writer.free.put(0)
    writer.host = torch.empty((1, 7 * c.target.size), dtype=torch.uint8)
    writer.valid = torch.ones((1, 1), dtype=torch.bool)
    writer.table = torch.arange(PAGE, 8 * PAGE).view(1, -1)
    writer.allocator = SimpleNamespace(translate_kv_indices_for_transfer=lambda rows: rows)

    def gather_and_publish(captures, *, copy_done):
        # Replace only the GPU stream/DMA submission with synchronous CPU gather.
        (item,) = captures
        writer.full.gather(item.rows, writer.host[item.slot])
        writer._publish([Transfer(item.slot, item.prefix, item.tokens, item.count, False, None, time.monotonic())])

    writer._flush_staged_captures = gather_and_publish
    req.extra_key, req.cache_salt = "model", "tenant"
    req.skip_radix_cache_insert = False
    req.input_embeds = req.beam_group = req.kv_rotation_base = req.finished_len = None
    req.output_ids = array("q", range(prompt, prompt + PAGE + 1))
    req.owned_kv_len = lambda: prompt + len(req.output_ids) - 1
    req.kv = SimpleNamespace(req_pool_idx=0, swa_evicted_seqlen=0)
    validate = Mock(wraps=is_multimodal_l3_compatible)
    monkeypatch.setattr(writer_module, "is_multimodal_l3_compatible", validate)
    writer.checkpoint(req)
    for token in range(prompt + PAGE + 1, prompt + 2 * PAGE + 1):
        req.output_ids.append(token)
        writer.checkpoint(req)
    assert c.store.data == reference
    assert writer.stats["full_pages"] == (7 if backfill else 2)
    assert writer.stats["mm_requests_recorded"] == 1
    validate.assert_called_once_with(req)
    req.origin_input_ids = req.origin_input_ids[:]
    req.origin_input_ids[251] = 0
    assert not writer._is_multimodal_compatible(req)
    assert validate.call_count == 2


@pytest.mark.parametrize(
    "name,bad",
    [
        ("cost_model", 1),
        ("min_pull_pages", 0),
        ("min_commit_pages", float("inf")),
        ("probe_wave_pages", 1.5),
        ("slot_reserve_pages", True),
        ("cold_hit_threshold", -0.1),
        ("cold_hit_threshold", 1.01),
        ("cold_hit_threshold", float("nan")),
        ("pd_rdma_bw_mbps", 0),
        ("pd_rdma_bw_mbps", 1e-320),
        ("pd_rdma_bw_mbps", float("inf")),
        ("min_net_gain_ms", float("nan")),
        ("min_net_gain_ms", float("inf")),
        ("min_net_gain_ms", -0.1),
        ("max_decode_load", 0),
        ("max_decode_load", 1.01),
        ("max_decode_load", float("nan")),
    ],
)
def test_invalid_cost_settings(name, bad):
    with pytest.raises(ValueError):
        PullSettings(**{name: bad})


def test_cost_admission_rules_and_probe_floor():
    settings = PullSettings(cost_model=True)
    model = DecodeL3CostModel(settings, slot_pages=64)
    args = dict(candidate_pages=32, page_bytes=2_000_000, free_slots=2, total_slots=2, active_h2d=0, max_inflight=1)
    assert DecodeL3CostModel(PullSettings(), 1).evaluate_admission(**(args | {"candidate_pages": 1})) == (True, None)

    def evaluate(**overrides):
        return model.evaluate_admission(**(args | overrides))

    assert evaluate(candidate_pages=3) == (False, "skip_cost_min_pages")
    assert evaluate(free_slots=1) == (False, "skip_cost_slot_reserve")
    assert evaluate(free_slots=1, candidate_pages=64) == (True, None)
    assert evaluate(free_slots=1, mm_candidate_tokens=4 * PAGE - 1) == (False, "skip_cost_slot_reserve")
    assert evaluate(free_slots=1, mm_candidate_tokens=4 * PAGE) == (True, None)
    assert evaluate(decode_load=0.9, active_h2d=1) == (False, "skip_cost_tpot_pressure")
    assert evaluate(page_bytes=32, mm_candidate_tokens=32 * PAGE) == (False, "skip_cost_low_roi")
    model.ewma_hit_rate = 0.0
    assert evaluate() == (True, None)


def test_cost_model_calibration():
    model = DecodeL3CostModel(PullSettings(cost_model=True), 128)
    model.observe_attempt_result(0, 64)
    model.observe_store_wave(32_000_000, 4, 4, 0.002)
    store_bw = 8000 * 0.8 + 0.2 * (32_000_000 / (0.0012 * 1e6))
    assert model.ewma_store_mbps == pytest.approx(store_bw)
    assert model.ewma_store_rpc_ms == pytest.approx(0.8 * 0.8 + 0.2 * 0.05)
    assert model.zero_hit_streak == 0
    model.observe_h2d_copy(32_000_000, 1)
    assert model.ewma_h2d_mbps == 25600
    model.observe_attempt_result(2, 4)
    assert model.ewma_hit_rate == pytest.approx(0.65 * 0.75**2 + 0.25 * 0.5)
    model.observe_store_wave(1, 0, 1, 1e6)
    assert model.ewma_store_rpc_ms == 50 and model.ewma_store_mbps == pytest.approx(store_bw)
    model.observe_h2d_copy(32_000_000, 1e-6)
    assert model.ewma_h2d_mbps == 200000


def test_pod_pressure_rejects_before_get_and_preserves_last_slot_for_large_prefix(cases, monkeypatch):
    c = cases(cost_model=True, pod_max_inflight=2, pd_rdma_bw_mbps=1)
    c.seed()
    get = Mock(wraps=c.store.batch_get)
    monkeypatch.setattr(c.store, "batch_get", get)
    first, last = c.reader.pod_paths
    with last.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert not c.submit((1, 1), end=4)
        with first.open("a") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not c.submit((1, 2))
        get.assert_not_called()
        stats = c.reader.snapshot()
        assert stats["skip_cost_pod_pressure"] == 2
        assert stats["prefetched_bytes"] == stats["prefetch_attempts"] == stats["active_attempts"] == 0
        assert len(c.reader.free) == c.reader.settings.host_slots
        assert c.submit((1, 3))
        c.wait_get((1, 3))
        assert c.reader.ready_end(1, 3, 0, 7) == 7
        assert c.reader.commit_h2d(1, 3, 0, list(range(1, 8)))
    assert c.reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 0


def test_adoption_feedback_tightens_admission_and_recovers():
    model = DecodeL3CostModel(PullSettings(cost_model=True), slot_pages=1024)

    def admit(pages, **hints):
        return model.evaluate_admission(pages, 417_920, 3, 4, 1, 2, **hints)

    assert model.snapshot()["ewma_adoption_rate"] == 0.9
    assert admit(8) == (True, None)
    model.observe_adoption(0, 8)
    assert model.snapshot()["ewma_adoption_rate"] == pytest.approx(0.72)
    assert admit(8) == (False, "skip_cost_low_roi")
    assert admit(384, decode_load=0.9, pod_busy=7, pod_max_inflight=8) == (True, None)
    before = model.snapshot()
    model.observe_adoption(0, 0)
    assert model.snapshot() == before
    for _ in range(8):
        model.observe_adoption(8, 8)
    assert admit(8) == (True, None)
    stats = model.snapshot()
    assert stats["ewma_adoption_rate"] > 0.9
    assert stats["wasted_prefetched_pages"] == 8 and stats["settled_prefetched_pages"] == 72


@pytest.mark.parametrize(
    "cold,adoption,expected",
    [
        (False, 0.90, [32, 64, 128]),
        (True, 0.90, [16, 32, 96, 128]),
        (False, 0.70, [16, 32, 96, 128]),
    ],
)
def test_progressive_get_wave_sizes(cold, adoption, expected):
    model = DecodeL3CostModel(PullSettings(cost_model=True), 1024)
    model.ewma_adoption_rate = adoption
    if cold:
        model.zero_hit_streak = 2
    ready = 0
    for wave in expected:
        assert model.select_get_wave_pages(128, ready) == wave
        ready += wave
    assert model.select_get_wave_pages(8, 0) == 8
    assert model.select_get_wave_pages(8, ready) == 8
    assert DecodeL3CostModel(PullSettings(), 1024).select_get_wave_pages(128, 0) == 128


def test_commit_counts_late_and_noncontiguous_store_hits_once(cases):
    c = cases(cost_model=True, pd_rdma_bw_mbps=1, get_wave_pages=4, host_slots=1, pod_max_inflight=1)
    peer = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    keys = c.seed()
    del c.store.data[keys[5]]
    entered, release = threading.Event(), threading.Event()

    def hold_second_wave():
        if len(c.store.waves) == 2:
            entered.set()
            assert release.wait(3)

    c.store.before_get = hold_second_wave
    copied = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=copied.is_set)
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        assert c.reader.ready_end(1, 1, 0, 7) == 4
        assert c.reader.commit_h2d(1, 1, 1, [1, 2])
        until(lambda: c.reader.attempts[(1, 1)].event_recorded)
        assert c.reader.poll_h2d(1, 1) == "PENDING"
        assert not peer.submit((2, 1))
        copied.set()
        assert c.reader.poll_h2d(1, 1) == "READY"
        assert peer.submit((2, 2))  # H2D is free before the scheduler finishes the remote handoff.
        c.reader.finish(1, 1, None)
        assert not c.reader.has_free_slot_and_accepting()  # The trailing GET still owns the host slot.
        assert c.reader.snapshot()["cost_model"]["settled_prefetched_pages"] == 0
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    c.reader.cancel_prefetch(1, 1)
    c.reader.close()
    stats = c.reader.snapshot()
    assert stats["prefetched_pages"] == 4 and stats["adopted_pages"] == 2
    model = stats["cost_model"]
    assert model["settled_prefetched_pages"] == 6 and model["wasted_prefetched_pages"] == 4
    assert model["ewma_adoption_rate"] == pytest.approx(0.9 * 0.8 + 0.2 * (2 / 6))


@pytest.mark.parametrize("elapsed_ms", [0, 8])
def test_untimed_h2d_observes_wall_clock_only_on_first_ready(cases, monkeypatch, elapsed_ms):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert c.reader.commit_h2d(1, 1, 0, [1, 2])
    job = c.reader.attempts[(1, 1)]
    until(lambda: job.event_recorded)
    assert c.reader.scatter.copy_starts == [] and job.copy_submitted_at == now[0]
    with monkeypatch.context() as m:
        # Exercise untimed GPU polling after the CPU fixture completed the physical copy.
        m.setattr(c.reader.scatter, "gpu", True)
        m.setattr(c.reader.scatter.events[job.slot], "query", Mock(side_effect=[False, True, True]))
        assert c.reader.poll_h2d(1, 1) == "PENDING"
        assert c.reader.cost_model.ewma_h2d_mbps == 24000
        now[0] += elapsed_ms / 1000
        assert c.reader.poll_h2d(1, 1) == "READY"
        expected = 24000 * 0.8 + 0.2 * 2 * c.target.size / (max(0.05, elapsed_ms) * 1000)
        assert c.reader.cost_model.ewma_h2d_mbps == pytest.approx(expected)
        assert c.reader.poll_h2d(1, 1) == "READY"
        assert c.reader.cost_model.ewma_h2d_mbps == pytest.approx(expected)


@pytest.mark.parametrize("cancel", [False, True])
def test_commit_retries_pod_slot_without_blocking_cancel(cases, monkeypatch, cancel):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    first_miss = threading.Event()
    take_slot = c.reader._take_pod_slot

    def probed_take():
        fd = take_slot()
        if fd is None:
            first_miss.set()
        return fd

    monkeypatch.setattr(c.reader, "_take_pod_slot", probed_take)
    # Leave enough real time for the peer thread to be scheduled on a busy CI host.
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: time.monotonic() / 1000))
    with c.reader.pod_paths[0].open("a") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def release():
            assert first_miss.wait(3)
            with c.reader.condition:
                if cancel:
                    c.reader.cancel_prefetch(1, 1)
                fcntl.flock(peer, fcntl.LOCK_UN)

        released = c.reader.get_workers.submit(release)
        assert c.reader.commit_h2d(1, 1, 0, list(range(1, 8))) is (not cancel)
        released.result(timeout=3)
    stats = c.reader.snapshot()
    assert stats["adopted_pages"] == (0 if cancel else 7)
    assert stats["cost_model"]["wasted_prefetched_pages"] == (7 if cancel else 0)
    assert stats.get("skip_pod_limit", 0) == 0


def test_commit_pod_retry_expires_within_budget(cases, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    now = [0.0]
    waits = []

    def advance(delay):
        waits.append(delay)
        now[0] += delay

    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(c.reader.condition, "wait", advance)
    with c.reader.pod_paths[0].open("a") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not c.reader.commit_h2d(1, 1, 0, [1, 2])
    assert 0 < max(waits) <= 0.0002 and sum(waits) == pytest.approx(0.0015)
    assert c.reader.snapshot()["skip_pod_limit"] == 1
    c.reader.cancel_prefetch(1, 1)
    assert c.reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 7


def test_store_wave_island_hits_calibrate_bandwidth_without_resetting_discovery():
    model = DecodeL3CostModel(PullSettings(cost_model=True), 64)
    model.observe_attempt_result(0, 64)
    model.cold_probe_skips = 2
    model.observe_store_wave(2 * 417_920, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == pytest.approx(0.8 * 8000 + 0.2 * 417.92)
    assert model.zero_hit_streak == 1 and model.cold_probe_skips == 2
    bw = model.ewma_store_mbps
    model.observe_store_wave(2 * 4096, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == bw
    model.observe_store_wave(2 * 4096, 1, 2, 0.001, transfer_hit_pages=1)
    assert model.zero_hit_streak == model.cold_probe_skips == 0
    assert model.ewma_store_mbps == bw


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_cost_model_rejects_nonfinite_samples_and_defaults_nonfinite_hints(invalid):
    model = DecodeL3CostModel(PullSettings(cost_model=True, wait_budget_s=0.035), 64)
    before = model.snapshot()
    model.observe_store_wave(4_000_000, 4, 4, invalid)
    model.observe_h2d_copy(4_000_000, invalid)
    assert model.snapshot() == before
    args = (64, 417_920, 2, 2, 0, 1)
    assert model.evaluate_admission(*args, decode_load=invalid, suffix_tokens=invalid) == (True, None)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0, suffix_tokens=0)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert baseline > 0
    job.decode_load = job.suffix_tokens = invalid
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == baseline
    assert model.compute_wait_budget_s(job, 417_920, 0, 1, decode_load=invalid) == baseline


def test_store_congestion_reduces_admission_and_wait_unless_prefill_can_overlap():
    model = DecodeL3CostModel(PullSettings(cost_model=True, pd_rdma_bw_mbps=12000.0, wait_budget_s=0.035), 64)
    args = (64, 417_920, 2, 2, 0, 1)
    job = SimpleNamespace(start=0, ready=16, target_end=64, decode_load=0.0, suffix_tokens=0)
    assert model.evaluate_admission(*args) == (True, None)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    model.ewma_store_mbps = 100
    assert model.evaluate_admission(*args) == (False, "skip_cost_low_roi")
    congested = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert 0 < congested < baseline / 20
    job.suffix_tokens = 150_000
    # Overlap hides request latency. Wasted traffic on the slow Store still costs fabric time.
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (False, "skip_cost_low_roi")
    for _ in range(16):
        model.observe_adoption(64, 64)
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (True, None)
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) > baseline


def test_flash_12k_multimodal_admitted_after_large_cross_node_wave():
    model = DecodeL3CostModel(PullSettings(cost_model=True, wait_budget_s=0.035), 128)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.001)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.0052)
    assert model.ewma_store_rpc_ms == 0.8
    assert model.evaluate_admission(48, 417_920, 2, 4, 0, 2, suffix_tokens=256, mm_candidate_tokens=212) == (
        True,
        None,
    )


def test_cost_commit_rejects_short_prefix_before_consuming_resources(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1)
    keys = c.seed()
    del c.store.data[keys[1]]
    assert not c.submit((1, 1), 0, 3)
    assert c.reader.snapshot()["skip_cost_min_pages"] == 1 and not c.store.waves
    assert c.submit((1, 2))
    c.wait_get((1, 2))
    assert not c.reader.commit_h2d(1, 2, 0, [1])
    stats = c.reader.snapshot()
    assert stats["active_h2d"] == stats["adopted_pages"] == 0 and stats["skip_cost_min_commit_pages"] == 1
    c.reader.cancel_prefetch(1, 2)
    assert len(c.reader.free) == c.reader.settings.host_slots


def test_last_slot_and_load_use_actual_reader_occupancy(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    assert not c.submit((2, 1), end=4)  # Last slot reserved for a full seven-page slot.
    assert c.reader.commit_h2d(1, 1, 0, [1, 2])
    hints = dict(mm_candidate_tokens=4 * PAGE, extra_key="model", cache_salt="tenant")
    waves = len(c.store.waves)
    assert not c.reader.submit_prefetch(2, 2, c.tokens, 0, 4, decode_load=1, **hints)
    assert not c.reader.submit_prefetch(2, 3, c.tokens, 0, 4, decode_load=0, **hints)
    assert len(c.store.waves) == waves
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    c.reader.finish(1, 1, None)
    assert c.reader.submit_prefetch(2, 4, c.tokens, 0, 4, decode_load=0, **hints)
    c.wait_get((2, 4))
    stats = c.reader.snapshot()
    assert stats["skip_cost_slot_reserve"] == 1 and stats["skip_cost_rank_busy"] == 2
    assert stats["prefetch_attempts"] == 2 and stats["mm_prefetch_attempts"] == 1


def test_wait_probability_and_saturation_bounds():
    model = DecodeL3CostModel(
        PullSettings(cost_model=True, pd_rdma_bw_mbps=12000.0, wait_budget_s=0.035), slot_pages=128
    )
    for _ in range(4):
        model.observe_attempt_result(0, 64)
    job = SimpleNamespace(start=5, ready=5, target_end=69, decode_load=0.0, suffix_tokens=0)

    def budget(size, active=0):
        return model.compute_wait_budget_s(job, size, active, 1)

    assert budget(100_000_000) == 0
    job.ready += 1
    assert budget(100_000_000) == 0.035
    normal = budget(2_000_000)
    nbytes = 63 * 2_000_000
    save_s = nbytes / 12e9
    store_s = 0.0008 + nbytes / 8e9
    assert normal == pytest.approx(0.85 * (save_s - nbytes / 24e9) * save_s / store_s)
    assert budget(2_000_000, active=1) == pytest.approx(normal / 2)
    job.mm_candidate_tokens = 64 * PAGE
    assert budget(2_000_000) == normal
    job.suffix_tokens = 4096
    assert budget(2_000_000) == pytest.approx(0.85 * (save_s - nbytes / 24e9))
    job.ready = job.target_end
    assert budget(100_000_000) == 0
    assert model.last_dynamic_wait_ms == 0


def test_unconfirmed_wait_caps_at_store_rpc_multiple():
    model = DecodeL3CostModel(PullSettings(cost_model=True, pd_rdma_bw_mbps=1, wait_budget_s=0.035), 64)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0)
    store_s = 0.0008 + 64 * 417_920 / 8e9
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == pytest.approx(2.5 * store_s)


def test_cancelled_cold_probe_can_rediscover_hits_without_adopting_them(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1, probe_wave_pages=2)
    c.seed()
    for _ in range(4):
        c.reader.cost_model.observe_attempt_result(0, 7)
    entered, release = threading.Event(), threading.Event()

    def hold_probe():
        entered.set()
        assert release.wait(3)

    c.store.before_get = hold_probe
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        c.reader.cancel_prefetch(1, 1)
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    stats = c.reader.snapshot()
    assert stats["prefetched_pages"] == stats["adopted_pages"] == 0
    assert stats["cost_model"]["zero_hit_streak"] == 0
    assert stats["cost_model"]["wasted_prefetched_pages"] == stats["cost_model"]["settled_prefetched_pages"] == 2
    assert stats["cost_model"]["ewma_adoption_rate"] == pytest.approx(0.72)


@pytest.mark.parametrize("contended,misses", [(False, 100), (True, 10)])
def test_flash_default_cost_policy_recovers_after_cold_misses(tmp_path, monkeypatch, contended, misses):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    # Exercise production page size with the in-memory SDK. Use a fixed clock
    # so host test timing does not train or throttle the Store cost estimates.
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: 0.0))
    pages, page_bytes = 64, 417_920
    layout = PageLayout([{"buffers": [torch.empty((2, page_bytes), dtype=torch.uint8)]}])
    store = MemoryStore()
    tokens = np.arange(pages * PAGE, dtype=np.int64)
    namespace = "flash"
    settings = PullSettings(
        cost_model=True, slot_bytes=pages * page_bytes, get_wave_pages=pages, pod_lock_dir=str(tmp_path)
    )
    reader = DecodeL3Reader(layout, namespace, store._config, settings, client_factory=lambda cfg: store)

    def wait_get(key):
        with reader.condition:
            assert reader.condition.wait_for(lambda: reader.attempts[key].get_done, 3)

    try:
        for i in range(misses):
            key = (1, i)
            assert reader.submit_prefetch(*key, tokens, 0, pages)
            wait_get(key)
            if not contended or i != misses - 1:
                reader.cancel_prefetch(*key)
        assert reader.cost_model.ewma_hit_rate < 0.05
        assert [len(wave) for wave in store.waves] == [32] * 2 + [16] * (misses - 2)
        for i in range(3 if contended else 0):
            assert not reader.submit_prefetch(2, i, tokens, 0, pages)
            assert reader.cost_model.snapshot()["cold_probe_skips"] == i + 1
        hashes = SequenceMeta(tokens, PAGE, [namespace]).block_hashes
        page = bytes(page_bytes)
        store.data = {build_key(int(h), PoolKind.KV): page for h in hashes}
        assert reader.submit_prefetch(2, 3, tokens, 0, pages)
        wait_get((2, 3))
        assert reader.ready_end(2, 3, 0, pages) == pages
        assert [len(wave) for wave in store.waves[misses:]] == [16, 32, 16]
        stats = reader.snapshot()["cost_model"]
        assert stats["zero_hit_streak"] == stats["cold_probe_skips"] == 0
        assert stats["cost_cold_probes"] == misses - 1 and not reader.cost_model.is_cold()
    finally:
        reader.close()


def test_cold_probes_recover_in_one_wave(cases):
    c = cases(cost_model=True, get_wave_pages=64, slot_bytes=2 << 20, pd_rdma_bw_mbps=100)
    pages = 144
    c.tokens = np.arange(pages * PAGE, dtype=np.int64)
    for attempt in range(12):
        assert c.submit((1, attempt), end=pages)
        c.wait_get((1, attempt))
        c.reader.cancel_prefetch(1, attempt)
    assert [len(w) for w in c.store.waves] == [32, 32] + [16] * 10
    assert c.reader.cost_model.ewma_hit_rate < 0.025
    hashes = SequenceMeta(c.tokens, PAGE, cache_namespace(c.ns, "model", "tenant")).block_hashes
    c.store.data = {build_key(int(h), PoolKind.KV): bytes(c.target.size) for h in hashes}
    assert c.submit((2, 1), end=pages)
    c.wait_get((2, 1))
    assert [len(w) for w in c.store.waves[12:]] == [16, 32, 64, 32]
    snap = c.reader.snapshot()["cost_model"]
    assert snap["zero_hit_streak"] == 0 and snap["ewma_hit_rate"] >= 0.25
    assert snap["cost_probe_waves"] == 13 and snap["cost_ramp_waves"] == 1 and snap["cost_full_waves"] == 2
    assert c.reader.commit_h2d(2, 1, 0, [1, 2])
    until(lambda: c.reader.poll_h2d(2, 1) == "READY")
    bandwidth = c.reader.cost_model.ewma_h2d_mbps
    assert bandwidth != 24000
    assert c.reader.poll_h2d(2, 1) == "READY" and c.reader.cost_model.ewma_h2d_mbps == bandwidth


def test_dynamic_wait_uses_live_progress_load_and_one_tick_clock(cases, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, wait_budget_s=0.05, probe_wave_pages=2)
    c.seed()
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    model = c.reader.cost_model
    model.observe_attempt_result(0, 7)
    model.observe_attempt_result(0, 7)
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def block_wave():
        i = len(c.store.waves) - 1
        if i < 2:
            entered[i].set()
            assert release[i].wait(3)

    c.store.before_get = block_wave
    try:
        assert c.submit((2, 1)) and entered[0].wait(3)
        now[0] += 1  # Free bootstrap overlap before WaitingForInput.
        assert c.reader.should_wait_for_prefetch(2, 1)
        assert model.last_dynamic_wait_ms == pytest.approx(2)
        now[0] += 0.0021
        assert not c.reader.should_wait_for_prefetch(2, 1)
        release[0].set()
        assert entered[1].wait(3)
        assert model.zero_hit_streak == 0
        assert c.reader.should_wait_for_prefetch(2, 1, decode_load=0.5)
        warm = model.last_dynamic_wait_ms
        assert 2 < warm <= 50
        for load, factor in ((0.7, 0.575), (0.9, 0.15)):
            c.reader.should_wait_for_prefetch(2, 1, decode_load=load)
            assert model.last_dynamic_wait_ms == pytest.approx(warm * factor)
        now[0] += warm / 1000
        assert not c.reader.should_wait_for_prefetch(2, 1, decode_load=0)
        assert model.stats["cost_wait_checks"] == 6
    finally:
        for gate in release:
            gate.set()
