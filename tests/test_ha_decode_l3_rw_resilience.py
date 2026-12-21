"""HA resilience tests for DecodeL3Reader, DecodeL3Writer, and dsv41_decode_l3_common (PR 5)."""

from __future__ import annotations

import ctypes
import json
import logging
import queue
import threading
import time
from array import array
from collections import Counter
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.integration.sglang import (
    DecodeL3Reader,
    DecodeL3Writer,
    PageLayout,
    PullSettings,
    dsv41_decode_l3_common,
    try_compute_full_cache_namespace,
)
from flexkv.integration.sglang import decode_l3_reader as reader_module
from flexkv.integration.sglang import decode_l3_writer as writer_module
from flexkv.integration.sglang.decode_l3_writer import Prefix, Tail
from flexkv.integration.sglang.dsv41_decode_l3_common import (
    PAGE,
    _target_full_groups,
    cache_namespace,
    full_cache_identity,
)

from tests.decode_l3_test_support import chunk_transfer, gather_and_publish, pool, staged_page, until

pytestmark = pytest.mark.unit


class MultiBufferMemoryStore(MooncakeStoreClient):
    """In-memory Store client supporting multiple registered buffers (primary + overflow)."""

    def __init__(self, config=None):
        super().__init__(config or MooncakeStoreConfig(global_segment_size=0))
        self.data: dict[str, bytes] = {}
        self.waves: list[list[str]] = []
        self.registered_buffers: dict[int, int] = {}
        self.before_get = lambda: None
        self.fail_next_register = False

    def setup(self) -> None:
        self._is_setup = True

    def batch_get(self, key_strs, buffer_ptrs, buffer_sizes):
        raw = self.zero_copy_get_impl(key_strs, buffer_ptrs, buffer_sizes)
        return [actual == expected for actual, expected in zip(raw, buffer_sizes, strict=True)]

    def batch_get_with_errors(self, key_strs, buffer_ptrs, buffer_sizes):
        return self.batch_get(key_strs, buffer_ptrs, buffer_sizes), False

    def register_buffer(self, tensor_or_ptr, size: int = 0):
        if self.fail_next_register:
            self.fail_next_register = False
            raise RuntimeError("injected RDMA MR registration failure")
        if isinstance(tensor_or_ptr, torch.Tensor):
            ptr, nbytes = tensor_or_ptr.data_ptr(), tensor_or_ptr.nbytes
        else:
            ptr, nbytes = int(tensor_or_ptr), int(size)
        assert ptr not in self.registered_buffers
        self.registered_buffers[ptr] = nbytes

    def unregister_buffer(self, buffer_or_ptr):
        ptr = buffer_or_ptr.data_ptr() if isinstance(buffer_or_ptr, torch.Tensor) else int(buffer_or_ptr)
        assert ptr in self.registered_buffers
        del self.registered_buffers[ptr]

    def _find_buffer_bounds(self, ptr: int, size: int) -> bool:
        return any(base <= ptr and ptr + size <= base + cap for base, cap in self.registered_buffers.items())

    def zero_copy_get_impl(self, keys_strs, buffer_ptrs, buffer_sizes):
        self.waves.append(list(keys_strs))
        self.before_get()
        result = []
        for key, ptr, size in zip(keys_strs, buffer_ptrs, buffer_sizes, strict=True):
            assert self._find_buffer_bounds(ptr, size), f"unregistered ptr={ptr:#x} size={size}"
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


class ReaderHarness:
    def __init__(self, tmp_path, *, client_factory=MultiBufferMemoryStore, **options):
        self.src, self.dst = pool(True, "cpu"), pool(False, "cpu")
        self.source = PageLayout.full(_target_full_groups(self.src))
        self.target = PageLayout.full(_target_full_groups(self.dst))
        self.args = SimpleNamespace(model_path="flash", revision="v1")
        self.ns = try_compute_full_cache_namespace(self.src, "fp8_e4m3", self.args)
        self.tokens = np.arange(PAGE * 7, dtype=np.int64)
        settings = replace(
            PullSettings(),
            **(dict(slot_bytes=7 * self.target.size, pod_lock_dir=str(tmp_path), wave_pages=2) | options),
        )
        self.reader = DecodeL3Reader(
            self.target, self.ns, MooncakeStoreConfig(global_segment_size=0), settings,
            client_factory=client_factory,
        )
        self.store = self.reader.client

    def seed(self):
        ns = cache_namespace(self.ns, "model", "tenant")
        hashes = SequenceMeta(self.tokens, PAGE, ns).block_hashes
        keys = [build_key(h, PoolKind.KV) for h in hashes]
        src_pages = torch.tensor([8, 2, 5, 1, 6, 7, 4])
        packed = torch.empty((7, self.source.size), dtype=torch.uint8)
        self.source.gather(src_pages, packed)
        assert self.store.batch_put(keys, [row.data_ptr() for row in packed], [self.source.size] * 7) == [True] * 7
        return keys

    def submit(self, key, start=0, end=7):
        return self.reader.submit_prefetch(*key, self.tokens, start, end, extra_key="model", cache_salt="tenant")

    def wait_get(self, key):
        with self.reader.condition:
            assert self.reader.condition.wait_for(lambda: self.reader.attempts[key].get_done, 3)


@pytest.fixture
def harnesses(tmp_path):
    created = []

    def make(**options):
        h = ReaderHarness(tmp_path, **options)
        created.append(h)
        return h

    yield make
    for h in created:
        h.reader.close()


# ---------------------------------------------------------------------------
# P1-3a: DecodeL3Reader pod-lock starvation, wedged GET detachment & quarantine
# ---------------------------------------------------------------------------


def test_wedged_get_releases_pod_flock_only_after_h2d_drains(harnesses):
    # Scenario 1: finish() releases pod flock as soon as H2D drains, even while wave 2 GET is wedged.
    rank_a = harnesses(
        host_slots=1, pod_max_inflight=1, cost_model=False,
        prefetch_timeout_s=30.0, cooldown_s=0.0,
    )
    rank_b = harnesses(host_slots=1, pod_max_inflight=1, cost_model=False, prefetch_timeout_s=30.0)
    rank_a.seed()
    rank_b.seed()
    wave2_entered, wave2_release = threading.Event(), threading.Event()

    def wedge_second_wave():
        if len(rank_a.store.waves) == 2:
            wave2_entered.set()
            wave2_release.wait(5)

    rank_a.store.before_get = wedge_second_wave
    try:
        assert rank_a.submit((1, 1))
        assert wave2_entered.wait(3)
        assert rank_a.reader.ready_end(1, 1, 0, 7) == 2
        assert rank_a.reader.commit_h2d(1, 1, 0, [1, 2])
        until(lambda: rank_a.reader.poll_h2d(1, 1) == "READY")

        assert rank_b.submit((2, 1), 0, 2)
        rank_b.wait_get((2, 1))
        # Before finish(), rank A still owns the single pod flock.
        assert not rank_b.reader.commit_h2d(2, 1, 0, [1, 2])

        # finish() drains H2D and MUST release pod_fd immediately despite wave 2 still wedged!
        rank_a.reader.finish(1, 1, None)
        assert rank_a.reader.snapshot()["active_h2d"] == 0
        # Wedged host slot 0 remains pinned (never reused while GET is still running).
        assert 0 not in rank_a.reader.free
        assert rank_b.reader.commit_h2d(2, 1, 0, [1, 2])
        until(lambda: rank_b.reader.poll_h2d(2, 1) == "READY")
        rank_b.reader.finish(2, 1, None)
    finally:
        wave2_release.set()
    until(lambda: rank_a.reader.snapshot()["active_attempts"] == 0)

    # Scenario 2: wedged GET times out with H2D still in flight.
    wave2_entered.clear()
    wave2_release.clear()
    rank_a.store.waves.clear()
    h2d_done = threading.Event()
    rank_a.reader.scatter.events[0] = Mock(query=h2d_done.is_set)
    try:
        assert rank_a.submit((3, 1))
        assert wave2_entered.wait(3)
        assert rank_a.reader.commit_h2d(3, 1, 0, [1, 2])
        until(lambda: rank_a.reader.attempts[(3, 1)].event_recorded)
        assert rank_a.reader.poll_h2d(3, 1) == "PENDING"
        assert rank_b.submit((4, 1), 0, 2)
        rank_b.wait_get((4, 1))
        assert not rank_b.reader.commit_h2d(4, 1, 0, [3, 4])

        job = rank_a.reader.attempts[(3, 1)]
        job.deadline = time.monotonic() - 1.0
        rank_a.reader.poll_local_resources()
        assert rank_a.reader.snapshot()["wedged_gets"] == 1
        assert job.executor is not rank_a.reader.get_workers
        assert rank_a.reader.snapshot()["active_h2d"] == 1
        assert not rank_b.reader.commit_h2d(4, 1, 0, [3, 4])
        assert not rank_a.reader.cancel_and_poll_quiescent(3, 1, gpu_only=True)

        h2d_done.set()
        rank_a.reader.poll_local_resources()
        assert rank_a.reader.snapshot()["active_h2d"] == 0
        assert 0 not in rank_a.reader.free
        assert rank_b.reader.commit_h2d(4, 1, 0, [3, 4])
        until(lambda: rank_b.reader.poll_h2d(4, 1) == "READY")
        rank_b.reader.finish(4, 1, None)
    finally:
        h2d_done.set()
        wave2_release.set()
        rank_a.reader.cancel_and_poll_quiescent(3, 1)
    until(lambda: rank_a.reader.snapshot()["active_attempts"] == 0)


@pytest.mark.parametrize("scatter_backend", ["ce", "triton"])
def test_wedged_get_detaches_worker_allocates_overflow_slot_and_recovers(harnesses, scatter_backend):
    h = harnesses(
        host_slots=1,
        max_wedged_slots=2,
        failure_threshold=1,
        cooldown_s=0.03,
        prefetch_timeout_s=0.03,
        scatter_backend=scatter_backend,
    )
    h.seed()
    wedge_entered, wedge_release = threading.Event(), threading.Event()
    calls = 0

    def wedge_first_only():
        nonlocal calls
        calls += 1
        if calls == 1:
            wedge_entered.set()
            wedge_release.wait(5)

    h.store.before_get = wedge_first_only
    try:
        assert h.submit((1, 1), 0, 2)
        assert wedge_entered.wait(3)
        # Sentinel pattern in wedged slot 0 to verify healthy recovery never reuses slot 0.
        h.reader.host[0].fill_(0x5A)
        old_executor = h.reader.get_workers

        # Expire GET timeout and reap.
        h.reader.attempts[(1, 1)].deadline = time.monotonic() - 1.0
        h.reader.poll_local_resources()
        snap = h.reader.snapshot()
        assert snap["breaker_trips"] == 1
        assert snap["wedged_gets"] == 1
        assert snap["wedged_slots"] == 1
        assert snap["escaped_get_workers"] == 1
        assert h.reader.get_workers is not old_executor
        assert 0 not in h.reader.free

        # Cancel retired wedged attempt; slot 0 must STAY pinned.
        assert not h.reader.cancel_and_poll_quiescent(1, 1)
        assert 0 not in h.reader.free

        # Wait for breaker cooldown to expire.
        until(h.reader.accepting)
        assert not h.reader.has_free_slot_and_accepting()
        until(h.reader.has_free_slot_and_accepting)

        # Healthy read resumes via replacement overflow slot 1!
        assert h.submit((2, 1), 0, 2)
        h.wait_get((2, 1))
        assert h.reader.attempts[(2, 1)].slot == 1
        assert h.reader.ready_end(2, 1, 0, 2) == 2
        assert h.reader.commit_h2d(2, 1, 0, [1, 2])
        until(lambda: h.reader.poll_h2d(2, 1) == "READY")
        h.reader.finish(2, 1, None)

        # Verify data copied accurately from overflow slot AND wedged slot 0 was never overwritten.
        assert (h.reader.host[0] == 0x5A).all()
        for ratio in (1, 2):
            for src, out in zip(h.src.kv_pools[ratio].kv_buffer, h.dst.kv_pools[ratio].kv_buffer, strict=True):
                assert torch.equal(out[[1, 2]], src[[8, 2]])

        # Subsequent healthy read reuses overflow slot 1 without allocating a 2nd overflow slot.
        assert h.submit((2, 2), 0, 2)
        h.wait_get((2, 2))
        assert h.reader.attempts[(2, 2)].slot == 1
        h.reader.cancel_prefetch(2, 2)
        assert h.reader.snapshot()["overflow_slots_allocated"] == 1
    finally:
        wedge_release.set()

    # Once the wedged GET eventually returns, slot 0 is cleanly reclaimed and close() unregisters both arenas.
    until(lambda: h.reader.snapshot()["active_attempts"] == 0)
    assert 0 in h.reader.free and 1 in h.reader.free
    assert h.reader.snapshot()["wedged_slots"] == 0
    h.reader.close()
    until(lambda: not h.store.registered_buffers)


def test_decode_recovery_get_reaches_healthy_peer_with_all_regular_sdk_lanes_wedged(
    harnesses, monkeypatch,
):
    class NativeDispatchStore(MultiBufferMemoryStore):
        batch_get = MooncakeStoreClient.batch_get
        batch_get_with_errors = MooncakeStoreClient.batch_get_with_errors

    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", "4")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "10")
    h = harnesses(
        client_factory=NativeDispatchStore, host_slots=1, get_concurrency=4, get_wave_pages=4,
        prefetch_timeout_s=2.0, cooldown_s=0.02,
    )
    keys = h.seed()
    dead_keys = set(keys[:4])
    entered = threading.Barrier(5)
    recovery_entered = threading.Event()
    release = threading.Event()
    healthy_calls = []
    native_get = h.store.zero_copy_get_impl

    def get_at_peer(batch, ptrs, sizes):
        if batch[0] in dead_keys:
            entered.wait(timeout=2)
            assert release.wait(5)
        elif batch[0] == keys[6]:
            recovery_entered.set()
            assert release.wait(5)
        else:
            healthy_calls.extend(batch)
        return native_get(batch, ptrs, sizes)

    monkeypatch.setattr(h.store, "zero_copy_get_impl", get_at_peer)
    monkeypatch.setattr(h.store, "_lookup_key_peers", lambda batch: {
        key: ("dead-peer",) if key in dead_keys else (
            ("second-dead-peer",) if key == keys[6] else ("healthy-peer",)
        )
        for key in batch
    })
    try:
        assert h.submit((1, 1), 0, 4)
        entered.wait(timeout=2)
        old = h.reader.attempts[(1, 1)]
        h.reader.host[0].fill_(0x5A)
        old.deadline = time.monotonic() - 1.0
        h.reader.poll_local_resources()
        assert not h.reader.cancel_and_poll_quiescent(1, 1)
        until(h.reader.has_free_slot_and_accepting)

        assert h.submit((2, 1), 4, 6)
        h.wait_get((2, 1))
        assert healthy_calls == keys[4:6]
        assert h.reader.attempts[(2, 1)].slot == 1
        assert not old.get_done and h.store._inflight_get_calls == 4
        assert (h.reader.host[0] == 0x5A).all()
        assert h.reader.ready_end(2, 1, 4, 6) == 6
        assert h.reader.commit_h2d(2, 1, 4, [1, 2])
        until(lambda: h.reader.poll_h2d(2, 1) == "READY")
        h.reader.finish(2, 1, None)
        for ratio in (1, 2):
            for src, out in zip(h.src.kv_pools[ratio].kv_buffer, h.dst.kv_pools[ratio].kv_buffer, strict=True):
                assert torch.equal(out[[1, 2]], src[[6, 7]])

        assert h.submit((3, 1), 6, 7)
        assert recovery_entered.wait(2)
        h.reader.attempts[(3, 1)].deadline = time.monotonic() - 1.0
        h.reader.poll_local_resources()
        assert not h.reader.cancel_and_poll_quiescent(3, 1)
        until(h.reader.has_free_slot_and_accepting)
        assert h.submit((4, 1), 4, 6)
        h.wait_get((4, 1))
        assert h.reader.attempts[(4, 1)].store_failed
        assert h.store._inflight_get_calls == 5
        assert healthy_calls == keys[4:6]
        h.reader.cancel_prefetch(4, 1)
    finally:
        release.set()
    until(lambda: h.reader.snapshot()["active_attempts"] == 0)


def test_wedged_get_caps_escaped_workers_and_overflow_slots(harnesses):
    h = harnesses(
        host_slots=1,
        max_wedged_slots=2,
        failure_threshold=10,
        cooldown_s=0.0,
        prefetch_timeout_s=0.05,
    )
    h.seed()
    entered = [threading.Event() for _ in range(3)]
    releases = [threading.Event() for _ in range(3)]
    lock = threading.Lock()
    idx = 0

    def wedge_first_three():
        nonlocal idx
        with lock:
            mine = idx
            idx += 1
        if mine < 3:
            entered[mine].set()
            releases[mine].wait(5)

    h.store.before_get = wedge_first_three
    try:
        for i in range(3):
            key = (10, i)
            until(h.reader.has_free_slot_and_accepting)
            assert h.submit(key, 0, 2)
            assert entered[i].wait(3)
            h.reader.attempts[key].deadline = time.monotonic() - 1.0
            h.reader.poll_local_resources()
            assert not h.reader.cancel_and_poll_quiescent(*key)

        snap = h.reader.snapshot()
        assert snap["wedged_gets"] == 3
        assert snap["escaped_get_workers"] == 2  # Capped at max_wedged_slots=2
        assert snap["active_escaped_get_workers"] == 2
        assert snap["overflow_slots_allocated"] == 2
        assert snap["wedged_worker_cap_hits"] == 1

        # 4th submission must be rejected cleanly (no 3rd escaped thread, no 3rd overflow slot).
        assert not h.reader.has_free_slot_and_accepting()
        assert not h.submit((10, 3), 0, 2)
        assert h.reader.snapshot()["overflow_slots_allocated"] == 2

        # Unblock wedged job #0: escaped worker finishes and slot 0 is reclaimed -> reader recovers!
        releases[0].set()
        until(lambda: 0 in h.reader.free)
        h.reader.poll_local_resources()
        assert h.reader.has_free_slot_and_accepting()
        assert h.submit((10, 4), 0, 2)
        h.wait_get((10, 4))
        assert h.reader.ready_end(10, 4, 0, 2) == 2
        h.reader.cancel_prefetch(10, 4)
    finally:
        for gate in releases:
            gate.set()
    until(lambda: h.reader.snapshot()["active_attempts"] == 0)


@pytest.mark.parametrize("failure", ["register", "event", "triton_rows", "unregister"])
def test_overflow_slot_allocation_failure_degrades_gracefully(harnesses, monkeypatch, failure):
    h = harnesses(
        host_slots=1, max_wedged_slots=2, failure_threshold=10, cooldown_s=0.0,
        scatter_backend="triton",
    )
    h.seed()
    entered, release = threading.Event(), threading.Event()
    first_call = True

    def wedge_once():
        nonlocal first_call
        if first_call:
            first_call = False
            entered.set()
            release.wait(5)

    h.store.before_get = wedge_once
    try:
        assert h.submit((1, 1), 0, 2)
        assert entered.wait(3)
        h.reader.attempts[(1, 1)].deadline = time.monotonic() - 1.0
        h.reader.poll_local_resources()

        scatter = h.reader.scatter
        original_arrays = (scatter.events, scatter.fences, scatter.copy_starts, scatter.host_rows)
        registered = h.store.registered_buffers.copy()
        retained = []
        monkeypatch.setattr(reader_module, "_retained_registrations", retained)
        with monkeypatch.context() as fail:
            if failure == "register":
                h.store.fail_next_register = True
            elif failure == "event":
                host = h.reader._allocate_overflow_host_tensor()
                fail.setattr(h.reader, "_allocate_overflow_host_tensor", lambda: host)
                fail.setattr(scatter, "gpu", True)
                fail.setattr(torch.cuda, "set_device", lambda _: None)
                fail.setattr(torch.cuda, "Event", Mock(side_effect=[Mock(), RuntimeError("event failed")]))
            else:
                allocate = torch.empty

                def fail_rows(*args, **kwargs):
                    if kwargs.get("dtype") == torch.int64:
                        raise RuntimeError("Triton staging row allocation failed")
                    return allocate(*args, **kwargs)

                fail.setattr(torch, "empty", fail_rows)
                if failure == "unregister":
                    fail.setattr(h.store, "unregister_buffer", Mock(side_effect=RuntimeError("unregister failed")))
            assert not h.submit((1, 2), 0, 2)
            until(lambda: h.reader._overflow_allocating == 0)
        assert all(
            current is original
            for current, original in zip(
                (scatter.events, scatter.fences, scatter.copy_starts, scatter.host_rows),
                original_arrays, strict=True,
            )
        )
        if failure == "unregister":
            (client, retained_host), = retained
            assert client is h.store
            assert retained_host.data_ptr() in h.store.registered_buffers
            client.unregister_buffer(retained_host)
        else:
            assert not retained
        assert h.store.registered_buffers == registered
        snap = h.reader.snapshot()
        assert snap["overflow_slot_errors"] == 1
        assert snap["overflow_slots"] == 0
        assert h.reader._overflow_allocating == 0

        # Unconfirmed rollback has consumed the only replacement for this
        # wedged slot. Recover via the primary slot when its GET drains.
        if failure == "unregister":
            assert snap["retained_overflow_slots"] == 1
            assert not h.reader.has_free_slot_and_accepting()
            release.set()
            until(lambda: h.reader.cancel_and_poll_quiescent(1, 1))
        until(h.reader.has_free_slot_and_accepting)
        assert h.submit((1, 3), 0, 2)
        h.wait_get((1, 3))
        assert h.reader.ready_end(1, 3, 0, 2) == 2
        h.reader.cancel_prefetch(1, 3)
    finally:
        release.set()
        h.reader.cancel_and_poll_quiescent(1, 1)
    until(lambda: h.reader.snapshot()["active_attempts"] == 0)


def test_failed_overflow_unregister_consumes_capacity_across_retries(harnesses, monkeypatch):
    h = harnesses(
        host_slots=1, max_wedged_slots=1, failure_threshold=10, cooldown_s=0.0,
        scatter_backend="triton",
    )
    h.seed()
    entered, release = threading.Event(), threading.Event()

    def wedge_get():
        entered.set()
        release.wait(5)

    h.store.before_get = wedge_get
    retained = []
    monkeypatch.setattr(reader_module, "_retained_registrations", retained)
    original = h.store.registered_buffers.copy()
    try:
        assert h.submit((1, 1), 0, 2)
        assert entered.wait(3)
        h.reader.attempts[(1, 1)].deadline = time.monotonic() - 1
        h.reader.poll_local_resources()

        allocate = torch.empty

        def fail_rows(*args, **kwargs):
            if kwargs.get("dtype") == torch.int64:
                raise RuntimeError("Triton staging row allocation failed")
            return allocate(*args, **kwargs)

        unregister = Mock(side_effect=RuntimeError("unregister failed"))
        with monkeypatch.context() as fail:
            fail.setattr(torch, "empty", fail_rows)
            fail.setattr(h.store, "unregister_buffer", unregister)
            # Try four times with both faults armed, then verify a fifth rejection.
            for attempt in range(2, 7):
                assert not h.submit((1, attempt), 0, 2)
                until(lambda: h.reader._overflow_allocating == 0)
                assert len(h.store.registered_buffers.keys() - original.keys()) <= 1
            unregister.assert_called_once()
            assert len(retained) == 1
            snap = h.reader.snapshot()
            assert snap["overflow_slots"] == 0
            assert snap["retained_overflow_slots"] == 1
    finally:
        release.set()
        for client, host in retained:
            client.unregister_buffer(host)


def test_quarantine_cooldown_auto_and_explicit_recovery(harnesses, monkeypatch):
    h = harnesses()
    h.seed()
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="quarantine cooldown"):
            h.reader.quarantine(cooldown_s=bad)

    # Auto-recovery after cooldown_s elapses.
    h.reader.quarantine(pages=3, cooldown_s=10.0)
    snap = h.reader.snapshot()
    assert snap["quarantined"] is True
    assert snap["quarantine_permanent"] is False
    assert snap["quarantine_remaining_s"] == pytest.approx(10.0)
    assert snap["quarantined_private_pages"] == 3
    assert not h.reader.accepting()
    assert not h.reader.set_enabled(True)
    assert not h.submit((1, 1), 0, 2)

    now[0] += 10.0
    assert h.reader.accepting()
    snap = h.reader.snapshot()
    assert snap["quarantined"] is False
    assert snap["enabled"] is True
    assert snap["quarantine_recoveries"] == 1
    assert h.submit((1, 2), 0, 2)
    h.wait_get((1, 2))
    h.reader.cancel_prefetch(1, 2)

    # Explicit recovery via set_enabled(True) after cooldown elapses.
    h.reader.quarantine(pages=1, cooldown_s=5.0)
    now[0] += 4.9
    assert not h.reader.set_enabled(True)
    now[0] += 0.2
    assert h.reader.set_enabled(True)
    assert h.reader.snapshot()["quarantine_recoveries"] == 2
    assert h.reader.accepting()

    # Manual disable during temporary quarantine stays disabled after cooldown until explicitly re-enabled.
    h.reader.quarantine(cooldown_s=5.0)
    assert h.reader.set_enabled(False)
    now[0] += 6.0
    assert not h.reader.accepting()
    assert h.reader.snapshot()["quarantined"] is False
    assert h.reader.snapshot()["enabled"] is False
    assert h.reader.set_enabled(True)
    assert h.reader.accepting()


def test_permanent_quarantine_and_stale_namespace_never_recover(harnesses, monkeypatch):
    h = harnesses()
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    h.reader.quarantine(pages=2)
    assert h.reader.snapshot()["quarantine_permanent"] is True
    # Attempting to overwrite with a cooldown quarantine must NOT downgrade permanence.
    h.reader.quarantine(cooldown_s=0.01)
    now[0] += 1000.0
    assert h.reader.snapshot()["quarantine_permanent"] is True
    assert not h.reader.accepting()
    assert not h.reader.set_enabled(True)
    h.reader.poll_local_resources()
    assert not h.reader.accepting()

    h2 = harnesses()
    h2.reader.invalidate_namespace()
    h2.reader.quarantine(cooldown_s=0.01)
    now[0] += 1000.0
    assert not h2.reader.accepting()
    assert not h2.reader.set_enabled(True)


# ---------------------------------------------------------------------------
# P1-3b: DecodeL3Writer circuit breaker, transient _write recovery, probe backoff
# ---------------------------------------------------------------------------


def test_writer_breaker_env_vars_and_defaults(mooncake_sdk, cpu_writer, monkeypatch):
    monkeypatch.delenv("FLEXKV_DECODE_L3_WRITER_BREAKER_THRESHOLD", raising=False)
    monkeypatch.delenv("FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", raising=False)
    w_default = cpu_writer()
    try:
        assert w_default.breaker_threshold == 3
        assert w_default.breaker_cooldown_s == 10.0
    finally:
        w_default.close()

    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_THRESHOLD", "5")
    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", "12.5")
    w_custom = cpu_writer()
    try:
        assert w_custom.breaker_threshold == 5
        assert w_custom.breaker_cooldown_s == 12.5
    finally:
        w_custom.close()

    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_THRESHOLD", "not-an-int")
    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", "nan")
    w_invalid = cpu_writer()
    try:
        assert w_invalid.breaker_threshold == 3
        assert w_invalid.breaker_cooldown_s == 10.0
    finally:
        w_invalid.close()


def _make_fake_req(prompt_pages: int, output_tokens: int):
    prompt = array("q", range(prompt_pages * PAGE))
    outputs = array("q", range(prompt_pages * PAGE, prompt_pages * PAGE + output_tokens))
    return SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=outputs,
        owned_kv_len=lambda: len(prompt) + len(outputs) - 1,
        skip_radix_cache_insert=False,
        finished_len=None,
        input_embeds=None,
        beam_group=None,
        kv_rotation_base=0,
        kv=SimpleNamespace(req_pool_idx=0, swa_evicted_seqlen=0),
        extra_key=None,
        cache_salt=None,
    )


def _enqueue_page(writer, slot, prefix):
    writer.pending.put(chunk_transfer(writer, staged_page(slot, prefix)))


def test_writer_partial_full_ack_breaks_prefix_and_skips_swa(mooncake_sdk, cpu_writer, monkeypatch):
    writer = cpu_writer()
    try:
        writer.tail = Tail(PoolKind.SWA, PageLayout([{"buffers": [torch.ones((3, 16), dtype=torch.uint8)]}]))
        writer.valid_pages = torch.zeros((1, 3), dtype=torch.uint8)
        put = Mock(return_value=[True, False])
        monkeypatch.setattr(writer, "_batch_put", put)
        prefix = Prefix(["model"])
        capture = writer_module._StagedCapture(
            prefix, torch.tensor([1, 2]), torch.tensor([2]), 2, array("q", range(2 * PAGE)), writer.free.get_nowait()
        )
        gather_and_publish(writer, [capture], copy_done=None)

        put.assert_called_once()
        assert put.call_args.args[2] == [writer.full.size, writer.full.size]
        assert prefix.broken
        assert writer.stats["full_pages"] == 1 and writer.stats["swa_pages"] == 0
        assert writer.free.get_nowait() == capture.slot and writer.free.empty()
    finally:
        writer.close()


def test_writer_circuit_breaker_pauses_capture_preserves_active_req_and_recovers(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(writer_module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))

    store = MultiBufferMemoryStore()
    layout = PageLayout.full(_target_full_groups(pool(True, "cpu")))

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.enabled = True
    writer.error = None
    writer.strict = False
    writer.backfill_prompt = False
    writer.max_retries = 0
    writer.breaker_threshold = 3
    writer.breaker_cooldown_s = 10.0
    writer._breaker_failures = 0
    writer._breaker_open_until = 0.0
    writer.cache_format_namespace = "test-ns"
    writer.client = store
    writer.full = layout
    writer.tail = None
    writer.lock = threading.Lock()
    writer.stats = Counter()
    writer.free = queue.Queue()
    writer.free.put(0)
    writer.host = torch.empty((1, 8 * layout.size), dtype=torch.uint8)
    writer.valid_pages = torch.zeros((1, 8), dtype=torch.uint8)
    writer.table = torch.arange(PAGE, 10 * PAGE).view(1, -1)
    writer.allocator = SimpleNamespace(translate_kv_indices_for_transfer=lambda rows: rows)

    emitted_ranges = []

    def sync_flush(captures, *, copy_done):
        (item,) = captures
        emitted_ranges.append((item.start, item.start + item.count))
        gather_and_publish(writer, captures, copy_done=copy_done)

    writer._flush_staged_captures = sync_flush

    # Active request publishes its first decode page (page 1) cleanly.
    req = _make_fake_req(prompt_pages=1, output_tokens=PAGE + 1)
    writer.checkpoint(req)
    assert emitted_ranges == [(1, 2)]
    assert req._decode_l3_prefix.pages == 2
    assert not req._decode_l3_prefix.broken
    assert len(store.data) == 1

    # Simulate Mooncake outage: 3 consecutive PUT failures trip the write circuit breaker.
    monkeypatch.setattr(writer, "_batch_put", Mock(side_effect=OSError("Mooncake 15s outage")))
    dummy_obj = [("k1", writer.host[0].data_ptr(), layout.size)]
    for _ in range(3):
        assert writer._put(dummy_obj) == set()
    assert writer.stats["breaker_trips"] == 1
    assert writer._is_breaker_open()

    # While breaker is open, active request advances through pages 2 and 3.
    # Writer MUST pause in O(1) without GPU gather/D2H AND without marking req broken!
    emitted_before = len(emitted_ranges)
    req.output_ids.extend(range(2 * PAGE + 1, 4 * PAGE + 1))
    writer.checkpoint(req)
    assert len(emitted_ranges) == emitted_before
    assert writer.stats["breaker_skips"] == 1
    assert req._decode_l3_recording is True
    assert req._decode_l3_prefix.broken is False
    assert req._decode_l3_prefix.pages == 2

    # Cooldown elapses and Mooncake recovers!
    now[0] += 10.5
    monkeypatch.setattr(writer, "_batch_put", store.batch_put)
    writer.checkpoint(req)
    assert writer.stats["breaker_recoveries"] == 1
    assert not writer._is_breaker_open()
    # Active request seamlessly catches up contiguous pages [2, 4) with valid hashes!
    assert emitted_ranges[len(emitted_ranges) - 1] == (2, 4)
    assert req._decode_l3_prefix.pages == 4
    assert not req._decode_l3_prefix.broken
    assert len(store.data) == 3


def test_writer_transient_error_in_write_thread_trips_cooldown_without_exiting(
    mooncake_sdk, cpu_writer, monkeypatch
):
    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_THRESHOLD", "3")
    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", "0.05")
    writer = cpu_writer()
    store, = mooncake_sdk.instances
    try:
        orig_publish = writer._publish
        fail_once = {"boom": True}

        def flaky_publish(jobs):
            if fail_once["boom"]:
                fail_once["boom"] = False
                # Simulate unexpected transient error inside _publish after slot release.
                try:
                    raise RuntimeError("transient transport glitch")
                finally:
                    writer._release_job_slots([job.slot for job in jobs])
            return orig_publish(jobs)

        monkeypatch.setattr(writer, "_publish", flaky_publish)

        prefix1 = Prefix(["model"])
        slot1 = writer.free.get_nowait()
        _enqueue_page(writer, slot1, prefix1)

        until(lambda: writer.stats.get("transient_write_errors", 0) == 1)
        # Writer thread MUST stay alive, error stays None, set_enabled(True) MUST NOT be blocked!
        assert writer.thread.is_alive()
        assert writer.error is None
        assert writer.enabled is True
        assert writer.set_enabled(True) is True
        assert writer.stats["breaker_trips"] == 1
        assert writer.snapshot()["breaker_open"] is True
        assert prefix1.broken is True
        # Slot was returned cleanly (not leaked).
        assert writer.free.qsize() == 1

        # Wait for short cooldown to elapse, then verify writer publishes normally on same thread!
        until(lambda: not writer.snapshot()["breaker_open"])
        prefix2 = Prefix(["model"])
        slot2 = writer.free.get_nowait()
        _enqueue_page(writer, slot2, prefix2)
        until(lambda: len(store.data) == 1)
        assert not prefix2.broken
        assert writer.thread.is_alive()
    finally:
        writer.close()


def test_writer_coalesces_receipts_arriving_during_first_gpu_fence(mooncake_sdk, cpu_writer, monkeypatch):
    writer = cpu_writer()
    waiting, first_ready, published = (threading.Event() for _ in range(3))
    batches = []

    def wait_first():
        waiting.set()
        assert first_ready.wait(3)

    def publish(jobs):
        slots = [job.slot for job in jobs]
        batches.append(slots)
        writer._release_job_slots(slots)
        published.set()

    writer.events = [Mock(synchronize=wait_first), Mock()]
    monkeypatch.setattr(writer, "_publish", publish)
    try:
        assert writer.free.get_nowait() == 0
        _enqueue_page(writer, 0, Prefix(["first"]))
        assert waiting.wait(3)
        _enqueue_page(writer, 1, Prefix(["second"]))
        first_ready.set()
        assert published.wait(3)
    finally:
        first_ready.set()
        writer.close()
    assert batches == [[0, 1]]


@pytest.mark.parametrize("drain_succeeds", [True, False])
def test_writer_holds_entire_batch_until_failed_gpu_fence_is_drained(
    mooncake_sdk, cpu_writer, monkeypatch, drain_succeeds
):
    writer = cpu_writer()
    store, = mooncake_sdk.instances
    first_waiting, first_ready, drain_waiting, drain_ready = (threading.Event() for _ in range(4))

    def wait_first():
        first_waiting.set()
        assert first_ready.wait(3)

    def drain():
        drain_waiting.set()
        assert drain_ready.wait(3)
        if not drain_succeeds:
            raise RuntimeError("stream unavailable")

    writer.events = [
        Mock(synchronize=wait_first),
        Mock(),
        Mock(query=lambda: False, synchronize=Mock(side_effect=RuntimeError("event failure"))),
    ]
    writer.stream = SimpleNamespace(synchronize=drain)
    publish = Mock(wraps=writer._publish)
    monkeypatch.setattr(writer, "_publish", publish)
    prefixes = [Prefix([str(i)]) for i in range(3)]

    try:
        assert writer.free.get_nowait() == 0
        _enqueue_page(writer, 0, prefixes[0])
        assert first_waiting.wait(3)
        _enqueue_page(writer, 1, prefixes[1])
        _enqueue_page(writer, 2, prefixes[2])
        first_ready.set()
        assert drain_waiting.wait(3)
        assert writer.free.empty()
        assert all(prefix.broken for prefix in prefixes)
        publish.assert_not_called()
        drain_ready.set()
        if drain_succeeds:
            until(lambda: writer.stats["transient_write_errors"] == 1)
            assert writer.thread.is_alive()
            assert {writer.free.get_nowait() for _ in range(3)} == {0, 1, 2}
            assert writer.free.empty()
        else:
            writer.thread.join(timeout=3)
            assert not writer.thread.is_alive()
            assert not writer.set_enabled(True)
            assert writer.free.empty()
            writer.close()
            assert writer.host_storage.data_ptr() in store.buffers
            assert writer in writer_module._undrained_writers
    finally:
        first_ready.set()
        drain_ready.set()
        writer.close()
        if not drain_succeeds and writer in writer_module._undrained_writers:
            writer.stream = SimpleNamespace(synchronize=lambda: None)
            writer.close()
    assert not store.buffers


def test_writer_probe_timeout_backoff_prevents_backfill_put_storm(monkeypatch):
    now = [200.0]
    monkeypatch.setattr(writer_module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.enabled = True
    writer.error = None
    writer.strict = False
    writer.backfill_prompt = True
    writer.tail = None
    writer.cache_format_namespace = "probe-ns"
    writer.probe_timeout_s = 0.01
    writer.probe_timeout_threshold = 3
    writer.probe_cooldown_s = 5.0
    writer._consecutive_probe_failures = 0
    writer._probe_cooldown_until = 0.0
    writer._breaker_open_until = 0.0
    writer.lock = threading.Lock()
    writer.stats = Counter()
    writer._stop_event = threading.Event()
    writer.probe_slots = threading.BoundedSemaphore(8)

    submitted_probes = []

    class FakeProbeWorker:
        def submit(self, fn, *args):
            fut = Future()
            submitted_probes.append(fut)
            return fut

    writer.probes = FakeProbeWorker()
    writer.client = object()

    emitted = []

    def record_emit(req, prefix, prompt, target_end, **kwargs):
        emitted.append((prefix.pages, target_end))
        prefix.pages = target_end

    writer._emit_range = record_emit

    # Requests 1, 2, 3 each have a 4-page prompt and cross into decode page 5 while probes hang.
    for i in range(3):
        req = _make_fake_req(prompt_pages=4, output_tokens=PAGE + 1)
        # First call submits probe, defers once (probe_defers=1), then expire deadline and timeout!
        writer.checkpoint(req)
        assert len(submitted_probes) == i + 1
        now[0] += 0.02
        writer.checkpoint(req)

    # First 2 timeouts backfilled full prompt (0 -> 5); 3rd timeout tripped 5s probe cooldown
    # and skipped prompt backfill (4 -> 5 only)!
    assert writer.stats["probe_timeouts"] == 3
    assert writer.stats["probe_cooldown_trips"] == 1
    assert writer._is_probe_cooldown_active()
    assert emitted == [(0, 5), (0, 5), (4, 5)]

    # Request 4 arrives DURING the 5s probe cooldown with a 16-page prompt:
    # MUST NOT submit a probe and MUST NOT launch a 16-page backfill PUT storm!
    req4 = _make_fake_req(prompt_pages=16, output_tokens=PAGE + 1)
    writer.checkpoint(req4)
    assert len(submitted_probes) == 3  # No new probe submitted!
    assert writer.stats["probe_cooldown_skips"] >= 1
    assert writer.stats["probe_cooldown_backfill_skips"] >= 2
    assert emitted[len(emitted) - 1] == (16, 17)  # Only the 1 new decode page, NOT 0..17!

    # Advance past 5.0s probe cooldown: Request 5 resumes probing normally!
    now[0] += 5.1
    assert not writer._is_probe_cooldown_active()
    req5 = _make_fake_req(prompt_pages=4, output_tokens=PAGE + 1)
    writer.checkpoint(req5)
    assert len(submitted_probes) == 4
    # Probe succeeds with all 4 prompt pages already in L3.
    submitted_probes[3].set_result(("hit", 4, None))
    writer.checkpoint(req5)
    assert writer._consecutive_probe_failures == 0
    assert emitted[len(emitted) - 1] == (4, 5)


# ---------------------------------------------------------------------------
# P1-4: dsv41_decode_l3_common weights_identity safety & FLEXKV_CANONICAL_MODEL_ID
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Weight shard changed during fingerprinting: /mnt/model/part.safetensors"),
        ValueError("No checkpoint metadata found in /mnt/model. Set an explicit weights digest."),
    ],
)
def test_try_compute_full_cache_namespace_catches_weights_identity_errors(monkeypatch, caplog, exc):
    target = pool(False)
    args = SimpleNamespace(model_path="/mnt/model", revision="v1")
    monkeypatch.setattr(dsv41_decode_l3_common, "weights_digest", Mock(side_effect=exc))
    with caplog.at_level(logging.WARNING, logger=dsv41_decode_l3_common.__name__):
        ns = try_compute_full_cache_namespace(target, "fp8_e4m3", args)
    assert ns is None
    assert any("Failed to compute FULL cache namespace" in rec.message for rec in caplog.records)


def test_canonical_model_id_decouples_namespace_from_mount_point(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "memo"))
    target = pool(False)

    def write_checkpoint(root):
        root.mkdir(parents=True)
        (root / "config.json").write_text('{"model_type":"flash"}')
        shard = root / "part.safetensors"
        shard.write_bytes(b"identical-weights-v1")
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard.name}}))
        return shard

    mount_a = tmp_path / "mnt_nfs_a/models/dsv41"
    mount_b = tmp_path / "local_nvme_b/models/dsv41"
    shard_a = write_checkpoint(mount_a)
    write_checkpoint(mount_b)
    args_a = SimpleNamespace(model_path=str(mount_a), revision="v1")
    args_b = SimpleNamespace(model_path=str(mount_b), revision="v1")

    # Without FLEXKV_CANONICAL_MODEL_ID, different mount points produce different namespaces.
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_ID", raising=False)
    ns_a_raw = try_compute_full_cache_namespace(target, "fp8_e4m3", args_a)
    ns_b_raw = try_compute_full_cache_namespace(target, "fp8_e4m3", args_b)
    assert ns_a_raw is not None and ns_b_raw is not None
    assert ns_a_raw != ns_b_raw

    # Blank/whitespace env behaves identically to unset.
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "   ")
    assert try_compute_full_cache_namespace(target, "fp8_e4m3", args_a) == ns_a_raw

    # With FLEXKV_CANONICAL_MODEL_ID set, both mount points share the exact same fingerprint & namespace.
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "deepseek-v4.1-prod")
    full_groups = _target_full_groups(target)
    fp_a, ns_a = full_cache_identity(full_groups, "fp8_e4m3", args_a, target=target)
    fp_b, ns_b = full_cache_identity(full_groups, "fp8_e4m3", args_b, target=target)
    assert fp_a == fp_b
    assert ns_a == ns_b
    assert ns_a == try_compute_full_cache_namespace(target, "fp8_e4m3", args_a)
    assert ":weights:" in ns_a

    # Mutating checkpoint weights on disk STILL rotates the namespace (raw_model_path is still hashed).
    shard_a.write_bytes(b"updated-weights-v2")
    ns_a_v2 = try_compute_full_cache_namespace(target, "fp8_e4m3", args_a)
    assert ns_a_v2 is not None and ns_a_v2 != ns_a


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_wedged_slots": -1},
        {"max_wedged_slots": True},
        {"max_wedged_slots": 1.5},
        {"max_wedged_workers": -1},
        {"max_wedged_workers": False},
    ],
)
def test_pull_settings_validates_wedged_caps(kwargs):
    with pytest.raises(ValueError, match="max_wedged_"):
        PullSettings(**kwargs)


def test_writer_strict_mode_still_fails_on_write_error_and_releases_sync_slot(
    mooncake_sdk, cpu_writer, monkeypatch
):
    # Non-strict synchronize() error releases slot and trips cooldown without exiting thread.
    monkeypatch.setenv("FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", "0.03")
    writer = cpu_writer()
    try:
        writer.events[0].synchronize.side_effect = [RuntimeError("transient event sync error"), None]
        prefix1 = Prefix(["model"])
        slot1 = writer.free.get_nowait()
        _enqueue_page(writer, slot1, prefix1)
        until(lambda: writer.stats.get("transient_write_errors", 0) == 1)
        assert writer.thread.is_alive()
        assert writer.error is None
        assert writer.free.qsize() == 1
        assert prefix1.broken is True
    finally:
        writer.close()

    # Strict mode still raises and stops the writer thread cleanly on _write error.
    strict_writer = cpu_writer()
    try:
        strict_writer.strict = True
        strict_writer.events[0].synchronize.side_effect = RuntimeError("strict sync failure")
        slot = strict_writer.free.get_nowait()
        _enqueue_page(strict_writer, slot, Prefix(["model"]))
        strict_writer.thread.join(timeout=3)
        assert not strict_writer.thread.is_alive()
        assert strict_writer.error == "strict sync failure"
        assert strict_writer.free.qsize() == 1
        with pytest.raises(RuntimeError, match="strict sync failure"):
            strict_writer.close()
    finally:
        strict_writer.strict = False
        strict_writer.close()


def test_writer_put_aborts_remaining_retries_when_breaker_trips(monkeypatch):
    sleeps = []
    monkeypatch.setattr(writer_module, "time", SimpleNamespace(monotonic=lambda: 100.0, sleep=sleeps.append))

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.max_retries = 5
    writer.breaker_threshold = 3
    writer.breaker_cooldown_s = 10.0
    writer._breaker_failures = 0
    writer._breaker_open_until = 0.0
    writer.lock = threading.Lock()
    writer.stats = Counter()
    calls = 0

    def always_fail(keys, ptrs, sizes):
        nonlocal calls
        calls += 1
        raise OSError("dead store")

    writer._batch_put = always_fail
    acked = writer._put([("k1", 0x1000, 64)])
    assert acked == set()
    # Must stop after 3 attempts (threshold) instead of all 6 (max_retries + 1)!
    assert calls == 3
    assert len(sleeps) == 2
    assert writer.stats["breaker_trips"] == 1
    assert writer._is_breaker_open()

    # While breaker is open, subsequent _put drops immediately in O(1) with 0 RPC calls.
    acked2 = writer._put([("k2", 0x1000, 64)])
    assert acked2 == set()
    assert calls == 3
    assert writer.stats["breaker_dropped_objects"] == 1


def test_close_drains_local_copy_and_releases_flock_before_wedged_get(harnesses, monkeypatch):
    writer = harnesses(host_slots=1, pod_max_inflight=1, cost_model=False)
    peer = harnesses(host_slots=1, pod_max_inflight=1, cost_model=False)
    writer.seed()
    peer.seed()
    get_entered, release_get = threading.Event(), threading.Event()
    copy_entered, release_copy = threading.Event(), threading.Event()
    calls = 0

    def wedge_second_wave():
        nonlocal calls
        calls += 1
        if calls == 2:
            get_entered.set()
            assert release_get.wait(5)

    copy = writer.reader.scatter.copy

    def blocked_copy(*args):
        copy_entered.set()
        assert release_copy.wait(5)
        return copy(*args)

    writer.store.before_get = wedge_second_wave
    monkeypatch.setattr(writer.reader.scatter, "copy", blocked_copy)
    try:
        assert writer.submit((1, 1), 0, 4)
        assert get_entered.wait(3)
        assert writer.reader.commit_h2d(1, 1, 0, [1, 2])
        assert copy_entered.wait(3)
        assert peer.submit((2, 1), 0, 2)
        peer.wait_get((2, 1))

        writer.reader.close()
        assert not writer.reader.commit_h2d(1, 1, 0, [1, 2])
        assert not peer.reader.commit_h2d(2, 1, 0, [1, 2])
        release_copy.set()
        until(lambda: not writer.reader.pod_fds)
        assert writer.store.registered_buffers
        assert not writer.reader.attempts[1, 1].get_done
        assert peer.reader.commit_h2d(2, 1, 0, [1, 2])
    finally:
        release_copy.set()
        release_get.set()
    until(lambda: not writer.store.registered_buffers)


def test_overflow_registration_is_bounded_and_closes_unpublished_slot(harnesses, monkeypatch):
    h = harnesses(host_slots=1, max_wedged_slots=2, failure_threshold=10, cooldown_s=0.0)
    h.seed()
    get_entered, release_get = threading.Event(), threading.Event()
    register_entered, release_registration = threading.Event(), threading.Event()

    def wedged_get():
        get_entered.set()
        assert release_get.wait(5)

    register = h.store.register_buffer

    def blocked_registration(host):
        register_entered.set()
        assert release_registration.wait(5)
        register(host)

    h.store.before_get = wedged_get
    monkeypatch.setattr(h.store, "register_buffer", Mock(side_effect=blocked_registration))
    try:
        assert h.submit((1, 1), 0, 2)
        assert get_entered.wait(3)
        h.reader.attempts[1, 1].deadline = time.monotonic() - 1
        h.reader.poll_local_resources()
        assert not h.submit((1, 2), 0, 2)
        assert register_entered.wait(3)
        for i in range(3, 10):
            assert not h.reader.has_free_slot_and_accepting()
            assert not h.submit((1, i), 0, 2)
        h.store.register_buffer.assert_called_once()
        h.reader.close()
        release_registration.set()
        until(lambda: h.reader._overflow_allocating == 0)
        assert not h.reader.free
        assert set(h.store.registered_buffers) == {h.reader.host.data_ptr()}
        assert h.reader.snapshot()["overflow_slots_allocated"] == 0
    finally:
        release_registration.set()
        release_get.set()
    until(lambda: not h.store.registered_buffers)


@pytest.mark.parametrize("coalesced", [False, True])
@pytest.mark.parametrize("drain_fails", [False, True])
def test_partial_gather_failure_drains_submitted_stream(monkeypatch, coalesced, drain_fails):
    from contextlib import nullcontext

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.gather_stream = Mock()
    writer.gather_stream.synchronize.side_effect = RuntimeError("device lost") if drain_fails else None
    writer.forward = Mock()
    writer._next_gpu_slot = lambda: 0
    writer._capture_lock = threading.RLock()
    writer._stop_event = threading.Event()
    writer.lock, writer.stats = threading.Lock(), Counter()
    writer.device = torch.device("cpu")
    writer.gpu_d2h_done = [Mock()]
    writer.gather_targets = [(torch.empty(4, dtype=torch.uint8), torch.empty(4, dtype=torch.bool))]
    writer.full = SimpleNamespace(size=1, gather=Mock())
    swa = SimpleNamespace(size=1, gather=Mock(side_effect=RuntimeError("SWA enqueue failed")))
    writer.tail = Tail(PoolKind.SWA, swa)
    writer.audit_remaining = 0
    scheduler_stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: scheduler_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(writer_module, "_undrained_writers", set())
    count = 2 if coalesced else 1
    captures = [
        writer_module._StagedCapture(
            Prefix(["ns"]), Mock(), Mock(), 1, array("q", range(PAGE)), 0 if i == 0 else None
        )
        for i in range(count)
    ]
    full_rows, swa_rows = Mock(), Mock()
    if coalesced:
        monkeypatch.setattr(torch, "cat", Mock(side_effect=[full_rows, swa_rows]))
    else:
        full_rows, swa_rows = captures[0].rows, captures[0].tail_rows

    if drain_fails:
        with pytest.raises(RuntimeError, match="gather stream could not be drained"):
            writer._flush_staged_captures(captures)
    else:
        writer._flush_staged_captures(captures)
    writer.full.gather.assert_called_once()
    writer.tail.layout.gather.assert_called_once()
    writer.gather_stream.synchronize.assert_called_once()
    scheduler_stream.synchronize.assert_not_called()
    full_rows.record_stream.assert_called_with(writer.gather_stream)
    swa_rows.record_stream.assert_called_with(writer.gather_stream)
    assert not writer.enabled
    assert all(c.prefix.broken for c in captures)


@pytest.mark.parametrize("bad_response", [[0, -1], [0], RuntimeError("SDK transport failed")])
def test_writer_failed_probe_counts_toward_timeout_backoff(mooncake_sdk, cpu_writer, monkeypatch, bad_response):
    writer = cpu_writer()
    writer.probe_timeout_threshold = 2
    sdk = writer.client._store

    def probe(response):
        statuses = Mock(side_effect=response) if isinstance(response, Exception) else Mock(return_value=response)
        monkeypatch.setattr(sdk, "batch_is_exist", statuses)
        prefix = Prefix(["ns"])
        req = SimpleNamespace(origin_input_ids=list(range(2 * PAGE)), session=None)
        assert writer._submit_prompt_probe(req, prefix, 2)
        prefix.probe.result(timeout=3)
        assert writer._resolve_probe_if_ready(prefix, req_finished=True, crossed_prompt=True)
        return prefix

    try:
        timed_out = Prefix(["ns"])
        timed_out.probe = Future()
        assert writer._resolve_probe_if_ready(timed_out, req_finished=True, crossed_prompt=True)
        assert writer._consecutive_probe_failures == 1
        assert probe(bad_response).pages == 0
        assert writer._is_probe_cooldown_active()
        assert writer.stats["probe_errors"] == writer.stats["probe_timeouts"] == 1
        assert writer._consecutive_probe_failures == 2

        writer._probe_cooldown_until = time.monotonic() - 1
        assert probe([False, 1]).pages == 0
        assert writer._consecutive_probe_failures == 0
        assert not writer._is_probe_cooldown_active()
    finally:
        writer.close()


def test_inline_gather_drain_failure_retains_staging_until_inline_stream_is_idle(monkeypatch):
    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.device = torch.device("cpu")
    writer.forward, writer.gather_stream, writer.stream = Mock(), Mock(), Mock()
    writer.gpu_d2h_done = [Mock()]
    writer.gather_targets = [(torch.empty(1, dtype=torch.uint8), torch.empty(1, dtype=torch.bool))]
    writer.full = SimpleNamespace(size=1, gather=Mock(side_effect=RuntimeError("FULL enqueue failed")))
    writer.tail = None
    writer._next_gpu_slot = lambda: 0
    writer._capture_lock = threading.RLock()
    writer._stop_event = threading.Event()
    writer.lock, writer.stats = threading.Lock(), Counter()
    writer._teardown_client = Mock()
    writer._teardown_claimed = False
    scheduler_stream = Mock()
    scheduler_stream.synchronize.side_effect = RuntimeError("stream drain failed")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: scheduler_stream)
    monkeypatch.setattr(writer_module, "_undrained_writers", set())
    capture = writer_module._StagedCapture(Prefix(["ns"]), Mock(), None, 1, array("q", range(PAGE)), 0)

    with pytest.raises(RuntimeError, match="gather stream could not be drained"):
        writer._flush_staged_captures([capture], copy_done=Mock())
    capture.rows.record_stream.assert_called_once_with(scheduler_stream)
    writer.gather_stream.synchronize.assert_not_called()

    writer._finish_close()
    writer._teardown_client.assert_not_called()
    assert writer in writer_module._undrained_writers
    scheduler_stream.synchronize.side_effect = None
    writer._finish_close()
    writer._teardown_client.assert_called_once()
    assert writer._undrained_capture is None
    assert writer not in writer_module._undrained_writers


def test_writer_probe_and_batch_exists_use_bounded_metadata_rpc_on_wedged_sdk(
    mooncake_sdk, cpu_writer, monkeypatch
):
    writer = cpu_writer()
    writer.client._metadata_timeout_s = 0.05
    writer.probe_timeout_threshold = 2
    writer.probe_cooldown_s = 5.0
    entered, release = threading.Event(), threading.Event()

    def wedged(keys):
        entered.set()
        release.wait(timeout=5.0)
        return [1] * len(keys)

    monkeypatch.setattr(writer.client._store, "batch_is_exist", wedged)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="metadata RPC"):
            writer._batch_exists(["k1", "k2"])
        assert entered.wait(timeout=1.0)
        assert time.monotonic() - t0 < 1.0

        # The independent prompt lane also times out, releases its probe slot,
        # and enters cooldown after repeated failures.
        for _ in range(2):
            prefix = Prefix(["ns"])
            req = SimpleNamespace(origin_input_ids=list(range(PAGE)), session=None)
            assert writer._submit_prompt_probe(req, prefix, 1)
            assert prefix.probe.result(timeout=1.0) == ("error", 0, None)
            assert writer._resolve_probe_if_ready(prefix, req_finished=True, crossed_prompt=True)

        assert writer.stats["probe_errors"] == 2
        assert writer._is_probe_cooldown_active()
        # Probe slots must not have leaked when the SDK wedged.
        assert writer.probe_slots.acquire(blocking=False)
        writer.probe_slots.release()
    finally:
        release.set()
        writer.close()


def test_writer_translate_pages_error_drops_request_without_permanent_disable(
    mooncake_sdk, cpu_writer, monkeypatch
):
    writer = cpu_writer()
    writer.backfill_prompt = False
    writer.breaker_threshold = 2
    writer.breaker_cooldown_s = 5.0
    free_before = writer.free.qsize()
    flushed = []
    monkeypatch.setattr(
        writer,
        "_flush_staged_captures",
        lambda captures, copy_done=None: (
            flushed.extend(captures),
            writer.free.put(captures[0].slot) if captures and captures[0].slot is not None else None,
        ),
    )

    calls = 0

    def flaky_translate(req_pool_idx, start, end, swa):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient page table translation error")
        return (torch.zeros(end - start, dtype=torch.int64), None)

    monkeypatch.setattr(writer, "_translate_pages_now", flaky_translate)

    def _req(req_pool_idx: int):
        return SimpleNamespace(
            origin_input_ids=array("q", range(PAGE)),
            output_ids=array("q", range(PAGE, 2 * PAGE + 1)),
            finished_len=None,
            finished=lambda: False,
            owned_kv_len=lambda: 2 * PAGE,
            skip_radix_cache_insert=False,
            input_embeds=None,
            multimodal_inputs=None,
            beam_group=None,
            kv_rotation_base=None,
            extra_key=None,
            cache_salt="test",
            session=None,
            kv=SimpleNamespace(req_pool_idx=req_pool_idx, swa_evicted_seqlen=0),
        )

    try:
        bad_req = _req(1)
        writer.checkpoint(bad_req)
        assert writer.enabled is True
        assert writer.error is None
        assert writer.free.qsize() == free_before
        assert writer.stats["translate_errors"] == 1
        assert writer.stats["errors"] == 1
        assert writer._breaker_failures == 1
        assert bad_req._decode_l3_prefix.broken is True

        # Subsequent healthy request still captures normally.
        good_req = _req(2)
        writer.checkpoint(good_req)
        assert len(flushed) == 1
        assert flushed[0].req is good_req
        assert writer.free.qsize() == free_before

        # Reaching breaker_threshold trips bounded cooldown rather than permanent disable.
        monkeypatch.setattr(
            writer,
            "_translate_pages_now",
            Mock(side_effect=RuntimeError("repeated translation error")),
        )
        writer.checkpoint(_req(3))
        assert writer.enabled is True
        assert writer.error is None
        assert writer.stats["breaker_trips"] == 1
        assert writer._is_breaker_open()
    finally:
        writer.close()
