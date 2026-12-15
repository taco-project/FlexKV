"""Unit tests for PR 4: SGLang fail-open HA, DirectL3Publisher resilience,
canonical model namespace, and bounded LocalLookupChannel timeout."""

from __future__ import annotations

from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
import logging
from threading import Barrier, Event, Lock
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.request import KVLaunchPreDispatchError, KVResponse, KVResponseStatus
from flexkv.integration.sglang import batch_enqueue
from flexkv.integration.sglang import comm as comm_mod
from flexkv.integration.sglang import connector as conn_mod
from flexkv.integration.sglang import direct_l3_publisher as pub_mod
from flexkv.integration.sglang.async_store import StoreLedger
from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector, StoreKVRequest
from flexkv.prefetch.queued import QueuedPrefetchResult, QueuedPrefetchState

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_connector(*, is_leader: bool = True, needs_sync: bool = False) -> FlexKVConnector:
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 4
    conn._swa_kv_pool = None
    conn._profile_store_stages = False
    conn._chunked_prefetch = False
    conn._queued_prefetch_enabled = False
    conn._prefetch_enabled = True
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._inflight_stores = {}
    conn._inflight_store_contexts = {}
    conn._store_tail_tasks = {}
    conn._store_batch_error = None
    conn._store_cooldown_until = 0.0
    conn._store_cooldown_reason = None
    conn._prefetch_sessions = {}
    conn._prefetch_result_sessions = {}
    conn._prefetch_loaded_tokens = {}
    conn._prefetch_loaded_spans = {}
    conn._ongoing_prefetches = {}
    conn._prefetch_contexts = {}
    conn._prefetch_planned_tokens = {}
    conn._async_store_ledger = None
    conn._launched_load_tids = []
    conn._launched_load_contexts = {}
    conn._inflight_loads = {}
    conn._completed_layerwise = []
    conn.layer_done_counter = None
    conn._sync_ctx = SimpleNamespace(
        is_sync_leader=is_leader,
        needs_sync=needs_sync,
        is_pp_active=False,
        is_cross_node_pp=False,
        should_send_slot_mapping_to_remote=False,
        world_rank=0 if is_leader else 1,
        scatter=MagicMock(side_effect=lambda payload, **_: payload),
        all_reduce_min=MagicMock(side_effect=lambda value: value),
    )
    conn.kv_manager = MagicMock() if is_leader else None
    conn._log_cache_op = MagicMock()
    return conn


def _wire_leader_follower():
    packets = []
    lead = _make_connector(is_leader=True, needs_sync=True)
    follow = _make_connector(is_leader=False, needs_sync=True)

    def send(payload, *, channel, **kwargs):
        packets.append((channel, payload))
        return payload

    def recv(payload, *, channel, **kwargs):
        sent_channel, sent_payload = packets.pop(0)
        assert sent_channel is channel
        return sent_payload

    lead._sync_ctx.scatter = MagicMock(side_effect=send)
    follow._sync_ctx.scatter = MagicMock(side_effect=recv)
    return lead, follow, packets


class _FakeMooncakeClient:
    def __init__(self, store_cfg=None, query_only=False):
        self.store_cfg = store_cfg
        self.registered = []
        self.unregistered = []
        self.puts = []
        self.exists_calls = []
        self.put_fn = None
        self.exists_fn = None
        self.shutdown_called = False

    def register_buffer(self, buf):
        self.registered.append(buf)

    def unregister_buffer(self, buf):
        self.unregistered.append(buf)

    def shutdown_get_workers(self):
        self.shutdown_called = True

    def batch_put(self, keys, ptrs, sizes):
        self.puts.append((list(keys), list(ptrs), list(sizes)))
        return self.put_fn(keys) if self.put_fn is not None else [True] * len(keys)

    def batch_exists_impl(self, keys):
        self.exists_calls.append(list(keys))
        return self.exists_fn(keys) if self.exists_fn is not None else [0] * len(keys)


def _make_dsv4_pool(*, request_window=None, width=585, dtype=None):
    def kv(ps):
        return SimpleNamespace(
            kv_buffer=[torch.empty((2, ps * width), dtype=torch.uint8)], page_size=ps
        )

    def idx(ps):
        return SimpleNamespace(
            uses_aiter_fp4_layout=True,
            page_size=ps,
            contiguous_page_row_buffers=lambda: [
                torch.empty((2, ps * 64), dtype=torch.uint8),
                torch.empty((2, ps * 4), dtype=torch.uint8),
            ],
        )

    pool = SimpleNamespace(
        _unified_kv=False,
        request_window=request_window,
        page_size=256,
        kv_pools={1: kv(256), 2: kv(128)},
        index_pools={1: idx(256), 2: idx(128)},
        sources_by_ratio={1: [0], 2: [1]},
    )
    if dtype is not None:
        pool.dtype = dtype
    return pool


# ---------------------------------------------------------------------------
# P0-2a: retrieve_kv fail-open with all-rank consensus
# ---------------------------------------------------------------------------


def test_retrieve_kv_pre_dispatch_rejection_fails_open_on_all_ranks(monkeypatch):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    lead, follow, packets = _wire_leader_follower()
    lead._pending_lookups["req-1"] = 17
    follow._pending_lookups["req-1"] = 17
    lead.kv_manager.launch.side_effect = KVLaunchPreDispatchError("invalid slot mapping")

    slots = torch.arange(8, dtype=torch.int64)
    assert lead.retrieve_kv("req-1", slots) == 0
    assert len(packets) == 1
    sent_channel, sent_outcome = packets[0]
    assert sent_channel is FlexKVScatterChannel.LOAD_COMPLETION
    assert sent_outcome == {"ok": False, "error": "", "dma_unknown": False}

    assert follow.retrieve_kv("req-1", slots) == 0
    assert not packets
    lead.kv_manager.wait.assert_not_called()
    lead.kv_manager.cancel.assert_called_once_with([17])
    assert not getattr(lead, "_sync_load_error", None)
    assert not getattr(follow, "_sync_load_error", None)


@pytest.mark.parametrize("fail_open", [True, False])
def test_cross_node_pp_slot_mapping_failure_prevents_launch_on_all_ranks(monkeypatch, fail_open):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", str(int(fail_open)))
    ranks = [_make_connector(is_leader=i == 0, needs_sync=True) for i in range(3)]
    local_values = [None] * len(ranks)
    barrier = Barrier(len(ranks), timeout=3)

    def reduce(rank, value):
        local_values[rank] = value
        barrier.wait()
        result = min(local_values)
        barrier.wait()
        return result

    for i, conn in enumerate(ranks):
        conn._pending_lookups["req"] = 17
        conn._sync_ctx.is_cross_node_pp = True
        conn._sync_ctx.all_reduce_min.side_effect = lambda value, rank=i: reduce(rank, value)
    ranks[1]._sync_ctx.should_send_slot_mapping_to_remote = True
    ranks[1]._send_slot_mapping_to_remote = Mock(side_effect=RuntimeError("remote mapping rejected"))
    ranks[1].tp_client = Mock()

    with ThreadPoolExecutor(max_workers=len(ranks)) as executor:
        futures = [executor.submit(conn.retrieve_kv, "req", torch.arange(4)) for conn in ranks]
        for future in futures:
            if fail_open:
                assert future.result(timeout=5) == 0
            else:
                with pytest.raises(RuntimeError, match="load preflight failed"):
                    future.result(timeout=5)
    ranks[1]._send_slot_mapping_to_remote.assert_called_once()
    ranks[1].tp_client.clear_slot_mapping.assert_called_once_with(17)
    ranks[0].kv_manager.cancel.assert_called_once_with([17])
    ranks[0].kv_manager.launch.assert_not_called()
    ranks[0].kv_manager.wait.assert_not_called()
    for conn in ranks:
        conn._sync_ctx.scatter.assert_not_called()


@pytest.mark.parametrize("stage", ["launch", "wait"])
def test_retrieve_kv_unknown_dma_fails_closed_on_all_ranks(stage, monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, follow, packets = _wire_leader_follower()
    for conn in (lead, follow):
        conn._pending_lookups["req"] = 17
    getattr(lead.kv_manager, stage).side_effect = TimeoutError("task owner unavailable")

    for conn in (lead, follow):
        with pytest.raises(RuntimeError, match="destination buffers retained.*task owner unavailable"):
            conn.retrieve_kv("req", torch.arange(4))
        with pytest.raises(RuntimeError, match="destination buffers retained"):
            conn.reset()
    assert not packets
    lead.kv_manager.launch.assert_called_once()
    lead.kv_manager.cancel.assert_not_called()
    if stage == "wait":
        lead.kv_manager.wait.assert_called_once_with([17], timeout=30.0, completely=True)
    else:
        lead.kv_manager.wait.assert_not_called()


def test_retrieve_kv_strict_mode_toggle_preserves_legacy_raise(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    lead, follow, _ = _wire_leader_follower()
    lead._pending_lookups["req-strict"] = 21
    follow._pending_lookups["req-strict"] = 21
    lead.kv_manager.launch.side_effect = KVLaunchPreDispatchError("invalid slot mapping")

    slots = torch.arange(4, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="invalid slot mapping"):
        lead.retrieve_kv("req-strict", slots)
    with pytest.raises(RuntimeError, match="invalid slot mapping"):
        follow.retrieve_kv("req-strict", slots)


def test_retrieve_kv_comm_failure_remains_fatal_under_fail_open(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead = _make_connector(is_leader=True, needs_sync=True)
    lead._pending_lookups["req-comm"] = 33
    lead.kv_manager.wait.side_effect = RuntimeError("l2 timeout")
    lead._sync_ctx.scatter.side_effect = ConnectionError("gloo transport closed")

    with pytest.raises(ConnectionError, match="gloo transport closed"):
        lead.retrieve_kv("req-comm", torch.arange(4, dtype=torch.int64))


# ---------------------------------------------------------------------------
# P0-2b: Prefetch polling fail-open with consensus & rate-limited logging
# ---------------------------------------------------------------------------


def test_chunked_prefetch_progress_fail_open_maintains_rank_consensus(monkeypatch):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    lead, follow, packets = _wire_leader_follower()
    for conn in (lead, follow):
        conn._chunked_prefetch = True
        conn._prefetch_sessions["req-p"] = "handle-1"
    lead.kv_manager.progress_prefetch.side_effect = RuntimeError("mooncake stall")

    assert lead._check_chunked_prefetch("req-p") is True
    assert follow._check_chunked_prefetch("req-p") is True
    assert not packets
    lead.kv_manager.release_prefetch.assert_called_once_with("handle-1")
    for conn in (lead, follow):
        assert "req-p" not in conn._prefetch_sessions
        assert conn.pop_prefetch_loaded_tokens("req-p") == 0

    # Strict toggle restores fail-closed raise.
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    for conn in (lead, follow):
        conn._prefetch_sessions["req-p2"] = "handle-2"
    with pytest.raises(RuntimeError, match="mooncake stall"):
        lead._check_chunked_prefetch("req-p2")
    with pytest.raises(RuntimeError, match="mooncake stall"):
        follow._check_chunked_prefetch("req-p2")


def test_observe_and_sync_queued_prefetch_fail_open_without_latching(monkeypatch, caplog):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    lead, follow, packets = _wire_leader_follower()
    for conn in (lead, follow):
        conn._chunked_prefetch = True
        conn._queued_prefetch_enabled = True
        conn._queued_prefetch_cmd_lock = Lock()
        conn._queued_prefetch_futures = []
        conn._inflight_queued_prefetch_job_ids = frozenset()
        conn._queued_prefetch_releases = set()
        conn._queued_prefetch_pending = {}
        conn._queued_prefetch_ready = {}
        conn._queued_prefetch_epoch = None
        conn._queued_prefetch_waiting = frozenset()
        conn._queued_prefetch_l3_targets = {}
        conn._queued_prefetch_fallback_jobs = {}

    failed, done = Future(), Future()
    failed.set_exception(RuntimeError("queued rpc dropped"))
    done.set_result(frozenset({2}))
    state_obj = QueuedPrefetchState(("ep", 0), 4, frozenset(), {})
    lead._queued_prefetch = SimpleNamespace(
        state=state_obj,
        batch_limit=8,
        submit=Mock(side_effect=[failed, done]),
    )
    assert lead.submit_queued_prefetch([SimpleNamespace(job_id=1)], [])
    assert lead.submit_queued_prefetch([SimpleNamespace(job_id=2)], [])

    with caplog.at_level(logging.WARNING, logger=conn_mod.logger.name):
        state, considered, can_submit, limit = lead.observe_queued_prefetch()
    assert state is state_obj
    assert considered == frozenset({2})
    assert can_submit is True
    assert limit == 8
    assert lead.inflight_queued_prefetch_job_ids == frozenset()

    # Runtime exception in queued_prefetch_delta scatters empty bypass delta across all ranks.
    lead.queued_prefetch_delta = Mock(side_effect=RuntimeError("delta boom"))
    assert lead.sync_queued_prefetch(state_obj, ((1, "r1"),)) is True
    assert follow.sync_queued_prefetch() is True
    assert not packets

    # Rate-limiting suppresses rapid repeat warning spam.
    lead._log_fail_open_warning("burst_op", RuntimeError("err1"))
    lead._log_fail_open_warning("burst_op", RuntimeError("err2"))
    lead._log_fail_open_warning("burst_op", RuntimeError("err3"))
    assert lead._fail_open_log_suppressed["burst_op"] == 2

    # Broken comm channel still propagates as fatal.
    lead._sync_ctx.scatter = Mock(side_effect=OSError("gloo socket reset"))
    with pytest.raises(OSError, match="gloo socket reset"):
        lead.sync_queued_prefetch(state_obj, ((1, "r1"),))


# ---------------------------------------------------------------------------
# P0-2c: Store write-back fail-open, _collect_completed_stores & StoreLedger cooldown
# ---------------------------------------------------------------------------


def test_collect_completed_stores_wait_error_retains_inflight_locks_and_cools_down(monkeypatch):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    monkeypatch.setenv("FLEXKV_STORE_ERROR_COOLDOWN_S", "5.0")
    lead, follow, packets = _wire_leader_follower()
    for conn in (lead, follow):
        conn._inflight_stores = {"r1": 101, "r2": 102}
        conn._inflight_store_contexts = {
            "r1": SimpleNamespace(task_id=101),
            "r2": SimpleNamespace(task_id=102),
        }
    lead.kv_manager.wait.side_effect = RuntimeError("worker pipe closed")

    lead_done = lead._check_completed_stores()
    follow_done = follow._check_completed_stores()
    assert lead_done == follow_done == []
    assert not packets
    assert lead._inflight_stores == follow._inflight_stores == {"r1": 101, "r2": 102}
    assert lead._store_tail_tasks == {}
    lead.kv_manager.cancel.assert_not_called()
    assert lead._is_store_in_cooldown() is True

    # During cooldown, new stores fast-skip cleanly across all ranks without calling put_match.
    lead.kv_manager.put_match.reset_mock()
    assert lead.store_kv("r3", [1, 2, 3, 4], torch.arange(4)) == -1
    assert follow.store_kv("r3", [1, 2, 3, 4], torch.arange(4)) == -1
    lead.kv_manager.put_match.assert_not_called()

    lead.kv_manager.wait.side_effect = None
    lead.kv_manager.wait.return_value = {101: KVResponse(KVResponseStatus.FAILED, 101, None)}
    assert lead._check_completed_stores() == follow._check_completed_stores() == ["r1"]
    assert lead._inflight_stores == follow._inflight_stores == {"r2": 102}
    lead.kv_manager.wait.return_value = {102: KVResponse(KVResponseStatus.CANCELLED, 102, None)}
    assert lead._check_completed_stores() == follow._check_completed_stores() == ["r2"]
    assert lead._inflight_stores == follow._inflight_stores == {}

    lead.reset()
    follow.reset()
    assert lead._is_store_in_cooldown() is False


def test_store_kv_launch_error_fails_open_with_cooldown_and_recovery(monkeypatch):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    monkeypatch.setenv("FLEXKV_STORE_ERROR_COOLDOWN_S", "0.05")
    lead, follow, _ = _wire_leader_follower()
    lead.kv_manager.put_match.return_value = (44, np.ones(4, dtype=bool))
    lead.kv_manager.launch.side_effect = KVLaunchPreDispatchError("invalid slot mapping")

    assert lead.store_kv("r1", [1, 2, 3, 4], torch.arange(4)) == -1
    assert follow.store_kv("r1", [1, 2, 3, 4], torch.arange(4)) == -1
    lead.kv_manager.cancel.assert_called_once_with([44])
    assert lead._inflight_stores == {}
    assert follow._inflight_stores == {}

    # Immediately skipped during cooldown.
    lead.kv_manager.put_match.reset_mock()
    assert lead.store_kv("r2", [1, 2, 3, 4], torch.arange(4)) == -1
    assert follow.store_kv("r2", [1, 2, 3, 4], torch.arange(4)) == -1
    lead.kv_manager.put_match.assert_not_called()

    # After cooldown expires, store resumes normally.
    time.sleep(0.06)
    lead.kv_manager.launch.side_effect = None
    lead.kv_manager.put_match.return_value = (45, np.ones(4, dtype=bool))
    assert lead.store_kv("r3", [1, 2, 3, 4], torch.arange(4)) == 45
    assert follow.store_kv("r3", [1, 2, 3, 4], torch.arange(4)) == 45
    assert lead._inflight_stores == {"r3": 45}
    assert follow._inflight_stores == {"r3": 45}

    # Strict toggle restores legacy raise.
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    lead.kv_manager.put_match.return_value = (46, np.ones(4, dtype=bool))
    lead.kv_manager.launch.side_effect = RuntimeError("strict boom")
    with pytest.raises(RuntimeError, match="strict boom"):
        lead.store_kv("r4", [1, 2, 3, 4], torch.arange(4))
    with pytest.raises(RuntimeError, match="strict boom"):
        follow.store_kv("r4", [1, 2, 3, 4], torch.arange(4))


def test_store_ledger_and_batch_enqueue_prelaunch_cooldown_and_reset_recovery(monkeypatch):
    monkeypatch.delenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", raising=False)
    monkeypatch.setenv("FLEXKV_STORE_ERROR_COOLDOWN_S", "0.05")
    lead, follow, _ = _wire_leader_follower()
    lead_ledger = StoreLedger(lead, type(lead).store_kv, type(lead)._check_completed_stores)
    follow_ledger = StoreLedger(follow, type(follow).store_kv, type(follow)._check_completed_stores)

    def _pending(rid):
        return SimpleNamespace(
            store_key=rid,
            token_ids=[1, 2, 3, 4],
            cpu_indices=torch.arange(4, dtype=torch.int64),
            swa_indices=None,
            sglang_req_id=rid,
            namespace=["ns"],
        )

    # Pre-launch submit failure does NOT poison ledger.error; enters cooldown and skips cleanly.
    lead_ledger.submit = Mock(side_effect=RuntimeError("lookup backend down"))
    assert lead_ledger.enqueue(_pending("k1")) is False
    assert follow_ledger.enqueue(_pending("k1")) is False
    assert lead_ledger.error is None
    assert follow_ledger.error is None
    assert lead_ledger.in_cooldown() is True

    # During cooldown, submit is not called at all.
    lead_ledger.submit.reset_mock()
    assert lead_ledger.enqueue(_pending("k2")) is False
    assert follow_ledger.enqueue(_pending("k2")) is False
    lead_ledger.submit.assert_not_called()
    assert lead_ledger.cooldown_skips == 1

    # Batch enqueue failing before index 0 launches (0 futures accepted) fails open safely.
    time.sleep(0.06)
    lead_ledger.submit = Mock(side_effect=RuntimeError("prelaunch batch error"))
    assert batch_enqueue.enqueue_many(lead_ledger, [_pending("b1"), _pending("b2")]) == []
    assert batch_enqueue.enqueue_many(follow_ledger, [_pending("b1"), _pending("b2")]) == []
    assert lead_ledger.error is None
    assert lead_ledger._unresolved_batch == []
    assert lead_ledger.in_cooldown() is True

    # Reset clears cooldown & recoverable error when no live DMA jobs remain.
    lead_ledger.error = "stale recoverable error"
    lead_ledger.reset()
    assert lead_ledger.error is None
    assert lead_ledger.in_cooldown() is False

    # Safety check: reset() MUST NOT clear error while live jobs remain (potential D2H DMA).
    lead_ledger.jobs["live-dma"] = Future()
    lead_ledger.error = "uncertain dma"
    lead_ledger.reset()
    assert lead_ledger.error == "uncertain dma"
    assert "live-dma" in lead_ledger.jobs


# ---------------------------------------------------------------------------
# P1-3: DirectL3Publisher breaker, recoverable _write_loop & probe backoff
# ---------------------------------------------------------------------------


def test_direct_l3_publisher_write_breaker_trips_skips_and_auto_recovers(monkeypatch):
    monkeypatch.setenv("FLEXKV_DIRECT_L3_BREAKER_THRESHOLD", "3")
    monkeypatch.setenv("FLEXKV_DIRECT_L3_BREAKER_COOLDOWN_S", "0.08")
    pub = pub_mod.DirectL3Publisher(
        store_cfg=SimpleNamespace(),
        device=torch.device("cpu"),
        full_page_bytes=16,
        swa_page_bytes=8,
        capacity=128,
        slots=4,
        max_valid_flags=8,
        max_retries=0,
        client_factory=_FakeMooncakeClient,
        start_worker=False,
    )
    try:
        pub.client.put_fn = lambda keys: [False] * len(keys)
        toks = array("q", range(256))

        # 3 consecutive failed PUT batches trip the breaker.
        for i in range(3):
            slot = pub.try_borrow_slot()
            assert slot is not None
            pub.valid_pages[slot, 0] = 1
            prefix = pub_mod.PrefixState([f"fail-{i}"])
            pub._publish(
                [
                    pub_mod.ChunkPublishJob(
                        slot,
                        [pub_mod.PublishedItem(prefix, toks, 1, False, 0, -1, 0, -1)],
                        0.0,
                    )
                ]
            )
            assert prefix.broken is True

        assert pub.is_breaker_open() is True
        assert pub.stats["breaker_trips"] == 1
        assert pub.snapshot()["breaker_open"] is True

        # During cooldown: try_borrow_slot fast-skips in O(1) even with allow_wait=True.
        t0 = time.monotonic()
        assert pub.try_borrow_slot(allow_wait=True, wait_budget_s=2.0) is None
        assert time.monotonic() - t0 < 0.05

        # A skipped chunk breaks the prefix even on the synchronous CPU path.
        raw_slot = pub.free.get_nowait()
        skipped = pub_mod.PrefixState(["new-req"])
        assert (
            pub.submit_chunk(
                raw_slot,
                [pub_mod.PublishedItem(skipped, toks, 1, False, 0, -1, 0, -1)],
            )
            is False
        )
        assert skipped.broken is True
        assert pub.free.qsize() == pub.slots

        # Wait for cooldown to expire -> auto-recovery on successful PUT.
        time.sleep(0.09)
        assert pub.is_breaker_open() is False
        pub.client.put_fn = lambda keys: [True] * len(keys)
        pub.client.puts.clear()

        recovered_slot = pub.try_borrow_slot()
        assert recovered_slot is not None
        pub.valid_pages[recovered_slot, 0] = 1
        good_prefix = pub_mod.PrefixState(["recovered"])
        pub._publish(
            [
                pub_mod.ChunkPublishJob(
                    recovered_slot,
                    [pub_mod.PublishedItem(good_prefix, toks, 1, False, 0, -1, 0, -1)],
                    0.0,
                )
            ]
        )
        assert good_prefix.broken is False
        assert pub.is_breaker_open() is False
        assert pub._consecutive_put_failures == 0
        assert pub.stats["breaker_recoveries"] == 1
        assert len(pub.client.puts) == 1
    finally:
        pub.close()


@pytest.mark.parametrize("queued_before_breaker", [True, False])
def test_direct_l3_breaker_drop_drains_slot_and_invalidates_prefix(queued_before_breaker):
    pub = pub_mod.DirectL3Publisher(
        store_cfg=SimpleNamespace(),
        device=torch.device("cpu"),
        full_page_bytes=16,
        capacity=128,
        slots=1,
        client_factory=_FakeMooncakeClient,
    )
    waiting, copy_done = Event(), Event()

    def synchronize():
        waiting.set()
        assert copy_done.wait(3)

    try:
        slot = pub.try_borrow_slot()
        pub.events[slot] = Mock(synchronize=synchronize)
        prefix = pub_mod.PrefixState(["model"])
        pub.valid_pages[slot, 0] = 1
        if not queued_before_breaker:
            pub._record_put_failure(trip_immediately=True)
        first = pub_mod.PublishedItem(prefix, array("q", range(256)), 1, False, 0, -1, 0, -1)
        assert pub.submit_chunk(slot, [first]) is queued_before_breaker
        assert waiting.wait(3)
        if queued_before_breaker:
            pub._record_put_failure(trip_immediately=True)
        else:
            # Cooldown has already elapsed while the producer copy is pending.
            pub._breaker_open_until = 0
            assert pub.try_borrow_slot() is None
        assert pub.free.empty()
        copy_done.set()
        assert pub.free.get(timeout=3) == slot
        assert prefix.broken
        assert not pub.client.puts

        pub._breaker_open_until = 0
        later = pub_mod.PublishedItem(prefix, array("q", range(256, 512)), 1, False, 0, -1, 0, -1)
        assert pub.submit_chunk(slot, [later])
        assert pub.free.get(timeout=3) == slot
        assert prefix.broken and prefix.hasher is None
        assert not pub.client.puts
        pub.return_slot(slot)
    finally:
        copy_done.set()
        pub.close()


def test_direct_l3_publisher_recoverable_worker_error_keeps_thread_alive():
    pub = pub_mod.DirectL3Publisher(
        store_cfg=SimpleNamespace(),
        device=torch.device("cpu"),
        full_page_bytes=16,
        swa_page_bytes=0,
        capacity=128,
        slots=3,
        max_valid_flags=8,
        max_retries=0,
        breaker_threshold=3,
        breaker_cooldown_s=0.05,
        client_factory=_FakeMooncakeClient,
        start_worker=True,
    )
    try:
        toks = array("q", range(256))
        orig_publish = pub._publish
        boom_done = Event()
        fail_once = {"flag": True}

        def flaky_publish(jobs):
            if fail_once["flag"]:
                fail_once["flag"] = False
                boom_done.set()
                raise RuntimeError("transient worker store exception")
            return orig_publish(jobs)

        pub._publish = flaky_publish
        s0 = pub.try_borrow_slot()
        assert s0 is not None
        pub.valid_pages[s0, 0] = 1
        p0 = pub_mod.PrefixState(["transient"])
        assert pub.submit_chunk(
            s0, [pub_mod.PublishedItem(p0, toks, 1, False, 0, -1, 0, -1)]
        )
        assert boom_done.wait(timeout=2.0)

        # Wait until worker finishes handling the exception and releases the slot.
        deadline = time.monotonic() + 2.0
        while pub.stats["recoverable_worker_errors"] < 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        assert pub.thread.is_alive() is True
        assert pub.error is None
        assert pub.enabled is True
        assert pub.set_enabled(True) is True
        assert pub.is_breaker_open() is True
        assert p0.broken is True
        assert pub.stats["pending"] == 0
        assert pub.free.qsize() == 3

        # After cooldown expires, worker thread publishes new chunks normally!
        time.sleep(0.06)
        s1 = pub.try_borrow_slot()
        assert s1 is not None
        pub.valid_pages[s1, 0] = 1
        p1 = pub_mod.PrefixState(["after-recovery"])
        assert pub.submit_chunk(
            s1, [pub_mod.PublishedItem(p1, toks, 1, False, 0, -1, 0, -1)]
        )
        deadline = time.monotonic() + 2.0
        while pub.stats["full_pages"] < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pub.stats["full_pages"] == 1
        assert p1.broken is False
        assert pub.is_breaker_open() is False
    finally:
        pub.close()


def test_direct_l3_publisher_probe_timeout_backoff_prevents_backfill_storm():
    release = Event()
    pub = pub_mod.DirectL3Publisher(
        store_cfg=SimpleNamespace(),
        device=torch.device("cpu"),
        full_page_bytes=16,
        capacity=128,
        slots=4,
        backfill_prompt=True,
        probe_timeout_s=0.001,
        probe_breaker_threshold=3,
        probe_cooldown_s=0.08,
        client_factory=_FakeMooncakeClient,
        start_worker=False,
    )
    try:
        pub.client.exists_fn = lambda keys: (release.wait(timeout=5.0), [0] * len(keys))[1]
        prompt_tokens = list(range(512))

        # 3 consecutive probe timeouts trip probe cooldown.
        for i in range(3):
            prefix = pub_mod.PrefixState([f"ns-{i}"])
            assert pub.start_prompt_probe(prefix, prompt_tokens, prompt_pages=2) is True
            # Force deadline expiry immediately and poll.
            prefix.probe_deadline = time.monotonic() - 1.0
            assert pub.poll_prompt_probe(prefix, req_finished=False, crossed_prompt=True) is True
            if i == 2:
                # 3rd timeout trips cooldown AND skips backfill for this request too.
                assert prefix.pages == 2
                assert prefix.prompt_seed_len == 512

        assert pub.is_probe_cooldown_active() is True
        assert pub.stats["probe_timeouts"] == 3
        assert pub.stats["probe_cooldown_trips"] == 1

        # During cooldown: start_prompt_probe does NOT submit RPCs and skips backfill,
        # while still seeding prompt_seed_src so decode pages hash identically!
        calls_before = len(pub.client.exists_calls)
        skipped_prefix = pub_mod.PrefixState(["ns-skip"])
        assert pub.start_prompt_probe(skipped_prefix, prompt_tokens, prompt_pages=2) is False
        assert skipped_prefix.probed is True
        assert skipped_prefix.pages == 2
        assert skipped_prefix.prompt_seed_len == 512
        assert len(pub.client.exists_calls) == calls_before

        # Verify decode page after skipped prompt produces the exact chained hash.
        decode_tokens = np.arange(512, 768, dtype=np.int64)
        full_tokens = np.arange(768, dtype=np.int64)
        hasher = pub._ensure_hasher(skipped_prefix)
        decode_hash = pub_mod.gen_hashes(decode_tokens, 256, hasher)
        expected_hashes = SequenceMeta(full_tokens, 256, ["ns-skip"]).block_hashes
        np.testing.assert_array_equal(decode_hash, expected_hashes[2:])

        # Release hung probes and wait for cooldown to expire -> probe recovers.
        release.set()
        pub.client.exists_fn = lambda keys: [1] * len(keys)
        time.sleep(0.09)
        assert pub.is_probe_cooldown_active() is False

        recovered = pub_mod.PrefixState(["ns-ok"])
        assert pub.start_prompt_probe(recovered, prompt_tokens, prompt_pages=2) is True
        recovered.probe.result(timeout=2.0)
        assert pub.poll_prompt_probe(recovered, req_finished=False, crossed_prompt=True) is True
        assert recovered.pages == 2
        assert pub._consecutive_probe_failures == 0
    finally:
        release.set()
        pub.close()


# ---------------------------------------------------------------------------
# P1-4: Canonical model_path namespace option (FLEXKV_CANONICAL_MODEL_ID)
# ---------------------------------------------------------------------------


def test_canonical_model_id_decouples_mount_paths_and_is_backward_compatible(monkeypatch):
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_REVISION", raising=False)
    pool_p = _make_dsv4_pool(request_window=object(), dtype=torch.float8_e4m3fn)
    pool_d = _make_dsv4_pool(request_window=None, dtype=torch.float8_e4m3fn)
    args_cfs_a = SimpleNamespace(
        model_path="/mnt/cfs-a/models/dsv41", revision="rev-1", kv_cache_dtype="auto"
    )
    args_data = SimpleNamespace(
        model_path="/data/models/dsv41", revision="rev-1", kv_cache_dtype="auto"
    )
    args_rev2 = SimpleNamespace(
        model_path="/data/models/dsv41", revision="rev-2", kv_cache_dtype="auto"
    )
    sgl_mc = SimpleNamespace(kv_cache_dtype="auto")

    def bind_connector(args):
        c = FlexKVConnector.__new__(FlexKVConnector)
        c.cache_format_namespace = None
        c._is_dsv4 = True
        c._dsv4_layer_groups = [object()]
        c._swa_kv_pool = None
        c.page_size = 256
        c._maybe_bind_dsv4_full_only_namespace(pool_p, sgl_mc, args)
        return c.cache_format_namespace

    # 1. Backward compatibility when unset: different mount paths yield different namespaces.
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_ID", raising=False)
    ns_a_raw = pub_mod.try_compute_full_cache_namespace(pool_d, "fp8_e4m3", args_cfs_a, allow_request_window=False)
    ns_b_raw = pub_mod.try_compute_full_cache_namespace(pool_d, "fp8_e4m3", args_data, allow_request_window=False)
    assert ns_a_raw != ns_b_raw
    assert bind_connector(args_cfs_a) == ns_a_raw
    assert bind_connector(args_data) == ns_b_raw

    # 2. Opt-in FLEXKV_CANONICAL_MODEL_ID: mount paths unify across publisher AND connector!
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "deepseek-v4.1-prod")
    ns_a_canon = pub_mod.try_compute_full_cache_namespace(pool_d, "fp8_e4m3", args_cfs_a, allow_request_window=False)
    ns_b_canon = pub_mod.try_compute_full_cache_namespace(pool_d, "fp8_e4m3", args_data, allow_request_window=False)
    ns_rev2_canon = pub_mod.try_compute_full_cache_namespace(pool_d, "fp8_e4m3", args_rev2, allow_request_window=False)
    assert ns_a_canon == ns_b_canon
    assert bind_connector(args_cfs_a) == ns_a_canon
    assert bind_connector(args_data) == ns_b_canon
    # Revision still differentiates namespace even with canonical model ID.
    assert ns_a_canon != ns_rev2_canon

    args_cfs_a.revision = args_data.revision = None

    def publisher_ns(args):
        return pub_mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args, allow_request_window=False
        )

    for namespace in (publisher_ns, bind_connector):
        with pytest.raises(ValueError, match="FLEXKV_CANONICAL_MODEL_REVISION"):
            namespace(args_cfs_a)

    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", "checkpoint-a")
    ns_a = publisher_ns(args_cfs_a)
    assert ns_a == publisher_ns(args_data) == bind_connector(args_cfs_a) == bind_connector(args_data)
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", "checkpoint-b")
    ns_b = publisher_ns(args_data)
    assert ns_b != ns_a
    assert ns_b == bind_connector(args_data)
    assert publisher_ns(args_rev2) == bind_connector(args_rev2) == ns_b


# ---------------------------------------------------------------------------
# P1-5: Bound LocalLookupChannel default timeout in FlexKVComm
# ---------------------------------------------------------------------------


def test_local_lookup_timeout_default_capped_to_30s(monkeypatch):
    def fake_group(seconds):
        backend = SimpleNamespace(options=SimpleNamespace(_timeout=timedelta(seconds=seconds)))
        return SimpleNamespace(_get_backend=lambda dev: backend)

    monkeypatch.delenv("FLEXKV_LOCAL_LOOKUP_TIMEOUT_S", raising=False)
    # 1800s Gloo default is capped to 30.0s.
    assert FlexKVComm._resolve_local_lookup_timeout_s(fake_group(1800.0)) == 30.0
    # Smaller Gloo timeout (e.g. 10s) is respected.
    assert FlexKVComm._resolve_local_lookup_timeout_s(fake_group(10.0)) == 10.0
    # Backend introspection failure falls back to 30.0s instead of 1800.0s.
    broken_group = SimpleNamespace(_get_backend=Mock(side_effect=RuntimeError("no backend")))
    assert FlexKVComm._resolve_local_lookup_timeout_s(broken_group) == 30.0

    # Explicit FLEXKV_LOCAL_LOOKUP_TIMEOUT_S overrides the cap.
    monkeypatch.setenv("FLEXKV_LOCAL_LOOKUP_TIMEOUT_S", "45.5")
    assert FlexKVComm._resolve_local_lookup_timeout_s(fake_group(1800.0)) == 45.5
    monkeypatch.setenv("FLEXKV_LOCAL_LOOKUP_TIMEOUT_S", "0.25")
    assert FlexKVComm._resolve_local_lookup_timeout_s(fake_group(1800.0)) == 0.25


@pytest.mark.parametrize("needs_sync", [False, True])
@pytest.mark.parametrize("preflight_failure", [False, True])
def test_local_restore_needs_only_the_allocator_vote(monkeypatch, needs_sync, preflight_failure):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    if needs_sync:
        lead, follower, _ = _wire_leader_follower()
        ranks = lead, follower
    else:
        lead = _make_connector()
        ranks = (lead,)
    for rank in ranks:
        rank._pending_lookups["req"] = 17
        assert rank.sync_load_ready(True)
    slots = torch.arange(4)
    lead.kv_manager.wait.return_value = {17: SimpleNamespace(status=KVResponseStatus.SUCCESS)}
    if preflight_failure:
        lead._build_swa_slot_mapping = Mock(side_effect=RuntimeError("SWA mapping failed"))
    for rank in ranks:
        assert rank.retrieve_kv("req", slots) == (0 if preflight_failure else 4)
        assert rank._sync_ctx.all_reduce_min.call_count == int(needs_sync)
    if preflight_failure:
        lead.kv_manager.launch.assert_not_called()
        lead.kv_manager.cancel.assert_called_once_with([17])


def test_cross_node_pp_leader_preparation_failure_never_sends_mapping(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    remote = _make_connector(is_leader=False, needs_sync=True)
    remote._pending_lookups["req"] = 17
    remote._sync_ctx.is_cross_node_pp = True
    remote._sync_ctx.should_send_slot_mapping_to_remote = True
    remote._sync_ctx.all_reduce_min.side_effect = [0, 1]
    remote._send_slot_mapping_to_remote = Mock()
    remote.tp_client = Mock()
    assert remote.retrieve_kv("req", torch.arange(4)) == 0
    remote._send_slot_mapping_to_remote.assert_not_called()
    remote.tp_client.clear_slot_mapping.assert_called_once_with(17)


@pytest.mark.parametrize("reject_mapping", [False, True])
def test_cross_node_pp_store_prepares_remote_full_and_swa_before_launch(monkeypatch, reject_mapping):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, remote = [_make_connector(is_leader=i == 0, needs_sync=True) for i in range(2)]
    barrier = Barrier(2, timeout=3)
    votes = [None, None]
    frame = {}

    def scatter(rank, payload, **_):
        if rank == 0:
            frame.update(payload)
        barrier.wait()
        result = frame.copy()
        barrier.wait()
        return result

    def reduce(rank, value):
        votes[rank] = value
        barrier.wait()
        result = min(votes)
        barrier.wait()
        return result

    for i, conn in enumerate((lead, remote)):
        conn._sync_ctx.is_cross_node_pp = True
        conn._sync_ctx.scatter.side_effect = lambda payload, rank=i, **kwargs: scatter(rank, payload, **kwargs)
        conn._sync_ctx.all_reduce_min.side_effect = lambda value, rank=i: reduce(rank, value)

    remote._sync_ctx.should_send_slot_mapping_to_remote = True
    remote.tp_client = Mock()
    if reject_mapping:
        remote.tp_client.set_slot_mapping.side_effect = RuntimeError("remote mapping rejected")
    lead.kv_manager.put_match.return_value = (17, np.ones(4, dtype=np.bool_))

    def launch(**_):
        task_id, full, swa = remote.tp_client.set_slot_mapping.call_args.args
        assert task_id == 17
        assert full.tolist() == list(range(76, 80))
        assert swa.tolist() == list(range(116, 120))

    lead.kv_manager.launch.side_effect = launch
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                conn.store_kv, "req", list(range(4)), torch.arange(full * 4, full * 4 + 4),
                swa_indices=torch.arange(swa * 4, swa * 4 + 4),
            )
            for conn, full, swa in ((lead, 7, 9), (remote, 19, 29))
        ]
        assert [future.result(timeout=5) for future in futures] == ([-1, -1] if reject_mapping else [17, 17])
    if reject_mapping:
        lead.kv_manager.launch.assert_not_called()
        lead.kv_manager.cancel.assert_called_once_with([17])
        remote.tp_client.clear_slot_mapping.assert_called_once_with(17)
    else:
        lead.kv_manager.launch.assert_called_once()
        assert lead._inflight_stores["req"] == remote._inflight_stores["req"] == 17


def test_unmatched_remote_slot_mappings_expire_and_clear_idempotently(monkeypatch):
    from collections import OrderedDict
    import threading

    import numpy as np

    from flexkv import transfer_manager as manager_module

    manager = manager_module.TransferManagerOnRemote.__new__(manager_module.TransferManagerOnRemote)
    manager._stop_requested = threading.Event()
    manager._generation = "gen-1"
    manager.cache_config = SimpleNamespace(tokens_per_block=4, swa=None)
    manager._pending_slot_mappings = OrderedDict()
    manager._pending_graphs = OrderedDict()
    manager._graph_by_task = {}
    manager._MAX_PENDING_SLOT_MAPPINGS = 2
    manager._PENDING_SLOT_MAPPING_TTL_S = 5
    now = Mock(return_value=100)
    monkeypatch.setattr(manager_module.time, "monotonic", now)
    mapping = np.arange(4)
    for task in range(3):
        manager._handle_set_slot_mapping(task, mapping)
    assert list(manager._pending_slot_mappings) == [1, 2]
    manager._handle_set_slot_mapping(1, None)
    manager._handle_set_slot_mapping(1, None)
    assert list(manager._pending_slot_mappings) == [2]
    now.return_value = 106
    graph = Mock(graph_id=200)
    manager.submit = Mock()
    manager.result_socket = Mock()
    manager._handle_submit(graph, slot_bindings={(0, "dst_block_ids"): [(2, False, slice(0, 1))]})
    manager.submit.assert_not_called()
    assert not manager._pending_slot_mappings
    assert manager._pending_graphs[200].graph is graph
    manager._handle_set_slot_mapping(2, None)
    manager._handle_set_slot_mapping(2, None)
    assert not manager._pending_graphs
    assert not manager._graph_by_task
    manager.result_socket.send_pyobj.assert_called_once()
    generation, completed = manager.result_socket.send_pyobj.call_args.args[0]
    assert generation == "gen-1"
    assert completed.is_graph_failed()


def test_explicit_queued_prefetch_error_reaches_both_ranks_in_fail_open(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, follower, packets = _wire_leader_follower()
    with pytest.raises(RuntimeError, match="queued prefetch failed: OSError: caller failure") as lead_error:
        lead.sync_queued_prefetch(error="OSError: caller failure")
    assert packets[0][1]["error"] == "OSError: caller failure"
    with pytest.raises(RuntimeError) as follower_error:
        follower.sync_queued_prefetch()
    assert str(follower_error.value) == str(lead_error.value)
    assert not packets


def test_queued_prefetch_recovers_before_scheduler_exchange(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, follower, packets = _wire_leader_follower()

    class StoppedQueue:
        @property
        def state(self):
            raise RuntimeError("Mooncake command queue stopped")

        def submit(self, *args, **kwargs):
            raise OSError("Mooncake submit failed")

    for rank in (lead, follower):
        rank._queued_prefetch_pending = {"wait": 1}
        rank._queued_prefetch_ready = {
            "ready": (2, QueuedPrefetchResult(4, 4, ((0, 4),))),
        }
        rank._queued_prefetch_waiting = frozenset({"wait"})
        rank._queued_prefetch_releases = set()
    lead._queued_prefetch = StoppedQueue()
    assert not lead.submit_queued_prefetch([SimpleNamespace(job_id=3)], [])
    state, _, can_submit, limit = lead.observe_queued_prefetch()
    assert (state.available_sessions, can_submit, limit) == (0, False, 0)
    assert lead.recs_refresh_due(state, (), ())
    assert lead.sync_queued_prefetch(state, ((1, "wait"),)) is True
    assert follower.sync_queued_prefetch() is True
    assert not packets
    for rank in (lead, follower):
        assert not rank._queued_prefetch_pending
        assert not rank._queued_prefetch_ready
        assert not rank._queued_prefetch_waiting


def test_queued_delta_internal_bypass_reports_one_group_receipt(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, follower, packets = _wire_leader_follower()
    for rank in (lead, follower):
        rank._queued_prefetch_pending = {}
        rank._queued_prefetch_ready = {}
        rank._queued_prefetch_epoch = ("ep", 0)
    # Fail inside queued_prefetch_delta, before the outer sync can see an exception.
    class BrokenState:
        @property
        def pending(self):
            raise OSError("prefetch state unavailable")

    lead._queued_prefetch_seals = {1}
    lead.submit_queued_prefetch = Mock()
    assert lead.sync_queued_prefetch(BrokenState(), ((1, "r"),)) is True
    lead.submit_queued_prefetch.assert_not_called()
    assert len(packets) == 1
    assert follower.sync_queued_prefetch() is True
    assert not packets

    state = QueuedPrefetchState(("ep", 0), 4, frozenset(), {})
    assert lead.sync_queued_prefetch(state, ()) is False
    assert len(packets) == 1
    assert follower.sync_queued_prefetch() is False
    assert not packets


@pytest.mark.parametrize("bad_response", [[0, -1], [0, -7], [0]])
def test_publisher_invalid_sdk_probe_opens_backoff_and_clean_miss_resets(bad_response):
    pub = pub_mod.DirectL3Publisher(
        store_cfg=SimpleNamespace(),
        device=torch.device("cpu"),
        full_page_bytes=16,
        capacity=128,
        slots=2,
        backfill_prompt=True,
        probe_breaker_threshold=1,
        probe_cooldown_s=5,
        client_factory=_FakeMooncakeClient,
        start_worker=False,
    )
    tokens = list(range(512))

    def probe(response):
        pub.client.exists_fn = lambda _: response
        prefix = pub_mod.PrefixState(["ns"])
        assert pub.start_prompt_probe(prefix, tokens, prompt_pages=2)
        result = prefix.probe.result(timeout=2)
        assert pub.poll_prompt_probe(prefix, req_finished=False, crossed_prompt=True)
        return result[0]

    try:
        assert probe(bad_response) == "error"
        assert pub.stats["probe_errors"] == 1
        assert pub.stats["probe_cooldown_trips"] == 1
        assert pub.is_probe_cooldown_active()

        pub._probe_cooldown_until = time.monotonic() - 1
        assert probe([False, 1]) == "miss"
        assert pub._consecutive_probe_failures == 0
    finally:
        pub.close()


def test_cross_node_pp_clears_sent_mapping_when_launch_rejected(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, remote, packets = _wire_leader_follower()
    for rank in (lead, remote):
        rank._pending_lookups["req"] = 17
        rank._sync_ctx.is_cross_node_pp = True
    remote._sync_ctx.should_send_slot_mapping_to_remote = True
    remote._send_slot_mapping_to_remote = Mock()
    remote.tp_client = Mock()
    lead.kv_manager.launch.side_effect = KVLaunchPreDispatchError("launch rejected")
    slots = torch.arange(4)

    assert lead.retrieve_kv("req", slots) == 0
    assert remote.retrieve_kv("req", slots) == 0
    assert not packets
    assert remote._send_slot_mapping_to_remote.call_args.args[0] == 17
    remote.tp_client.clear_slot_mapping.assert_called_once_with(17)


# ---------------------------------------------------------------------------
# P0: Non-deferred start_load_kv_layerwise all-rank launch consensus
# ---------------------------------------------------------------------------


class _FakeLayerEvent:
    def __init__(self) -> None:
        self._pending = 0
        self._wait_started = False
        self.reusable = True

    def pending_transfers(self) -> int:
        return self._pending

    def add_transfer(self) -> None:
        self._pending += 1
        self.reusable = False

    def remove_transfer(self) -> None:
        if self._pending <= 0:
            raise RuntimeError("no pending transfer to remove")
        self._pending -= 1

    def mark_reusable(self) -> None:
        self.reusable = True


class _FakeLayerDoneCounter:
    """In-memory mirror of FlexKVLayerDoneCounter for OS-independent tests."""

    def __init__(self, num_counters: int = 4) -> None:
        self.num_counters = num_counters
        self.consumer_index = -1
        self._producer_cursor = 0
        self._task_to_producer: dict[int, int] = {}
        self._consumer_task_ids: list[int] = []
        self.events = [_FakeLayerEvent() for _ in range(num_counters)]
        self.fail_rollback = False

    def update_producer(self) -> int:
        if self.consumer_index >= 0:
            return self.consumer_index
        pid = self._producer_cursor % self.num_counters
        self._producer_cursor += 1
        self.events[pid].reusable = False
        return pid

    def expected_transfer_count(
        self, producer_id: int, *, allow_unclaimed_active: bool = False
    ) -> int:
        return self.events[producer_id].pending_transfers() + 1

    def register_task(self, task_id: int, producer_id: int) -> None:
        self._task_to_producer[task_id] = producer_id

    def register_task_with_explicit_counter_id(
        self, task_id: int, producer_id: int
    ) -> None:
        self._task_to_producer[task_id] = producer_id

    def set_consumer(self, task_id: int) -> None:
        pid = self._task_to_producer[task_id]
        if self.consumer_index < 0:
            self.consumer_index = pid
        elif self.consumer_index != pid:
            raise RuntimeError("counter mismatch")
        self.events[pid].add_transfer()
        self._consumer_task_ids.append(task_id)

    def rollback_prepared_transfer(
        self, task_id: int, producer_id: int, *, transfer_added: bool
    ) -> None:
        if self.fail_rollback:
            raise RuntimeError("counter rollback failed")
        self._task_to_producer.pop(task_id, None)
        event = self.events[producer_id]
        if transfer_added:
            event.remove_transfer()
            self._consumer_task_ids.remove(task_id)
        if not event._wait_started and event.pending_transfers() == 0:
            if self.consumer_index == producer_id:
                self.consumer_index = -1
            event.mark_reusable()

    def abort_unregistered_selection(self, producer_id: int) -> None:
        self.events[producer_id].mark_reusable()


def _wire_layerwise_ranks(n_ranks: int = 3):
    ranks = [_make_connector(is_leader=i == 0, needs_sync=True) for i in range(n_ranks)]
    barrier = Barrier(n_ranks, timeout=3)
    shared_payload = [None]
    shared_channel = [None]
    shared_blocking = [None]
    votes = [None] * n_ranks
    scatter_log = []

    def make_scatter(rank: int):
        def scatter(value, *, channel, blocking=False, skip_pp=False):
            if channel in (FlexKVScatterChannel.RESET, FlexKVScatterChannel.STORE_RESET):
                assert skip_pp
            if rank == 0:
                shared_payload[0] = value
                shared_channel[0] = channel
                shared_blocking[0] = blocking
                scatter_log.append((channel, blocking, dict(value)))
            barrier.wait()
            assert shared_channel[0] is channel
            res = dict(shared_payload[0])
            barrier.wait()
            return res

        return scatter

    def make_reduce_min(rank: int):
        def reduce_min(value: int) -> int:
            votes[rank] = value
            barrier.wait()
            res = min(votes)
            barrier.wait()
            return res

        return reduce_min

    for i, conn in enumerate(ranks):
        conn.enable_layerwise = True
        conn.layer_done_counter = _FakeLayerDoneCounter(4)
        conn._prepared_layerwise_loads = {}
        conn._layerwise_batch_launch_error = None
        conn._sync_ctx.scatter = MagicMock(side_effect=make_scatter(i))
        conn._sync_ctx.all_reduce_min = MagicMock(side_effect=make_reduce_min(i))
    return ranks, scatter_log


@pytest.mark.parametrize("fail_open", [True, False])
def test_layerwise_immediate_pre_dispatch_launch_error_syncs_and_rolls_back_all_ranks(
    monkeypatch, fail_open
):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", str(int(fail_open)))
    ranks, scatter_log = _wire_layerwise_ranks(3)
    ranks[1]._sync_ctx.should_send_slot_mapping_to_remote = True
    ranks[1]._send_slot_mapping_to_remote = Mock()
    ranks[1].tp_client = Mock()
    for conn in ranks:
        conn._pending_lookups["req-1"] = 41
        conn._prefetch_result_sessions["req-1"] = "lease-1"
    ranks[0].kv_manager.launch.side_effect = KVLaunchPreDispatchError("rejected before dma")

    slots = torch.arange(8, dtype=torch.int64)
    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        futures = [
            pool.submit(conn.start_load_kv_layerwise, "req-1", slots, defer_launch=False)
            for conn in ranks
        ]
        for fut in futures:
            if fail_open:
                assert fut.result(timeout=5) == (0, -1)
            else:
                with pytest.raises(RuntimeError, match="rejected before dma"):
                    fut.result(timeout=5)

    # Launch outcome was scattered synchronously across all ranks.
    assert scatter_log[-1][0] is FlexKVScatterChannel.LOAD_COMPLETION
    assert scatter_log[-1][1] is True
    assert scatter_log[-1][2]["pre_dispatch"] is True
    ranks[0].kv_manager.launch.assert_called_once()
    assert ranks[0].kv_manager.launch.call_args.kwargs["wait_for_dispatch"] is True
    ranks[0].kv_manager.cancel.assert_called_once_with([41])
    ranks[1].tp_client.clear_slot_mapping.assert_called_once_with(41)
    for conn in ranks:
        assert conn._layerwise_batch_launch_error is None
        assert conn.layer_done_counter.consumer_index == -1
        assert conn.layer_done_counter.events[0].pending_transfers() == 0
        assert conn.layer_done_counter.events[0].reusable is True
        assert "req-1" not in conn._prefetch_result_sessions

    # Subsequent loads and reset remain usable (no permanent latch).
    ranks[0].kv_manager.launch.side_effect = None
    ranks[0].kv_manager.launch.return_value = [501]
    for conn in ranks:
        conn._pending_lookups["req-2"] = 42
    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        results = list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("req-2", slots, defer_launch=False),
                ranks,
            )
        )
    assert all(res == (8, 1) for res in results)


def test_layerwise_immediate_pre_dispatch_preserves_prior_transfer_on_same_counter(
    monkeypatch,
):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    ranks, _ = _wire_layerwise_ranks(2)
    ranks[0].kv_manager.launch.return_value = [600]
    slots = torch.arange(4, dtype=torch.int64)

    for conn in ranks:
        conn._pending_lookups["first"] = 10
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_res = list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("first", slots, defer_launch=False),
                ranks,
            )
        )
    assert first_res == [(4, 0), (4, 0)]

    ranks[0].kv_manager.launch.side_effect = KVLaunchPreDispatchError("second rejected")
    for conn in ranks:
        conn._pending_lookups["second"] = 11
    with ThreadPoolExecutor(max_workers=2) as pool:
        second_res = list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("second", slots, defer_launch=False),
                ranks,
            )
        )
    assert second_res == [(0, -1), (0, -1)]
    ranks[0].kv_manager.cancel.assert_called_once_with([11])
    for conn in ranks:
        assert conn.layer_done_counter.consumer_index == 0
        assert conn.layer_done_counter.events[0].pending_transfers() == 1
        assert conn.layer_done_counter._consumer_task_ids == [10]


@pytest.mark.parametrize("failure", [TimeoutError("owner hung"), "empty_return"])
def test_layerwise_immediate_unknown_dma_fails_closed_on_all_ranks(monkeypatch, failure):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    ranks, scatter_log = _wire_layerwise_ranks(3)
    ranks[1]._sync_ctx.should_send_slot_mapping_to_remote = True
    ranks[1]._send_slot_mapping_to_remote = Mock()
    ranks[1].tp_client = Mock()
    for conn in ranks:
        conn._pending_lookups["req-dma"] = 55
        conn._prefetch_result_sessions["req-dma"] = "lease-dma"
    if failure == "empty_return":
        ranks[0].kv_manager.launch.return_value = []
        expected_msg = "Layerwise launch did not return one batch task"
    else:
        ranks[0].kv_manager.launch.side_effect = failure
        expected_msg = "owner hung"

    slots = torch.arange(4, dtype=torch.int64)
    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        futures = [
            pool.submit(conn.start_load_kv_layerwise, "req-dma", slots, defer_launch=False)
            for conn in ranks
        ]
        for fut in futures:
            with pytest.raises(RuntimeError, match=expected_msg):
                fut.result(timeout=5)

    assert scatter_log[-1][0] is FlexKVScatterChannel.LOAD_COMPLETION
    assert scatter_log[-1][1] is True
    assert scatter_log[-1][2]["pre_dispatch"] is False
    ranks[0].kv_manager.cancel.assert_not_called()
    ranks[1].tp_client.clear_slot_mapping.assert_not_called()
    for conn in ranks:
        assert conn._layerwise_batch_launch_error is not None
        # Counter & prefetch ownership retained; reset and future loads refuse reuse.
        assert conn.layer_done_counter.events[0].pending_transfers() == 1
        assert "req-dma" in conn._prefetch_result_sessions
        with pytest.raises(RuntimeError, match="unacknowledged layerwise batch launch"):
            conn.reset()
        conn._pending_lookups["req-next"] = 56
        with pytest.raises(RuntimeError, match="Previous layerwise batch has unknown launch status"):
            conn.start_load_kv_layerwise("req-next", slots, defer_launch=False)


def test_layerwise_immediate_pre_dispatch_rollback_failure_latches_all_ranks(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    ranks, _ = _wire_layerwise_ranks(2)
    ranks[1].layer_done_counter.fail_rollback = True
    for conn in ranks:
        conn._pending_lookups["req-rb"] = 77
    ranks[0].kv_manager.launch.side_effect = KVLaunchPreDispatchError("rejected")

    slots = torch.arange(4, dtype=torch.int64)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(conn.start_load_kv_layerwise, "req-rb", slots, defer_launch=False)
            for conn in ranks
        ]
        for fut in futures:
            with pytest.raises(RuntimeError, match="Layerwise counter rollback failed"):
                fut.result(timeout=5)

    for conn in ranks:
        assert conn._layerwise_batch_launch_error is not None
        with pytest.raises(RuntimeError, match="unacknowledged layerwise batch launch"):
            conn.reset()


def test_layerwise_immediate_missing_kv_manager_fails_open_without_follower_deadlock(
    monkeypatch,
):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    ranks, _ = _wire_layerwise_ranks(2)
    ranks[0].kv_manager = None
    for conn in ranks:
        conn._pending_lookups["req-nomgr"] = 88

    slots = torch.arange(4, dtype=torch.int64)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("req-nomgr", slots, defer_launch=False),
                ranks,
            )
        )
    assert results == [(0, -1), (0, -1)]
    for conn in ranks:
        assert conn._layerwise_batch_launch_error is None
        assert conn.layer_done_counter.consumer_index == -1


@pytest.mark.parametrize("launch_error", [None, KVLaunchPreDispatchError("rejected")])
def test_layerwise_immediate_partial_outcome_delivery_retains_all_ranks(monkeypatch, launch_error):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    ranks, _ = _wire_layerwise_ranks(3)
    for conn in ranks:
        conn._pending_lookups["req-comm"] = 99
        conn._prefetch_result_sessions["req-comm"] = "lease-comm"
    ranks[0].kv_manager.launch.return_value = [909]
    ranks[0].kv_manager.launch.side_effect = launch_error
    scatter = ranks[2]._sync_ctx.scatter.side_effect

    def fail_on_one_rank(payload, *, channel, blocking=False):
        result = scatter(payload, channel=channel, blocking=blocking)
        if channel is FlexKVScatterChannel.LOAD_COMPLETION:
            raise ConnectionError("gloo transport closed")
        return result

    ranks[2]._sync_ctx.scatter.side_effect = fail_on_one_rank
    slots = torch.arange(4)
    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        futures = [
            pool.submit(conn.start_load_kv_layerwise, "req-comm", slots)
            for conn in ranks
        ]
        for fut in futures:
            with pytest.raises(RuntimeError, match="launch outcome could not be confirmed"):
                fut.result(timeout=5)

    for conn in ranks:
        assert conn.layer_done_counter.events[0].pending_transfers() == 1
        assert "req-comm" in conn._prefetch_result_sessions
        with pytest.raises(RuntimeError, match="unacknowledged layerwise batch launch"):
            conn.reset()


def test_drain_launched_loads_swallows_idle_try_wait_transient_error(monkeypatch):
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    manager = SimpleNamespace(
        kv_task_engine=SimpleNamespace(_runtime=None),
        try_wait=MagicMock(side_effect=OSError("zmq timeout")),
    )
    connector = SimpleNamespace(
        _sync_ctx=SimpleNamespace(is_sync_leader=True),
        kv_manager=manager,
        _launched_load_tids=[],
    )
    FlexKVConnector.drain_launched_loads(connector)
    manager.try_wait.assert_called_once_with(task_ids=[])

    FlexKVConnector.drain_launched_loads(connector)
    assert manager.try_wait.call_count == 1
    now += 1.0
    FlexKVConnector.drain_launched_loads(connector)
    assert manager.try_wait.call_count == 2
    now += 4.0
    FlexKVConnector.drain_launched_loads(connector)
    assert manager.try_wait.call_count == 2
    now += 1.0
    manager.try_wait.side_effect = None
    FlexKVConnector.drain_launched_loads(connector)
    assert connector._idle_poll_backoff_s == 0

    # Owner-delegated idle poll also swallows transient try_wait failures.
    runtime = SimpleNamespace(try_call=MagicMock(side_effect=lambda fn: (True, fn())))
    engine = SimpleNamespace(_runtime=runtime, graph_to_task={}, _prefetch_queue=())
    manager2 = SimpleNamespace(
        kv_task_engine=engine,
        try_wait=MagicMock(side_effect=RuntimeError("transient ipc error")),
    )
    connector2 = SimpleNamespace(
        _sync_ctx=SimpleNamespace(is_sync_leader=True),
        kv_manager=manager2,
        _launched_load_tids=[],
    )
    FlexKVConnector.drain_launched_loads(connector2)
    manager2.try_wait.assert_called_once_with(task_ids=[])

    # Dead local runtime owner still fails closed.
    dead_runtime = SimpleNamespace(
        background_polling=True, error=RuntimeError("owner crashed"), stopping=True
    )
    manager3 = SimpleNamespace(
        kv_task_engine=SimpleNamespace(_runtime=dead_runtime),
        try_wait=MagicMock(),
    )
    connector3 = SimpleNamespace(
        _sync_ctx=SimpleNamespace(is_sync_leader=True),
        kv_manager=manager3,
        _launched_load_tids=[],
    )
    with pytest.raises(RuntimeError, match="Task owner failed"):
        FlexKVConnector.drain_launched_loads(connector3)


@pytest.mark.parametrize("dp_size,instances,explicit", [(1, 1, True), (2, 1, False), (1, 2, False)])
def test_deferred_restore_rejects_sc_before_connector_start(monkeypatch, dp_size, instances, explicit):
    config = MagicMock()
    config.model_config = SimpleNamespace(dp_size=dp_size, instance_num=instances)
    monkeypatch.setattr(conn_mod.FlexKVConfig, "from_env", lambda: config)
    monkeypatch.setattr(conn_mod.GLOBAL_CONFIG_FROM_ENV, "server_client_mode", explicit)
    monkeypatch.setenv("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "1")
    monkeypatch.delenv("FLEXKV_BATCH_LAYERWISE_RESTORE", raising=False)
    with pytest.raises(ValueError, match="FLEXKV_BATCH_LAYERWISE_RESTORE=0"):
        FlexKVConnector(sgl_model_config=None, server_args=None, page_size=4, kvcache=None,
                        tp_rank=0, dp_rank=0, pp_rank=0, attn_cp_rank=0)


def test_explicit_deferred_call_rejects_sc_before_preparation():
    ranks, _ = _wire_layerwise_ranks(2)
    for conn in ranks:
        conn._server_client_mode = True
        conn._pending_lookups["req"] = 42
        with pytest.raises(ValueError, match="in-process"):
            conn.start_load_kv_layerwise("req", torch.arange(4), defer_launch=True)
        assert conn._pending_lookups["req"] == 42
        assert not conn._prepared_layerwise_loads
        conn._sync_ctx.scatter.assert_not_called()
        conn._sync_ctx.all_reduce_min.assert_not_called()
    ranks[0].kv_manager.launch.assert_not_called()


def test_release_pending_swallows_cancel_errors_and_cleans_local_state():
    ranks, _ = _wire_layerwise_ranks(1)
    conn = ranks[0]
    conn.kv_manager.cancel.side_effect = OSError("zmq cancel timeout")
    conn._pending_lookups["req-pending"] = 51
    conn._pending_lookup_contexts["req-pending"] = conn._new_op_context("load", "req-pending")

    conn._server_client_mode = True
    # Best-effort pending lookup cancel must not raise into abort/cleanup callers.
    conn.release_pending("req-pending")
    conn.kv_manager.cancel.assert_called_once_with([51], best_effort=True)
    conn._server_client_mode = False
    assert "req-pending" not in conn._pending_lookups
    assert "req-pending" not in conn._pending_lookup_contexts

    # Best-effort prepared layerwise cancel still rolls back local counter & state.
    conn._pending_lookups["req-prep"] = 52
    conn._prefetch_result_sessions["req-prep"] = "lease-prep"
    loaded, producer_id = conn.start_load_kv_layerwise(
        "req-prep", torch.arange(4, dtype=torch.int64), defer_launch=True
    )
    assert loaded == 4
    assert producer_id >= 0
    conn.release_pending("req-prep")
    assert "req-prep" not in conn._prepared_layerwise_loads
    assert "req-prep" not in conn._prefetch_result_sessions
    assert conn.layer_done_counter.consumer_index == -1


@pytest.mark.parametrize("snapshots", [False, True])
@pytest.mark.parametrize(
    "failure",
    ["success", "success_receipt_lost", "recover", "legacy", "strict", "unknown",
     "rollback", "release", "receipt", "missing_rid"],
)
def test_flush_layerwise_loads_dispatch_and_rollback_agreement(
    monkeypatch, snapshots, failure
):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0" if failure == "strict" else "1")
    # Exercise the production counter state machine without Linux eventfds.
    def init_without_fds(event, num_layers):
        event._num_layers = num_layers
        event.load_event_fds = []
        event.mark_reusable()

    monkeypatch.setattr(comm_mod.FlexKVLayerLoadingEvent, "__init__", init_without_fds)
    ranks, scatters = _wire_layerwise_ranks(2)
    for rank in ranks:
        rank.layer_done_counter = comm_mod.FlexKVLayerDoneCounter(4)
        rank._batch_mapping_snapshots = snapshots
    if failure == "rollback":
        ranks[1].layer_done_counter.rollback_coalesced_batch = Mock(side_effect=ValueError("broken receipt"))
    if failure in {"receipt", "success_receipt_lost"}:
        scatter = ranks[1]._sync_ctx.scatter

        def lose_outcome(value, **kwargs):
            result = scatter(value, **kwargs)
            if "pre_dispatch" in result:
                raise OSError("lost response")
            return result

        ranks[1]._sync_ctx.scatter = lose_outcome
    if failure in {"success", "success_receipt_lost"}:
        ranks[0].kv_manager.launch.return_value = [900]
    elif failure == "unknown":
        ranks[0].kv_manager.launch.side_effect = OSError("lost dispatch acknowledgement")
    else:
        ranks[0].kv_manager.launch.side_effect = KVLaunchPreDispatchError("rejected before dispatch")

    slots_a = torch.arange(4, dtype=torch.int64)
    slots_b = torch.arange(4, 8, dtype=torch.int64)
    for conn in ranks:
        conn._pending_lookups["req-a"] = 61
        conn._pending_lookups["req-b"] = 62
        conn._prefetch_result_sessions["req-a"] = "lease-a"
        conn._prefetch_result_sessions["req-b"] = "lease-b"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("req-a", slots_a, defer_launch=True),
                ranks,
            )
        )
        list(
            pool.map(
                lambda c: c.start_load_kv_layerwise("req-b", slots_b, defer_launch=True),
                ranks,
            )
        )
        if failure == "release":
            ranks[1]._release_prefetch_result = Mock(side_effect=RuntimeError("lease release failed"))
        if failure == "missing_rid":
            ranks[1]._prepared_layerwise_loads["req-b"].rid = None
        scatters.clear()
        for conn in ranks:
            conn._sync_ctx.all_reduce_min.reset_mock()
        futures = [
            pool.submit(
                conn.flush_layerwise_loads if failure == "legacy" else conn.flush_layerwise_loads_for_admission,
                ["req-a", "gpu-only", "req-b"],
            )
            for conn in ranks
        ]
        for rank, future in enumerate(futures):
            if failure == "success" or (failure == "success_receipt_lost" and rank == 0):
                assert future.result(timeout=5) == ()
            elif failure == "recover":
                assert future.result(timeout=5) == ("req-a", "req-b")
            else:
                expected = {
                    "legacy": "rejected before dispatch", "strict": "rejected before dispatch",
                    "unknown": "lost dispatch", "rollback": "rollback failed", "release": "rollback failed", "receipt": "could not be confirmed",
                    "success_receipt_lost": "could not be confirmed", "missing_rid": "Missing request identity",
                }
                with pytest.raises(RuntimeError, match=expected[failure]):
                    future.result(timeout=5)
    # From flush entry: original manifest scatter, preflight MIN, and blocking
    # launch-outcome scatter. Successful dispatch needs no receipt MIN.
    assert [(channel, blocking) for channel, blocking, _ in scatters] == [
        (FlexKVScatterChannel.LAYERWISE_BATCH, False),
        (FlexKVScatterChannel.LAYERWISE_BATCH, True),
    ]
    if failure in {"success", "success_receipt_lost", "unknown"}:
        for conn in ranks:
            conn._sync_ctx.all_reduce_min.assert_called_once_with(1)
    if failure in {"success", "success_receipt_lost"}:
        assert not ranks[0].kv_manager.launch.call_args.kwargs.get("wait_for_dispatch", False)
        ranks[0].kv_manager.cancel.assert_not_called()
        assert ranks[0]._launched_load_tids == [900]
        for i, conn in enumerate(ranks):
            assert conn.layer_done_counter.events[0].pending_transfers() == 1
            if failure == "success_receipt_lost" and i == 1:
                assert set(conn._prepared_layerwise_loads) == {"req-a", "req-b"}
                with pytest.raises(RuntimeError, match="unacknowledged"):
                    conn.reset()
            else:
                assert not conn._prepared_layerwise_loads
                assert conn._layerwise_batch_launch_error is None
        return
    if failure in {"unknown", "rollback", "release", "receipt", "missing_rid"}:
        for conn in ranks:
            assert conn._layerwise_batch_launch_error
            assert set(conn._prepared_layerwise_loads) == {"req-a", "req-b"}
            with pytest.raises(RuntimeError, match="unacknowledged"):
                conn.reset()
            if failure in {"receipt", "missing_rid"}:
                assert conn.layer_done_counter.events[0].pending_transfers() == 1
                assert set(conn._prefetch_result_sessions) == {"req-a", "req-b"}
        return

    if failure == "recover":
        assert ranks[0]._restore_retry_at > time.monotonic()
        assert ranks[1]._restore_retry_at == 0
        for conn in ranks:
            assert conn._sync_ctx.all_reduce_min.call_count == 3

    ranks[0].kv_manager.cancel.assert_called_once_with([61, 62])
    for conn in ranks:
        assert conn._layerwise_batch_launch_error is None
        assert not conn._prepared_layerwise_loads
        assert "req-a" not in conn._prefetch_result_sessions
        assert "req-b" not in conn._prefetch_result_sessions
        assert conn.layer_done_counter.consumer_index == -1
        assert conn.layer_done_counter.events[0].pending_transfers() == 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda c: c.reset(), ranks))


def test_sync_queued_prefetch_explicit_error_degrades_symmetrically_with_allow_fail_open(
    monkeypatch,
):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1")
    lead, follower, packets = _wire_leader_follower()
    for rank in (lead, follower):
        rank._queued_prefetch_pending = {"wait": 1}
        rank._queued_prefetch_ready = {
            "ready": (2, QueuedPrefetchResult(4, 4, ((0, 4),))),
        }
        rank._queued_prefetch_waiting = frozenset({"wait"})
    assert lead.supports_queued_prefetch_error_fail_open is True

    lead.sync_queued_prefetch(error="OSError: caller failure", allow_fail_open=True)
    follower.sync_queued_prefetch()
    assert not packets
    for rank in (lead, follower):
        assert not rank._queued_prefetch_pending
        assert not rank._queued_prefetch_ready
        assert not rank._queued_prefetch_waiting

    # With fail-open disabled, allow_fail_open=True still propagates the error to all ranks.
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    with pytest.raises(RuntimeError, match="OSError: strict failure"):
        lead.sync_queued_prefetch(error="OSError: strict failure", allow_fail_open=True)
    with pytest.raises(RuntimeError, match="OSError: strict failure"):
        follower.sync_queued_prefetch()
    assert not packets

def test_restore_cooldown_shares_leader_miss_and_resumes_lookup(monkeypatch):
    lead, follower, packets = _wire_leader_follower()
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    lead._restore_retry_at = now + 5
    lead.kv_manager.get_match.return_value = (17, 4)
    for expected in [(-1, 0), (17, 4)]:
        for rank in (lead, follower):
            assert rank.lookup_kv(range(4), torch.ones(4, dtype=torch.bool), rid="r") == expected
        assert not packets
        if expected[0] < 0:
            lead.kv_manager.get_match.assert_not_called()
        now += 5.0
    lead.kv_manager.get_match.assert_called_once()


@pytest.mark.parametrize("configured,expected", [(-1, 100), (30000, 100), (20, 20)])
def test_scheduler_rpc_budget_only_for_idle_and_best_effort(configured, expected):
    from flexkv.server.client import KVDPClient

    client = KVDPClient.__new__(KVDPClient)
    client.dp_client_id = 0
    client._rpc_timeout_ms = configured
    client._call_rpc = MagicMock(return_value=SimpleNamespace(status={}))
    client._send_rpc = MagicMock()
    client.try_wait([])
    assert client._call_rpc.call_args.kwargs["timeout_ms"] == expected
    client.try_wait([1])
    assert client._call_rpc.call_args.kwargs["timeout_ms"] is None
    client.cancel_tasks([1], best_effort=True)
    assert client._send_rpc.call_args.kwargs["timeout_ms"] == expected
    client.cancel_tasks([1])
    assert client._send_rpc.call_args.kwargs["timeout_ms"] is None
