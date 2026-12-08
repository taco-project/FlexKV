"""Unit tests for flexkv.integration.sglang.direct_l3_publisher and connector binding."""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import threading
import time
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.integration.sglang import connector as conn_mod
from flexkv.integration.sglang import direct_l3_publisher as mod

pytestmark = pytest.mark.unit


class _FakeMooncakeClient:
    def __init__(self, store_cfg=None, query_only=False):
        self.store_cfg = store_cfg
        self.query_only = query_only
        self.registered = []
        self.unregistered = []
        self.puts = []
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

    def batch_exists_impl(self, keys) -> list[int]:
        return self.exists_fn(keys) if self.exists_fn is not None else [0] * len(keys)

    def batch_exists(self, keys) -> int:
        return next((i for i, status in enumerate(self.batch_exists_impl(keys)) if status != 1), len(keys))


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


class TestDirectL3Publisher(unittest.TestCase):
    def _publisher(self, **overrides):
        kwargs = dict(
            store_cfg=SimpleNamespace(),
            device=torch.device("cpu"),
            full_page_bytes=16,
            swa_page_bytes=8,
            capacity=128,
            slots=3,
            max_valid_flags=8,
            client_factory=_FakeMooncakeClient,
            start_worker=False,
        )
        kwargs.update(overrides)
        return mod.DirectL3Publisher(**kwargs)

    def test_full_namespace_dtype_normalization_and_layout_sensitivity(self):
        self.assertIsNone(mod.normalize_kv_dtype(None))
        self.assertIsNone(mod.normalize_kv_dtype(""))
        self.assertIsNone(mod.normalize_kv_dtype("auto"))
        self.assertEqual(mod.normalize_kv_dtype(torch.float8_e4m3fn), "fp8_e4m3")
        self.assertEqual(mod.normalize_kv_dtype(torch.float8_e4m3fnuz), "fp8_e4m3fnuz")
        self.assertEqual(mod.normalize_kv_dtype(torch.float8_e5m2), "fp8_e5m2")
        self.assertEqual(mod.normalize_kv_dtype(torch.float8_e5m2fnuz), "fp8_e5m2fnuz")
        self.assertEqual(
            mod.resolve_kv_cache_dtype(None, "auto", torch.float8_e4m3fn), "fp8_e4m3"
        )
        self.assertEqual(
            mod.resolve_kv_cache_dtype(None, "auto", torch.float8_e4m3fnuz), "fp8_e4m3fnuz"
        )

        pool_p = _make_dsv4_pool(request_window=object())
        pool_d = _make_dsv4_pool(request_window=None)
        pool_fnuz = _make_dsv4_pool(request_window=None, dtype=torch.float8_e4m3fnuz)
        pool_wide = _make_dsv4_pool(request_window=None, width=640)

        with self.assertRaises(ValueError):
            mod.build_dsv4_full_groups(pool_p, allow_request_window=False)

        args_a = SimpleNamespace(model_path="/models/dsv41", revision="rev-a")
        args_b = SimpleNamespace(model_path="/models/dsv41", revision="rev-b")

        ns_p = mod.try_compute_full_cache_namespace(
            pool_p, torch.float8_e4m3fn, args_a, allow_request_window=True
        )
        ns_d = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args_a, allow_request_window=False
        )
        ns_e4m3_fnuz = mod.try_compute_full_cache_namespace(
            pool_d, torch.float8_e4m3fnuz, args_a, allow_request_window=False
        )
        ns_e4m3_fnuz_via_cli = mod.try_compute_full_cache_namespace(
            pool_fnuz, "fp8_e4m3", args_a, allow_request_window=False
        )
        ns_e5m2 = mod.try_compute_full_cache_namespace(
            pool_d, torch.float8_e5m2, args_a, allow_request_window=False
        )
        ns_e5m2_fnuz = mod.try_compute_full_cache_namespace(
            pool_d, torch.float8_e5m2fnuz, args_a, allow_request_window=False
        )
        ns_b = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args_b, allow_request_window=False
        )
        ns_wide = mod.try_compute_full_cache_namespace(
            pool_wide, "fp8_e4m3", args_a, allow_request_window=False
        )
        self.assertEqual(ns_p, ns_d)
        self.assertNotEqual(ns_p, ns_e4m3_fnuz)
        self.assertEqual(ns_e4m3_fnuz, ns_e4m3_fnuz_via_cli)
        self.assertNotEqual(ns_e5m2, ns_e5m2_fnuz)
        self.assertNotEqual(ns_p, ns_e5m2)
        self.assertNotEqual(ns_p, ns_b)
        self.assertNotEqual(ns_p, ns_wide)

        tokens = np.arange(256, dtype=np.int64)
        h_d = mod.gen_hashes(tokens, 256, mod.DirectL3Publisher.make_hasher([ns_d]))
        h_p = SequenceMeta(tokens, 256, [ns_p]).block_hashes
        np.testing.assert_array_equal(h_d, h_p)

        for bad in (None, "", "auto"):
            with self.assertLogs(mod.logger, level="WARNING"):
                self.assertIsNone(
                    mod.try_compute_full_cache_namespace(pool_p, bad, args_a)
                )

    def test_connector_full_only_binding_and_warnings(self):
        pool_p = _make_dsv4_pool(request_window=object(), dtype=torch.float8_e4m3fn)
        pool_d = _make_dsv4_pool(request_window=None)
        args = SimpleNamespace(
            model_path="/models/dsv41", revision="rev-a", kv_cache_dtype="auto"
        )
        sgl_mc = SimpleNamespace(kv_cache_dtype="auto")

        def make_conn():
            c = conn_mod.FlexKVConnector.__new__(conn_mod.FlexKVConnector)
            c.cache_format_namespace = None
            c._is_dsv4 = True
            c._dsv4_layer_groups = [object()]
            c._swa_kv_pool = None
            c.page_size = 256
            return c

        c = make_conn()
        with self.assertLogs(conn_mod.logger, level="INFO") as cm:
            c._maybe_bind_dsv4_full_only_namespace(pool_p, sgl_mc, args)
        expected = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args, allow_request_window=False
        )
        self.assertEqual(c.cache_format_namespace, expected)
        self.assertTrue(any("groups=6" in line for line in cm.output))

        # Regression guard: must NOT fall back to FlexKV's internal self.model_config.dtype
        # when kvcache / sgl_model_config / server_args are all unresolved.
        c_unresolved = make_conn()
        c_unresolved.model_config = SimpleNamespace(dtype=torch.bfloat16)
        with self.assertLogs(conn_mod.logger, level="WARNING"):
            c_unresolved._maybe_bind_dsv4_full_only_namespace(
                _make_dsv4_pool(request_window=object()), sgl_mc, args
            )
        self.assertIsNone(c_unresolved.cache_format_namespace)

    def test_cpu_worker_end_to_end_dedup_swa_ordering_and_invalid_page_skip(self):
        pub = self._publisher(start_worker=True)
        try:
            s0 = pub.try_borrow_slot()
            s1 = pub.try_borrow_slot()
            pub.valid_pages[s0, :2] = 1
            pub.valid_pages[s1, 0] = 1
            pub.valid_pages[s1, 1] = 0  # invalid second item -> skipped & marked broken

            p_a, p_dup, p_bad = (
                mod.PrefixState(["ns"]),
                mod.PrefixState(["ns"]),
                mod.PrefixState(["ns"]),
            )
            toks = array("q", range(256))
            pub.submit_chunk(
                s0,
                [
                    mod.PublishedItem(p_a, toks, 1, True, 0, 16, 0, 1),
                    mod.PublishedItem(p_dup, toks, 1, True, 0, 16, 0, 1),
                ],
            )
            pub.submit_chunk(
                s1,
                [mod.PublishedItem(p_bad, array("q", range(256, 512)), 1, False, 0, -1, 1, -1)],
            )
        finally:
            pub.close()

        # FULL published before SWA, duplicate coalesced, invalid page skipped.
        self.assertIsNone(pub.error)
        self.assertEqual(pub.stats["full_pages"], 2)  # p_a + p_dup receipts share 1 PUT
        self.assertEqual(pub.stats["swa_pages"], 2)
        self.assertEqual(pub.stats["invalid_page_skips"], 1)
        self.assertTrue(p_bad.broken)
        self.assertEqual(pub.free.qsize(), 3)

    def test_publish_first_page_drop_partial_retry_and_bounded_drop(self):
        # 1. Partial ACK retries only missing object.
        pub = self._publisher(max_retries=2)
        calls = [[True, False], [True]]
        pub.client.put_fn = lambda _keys: calls.pop(0)
        with patch.object(pub._stop_event, "wait", return_value=False):
            acked = pub._put([("k1", 100, 16), ("k2", 200, 16)])
        self.assertEqual(acked, {"k1", "k2"})
        puts = pub.client.puts
        self.assertEqual(puts[len(puts) - 1][0], ["k2"])
        self.assertEqual(pub.stats["retry_objects"], 1)

        # 2. First FULL page failure marks prefix broken and gates subsequent SWA.
        pub.client.puts.clear()
        pub.client.put_fn = lambda keys: [False, True] if len(keys) == 2 else [False] * len(keys)
        pub.valid_pages[:, :4] = 1
        shared = mod.PrefixState(["ns"])
        s2 = pub.try_borrow_slot()
        with patch.object(pub._stop_event, "wait", return_value=False):
            pub._publish(
                [
                    mod.ChunkPublishJob(
                        s2,
                        [
                            mod.PublishedItem(shared, array("q", range(256)), 1, False, 0, -1, 0, -1),
                            mod.PublishedItem(shared, array("q", range(256, 512)), 1, True, 16, 32, 1, 2),
                        ],
                        0.0,
                    )
                ]
            )
        self.assertTrue(shared.broken)
        self.assertEqual(pub.stats["swa_pages"], 0)
        self.assertEqual(pub.stats["dropped_objects"], 1)

        # 3. In non-strict mode, a malformed ChunkItem (bad token count / OOB / bad SWA)
        #    is isolated per-request: bad A is marked broken & skipped, good B in the same
        #    batch still publishes, worker stays healthy, and a later batch C still publishes.
        iso_pub = self._publisher(slots=2, start_worker=True, strict=False)
        try:
            s_batch1 = iso_pub.try_borrow_slot()
            iso_pub.valid_pages[s_batch1, :] = 1
            bad_a, good_b, good_c = (
                mod.PrefixState(["ns"]),
                mod.PrefixState(["ns"]),
                mod.PrefixState(["ns"]),
            )
            with self.assertLogs(mod.logger, level="ERROR"):
                self.assertTrue(
                    iso_pub.submit_chunk(
                        s_batch1,
                        [
                            mod.PublishedItem(bad_a, array("q", range(512)), 1, False, 0, -1, 0, -1),
                            mod.PublishedItem(good_b, array("q", range(256)), 1, False, 0, -1, 0, -1),
                        ],
                    )
                )
                s_batch2 = iso_pub.try_borrow_slot()
                iso_pub.valid_pages[s_batch2, :] = 1
                self.assertTrue(
                    iso_pub.submit_chunk(
                        s_batch2,
                        [mod.PublishedItem(good_c, array("q", range(256, 512)), 1, False, 0, -1, 0, -1)],
                    )
                )
                iso_pub.close()
        finally:
            iso_pub.close()
        self.assertIsNone(iso_pub.error)
        self.assertTrue(bad_a.broken)
        self.assertIsNone(bad_a.hasher)
        self.assertFalse(good_b.broken)
        self.assertFalse(good_c.broken)
        self.assertEqual(iso_pub.stats["full_pages"], 2)
        self.assertEqual(iso_pub.stats["invalid_page_skips"], 1)
        self.assertEqual(iso_pub.stats["pending"], 0)
        self.assertEqual(iso_pub.free.qsize(), 2)

        # 4. In strict mode, OOB valid_off, token-count mismatch, bad SWA, and unbound
        #    physical pages all raise RuntimeError before batch_put and still release slots.
        pub.client.puts.clear()
        pub.client.put_fn = None
        pub.strict = True
        oob_slot = pub.try_borrow_slot()
        with pub.lock:
            pub.stats["pending"] = 1
        oob_prefix = mod.PrefixState(["ns"])
        with self.assertRaisesRegex(RuntimeError, "exceeds slot/valid-flag/token bounds"):
            pub._publish(
                [
                    mod.ChunkPublishJob(
                        oob_slot,
                        [
                            mod.PublishedItem(
                                oob_prefix,
                                array("q", range(256)),
                                1,
                                False,
                                0,
                                -1,
                                pub.max_valid_flags,  # empty slice in PyTorch if unguarded
                                -1,
                            )
                        ],
                        0.0,
                    )
                ]
            )
        self.assertTrue(oob_prefix.broken)
        self.assertIsNone(oob_prefix.hasher)
        self.assertEqual(len(pub.client.puts), 0)
        self.assertEqual(pub.stats["pending"], 0)
        self.assertEqual(pub.free.qsize(), 3)

        for bad_pages, bad_tok_len in ((1, 512), (0, 0)):
            mismatch_slot = pub.try_borrow_slot()
            pub.valid_pages[mismatch_slot, :] = 1
            with pub.lock:
                pub.stats["pending"] = 1
            mismatch_prefix = mod.PrefixState(["ns"])
            with self.assertRaisesRegex(RuntimeError, "exceeds slot/valid-flag/token bounds"):
                pub._publish(
                    [
                        mod.ChunkPublishJob(
                            mismatch_slot,
                            [
                                mod.PublishedItem(
                                    mismatch_prefix,
                                    array("q", range(bad_tok_len)),
                                    bad_pages,
                                    False,
                                    0,
                                    -1,
                                    0,
                                    -1,
                                )
                            ],
                            0.0,
                        )
                    ]
                )
            self.assertTrue(mismatch_prefix.broken)
            self.assertIsNone(mismatch_prefix.hasher)
            self.assertEqual(len(pub.client.puts), 0)
            self.assertEqual(pub.stats["pending"], 0)
            self.assertEqual(pub.free.qsize(), 3)

        for bad_swa_off, bad_swa_valid in ((16, -1), (-1, 1)):
            swa_bad_slot = pub.try_borrow_slot()
            pub.valid_pages[swa_bad_slot, :] = 1
            with pub.lock:
                pub.stats["pending"] = 1
            swa_bad_prefix = mod.PrefixState(["ns"])
            with self.assertRaisesRegex(RuntimeError, "exceeds slot/valid-flag/token bounds"):
                pub._publish(
                    [
                        mod.ChunkPublishJob(
                            swa_bad_slot,
                            [
                                mod.PublishedItem(
                                    swa_bad_prefix,
                                    array("q", range(256)),
                                    1,
                                    True,
                                    0,
                                    bad_swa_off,
                                    0,
                                    bad_swa_valid,
                                )
                            ],
                            0.0,
                        )
                    ]
                )
            self.assertEqual(len(pub.client.puts), 0)
            self.assertEqual(pub.stats["pending"], 0)
            self.assertEqual(pub.free.qsize(), 3)

        for bad_slot in (-1, pub.slots, True):
            with self.assertRaises(ValueError):
                pub.return_slot(bad_slot)
            with self.assertRaises(ValueError):
                pub.submit_chunk(bad_slot, [])

        strict_slot = pub.try_borrow_slot()
        pub.valid_pages[strict_slot, 0] = 0
        with pub.lock:
            pub.stats["pending"] = 1
        with self.assertRaisesRegex(RuntimeError, "unbound physical page"):
            pub._publish(
                [
                    mod.ChunkPublishJob(
                        strict_slot,
                        [mod.PublishedItem(mod.PrefixState(["ns"]), array("q", range(256)), 1, False, 0, -1, 0, -1)],
                        0.0,
                    )
                ]
            )
        self.assertEqual(pub.stats["pending"], 0)
        self.assertEqual(pub.free.qsize(), 3)
        pub.strict = False
        pub.close()

    def test_prompt_probe_hole_resume_and_slot_contention_retry(self):
        pub = self._publisher(slots=1, backfill_prompt=True)
        try:
            ids = np.arange(4 * 256, dtype=np.int64)
            expected_hashes = SequenceMeta(ids, 256, ["P"]).block_hashes
            existing = {
                mod.build_mooncake_key(expected_hashes[0], mod.PoolKind.KV),
                mod.build_mooncake_key(expected_hashes[1], mod.PoolKind.KV),
                mod.build_mooncake_key(expected_hashes[3], mod.PoolKind.KV),
            }
            pub.client.exists_fn = lambda keys: [int(k in existing) for k in keys]
            status, hit, hasher = mod._probe_prompt(pub.client, ["P"], ids, pub.page_size, pub._stop_event)
            self.assertEqual(status, "hit")
            self.assertEqual(hit, 2)
            tail_hashes = mod.gen_hashes(ids[2 * 256 :], 256, hasher)
            np.testing.assert_array_equal(tail_hashes, expected_hashes[2:])

            # Slot contention does not permanently mark prefix.probed.
            self.assertTrue(pub.probe_slots.acquire(blocking=False))
            prefix = mod.PrefixState(["P"])
            self.assertFalse(pub.start_prompt_probe(prefix, ids, 4))
            self.assertFalse(
                pub.poll_prompt_probe(prefix, req_finished=False, crossed_prompt=False)
            )
            self.assertFalse(prefix.probed)

            pub.probe_slots.release()
            self.assertTrue(pub.start_prompt_probe(prefix, ids, 4))
            prefix.probe.result(timeout=2.0)
            self.assertTrue(
                pub.poll_prompt_probe(prefix, req_finished=False, crossed_prompt=False)
            )
            self.assertEqual(prefix.pages, 2)
        finally:
            pub.close()

    def test_prompt_backfill_creates_one_client(self):
        factory = Mock(side_effect=_FakeMooncakeClient)
        pub = self._publisher(backfill_prompt=True, client_factory=factory)
        try:
            factory.assert_called_once_with(pub.client.store_cfg)
            self.assertIsNone(pub.probe_client)
        finally:
            pub.close()

    def test_batch_exists_converts_legacy_prefix_to_per_key_results(self):
        pub = self._publisher()
        try:
            keys = ["a", "b", "c"]
            for n in range(4):
                with self.subTest(n=n):
                    fallback = SimpleNamespace(batch_exists=lambda keys: n)
                    with patch.object(pub, "client", fallback):
                        self.assertEqual(mod._batch_exists(pub.client, keys), [1] * n + [0] * (3 - n))
            pub.client.exists_fn = lambda keys: [1, 0, 1]
            self.assertEqual(pub.client.batch_exists(keys), 1)
            self.assertEqual(mod._batch_exists(pub.client, keys), [1, 0, 1])
        finally:
            pub.close()

    def test_probe_or_writer_startup_failure_rolls_back_registration(self):
        created = []
        with patch.object(mod, "_DaemonProbeWorker", side_effect=RuntimeError("probe init failed")):
            client = _FakeMooncakeClient()
            with self.assertRaisesRegex(RuntimeError, "probe init failed"):
                self._publisher(backfill_prompt=True, client_factory=lambda cfg: client)
        self.assertEqual(len(client.unregistered), 1)
        self.assertTrue(client.shutdown_called)

        # 2. Thread.start() failure rolls back registered buffer & preserves original error.
        with patch.object(
            threading.Thread, "start", side_effect=RuntimeError("can't start new thread")
        ):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                self._publisher(
                    start_worker=True,
                    client_factory=lambda cfg, query_only=False: (
                        created.append(_FakeMooncakeClient(cfg, query_only)) or created[len(created) - 1]
                    ),
                )
        self.assertEqual(len(created[0].unregistered), 1)
        self.assertTrue(created[0].shutdown_called)

    def test_wedged_probe_can_outlive_close_and_buffer_registration(self):
        entered = threading.Event()
        release_rpc = threading.Event()
        pub = self._publisher(slots=1, backfill_prompt=True, probe_timeout_s=0.05)

        def slow_exists(keys):
            entered.set()
            release_rpc.wait(timeout=5.0)
            return [0] * len(keys)

        pub.client.exists_fn = slow_exists
        prefix = mod.PrefixState(["ns"])
        self.assertTrue(pub.start_prompt_probe(prefix, list(range(256)), 1))
        self.assertTrue(entered.wait(timeout=2.0))

        t0 = time.monotonic()
        try:
            pub.close()
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertEqual(len(pub.client.unregistered), 1)
            self.assertFalse(pub.client.shutdown_called)
            self.assertFalse(pub.set_enabled(True))
        finally:
            release_rpc.set()
            pub.probes.shutdown(wait=True)
        self.assertTrue(pub.client.shutdown_called)

    def test_hung_probe_releases_storage_even_if_cleanup_thread_cannot_start(self):
        for fail_start in (False, True):
            with self.subTest(cleanup_start_failure=fail_start):
                entered, release = threading.Event(), threading.Event()
                pub = self._publisher(backfill_prompt=True, close_timeout_s=0.05)
                client, probes = pub.client, pub.probes
                # Model native ownership: the SDK keeps a raw address, not a tensor.
                client.registered.clear()
                client.unregister_buffer = lambda buf: client.unregistered.append(buf.data_ptr())
                address = pub.host_storage.data_ptr()
                storage, publisher = weakref.ref(pub.host_storage), weakref.ref(pub)

                def hung(keys):
                    entered.set()
                    self.assertTrue(release.wait(5))
                    return [0] * len(keys)

                client.exists_fn = hung
                prefix = mod.PrefixState(["ns"])
                try:
                    self.assertTrue(pub.start_prompt_probe(prefix, list(range(256)), 1))
                    self.assertTrue(entered.wait(1))
                    with (patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads"))
                          if fail_start else nullcontext()):
                        start = time.monotonic()
                        pub.close()
                        self.assertLess(time.monotonic() - start, 0.5)
                    self.assertEqual(client.unregistered, [address])
                    self.assertFalse(client.shutdown_called)
                    del pub
                    gc.collect()
                    self.assertIsNone(publisher())
                    self.assertIsNone(storage())
                    self.assertFalse(prefix.probe.done())
                finally:
                    release.set()
                    probes.shutdown(wait=True)
                self.assertTrue(client.shutdown_called)

    def test_probe_overlaps_write_and_close_defers_unregister_until_writer_exits(self):
        put_entered = threading.Event()
        release_put = threading.Event()
        slow_pub = self._publisher(
            slots=1,
            backfill_prompt=True,
            start_worker=True,
            strict=True,
            close_timeout_s=0.05,
        )

        def slow_put(keys):
            put_entered.set()
            release_put.wait(timeout=5.0)
            return [True] * len(keys)

        slow_pub.client.put_fn = slow_put
        slot = slow_pub.try_borrow_slot()
        slow_pub.valid_pages[slot, 0] = 1
        slow_pub.submit_chunk(
            slot,
            [mod.PublishedItem(mod.PrefixState(["ns"]), array("q", range(256)), 1, False, 0, -1, 0, -1)],
        )
        self.assertTrue(put_entered.wait(timeout=2.0))
        writer_alive_at_unregister = []
        unregister = slow_pub.client.unregister_buffer

        def observe_unregister(buf):
            writer_alive_at_unregister.append(slow_pub.thread.is_alive())
            unregister(buf)

        slow_pub.client.unregister_buffer = observe_unregister
        # Exercise the SDK's raw metadata API while the writer holds _client_lock.
        slow_pub.client.batch_exists_impl = Mock(return_value=[1])
        try:
            prefix = mod.PrefixState(["ns"])
            self.assertTrue(slow_pub.start_prompt_probe(prefix, list(range(256)), 1))
            self.assertEqual(prefix.probe.result(timeout=1)[:2], ("hit", 1))
            slow_pub.client.batch_exists_impl.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "drain timed out"):
                slow_pub.close()
            self.assertEqual(slow_pub.client.unregistered, [])
        finally:
            release_put.set()
            slow_pub.close()
        self.assertEqual(writer_alive_at_unregister, [False])
        self.assertEqual(len(slow_pub.client.unregistered), 1)
        self.assertEqual(slow_pub.stats["full_pages"], 1)
        self.assertEqual(slow_pub.stats["dropped_objects"], 0)
        slow_pub.close()  # idempotent second close
        self.assertEqual(len(slow_pub.client.unregistered), 1)

    def test_close_retries_failed_unregister(self):
        flaky_pub = self._publisher(slots=1)
        attempts = 0
        orig_unregister = flaky_pub.client.unregister_buffer

        def flaky_unregister(buf):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient rdma unregister error")
            orig_unregister(buf)

        flaky_pub.client.unregister_buffer = flaky_unregister
        with self.assertLogs(mod.logger, level="ERROR"):
            flaky_pub.close()
        self.assertEqual(len(flaky_pub.client.unregistered), 0)
        self.assertTrue(flaky_pub._buffer_registered)
        self.assertTrue(flaky_pub.client.shutdown_called)
        storage_id = id(flaky_pub.host_storage)
        self.assertIs(mod._failed_unregister_pins[storage_id][1], flaky_pub.host_storage)

        flaky_pub.close()
        self.assertEqual(attempts, 2)
        self.assertEqual(len(flaky_pub.client.unregistered), 1)
        self.assertFalse(flaky_pub._buffer_registered)
        self.assertNotIn(storage_id, mod._failed_unregister_pins)
        self.assertTrue(flaky_pub.client.shutdown_called)
        flaky_pub.close()
        self.assertEqual(attempts, 2)

    def test_failed_unregister_pins_client_and_buffer_after_publisher_gc(self):
        pub = self._publisher()
        pub.client.registered.clear()  # The native SDK retains only the raw pointer.
        client, storage = weakref.ref(pub.client), weakref.ref(pub.host_storage)
        storage_id = id(pub.host_storage)
        with patch.object(pub.client, "unregister_buffer", side_effect=RuntimeError("busy")):
            with self.assertLogs(mod.logger, level="ERROR"):
                pub.close()
        self.assertTrue(pub.client.shutdown_called)
        publisher = weakref.ref(pub)
        del pub
        gc.collect()
        try:
            self.assertIsNone(publisher())
            self.assertIsNotNone(client())
            self.assertIsNotNone(storage())
        finally:
            pinned_client, pinned_storage = mod._failed_unregister_pins[storage_id]
            pinned_client.unregister_buffer(pinned_storage)
            del mod._failed_unregister_pins[storage_id]

    def test_concurrent_close_synchronizes_every_stream_before_unregister(self):
        pub = self._publisher()
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]

        def sync(i):
            entered[i].set()
            self.assertTrue(release[i].wait(3))

        streams = [Mock(synchronize=lambda: sync(0)), Mock(synchronize=lambda: sync(1))]
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(pub.close, extra_streams=[stream]) for stream in streams]
            try:
                self.assertTrue(all(ev.wait(1) for ev in entered))
                self.assertFalse(any(call.done() for call in calls))
                release[0].set()
                calls[0].result(timeout=1)
                self.assertFalse(calls[1].done())
                self.assertEqual(pub.client.unregistered, [])
            finally:
                for ev in release:
                    ev.set()
            calls[1].result(timeout=1)
        self.assertEqual(len(pub.client.unregistered), 1)
        pub.close(extra_streams=streams)
        self.assertEqual(len(pub.client.unregistered), 1)

    def test_cannot_add_a_producer_stream_after_unregister_claim(self):
        pub = self._publisher(close_timeout_s=0.02)
        entered, release = threading.Event(), threading.Event()
        unregister = pub.client.unregister_buffer

        def slow_unregister(buf):
            entered.set()
            self.assertTrue(release.wait(3))
            unregister(buf)

        pub.client.unregister_buffer = slow_unregister
        stream = Mock()
        try:
            pub.close()
            self.assertTrue(entered.wait(1))
            self.assertTrue(pub._unregister_started)
            with self.assertRaisesRegex(RuntimeError, "producer stream after unregister starts"):
                pub.close(extra_streams=[stream])
            stream.synchronize.assert_not_called()
        finally:
            release.set()
            pub._cleanup_thread.join(timeout=1)
        self.assertEqual(len(pub.client.unregistered), 1)

    def test_close_accepts_equal_stream_wrappers_and_unhashable_streams(self):
        class _StreamWrapper:
            def __init__(self, handle, log):
                self.handle = handle
                self.log = log

            def __eq__(self, other):
                return isinstance(other, _StreamWrapper) and self.handle == other.handle

            def __hash__(self):
                return hash(self.handle)

            def synchronize(self):
                self.log.append(self.handle)

        class _UnhashableStream:
            __hash__ = None

            def __init__(self, log):
                self.log = log

            def synchronize(self):
                self.log.append("unhashable")

        syncs = []
        pub = self._publisher()
        s1 = _StreamWrapper(42, syncs)
        s1_alias = _StreamWrapper(42, syncs)
        s2 = _StreamWrapper(99, syncs)
        u1 = _UnhashableStream(syncs)
        self.assertIsNot(s1, s1_alias)
        pub.close(extra_streams=[s1, u1])
        self.assertEqual(syncs, [42, "unhashable"])
        self.assertEqual(len(pub.client.unregistered), 1)
        # Re-closing with a distinct wrapper for the same stream handle (like torch.cuda.current_stream()) is idempotent.
        pub.close(extra_streams=[s1_alias, u1])
        self.assertEqual(syncs, [42, "unhashable"])
        with self.assertRaisesRegex(RuntimeError, "producer stream after unregister starts"):
            pub.close(extra_streams=[s2])

    def test_stream_retry_while_cleanup_is_in_progress_unregisters_once(self):
        pub = self._publisher(close_timeout_s=0.02)
        entered, release = threading.Event(), threading.Event()
        stream = Mock()
        stream.synchronize.side_effect = [RuntimeError("stream busy"), None]

        def slow_shutdown():
            entered.set()
            self.assertTrue(release.wait(3))

        pub.client.shutdown_get_workers = slow_shutdown
        try:
            with self.assertLogs(mod.logger, level="ERROR"):
                pub.close(extra_streams=[stream])
            self.assertTrue(entered.wait(1))
            self.assertEqual(pub.client.unregistered, [])
            pub.close()
            self.assertEqual(stream.synchronize.call_count, 2)
        finally:
            release.set()
            pub._cleanup_thread.join(timeout=1)
        self.assertEqual(len(pub.client.unregistered), 1)
        self.assertNotIn(id(pub.host_storage), mod._failed_unregister_pins)

    def test_cleanup_thread_start_failure_without_writer_unregisters_inline(self):
        pub = self._publisher()
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            pub.close()
        self.assertEqual(len(pub.client.unregistered), 1)
        self.assertTrue(pub.client.shutdown_called)

    def test_close_retries_failed_stream_before_unregister(self):
        pub = self._publisher()
        stream = Mock()
        stream.synchronize.side_effect = [RuntimeError("stream busy"), None]
        with self.assertLogs(mod.logger, level="ERROR"):
            pub.close(extra_streams=[stream])
        self.assertTrue(pub._buffer_registered)
        self.assertEqual(pub.client.unregistered, [])
        pub.close()
        self.assertEqual(stream.synchronize.call_count, 2)
        self.assertEqual(len(pub.client.unregistered), 1)
        self.assertNotIn(id(pub.host_storage), mod._failed_unregister_pins)

    def test_cleanup_thread_start_failure_while_writing_unregisters_on_writer_exit(self):
        pub = self._publisher(start_worker=True, close_timeout_s=0.02)
        entered, release = threading.Event(), threading.Event()

        def slow_publish(jobs):
            entered.set()
            self.assertTrue(release.wait(3))

        with patch.object(pub, "_publish", slow_publish):
            pub.submit_chunk(pub.try_borrow_slot(), [])
            try:
                self.assertTrue(entered.wait(1))
                with patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
                    pub.close()
                self.assertEqual(pub.client.unregistered, [])
            finally:
                release.set()
                pub.thread.join(2)
        self.assertFalse(pub.thread.is_alive())
        self.assertEqual(len(pub.client.unregistered), 1)
        self.assertTrue(pub.client.shutdown_called)

    def test_late_submit_returns_borrowed_slot_after_close(self):
        race_pub = self._publisher(slots=2, start_worker=True)
        borrowed_before_close = race_pub.try_borrow_slot()
        self.assertIsNotNone(borrowed_before_close)
        stream = Mock()
        event = Mock()
        race_pub.events[borrowed_before_close] = event
        unregister = race_pub.client.unregister_buffer

        def verify_drained(buffer):
            event.synchronize.assert_called_once_with()
            self.assertEqual(stream.synchronize.call_count, 2)
            unregister(buffer)

        race_pub.client.unregister_buffer = verify_drained
        race_pub.close()
        self.assertEqual(race_pub.client.unregistered, [])
        race_pub.close(extra_streams=[stream])
        self.assertEqual(race_pub.client.unregistered, [])
        self.assertIsNone(race_pub.try_borrow_slot())
        late_prefix = mod.PrefixState(["ns"])
        accepted = race_pub.submit_chunk(
            borrowed_before_close,
            [mod.PublishedItem(late_prefix, array("q", range(256)), 1, False, 0, -1, 0, -1)],
        )
        self.assertFalse(accepted)
        self.assertTrue(late_prefix.broken)
        self.assertEqual(race_pub.stats["pending"], 0)
        race_pub.close()
        self.assertEqual(race_pub.free.qsize(), 2)
        self.assertEqual(len(race_pub.client.unregistered), 1)

    def test_slow_unregister_keeps_close_bounded_without_a_writer(self):
        entered = threading.Event()
        release = threading.Event()
        pub = self._publisher(slots=1, backfill_prompt=True, close_timeout_s=0.05)
        unregister = pub.client.unregister_buffer

        def slow_unregister(buf):
            entered.set()
            release.wait(timeout=5)
            unregister(buf)

        pub.client.unregister_buffer = slow_unregister
        try:
            start = time.monotonic()
            pub.close()
            self.assertTrue(entered.wait(timeout=1))
            pub.close()
            self.assertLess(time.monotonic() - start, 0.5)
            self.assertFalse(pub.client.shutdown_called)
        finally:
            release.set()
            pub._cleanup_thread.join(timeout=2)
        self.assertEqual(len(pub.client.unregistered), 1)
        self.assertTrue(pub.client.shutdown_called)

    def test_failed_event_sync_holds_slot_and_registration_until_retry(self):
        ev_pub = self._publisher(slots=2, start_worker=True)

        ready = threading.Event()

        class _BoomEvent:
            def query(self):
                return False

            def synchronize(self):
                if not ready.is_set():
                    raise RuntimeError("simulated hipEventSynchronize failure")

        ev_slot = ev_pub.try_borrow_slot()
        ev_pub.events[ev_slot] = _BoomEvent()
        ev_prefix = mod.PrefixState(["ns"])
        with self.assertLogs(mod.logger, level="ERROR"):
            self.assertTrue(
                ev_pub.submit_chunk(
                    ev_slot,
                    [mod.PublishedItem(ev_prefix, array("q", range(256)), 1, False, 0, -1, 0, -1)],
                )
            )
            ev_pub.thread.join(timeout=2.0)
        self.assertFalse(ev_pub.thread.is_alive())
        self.assertIn("simulated hipEventSynchronize failure", ev_pub.error)
        self.assertTrue(ev_prefix.broken)
        self.assertEqual(ev_pub.stats["pending"], 0)
        self.assertEqual(ev_pub.free.qsize(), 1)
        ev_pub.close()
        self.assertEqual(ev_pub.free.qsize(), 1)
        self.assertEqual(ev_pub.client.unregistered, [])
        ready.set()
        ev_pub.close()
        ev_pub.close()
        self.assertEqual(ev_pub.free.qsize(), 2)
        self.assertEqual(len(ev_pub.client.unregistered), 1)

    def test_daemon_probe_does_not_delay_process_exit(self):
        import subprocess
        import sys

        code = (
            "import threading, time, torch\n"
            "from types import SimpleNamespace\n"
            "from flexkv.integration.sglang import direct_l3_publisher as mod\n"
            "entered = threading.Event()\n"
            "class C:\n"
            "  def __init__(self, cfg, query_only=False): pass\n"
            "  def register_buffer(self, b): pass\n"
            "  def unregister_buffer(self, b): pass\n"
            "  def shutdown_get_workers(self): pass\n"
            "  def batch_exists(self, keys):\n"
            "    entered.set()\n"
            "    time.sleep(10.0)\n"
            "    return 0\n"
            "pub = mod.DirectL3Publisher(store_cfg=SimpleNamespace(), device=torch.device('cpu'), "
            "full_page_bytes=16, capacity=64, slots=1, backfill_prompt=True, probe_timeout_s=0.05, "
            "client_factory=C, start_worker=False)\n"
            "pub.start_prompt_probe(mod.PrefixState(['ns']), list(range(256)), 1)\n"
            "assert entered.wait(timeout=2.0)\n"
            "t_close = time.monotonic()\n"
            "pub.close()\n"
            "print(f'CLOSE_MONOTONIC={t_close:.6f}', flush=True)\n"
        )
        if "tests.flexkv_cpu_test_support" in sys.modules:
            code = (
                "from tests.flexkv_cpu_test_support import load_control_plane\n"
                "load_control_plane()\n"
            ) + code
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        t_exit = time.monotonic()
        self.assertEqual(proc.returncode, 0)
        close_lines = [
            line.split("=", 1)[1]
            for line in proc.stdout.splitlines()
            if line.startswith("CLOSE_MONOTONIC=")
        ]
        self.assertEqual(len(close_lines), 1)
        # Measure close-to-exit elapsed time excluding interpreter/torch import overhead;
        # if the 10s daemon probe blocked interpreter exit, this would exceed 2.0s.
        exit_elapsed = t_exit - float(close_lines[0])
        self.assertLess(exit_elapsed, 2.0)

    def test_coalesced_batch_synchronizes_middle_slot_event_and_swa_publish(self):
        clients = []

        def factory(cfg, query_only=False):
            c = _FakeMooncakeClient(cfg, query_only=query_only)
            clients.append(c)
            return c

        pub = mod.DirectL3Publisher(
            store_cfg=SimpleNamespace(),
            device=torch.device("cpu"),
            page_size=256,
            full_page_bytes=16,
            swa_page_bytes=32,
            capacity=128,
            slots=4,
            store_batch=4,
            client_factory=factory,
            start_worker=True,
        )
        try:
            gate = threading.Event()
            first_entered = threading.Event()
            middle_synced = threading.Event()

            class _FirstEvent:
                def query(self):
                    return False

                def synchronize(self):
                    first_entered.set()
                    assert gate.wait(timeout=2.0)

            class _MiddleEvent:
                def __init__(self, slot_idx):
                    self.slot_idx = slot_idx
                    self.done = False

                def query(self):
                    return self.done

                def synchronize(self):
                    # Simulate D2H completing only when synchronize() runs.
                    pub.valid_pages[self.slot_idx, 0] = 1
                    self.done = True
                    middle_synced.set()

            class _ReadyEvent:
                def query(self):
                    return True

                def synchronize(self):
                    raise AssertionError("already-ready event should not synchronize")

            s0 = pub.try_borrow_slot()
            s1 = pub.try_borrow_slot()
            s2 = pub.try_borrow_slot()
            pub.valid_pages[s0, 0] = 1
            pub.valid_pages[s1, 0] = 0  # becomes 1 ONLY when _MiddleEvent.synchronize() runs
            pub.valid_pages[s2, 0] = 1
            pub.valid_pages[s2, 1] = 1
            pub.events[s0] = _FirstEvent()
            pub.events[s1] = _MiddleEvent(s1)
            pub.events[s2] = _ReadyEvent()

            p0 = mod.PrefixState(["ns-0"])
            p1 = mod.PrefixState(["ns-1"])
            p2 = mod.PrefixState(["ns-2"])

            self.assertTrue(
                pub.submit_chunk(
                    s0,
                    [mod.PublishedItem(p0, array("q", range(256)), 1, False, 0, -1, 0, -1)],
                )
            )
            self.assertTrue(first_entered.wait(timeout=2.0))
            # Enqueue middle and last jobs while worker is blocked on job 0's event,
            # guaranteeing all 3 jobs coalesce into a single store batch.
            self.assertTrue(
                pub.submit_chunk(
                    s1,
                    [mod.PublishedItem(p1, array("q", range(256, 512)), 1, False, 0, -1, 0, -1)],
                )
            )
            self.assertTrue(
                pub.submit_chunk(
                    s2,
                    [mod.PublishedItem(p2, array("q", range(512, 768)), 1, True, 0, 16, 0, 1)],
                )
            )
            gate.set()
            deadline = time.monotonic() + 2.0
            while pub.stats["pending"] > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(middle_synced.is_set())
            self.assertIsNone(pub.error)
            self.assertEqual(pub.stats["store_batches"], 1)
            self.assertEqual(pub.stats["full_pages"], 3)
            self.assertEqual(pub.stats["swa_pages"], 1)
            self.assertEqual(pub.stats["invalid_page_skips"], 0)
            self.assertEqual(pub.stats["pending"], 0)
            self.assertFalse(p0.broken)
            self.assertFalse(p1.broken)
            self.assertFalse(p2.broken)
        finally:
            pub.close()

    def test_batch_exists_routes_mooncake_store_client_through_bounded_metadata_rpc(self):
        client = object.__new__(mod.MooncakeStoreClient)
        client.batch_exists_bounded = Mock(return_value=[1, 0])
        client.batch_exists_impl = Mock(side_effect=AssertionError("must not bypass bounded RPC"))

        with patch.object(mod, "MooncakeStoreClient", Mock(wraps=mod.MooncakeStoreClient)):
            self.assertEqual(mod._batch_exists(client, ["k1", "k2"]), [1, 0])
        client.batch_exists_bounded.assert_called_once_with(["k1", "k2"])

        client.batch_exists_bounded = Mock(return_value=None)
        status, hit, hasher = mod._probe_prompt(
            client, ["ns"], array("q", range(256)), 256, threading.Event()
        )
        self.assertEqual((status, hit, hasher), ("error", 0, None))
        client.batch_exists_bounded.assert_called_once()


if __name__ == "__main__":
    unittest.main()
