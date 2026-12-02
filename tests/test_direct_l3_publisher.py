"""Unit tests for flexkv.integration.sglang.direct_l3_publisher."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from flexkv.common.block import SequenceMeta
from flexkv.integration.sglang import direct_l3_publisher as mod


class _FakeMooncakeClient:
    def __init__(self, store_cfg, query_only=False):
        self.store_cfg = store_cfg
        self.query_only = query_only
        self.registered = []
        self.unregistered = []
        self.puts = []
        self.put_results = None
        self.existing = set()
        self.shutdown_called = False

    def register_buffer(self, buf):
        self.registered.append(buf)

    def unregister_buffer(self, buf):
        self.unregistered.append(buf)

    def shutdown_get_workers(self):
        self.shutdown_called = True

    def batch_put(self, keys, ptrs, sizes):
        self.puts.append((list(keys), list(ptrs), list(sizes)))
        if self.put_results is not None:
            return self.put_results(keys)
        return [True] * len(keys)

    def batch_exists(self, keys):
        return [k in self.existing for k in keys]


class TestDirectL3Publisher(unittest.TestCase):
    def _fake_pool(self, *, request_window=None):
        kv_c1 = SimpleNamespace(
            kv_buffer=[torch.empty((2, 256 * 585), dtype=torch.uint8)],
            page_size=256,
        )
        kv_c2 = SimpleNamespace(
            kv_buffer=[torch.empty((2, 128 * 585), dtype=torch.uint8)],
            page_size=128,
        )
        idx_c1 = SimpleNamespace(
            uses_aiter_fp4_layout=True,
            page_size=256,
            contiguous_page_row_buffers=lambda: [
                torch.empty((2, 256 * 64), dtype=torch.uint8),
                torch.empty((2, 256 * 4), dtype=torch.uint8),
            ],
        )
        idx_c2 = SimpleNamespace(
            uses_aiter_fp4_layout=True,
            page_size=128,
            contiguous_page_row_buffers=lambda: [
                torch.empty((2, 128 * 64), dtype=torch.uint8),
                torch.empty((2, 128 * 4), dtype=torch.uint8),
            ],
        )
        return SimpleNamespace(
            _unified_kv=False,
            request_window=request_window,
            page_size=256,
            kv_pools={1: kv_c1, 2: kv_c2},
            index_pools={1: idx_c1, 2: idx_c2},
            sources_by_ratio={1: [0], 2: [1]},
        )

    def test_full_namespace_matches_p_request_window_and_d_and_isolates_revisions(self):
        pool_p = self._fake_pool(request_window=object())
        pool_d = self._fake_pool(request_window=None)

        with self.assertRaises(ValueError):
            mod.build_dsv4_full_groups(pool_p, allow_request_window=False)

        args_p = SimpleNamespace(model_path="/models/dsv41", revision="rev-a")
        args_d = SimpleNamespace(model_path="/models/dsv41", revision="rev-a")
        args_b = SimpleNamespace(model_path="/models/dsv41", revision="rev-b")

        ns_p = mod.try_compute_full_cache_namespace(
            pool_p, torch.float8_e4m3fn, args_p, allow_request_window=True
        )
        ns_d = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args_d, allow_request_window=False
        )
        ns_b = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args_b, allow_request_window=False
        )
        self.assertIsNotNone(ns_p)
        self.assertTrue(ns_p.startswith("sglang-full-cache-v1:"))
        self.assertEqual(ns_p, ns_d)
        self.assertNotEqual(ns_p, ns_b)

        tokens = np.arange(256, dtype=np.int64)
        h_a = mod.gen_hashes(tokens, 256, mod.DirectL3Publisher.make_hasher([ns_d]))
        h_p = SequenceMeta(tokens, 256, [ns_p]).block_hashes
        h_b = mod.gen_hashes(tokens, 256, mod.DirectL3Publisher.make_hasher([ns_b]))
        np.testing.assert_array_equal(h_a, h_p)
        self.assertFalse(np.array_equal(h_a, h_b))

    def test_publish_dedups_publishes_full_before_swa_and_returns_slot(self):
        pub = mod.DirectL3Publisher(
            store_cfg=SimpleNamespace(),
            device=torch.device("cpu"),
            full_page_bytes=64,
            swa_page_bytes=32,
            capacity=256,
            slots=2,
            max_valid_flags=8,
            client_factory=_FakeMooncakeClient,
            start_worker=False,
        )
        slot = pub.try_borrow_slot()
        self.assertEqual(slot, 0)
        pub.valid_pages[slot, :2] = 1
        prefix = mod.PrefixState(namespace=["sglang-full-cache-v1:test"])
        item = mod.PublishedItem(
            prefix=prefix,
            tokens=array("q", range(256)),
            pages=1,
            swa=True,
            full_off=0,
            swa_off=64,
            valid_off=0,
            swa_valid_idx=1,
        )
        pub._publish([mod.ChunkPublishJob(slot=slot, items=[item], enqueued=0.0)])
        self.assertEqual(len(pub.client.puts), 2)
        self.assertEqual(pub.stats["full_pages"], 1)
        self.assertEqual(pub.stats["swa_pages"], 1)
        self.assertEqual(pub.free.qsize(), 2)
        pub.close()
        self.assertTrue(pub.client.shutdown_called)

    def test_set_enabled_rejects_reenable_after_fault_or_close(self):
        pub = mod.DirectL3Publisher(
            store_cfg=SimpleNamespace(),
            device=torch.device("cpu"),
            full_page_bytes=64,
            capacity=128,
            slots=1,
            client_factory=_FakeMooncakeClient,
            start_worker=False,
        )
        self.assertTrue(pub.set_enabled(False))
        self.assertFalse(pub.enabled)
        self.assertTrue(pub.set_enabled(True))
        pub.error = "boom"
        self.assertFalse(pub.set_enabled(True))
        pub.error = None
        pub.close()
        self.assertFalse(pub.set_enabled(True))

    def test_unresolved_dtype_returns_none_and_never_hashes_unknown(self):
        pool = self._fake_pool(request_window=object())
        args = SimpleNamespace(model_path="/models/dsv41", revision="rev-a")
        for bad_dtype in (None, "", "auto", "AUTO"):
            with self.assertLogs(mod.logger, level="WARNING"):
                self.assertIsNone(
                    mod.try_compute_full_cache_namespace(pool, bad_dtype, args)
                )
        groups = mod.build_dsv4_full_groups(pool, allow_request_window=True)
        with self.assertRaises(ValueError):
            mod.full_layout_fingerprint(groups, None)
        with self.assertRaises(ValueError):
            mod.full_layout_fingerprint(groups, "auto")

    def test_connector_full_only_binding_and_warnings(self):
        from flexkv.integration.sglang import connector as conn_mod

        pool_p = self._fake_pool(request_window=object())
        pool_p.dtype = torch.float8_e4m3fn
        pool_d = self._fake_pool(request_window=None)
        args = SimpleNamespace(
            model_path="/models/dsv41", revision="rev-a", kv_cache_dtype="auto"
        )
        sgl_mc = SimpleNamespace(kv_cache_dtype="auto")

        c = conn_mod.FlexKVConnector.__new__(conn_mod.FlexKVConnector)
        c.cache_format_namespace = None
        c._is_dsv4 = True
        c._dsv4_layer_groups = [object()]  # intentionally != 6 to verify log uses full_groups
        c._swa_kv_pool = None
        c.page_size = 256
        # Even if FlexKV's internal model_config fell back to bfloat16, runtime kvcache.dtype wins.
        c.model_config = SimpleNamespace(dtype=torch.bfloat16)

        with self.assertLogs(conn_mod.logger, level="INFO") as cm:
            c._maybe_bind_dsv4_full_only_namespace(pool_p, sgl_mc, args)
        expected_ns = mod.try_compute_full_cache_namespace(
            pool_d, "fp8_e4m3", args, allow_request_window=False
        )
        self.assertEqual(c.cache_format_namespace, expected_ns)
        self.assertTrue(any("groups=6" in line for line in cm.output))

        # When dtype is unresolved everywhere, connector warns instead of hashing bfloat16/unknown.
        pool_no_dtype = self._fake_pool(request_window=object())
        c2 = conn_mod.FlexKVConnector.__new__(conn_mod.FlexKVConnector)
        c2.cache_format_namespace = None
        c2._is_dsv4 = True
        c2._dsv4_layer_groups = [object()]
        c2._swa_kv_pool = None
        c2.page_size = 256
        c2.model_config = SimpleNamespace(dtype=torch.bfloat16)
        with self.assertLogs(conn_mod.logger, level="WARNING"):
            c2._maybe_bind_dsv4_full_only_namespace(pool_no_dtype, sgl_mc, args)
        self.assertIsNone(c2.cache_format_namespace)

    def test_prompt_probe_slot_exhaustion_allows_retry_on_next_step(self):
        pub = mod.DirectL3Publisher(
            store_cfg=SimpleNamespace(),
            device=torch.device("cpu"),
            full_page_bytes=64,
            capacity=128,
            slots=1,
            backfill_prompt=True,
            client_factory=_FakeMooncakeClient,
            start_worker=False,
        )
        try:
            # Exhaust the single probe slot temporarily.
            self.assertTrue(pub.probe_slots.acquire(blocking=False))
            prefix = mod.PrefixState(namespace=["ns"])
            tokens = list(range(256))
            self.assertFalse(pub.start_prompt_probe(prefix, tokens, 1))
            self.assertFalse(prefix.probed)
            self.assertEqual(pub.stats["probe_skipped"], 1)

            # Release slot -> next step succeeds in scheduling the probe.
            pub.probe_slots.release()
            self.assertTrue(pub.start_prompt_probe(prefix, tokens, 1))
            self.assertIsNotNone(prefix.probe)
            prefix.probe.result(timeout=2.0)
        finally:
            pub.close()

    def test_init_rolls_back_registered_buffer_when_probe_client_fails(self):
        created = []

        def flaky_factory(store_cfg, query_only=False):
            if query_only:
                raise RuntimeError("probe client boom")
            cli = _FakeMooncakeClient(store_cfg, query_only=False)
            created.append(cli)
            return cli

        with self.assertRaisesRegex(RuntimeError, "probe client boom"):
            mod.DirectL3Publisher(
                store_cfg=SimpleNamespace(),
                device=torch.device("cpu"),
                full_page_bytes=64,
                capacity=128,
                slots=1,
                backfill_prompt=True,
                client_factory=flaky_factory,
                start_worker=False,
            )
        self.assertEqual(len(created), 1)
        self.assertEqual(len(created[0].registered), 1)
        self.assertEqual(len(created[0].unregistered), 1)
        self.assertTrue(created[0].shutdown_called)


if __name__ == "__main__":
    unittest.main()
