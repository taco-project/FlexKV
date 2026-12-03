"""P0 & review regressions: Mooncake R/W & peer isolation, PUT budget/epoch, 3-state metadata, and RPC timeout guard."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from importlib import import_module
from importlib.util import find_spec
import multiprocessing as mp
import queue
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from flexkv.common.transfer import DeviceType, TransferType, WorkerKey
from flexkv.common.type import MatchResultAccel
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from tests.flexkv_cpu_test_support import Hasher, NativeOnly, gen_hashes, load_control_plane


def _import_native_dependent_modules():
    """Load Python cache/transfer control plane on CPU-only hosts without native c_ext."""
    load_control_plane()
    if find_spec("flexkv.c_ext") is not None:
        return (
            import_module("flexkv.cache.cache_engine"),
            import_module("flexkv.transfer.transfer_engine"),
            import_module("flexkv.transfer.worker"),
            import_module("flexkv.prefetch.planner"),
            import_module("flexkv.cache.radixtree").MatchResult,
            import_module("flexkv.common.block").SequenceMeta,
            import_module("flexkv.external.mooncake_store_utils").MooncakeStoreCacheEngine,
        )

    cdll = ctypes.CDLL

    def load_library(name, *args, **kwargs):
        if name == "libc.so.6":
            return cdll(None, *args, **kwargs)
        if name == "libcudart.so":
            return SimpleNamespace()
        return cdll(name, *args, **kwargs)

    shim = ModuleType("flexkv.c_ext")
    shim.Hasher = Hasher
    shim.gen_hashes = gen_hashes
    shim.get_hash_size = lambda: 8
    for name in (
        "CRadixNode",
        "CRadixTreeIndex",
        "CMatchResult",
        "transfer_kv_blocks",
        "transfer_kv_blocks_ssd",
        "TPTransferThreadGroup",
        "LayerwiseTransferGroup",
    ):
        setattr(shim, name, NativeOnly)

    had_c_ext = "flexkv.c_ext" in sys.modules
    old_c_ext = sys.modules.get("flexkv.c_ext")
    sys.modules["flexkv.c_ext"] = shim
    try:
        with patch.object(ctypes, "CDLL", load_library):
            cache_mod = import_module("flexkv.cache.cache_engine")
            te_mod = import_module("flexkv.transfer.transfer_engine")
            worker_mod = import_module("flexkv.transfer.worker")
            planner_mod = import_module("flexkv.prefetch.planner")
            match_result_cls = import_module("flexkv.cache.radixtree").MatchResult
            seq_meta_cls = import_module("flexkv.common.block").SequenceMeta
            mc_engine_cls = import_module("flexkv.external.mooncake_store_utils").MooncakeStoreCacheEngine
        import_module("flexkv").c_ext = shim
    finally:
        if had_c_ext:
            sys.modules["flexkv.c_ext"] = old_c_ext
        else:
            sys.modules.pop("flexkv.c_ext", None)
    return (
        cache_mod,
        te_mod,
        worker_mod,
        planner_mod,
        match_result_cls,
        seq_meta_cls,
        mc_engine_cls,
    )


(
    cache_engine_mod,
    transfer_engine_mod,
    worker_mod,
    planner_mod,
    MatchResult,
    SequenceMeta,
    MooncakeStoreCacheEngine,
) = _import_native_dependent_modules()


class _MooncakeRemoteStub:
    def __init__(self, kv_hit: int = 0, swa_enabled: bool = False):
        self.kv_hit = kv_hit
        self.swa_enabled = swa_enabled
        self.match_calls = 0
        self.remote_unavailable = False
        self.tail_status: bool | None = False
        self.kv_exists_override: tuple[int, ...] | None = None
        self.swa_exists_override: tuple[int, ...] | None = None

    def match(self, sequence_meta):
        self.match_calls += 1
        if self.remote_unavailable:
            return MatchResultAccel(matched_pos="global", remote_unavailable=True)
        if self.kv_exists_override is not None:
            kv_exists = self.kv_exists_override[: sequence_meta.num_blocks]
            kv_hit = 0
            for status in kv_exists:
                if status == 1:
                    kv_hit += 1
                else:
                    break
            return MatchResultAccel(
                num_ready_matched_blocks=kv_hit,
                num_matched_blocks=kv_hit,
                kv_matched_blocks=kv_hit,
                physical_blocks=np.arange(kv_hit, dtype=np.int64),
                matched_pos="global",
                remote_unavailable=(
                    kv_hit < len(kv_exists)
                    and all(s not in (0, 1) for s in kv_exists[kv_hit:])
                ),
                remote_kv_exists=kv_exists,
                remote_swa_exists=self.swa_exists_override,
            )
        hit = min(self.kv_hit, sequence_meta.num_blocks)
        return MatchResultAccel(
            num_ready_matched_blocks=hit,
            num_matched_blocks=hit,
            kv_matched_blocks=hit,
            physical_blocks=np.arange(hit, dtype=np.int64),
            matched_pos="global",
        )

    def swa_tail_key_status(self, tail_hash: str):
        del tail_hash
        return None if self.remote_unavailable else self.tail_status

    def take(self, num_required_blocks, protected_node=None, strict=True):
        del protected_node, strict
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, physical_blocks):
        del physical_blocks

    def reset(self):
        return None


def _make_manager(
    *,
    remote_hit: int = 0,
    num_cpu_blocks: int = 32,
    max_inflight_put_ops: int = 16,
    max_inflight_put_cpu_ratio: float = 0.2,
):
    CacheEngine = cache_engine_mod.CacheEngine
    GlobalCacheEngine = cache_engine_mod.GlobalCacheEngine
    PutTransferPlan = cache_engine_mod.PutTransferPlan

    manager = object.__new__(GlobalCacheEngine)
    manager._cache_tree_lock = threading.RLock()
    manager._metrics_collector = None
    manager.tokens_per_block = 1
    manager.index_accel = False
    manager.use_mooncake_store_backend = True
    manager.enable_kv_sharing = False
    manager._mooncake_put_epoch = 0
    manager._inflight_mooncake_put_ops = 0
    manager._inflight_mooncake_put_cpu_blocks = 0
    manager.shed_mooncake_put_ops = 0
    manager._mooncake_max_inflight_put_ops = max_inflight_put_ops
    manager._mooncake_max_inflight_put_cpu_ratio = max_inflight_put_cpu_ratio
    manager.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=True,
        enable_3rd_remote=False,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    manager.cpu_cache_engine = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=num_cpu_blocks,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    manager.ssd_cache_engine = None
    manager.remote_cache_engine = _MooncakeRemoteStub(kv_hit=remote_hit)
    manager.cache_engines = {
        DeviceType.CPU: manager.cpu_cache_engine,
        DeviceType.REMOTE: manager.remote_cache_engine,
    }
    manager.swa_op_constructor = SimpleNamespace(enabled=False)
    manager.match_all = lambda sequence_meta, temp_cache_strategy: (
        manager.cpu_cache_engine.match(sequence_meta),
        MatchResult(),
        (
            MatchResultAccel()
            if temp_cache_strategy.ignore_remote
            else manager.remote_cache_engine.match(sequence_meta)
        ),
    )
    manager._empty_put_return = lambda request_id: PutTransferPlan.empty()
    return manager


def _put(manager, request_id: int, tokens: list[int], gpu_start: int = 100):
    arr = np.asarray(tokens, dtype=np.int64)
    mask = np.ones(len(tokens), dtype=np.int64)
    slots = np.arange(gpu_start, gpu_start + len(tokens), dtype=np.int64)
    return manager.put(
        request_id=request_id,
        token_ids=arr,
        token_mask=mask,
        slot_mapping=slots,
        dp_client_id=0,
    )


def _ops_of_type(graph, transfer_type: TransferType, *, is_swa: bool = False):
    return [
        op
        for op in graph._op_map.values()
        if op.transfer_type == transfer_type and bool(getattr(op, "is_swa", False)) == is_swa
    ]


# ---------------------------------------------------------------------------
# 1. Separate Mooncake read/write worker processes + Two-Peer Read Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("isolate", ["1", "0"])
def test_transfer_engine_isolates_mooncake_read_and_write_workers(monkeypatch, isolate):
    monkeypatch.setenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", isolate)
    monkeypatch.setattr(
        transfer_engine_mod.GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", False
    )

    created_mooncake = []

    def fake_mooncake_worker(**kwargs):
        handle = SimpleNamespace(
            worker_id=len(created_mooncake) + 10,
            ready_event=SimpleNamespace(wait=lambda timeout=None: True),
            process=SimpleNamespace(is_alive=lambda: True, pid=100 + len(created_mooncake)),
            kwargs=kwargs,
        )
        created_mooncake.append(handle)
        return handle

    monkeypatch.setattr(
        transfer_engine_mod.MooncakeStoreTransferWorker, "create_worker", fake_mooncake_worker
    )
    monkeypatch.setattr(
        transfer_engine_mod.GPUCPUTransferWorker,
        "create_worker",
        lambda **kwargs: SimpleNamespace(
            worker_id=1,
            ready_event=SimpleNamespace(wait=lambda timeout=None: True),
            process=SimpleNamespace(is_alive=lambda: True, pid=1),
        ),
    )

    wk = WorkerKey(dp_client_id=0, pp_rank=0)
    gpu_handle = SimpleNamespace(
        get_tensor_handle_list=lambda: [],
        kv_layout=SimpleNamespace(num_layer=1, layer_groups=None),
        dtype="uint8",
        gpu_device_id=0,
    )
    cpu_handle = SimpleNamespace(
        get_worker_tensor=lambda: "cpu_tensor",
        kv_layout=SimpleNamespace(num_layer=1, layer_groups=None),
        dtype="uint8",
    )

    te = object.__new__(transfer_engine_mod.TransferEngine)
    te._running = False
    te.mp_ctx = SimpleNamespace()
    te.finished_ops_queue = SimpleNamespace()
    te.pin_buffer = SimpleNamespace(get_buffer=lambda: "pin_buf")
    te.model_config = SimpleNamespace(effective_tp_size_per_node=1, layer_groups=None)
    te.cache_config = SimpleNamespace(
        use_mooncake_store_backend=True,
        enable_gds=False,
        enable_kv_sharing=False,
    )
    te._cache_config = te.cache_config
    te._cpu_handle = cpu_handle
    te._ssd_handle = None
    te._remote_handle = None
    te.gpu_handle_groups = {wk: [gpu_handle]}
    te._gpu_blocks_per_group = None
    te._gpu_layouts_per_group = None
    te._has_swa = True
    te._swa_gpu_handles = {wk: [gpu_handle]}
    te._swa_cpu_handle = cpu_handle
    te._swa_ssd_handle = None
    te._swa_remote_handle = None
    te._swa_layer_groups = None
    te._swa_gpu_blocks_per_group = None
    te._swa_gpu_layouts_per_group = None
    te._compressors = {"gpu_cpu": None, "gpu_cpu_tp": None, "cpu_ssd": None}
    te._scheduler_loop = lambda: None
    monkeypatch.setattr(transfer_engine_mod.threading, "Thread", lambda target: SimpleNamespace(start=Mock()))

    te._init_workers()

    kv_write = te._worker_map[TransferType.H2REMOTE]
    kv_read = te._worker_map[TransferType.REMOTE2H]
    if isolate == "1":
        assert kv_write is not kv_read
        assert kv_read.kwargs.get("override_global_segment_size") == 0
    else:
        assert kv_write is kv_read


def test_dead_peer_a_hang_does_not_block_healthy_peer_b_on_same_read_worker(monkeypatch):
    """Colleague Review #1: While Peer A's GET is still blocked, Peer B's GET finishes."""
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "20")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    peer_a_entered = threading.Event()
    release_peer_a = threading.Event()
    replica_rpc_calls = 0

    class _FakeReplica:
        def __init__(self, endpoint: str):
            self._ep = endpoint

        def is_memory_replica(self) -> bool:
            return True

        def get_memory_descriptor(self):
            return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))

    class _TwoPeerStore:
        def batch_get_replica_desc(self, keys):
            nonlocal replica_rpc_calls
            replica_rpc_calls += 1
            return {
                k: [_FakeReplica("10.130.49.42:15000" if k.startswith("peerA") else "10.130.49.99:15000")]
                for k in keys
            }

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs
            if any(k.startswith("peerA") for k in keys):
                peer_a_entered.set()
                release_peer_a.wait(timeout=5.0)
                return [-1 for _ in keys]
            return list(sizes)

    client = MooncakeStoreClient(MooncakeStoreConfig())
    client._store = _TwoPeerStore()

    # Healthy path check first: 0 replica RPCs when no read is stuck!
    assert client.batch_get(["peerB_warm"], [1], [64]) == [True]
    assert replica_rpc_calls == 0

    # Spin up a real MooncakeStoreTransferWorker run-loop over Pipe + Queue!
    parent_conn, child_conn = mp.Pipe()
    finished_q: queue.Queue = queue.Queue()
    worker = object.__new__(worker_mod.MooncakeStoreTransferWorker)
    worker.worker_id = 7
    worker.transfer_conn = child_conn
    worker.finished_ops_queue = finished_q
    worker.pool_kind = PoolKind.KV
    worker.mooncake_client = client
    worker._bytes_per_block = 64
    worker.kv_dim = 2
    worker._read_lanes = 4
    worker._read_lane_lock = threading.Lock()
    worker._read_lane_cond = threading.Condition(worker._read_lane_lock)
    worker._inflight_read_items = 0
    worker._read_lane_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="test-mc-lane")
    worker._mooncake_registered_regions = []
    worker._cuda_device_ids = ()
    worker._preprocess_kv = lambda op: ([100] * len(op.src_block_ids), [64] * len(op.src_block_ids), list(op.keys))

    def _op(op_id: int, keys: list[str], ttype=TransferType.REMOTE2H):
        return SimpleNamespace(
            transfer_op_id=op_id,
            transfer_graph_id=op_id,
            transfer_type=ttype,
            src_block_ids=np.arange(len(keys), dtype=np.int64),
            dst_block_ids=np.arange(len(keys), dtype=np.int64),
            valid_block_num=len(keys),
            mooncake_store_block_hashes=keys,
            mooncake_store_swa_block_hashes=None,
            keys=keys,
        )

    loop_thread = threading.Thread(target=worker.run, daemon=True)
    loop_thread.start()
    try:
        # 1. Send 4 separate GET items targeting dead Peer A within suspect_ms (20ms) (Codex R1 #2):
        # Op 1 enters SDK and hangs; Ops 2..4 arrive as separate worker items, wait until 20ms,
        # quarantine Peer A, and fail open in 0ms WITHOUT wedging lanes 2..4!
        parent_conn.send(_op(1, ["peerA_k1"]))
        assert peer_a_entered.wait(timeout=1.0)
        for op_id in (2, 3, 4):
            parent_conn.send(_op(op_id, [f"peerA_k{op_id}"]))
            time.sleep(0.002)

        # 2. While Op 1 is STILL blocked on Peer A, send Op 5 targeting healthy Peer B!
        parent_conn.send(_op(5, ["peerB_k1"]))
        completed_by_id = {}
        deadline = time.monotonic() + 1.5
        while not {2, 3, 4, 5}.issubset(completed_by_id) and time.monotonic() < deadline:
            res_item, ok_item, _ = finished_q.get(timeout=1.0)
            assert ok_item is True
            completed_by_id[res_item.transfer_op_id] = res_item.block_results
        assert completed_by_id[5] == (True,)
        for fast_fail_id in (2, 3, 4):
            assert completed_by_id[fast_fail_id] == (False,)

        # 3. Mixed batch [peerA_k9, peerB_k9] skips peerA_k9 (False) and reads peerB_k9 (True)!
        parent_conn.send(_op(6, ["peerA_k9", "peerB_k9"]))
        res_mixed, ok_mixed, _ = finished_q.get(timeout=1.0)
        assert ok_mixed is True
        assert res_mixed.transfer_op_id == 6
        assert res_mixed.block_results == (False, True)
        assert replica_rpc_calls >= 1
    finally:
        release_peer_a.set()
        parent_conn.send(None)
        loop_thread.join(timeout=2.0)
        worker.shutdown()


def test_shared_rw_worker_preserves_get_before_put_block_order():
    """Codex R1 #1 (P0): When isolate_rw=0 (shared worker), GET(dst=7) finishes before PUT(src=7)."""
    page = {"val": "stale"}
    observed_put_vals = []

    parent_conn, child_conn = mp.Pipe()
    finished_q: queue.Queue = queue.Queue()
    worker = object.__new__(worker_mod.MooncakeStoreTransferWorker)
    worker.worker_id = 8
    worker.transfer_conn = child_conn
    worker.finished_ops_queue = finished_q
    worker.pool_kind = PoolKind.KV
    worker.mooncake_client = None
    worker._bytes_per_block = 64
    worker.kv_dim = 2
    worker._read_lanes = 1
    worker._read_lane_executor = None
    worker._mooncake_registered_regions = []
    worker._cuda_device_ids = ()
    worker._preprocess_kv = lambda op: ([700], [64], ["k7"])

    def _transfer_impl(ptrs, sizes, keys, ttype):
        del ptrs, sizes, keys
        if ttype == TransferType.REMOTE2H:
            time.sleep(0.02)
            page["val"] = "loaded"
            return [True]
        observed_put_vals.append(page["val"])
        return [True]

    worker._transfer_impl = _transfer_impl

    get_op = SimpleNamespace(
        transfer_op_id=10,
        transfer_graph_id=10,
        transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.asarray([0], dtype=np.int64),
        dst_block_ids=np.asarray([7], dtype=np.int64),
        valid_block_num=1,
        mooncake_store_block_hashes=["k7"],
        mooncake_store_swa_block_hashes=None,
    )
    put_op = SimpleNamespace(
        transfer_op_id=11,
        transfer_graph_id=11,
        transfer_type=TransferType.H2REMOTE,
        src_block_ids=np.asarray([7], dtype=np.int64),
        dst_block_ids=np.asarray([0], dtype=np.int64),
        valid_block_num=1,
        mooncake_store_block_hashes=["k7"],
        mooncake_store_swa_block_hashes=None,
    )

    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    try:
        parent_conn.send(get_op)
        parent_conn.send(put_op)
        r1 = finished_q.get(timeout=1.0)
        r2 = finished_q.get(timeout=1.0)
        assert r1[1] is True and r2[1] is True
        assert observed_put_vals == ["loaded"]
    finally:
        parent_conn.send(None)
        t.join(timeout=2.0)
        worker.shutdown()


# ---------------------------------------------------------------------------
# 2. Three-State Metadata Status (1=exists, 0=missing, <0=error): [1, -1, 0]
# ---------------------------------------------------------------------------


def test_negative_metadata_error_codes_never_trigger_remote_put(monkeypatch):
    """Colleague Review #2: Only status == 0 keys are uploaded; [-1, -1] and [1, -1, 0] skip -1."""
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    put_calls = []

    class _MockStore:
        def __init__(self, statuses):
            self.statuses = list(statuses)

        def batch_is_exist(self, keys):
            assert len(keys) == len(self.statuses)
            return list(self.statuses)

        def batch_put_from(self, keys, ptrs, sizes):
            put_calls.append((list(keys), list(ptrs), list(sizes)))
            return [0 for _ in keys]

    client = MooncakeStoreClient(MooncakeStoreConfig())

    # Case A: [-1, -1] -> zero keys written, returns [False, False].
    client._store = _MockStore([-1, -1])
    assert client.batch_put(["k0", "k1"], [10, 20], [8, 8]) == [False, False]
    assert put_calls == []

    # Case B: Mixed [1, -1, 0] -> ONLY "k2" (status 0) is sent to batch_put_from!
    client._store = _MockStore([1, -1, 0])
    assert client.batch_put(["k0", "k1", "k2"], [10, 20, 30], [8, 8, 8]) == [True, False, True]
    assert put_calls == [(["k2"], [30], [8])]

    # Case C: MooncakeStoreCacheEngine.match + GlobalCacheEngine._put_impl_global on [-1, -1] & [1, -1, 0].
    engine = object.__new__(MooncakeStoreCacheEngine)
    engine.tokens_per_block = 1
    engine.pp_rank = 0
    engine.pp_size = 1
    engine.node_layer_start = 0
    engine.node_layer_end = 0
    engine.total_layers = 0
    engine._swa_enabled = False
    engine._metadata_timeout_s = 0.2
    engine._meta_closing = False
    engine.mooncake_store_client = client

    seq2 = SequenceMeta(np.asarray([1, 2], dtype=np.int64), tokens_per_block=1)
    client._store = _MockStore([-1, -1])
    res_err = engine.match(seq2)
    assert res_err.num_matched_blocks == 0
    assert res_err.remote_unavailable is True

    manager = _make_manager(max_inflight_put_cpu_ratio=1.0)
    manager.remote_cache_engine = engine
    manager.cache_engines[DeviceType.REMOTE] = engine
    g_err, _, cb_err, _, _ = _put(manager, 1, [1, 2])
    assert len(_ops_of_type(g_err, TransferType.H2REMOTE)) == 0
    cb_err()

    # Mixed [1, -1, 0] in GlobalCacheEngine.put: ONLY block index 2 (token 30) is in H2REMOTE!
    client._store = _MockStore([1, -1, 0])
    g_mix, _, cb_mix, _, _ = _put(manager, 2, [10, 20, 30], gpu_start=200)
    h2r_ops = _ops_of_type(g_mix, TransferType.H2REMOTE)
    assert len(h2r_ops) == 1
    seq3 = SequenceMeta(np.asarray([10, 20, 30], dtype=np.int64), tokens_per_block=1)
    np.testing.assert_array_equal(h2r_ops[0].mooncake_store_block_hashes, seq3.block_hashes[[2]])
    cb_mix()
    engine.stop()


# ---------------------------------------------------------------------------
# 3. First PUT CPU Block Budget Gate + Reset Epoch Accounting
# ---------------------------------------------------------------------------


def test_first_oversized_put_respects_cpu_block_budget_and_reset_epoch():
    """Colleague Review #3 & Agent Review #9: First PUT > ratio sheds H2REMOTE; reset bumps epoch."""
    # L2 has 100 blocks, ratio=0.5 (cap=50). First PUT requiring 80 blocks MUST shed H2REMOTE!
    manager = _make_manager(
        num_cpu_blocks=100,
        max_inflight_put_ops=16,
        max_inflight_put_cpu_ratio=0.5,
    )
    g_big, _, cb_big, _, _ = _put(manager, 1, list(range(80)), gpu_start=1000)
    assert len(_ops_of_type(g_big, TransferType.D2H)) == 1
    assert len(_ops_of_type(g_big, TransferType.H2REMOTE)) == 0
    assert manager.remote_cache_engine.match_calls == 0
    assert manager.shed_mooncake_put_ops == 1
    cb_big()
    assert (
        manager.cpu_cache_engine.match(
            SequenceMeta(np.arange(80, dtype=np.int64), tokens_per_block=1)
        ).num_ready_matched_blocks
        == 80
    )

    # A 30-block PUT fits cap=50 -> admitted to H2REMOTE; reset() MUST reject while in flight!
    g_fit, _, cb_fit, _, _ = _put(manager, 2, list(range(100, 130)), gpu_start=2000)
    assert len(_ops_of_type(g_fit, TransferType.H2REMOTE)) == 1
    assert manager._inflight_mooncake_put_ops == 1
    assert manager._inflight_mooncake_put_cpu_blocks == 30
    with pytest.raises(RuntimeError, match="drain"):
        manager.reset()

    # Once drained (via abort), reset() succeeds and stale pre-reset callbacks become no-ops!
    cb_fit.abort()
    assert manager._inflight_mooncake_put_ops == 0
    manager.reset()
    free_before_stale = manager.cpu_cache_engine.mempool.num_free_blocks

    g_post, _, cb_post, _, _ = _put(manager, 3, list(range(200, 210)), gpu_start=3000)
    assert len(_ops_of_type(g_post, TransferType.H2REMOTE)) == 1
    assert manager._inflight_mooncake_put_ops == 1
    assert manager._inflight_mooncake_put_cpu_blocks == 10
    assert manager.cpu_cache_engine.mempool.num_free_blocks == free_before_stale - 10

    # Stale pre-reset callback/credit release MUST NOT recycle g_post's blocks or decrement counters!
    cb_fit.abort()
    manager._release_remote_put_credit([0, 30])
    assert manager.cpu_cache_engine.mempool.num_free_blocks == free_before_stale - 10
    assert manager._inflight_mooncake_put_ops == 1
    assert manager._inflight_mooncake_put_cpu_blocks == 10
    cb_post()
    assert manager._inflight_mooncake_put_ops == 0
    assert manager._inflight_mooncake_put_cpu_blocks == 0

    # Compressed 90-block CPU radix node budget accounting (Codex R1 #10 & test_mooncake_deferred_put):
    # Stage 90 blocks into L2 without remote, then attempt a 1-block PUT: because locking cpu_anchor
    # would pin all 90 blocks (> cap=20), H2REMOTE is shed immediately so [0..89] stays evictable!
    manager2 = _make_manager(num_cpu_blocks=100, max_inflight_put_ops=16, max_inflight_put_cpu_ratio=0.2)
    g_seed, _, cb_seed, _, _ = _put(manager2, 10, list(range(90)), gpu_start=4000)
    assert len(_ops_of_type(g_seed, TransferType.H2REMOTE)) == 0
    cb_seed()
    g_1blk, _, cb_1blk, _, _ = _put(manager2, 11, [0], gpu_start=5000)
    assert len(_ops_of_type(g_1blk, TransferType.H2REMOTE)) == 0
    cb_1blk()
    g_evict, _, cb_evict, _, _ = _put(manager2, 12, list(range(500, 580)), gpu_start=6000)
    assert len(_ops_of_type(g_evict, TransferType.D2H)) == 1
    cb_evict()


# ---------------------------------------------------------------------------
# 4. Chunked Prefetch Planner._query Bounded Metadata Timeout + Busy-Bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("swa_aware", [False, True])
def test_chunk_planner_query_bounds_hung_metadata_rpc_and_recovers(bootstrap, swa_aware):
    """Colleague Review #4: planner._query uses timeout + 0ms busy-bypass and recovers."""
    from flexkv.common.block import PreparedPrefix
    from flexkv.prefetch.queued import BootstrapQuery
    from flexkv.prefetch.types import PrefetchOptions

    entered = threading.Event()
    release_stw = threading.Event()
    calls = 0

    class _HungQueryClient:
        def batch_exists_impl(self, keys):
            nonlocal calls
            calls += 1
            if not release_stw.is_set():
                entered.set()
                release_stw.wait(timeout=5.0)
                return [-1 for _ in keys]
            return [1 for _ in keys]

    planner = object.__new__(planner_mod.MooncakeChunkPlanner)
    planner.block_size = 1
    planner.block_bytes = 64
    planner.swa_slot_bytes = 64 if swa_aware else 0
    planner.max_pinned_bytes = 4096
    planner.pinned_bytes = 0
    planner.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-pq")
    planner._bootstrap_workers = 1
    planner._bootstrap_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-bq")
    query_client = _HungQueryClient()
    planner._query_client = query_client
    planner._bootstrap_query_client = query_client
    planner._bootstrap_client_local = threading.local()
    planner._bootstrap_clients = []
    planner._bootstrap_clients_lock = threading.Lock()
    planner.cache = SimpleNamespace(
        _cache_tree_lock=threading.RLock(),
        swa_op_constructor=SimpleNamespace(enabled=swa_aware),
        remote_cache_engine=SimpleNamespace(
            _metadata_timeout_s=0.04,
            _build_pool_key=lambda h, kind: f"{kind.value}:{h}",
        ),
    )

    opts = PrefetchOptions(policy="timeout", swa_aware=swa_aware, fallback_on_timeout=True)
    tokens = np.asarray([101, 102, 103], dtype=np.int64)
    try:
        # 1. First query blocks in batch_exists_impl -> planner._query times out at ~40ms,
        # freeing the 1-thread query pool immediately!
        t0 = time.monotonic()
        bq1 = BootstrapQuery(1.0) if bootstrap else None
        shared_pp = PreparedPrefix(tokens, 1, None, cache_remote=True) if bootstrap else None
        ctx1 = planner.begin(tokens, None, 0, opts, prepared_prefix=shared_pp, bootstrap_query=bq1)
        _, matched1 = ctx1.future.result(timeout=0.5)
        assert entered.is_set()
        assert matched1 == 0
        assert (time.monotonic() - t0) < 0.4
        assert calls == 1
        if shared_pp is not None:
            # Timeout MUST NOT poison PreparedPrefix.remote_observation with a 0-block full-prefix miss!
            assert getattr(shared_pp, "remote_observation", None) is None

        # 2. Second query while 1st RPC is STILL hung returns in ~0ms on the same 1-thread pool!
        t1 = time.monotonic()
        bq2 = BootstrapQuery(1.0) if bootstrap else None
        ctx2 = planner.begin(tokens, None, 0, opts, prepared_prefix=shared_pp, bootstrap_query=bq2)
        _, matched2 = ctx2.future.result(timeout=0.2)
        assert matched2 == 0
        assert (time.monotonic() - t1) < 0.05
        assert calls == 1

        # 3. Release STW -> reusing the SAME PreparedPrefix queries Master again and hits all 3 blocks!
        release_stw.set()
        recovered = 0
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            bq3 = BootstrapQuery(1.0) if bootstrap else None
            ctx3 = planner.begin(tokens, None, 0, opts, prepared_prefix=shared_pp, bootstrap_query=bq3)
            _, matched3 = ctx3.future.result(timeout=0.5)
            if matched3 == 3:
                recovered = matched3
                break
            time.sleep(0.005)
        assert recovered == 3
    finally:
        release_stw.set()
        t_shut = time.monotonic()
        planner.shutdown()
        assert (time.monotonic() - t_shut) < 0.5


def test_round2_swa_split_anchor_and_call_coupled_quarantine(monkeypatch):
    """Codex R2: SWA compressed-node split attaches to prefix (not suffix), and quarantine tracks live calls."""
    from flexkv.cache.swa_cache_engine import SWAOpConstructor
    from flexkv.common.config import SWAPoolConfig

    # 1. R2-P0: 8-block compressed L2 node without SWA -> 2-block SWA repair PUT attaches ONLY to block 2!
    for prefix_len in (2, 5):
        swa_cfg = SWAPoolConfig(enabled=True, num_slots=8)
        manager = _make_manager(num_cpu_blocks=32, max_inflight_put_ops=16, max_inflight_put_cpu_ratio=0.8)
        manager.cache_config.swa = swa_cfg
        manager.cache_config.enable_swa_transfer = True
        manager.cpu_cache_engine = cache_engine_mod.CacheEngine(
            device_type=DeviceType.CPU,
            num_total_blocks=32,
            tokens_per_block=1,
            evict_ratio=0.1,
            swa_config=swa_cfg,
        )
        manager.cache_engines[DeviceType.CPU] = manager.cpu_cache_engine
        manager.swa_op_constructor = SWAOpConstructor(manager)
        seq8 = SequenceMeta(np.arange(8, dtype=np.int64), tokens_per_block=1)
        blocks8 = manager.cpu_cache_engine.take(8)
        manager.cpu_cache_engine.insert(seq8, blocks8, is_ready=True)

        g_swa, _, cb_swa, op_cbs, _ = _put(
            manager, 100 + prefix_len, list(range(prefix_len)), gpu_start=7000
        )
        for fn in op_cbs.values():
            fn()
        cb_swa()

        m_exact = manager.cpu_cache_engine.match(
            SequenceMeta(np.arange(prefix_len, dtype=np.int64), tokens_per_block=1)
        )
        m_longer = manager.cpu_cache_engine.match(
            SequenceMeta(np.arange(prefix_len + 2, dtype=np.int64), tokens_per_block=1)
        )
        assert m_exact.swa_hit_blocks == prefix_len
        assert m_longer.swa_hit_blocks == prefix_len

    # 2. R2-P1: Quarantine stays active while A's SDK call is wedged across TTL, and clears on slow healthy success!
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "15")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "0.03")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    entered_a = threading.Event()
    release_a = threading.Event()
    a_sdk_calls = 0

    class _FakeRep:
        def __init__(self, ep):
            self._ep = ep

        def is_memory_replica(self):
            return True

        def get_memory_descriptor(self):
            return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))

    class _Store:
        def batch_get_replica_desc(self, keys):
            return {
                k: [_FakeRep("10.0.0.1:15000" if k.startswith("A") else "10.0.0.2:15000")]
                for k in keys
            }

        def batch_get_into(self, keys, ptrs, sizes):
            nonlocal a_sdk_calls
            del ptrs
            if any(k.startswith("A") for k in keys):
                a_sdk_calls += 1
                entered_a.set()
                release_a.wait(timeout=5.0)
                return list(sizes)
            return list(sizes)

    c = MooncakeStoreClient(MooncakeStoreConfig())
    c._store = _Store()
    t_a = threading.Thread(target=lambda: c.batch_get(["A1"], [1], [64]), daemon=True)
    t_a.start()
    assert entered_a.wait(timeout=1.0)
    time.sleep(0.05)  # Exceeds both suspect_ms (15ms) and quarantine_s (30ms) while A1 is STILL wedged!
    for idx in range(4):
        assert c.batch_get([f"A_extra_{idx}"], [1], [64]) == [False]
        assert c.batch_get([f"B_ok_{idx}"], [1], [64]) == [True]
    # A1 remained the ONLY native SDK call to peer A across multiple TTL expirations!
    assert a_sdk_calls == 1

    # Now let A1 succeed with full byte count -> peer A is unquarantined immediately!
    release_a.set()
    t_a.join(timeout=1.0)
    assert c.batch_get(["A_recovered"], [1], [64]) == [True]
    c.shutdown_get_workers()


def test_oversize_wedged_first_get_does_not_starve_healthy_peer_b_budget(monkeypatch):
    """P1: A single wedged serial GET exceeding _get_max_inflight_bytes must not block healthy Peer B."""
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(64 * 1024))
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "20")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    entered_a = threading.Event()
    release_a = threading.Event()

    class _FakeRep:
        def __init__(self, ep):
            self._ep = ep

        def is_memory_replica(self):
            return True

        def get_memory_descriptor(self):
            return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))

    class _Store:
        def batch_get_replica_desc(self, keys):
            return {
                k: [_FakeRep("10.0.0.1:15000" if k.startswith("A") else "10.0.0.2:15000")]
                for k in keys
            }

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs
            if any(k.startswith("A") for k in keys):
                entered_a.set()
                release_a.wait(timeout=5.0)
                return [-1 for _ in sizes]
            return list(sizes)

    c = MooncakeStoreClient(MooncakeStoreConfig())
    c._store = _Store()

    # First serial GET is 128 KiB (> 64 KiB aggregate byte budget) and hangs on Peer A.
    t_a = threading.Thread(
        target=lambda: c.batch_get(["A_big_0", "A_big_1"], [1, 2], [64 * 1024, 64 * 1024]),
        daemon=True,
    )
    t_a.start()
    assert entered_a.wait(timeout=1.0)

    # While A's 128 KiB GET is still wedged, healthy Peer B reads must succeed cleanly!
    assert c.batch_get(["B_small_0"], [3], [16 * 1024]) == [True]
    assert c.batch_get(["B_small_1"], [4], [16 * 1024]) == [True]

    release_a.set()
    t_a.join(timeout=1.0)
    assert c._inflight_get_bytes == 0
    assert c._escaped_get_bytes == 0
    c.shutdown_get_workers()


def test_mixed_peer_initial_hang_bounds_suspect_probes_and_unblocks_healthy_peer_b(monkeypatch):
    """P1: Mixed [A, B] initial hang caps suspect probes per peer to 1 and runs healthy peers first."""
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", "4")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "20")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    mixed_entered = threading.Event()
    probe_a_entered = threading.Event()
    release_a = threading.Event()
    sdk_call_log: list[list[str]] = []
    log_lock = threading.Lock()

    class _FakeRep:
        def __init__(self, ep):
            self._ep = ep

        def is_memory_replica(self):
            return True

        def get_memory_descriptor(self):
            return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))

    def _peer_for(k: str) -> str:
        if k.startswith("A"):
            return "10.0.0.1:15000"
        if k.startswith("B"):
            return "10.0.0.2:15000"
        return "10.0.0.3:15000"

    class _Store:
        def batch_get_replica_desc(self, keys):
            return {k: [_FakeRep(_peer_for(k))] for k in keys}

        def batch_get_into(self, keys, ptrs, sizes):
            del ptrs
            with log_lock:
                sdk_call_log.append(list(keys))
            if any(k.startswith("A") for k in keys):
                if any(k.startswith("B") for k in keys):
                    mixed_entered.set()
                else:
                    probe_a_entered.set()
                release_a.wait(timeout=5.0)
                return [-1 for _ in sizes]
            return list(sizes)

    c = MooncakeStoreClient(MooncakeStoreConfig())
    c._store = _Store()

    # 1. Initial wedged batch mixes dead Peer A and healthy Peer B -> both become suspect.
    t_mixed = threading.Thread(
        target=lambda: c.batch_get(["A_0", "B_0"], [1, 2], [64, 64]),
        daemon=True,
    )
    t_mixed.start()
    assert mixed_entered.wait(timeout=1.0)
    time.sleep(0.03)

    # 2. First follow-up [A_1, C_1] has suspect A BEFORE known-healthy C:
    #    healthy C must execute BEFORE suspect A is probed!
    t_probe = threading.Thread(
        target=lambda: c.batch_get(["A_1", "C_1"], [3, 4], [64, 64]),
        daemon=True,
    )
    t_probe.start()
    assert probe_a_entered.wait(timeout=1.0)
    with log_lock:
        c_idx = next(i for i, ks in enumerate(sdk_call_log) if ks == ["C_1"])
        a_probe_idx = next(i for i, ks in enumerate(sdk_call_log) if ks == ["A_1"])
    assert c_idx < a_probe_idx, f"Healthy peer C must run before suspect peer A: {sdk_call_log}"

    # 3. Concurrent follow-ups [A_k, B_k] while A_1 probe is wedged must NOT send more probes to A,
    #    and must succeed on healthy Peer B and clear B from _suspect_peers!
    assert c.batch_get(["A_2", "B_2"], [5, 6], [64, 64]) == [False, True]
    assert c.batch_get(["A_3", "B_3"], [7, 8], [64, 64]) == [False, True]

    with log_lock:
        a_calls = [ks for ks in sdk_call_log if any(k.startswith("A") for k in ks)]
    # Only the initial mixed batch [A_0, B_0] and 1 single-peer disambiguation probe [A_1] ever hit A!
    assert len(a_calls) == 2, f"Expected at most 2 calls touching A, got {a_calls}"
    assert "10.0.0.2" not in c._suspect_peers
    assert "10.0.0.1" in c._quarantined_peers

    release_a.set()
    t_mixed.join(timeout=1.0)
    t_probe.join(timeout=1.0)
    assert not c._suspect_probing_peers
    c.shutdown_get_workers()


def test_multi_replica_keys_touching_suspect_peer_do_not_bypass_probe_cap(monkeypatch):
    """MR !43 P1: Multi-replica keys containing a suspect peer must be skipped in fault mode."""
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", "4")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "20")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "5")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    mixed_entered = threading.Event()
    release_a = threading.Event()
    multi_sdk_calls = 0

    class _FakeRep:
        def __init__(self, ep):
            self._ep = ep

        def is_memory_replica(self):
            return True

        def get_memory_descriptor(self):
            return SimpleNamespace(buffer_descriptor=SimpleNamespace(transport_endpoint=self._ep))

    class _Store:
        def batch_get_replica_desc(self, keys):
            out = {}
            for k in keys:
                if k.startswith("M"):
                    out[k] = [_FakeRep("10.0.0.1:15000"), _FakeRep("10.0.0.2:15000")]
                elif k.startswith("A"):
                    out[k] = [_FakeRep("10.0.0.1:15000")]
                elif k.startswith("B"):
                    out[k] = [_FakeRep("10.0.0.2:15000")]
                else:
                    out[k] = [_FakeRep("10.0.0.3:15000")]
            return out

        def batch_get_into(self, keys, ptrs, sizes):
            nonlocal multi_sdk_calls
            del ptrs
            if any(k.startswith("M") for k in keys):
                multi_sdk_calls += 1
                release_a.wait(timeout=5.0)
                return [-1 for _ in sizes]
            if any(k.startswith("A") for k in keys):
                mixed_entered.set()
                release_a.wait(timeout=5.0)
                return [-1 for _ in sizes]
            return list(sizes)

    c = MooncakeStoreClient(MooncakeStoreConfig())
    c._store = _Store()

    t_mixed = threading.Thread(
        target=lambda: c.batch_get(["A_0", "B_0"], [1, 2], [64, 64]),
        daemon=True,
    )
    t_mixed.start()
    assert mixed_entered.wait(timeout=1.0)
    time.sleep(0.03)

    # 4 multi-replica GETs touching suspect peers [A, B] must skip safely instead of wedging lanes.
    for i in range(4):
        assert c.batch_get([f"M_{i}"], [10 + i], [64]) == [False]
    assert multi_sdk_calls == 0
    # Third healthy peer C still succeeds immediately!
    assert c.batch_get(["C_ok"], [20], [64]) == [True]

    release_a.set()
    t_mixed.join(timeout=1.0)
    c.shutdown_get_workers()


@pytest.mark.parametrize("bootstrap", [False, True])
def test_planner_adopts_late_completed_metadata_client_after_init_timeout(monkeypatch, bootstrap):
    """MR !41 P1: A metadata client that finishes setup after timeout must be adopted on next query."""
    from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext
    import flexkv.external.mooncake_store_utils as mc_mod
    import numpy as np

    init_calls = 0
    exists_calls = 0

    class _SlowQueryClient:
        def __init__(self, config, query_only=True):
            nonlocal init_calls
            del config, query_only
            init_calls += 1
            time.sleep(0.06)

        def batch_exists_impl(self, keys):
            nonlocal exists_calls
            exists_calls += 1
            return [1] * len(keys)

    monkeypatch.setattr(mc_mod, "MooncakeStoreClient", _SlowQueryClient)
    monkeypatch.setattr(
        mc_mod.MooncakeStoreConfig,
        "from_file",
        classmethod(lambda cls, *_a, **_kw: SimpleNamespace()),
    )

    remote_stub = SimpleNamespace(
        _metadata_timeout_s=0.02,
        _build_pool_key=lambda h, _kind: f"k_{h}",
    )
    planner = object.__new__(MooncakeChunkPlanner)
    planner.block_size = 16
    planner.cache = SimpleNamespace(remote_cache_engine=remote_stub)
    planner.engine = SimpleNamespace(cache_config=SimpleNamespace())
    planner._bootstrap_workers = 1
    planner._bootstrap_client_local = threading.local()
    planner._bootstrap_clients_lock = threading.Lock()
    planner._bootstrap_clients = []
    planner._bootstrap_query_client = None
    planner._query_client = None
    planner._client_setup_guards = {}
    planner._bootstrap_executor = SimpleNamespace(shutdown=lambda **_kw: None)
    planner.executor = SimpleNamespace(shutdown=lambda **_kw: None)

    def _make_ctx():
        ctx = object.__new__(PrefetchContext)
        ctx.cancel_query = threading.Event()
        ctx.sequence = None
        ctx.bootstrap_prefix = None
        ctx.tokens = np.arange(32, dtype=np.int64)
        ctx.namespace = ["ns"]
        ctx.bootstrap = bootstrap
        ctx.swa_aware = False
        ctx.confirmed_cover_tokens = 0
        ctx.checkpoints = ()
        ctx.query_lock = threading.Lock()
        ctx.query_snapshot = None
        return ctx

    try:
        # 1st query times out at 20ms while _SlowQueryClient takes 60ms.
        _, matched_1 = planner._query(_make_ctx())
        assert matched_1 == 0
        assert init_calls == 1
        assert exists_calls == 0

        # Wait for background init to finish; 2nd & 3rd queries must adopt it without re-creating!
        time.sleep(0.08)
        _, matched_2 = planner._query(_make_ctx())
        _, matched_3 = planner._query(_make_ctx())
        assert matched_2 == 2
        assert matched_3 == 2
        assert init_calls == 1
        assert exists_calls == 2
    finally:
        planner.shutdown()
