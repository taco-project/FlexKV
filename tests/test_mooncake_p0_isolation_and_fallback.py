"""P0 regressions: Mooncake R/W worker isolation, early D2H L2 publish, and Master STW metadata guard."""

from __future__ import annotations

import ctypes
from importlib import import_module
from importlib.util import find_spec
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from flexkv.common.transfer import DeviceType, TransferOp, TransferType, WorkerKey
from flexkv.common.type import MatchResultAccel
from flexkv.external.mooncake_store_keys import PoolKind
from tests.flexkv_cpu_test_support import Hasher, NativeOnly, gen_hashes, load_control_plane


def _import_native_dependent_modules():
    """Load Python cache/transfer control plane on CPU-only hosts without native c_ext."""
    load_control_plane()
    if find_spec("flexkv.c_ext") is not None:
        return (
            import_module("flexkv.cache.cache_engine"),
            import_module("flexkv.transfer.transfer_engine"),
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
            match_result_cls = import_module("flexkv.cache.radixtree").MatchResult
            seq_meta_cls = import_module("flexkv.common.block").SequenceMeta
            mc_engine_cls = import_module("flexkv.external.mooncake_store_utils").MooncakeStoreCacheEngine
        import_module("flexkv").c_ext = shim
    finally:
        if had_c_ext:
            sys.modules["flexkv.c_ext"] = old_c_ext
        else:
            sys.modules.pop("flexkv.c_ext", None)
    return cache_mod, te_mod, match_result_cls, seq_meta_cls, mc_engine_cls


(
    cache_engine_mod,
    transfer_engine_mod,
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
        self.tail_status = False

    def match(self, sequence_meta):
        self.match_calls += 1
        if self.remote_unavailable:
            return MatchResultAccel(
                matched_pos="global",
                remote_unavailable=True,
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


def _make_manager(
    *,
    remote_hit: int = 0,
    num_cpu_blocks: int = 32,
    max_inflight_put_ops: int = 32,
    max_inflight_put_cpu_ratio: float = 0.5,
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
    manager._inflight_mooncake_put_ops = 0
    manager._inflight_mooncake_put_cpu_blocks = 0
    manager._mooncake_max_inflight_put_ops = max_inflight_put_ops
    manager._mooncake_max_inflight_put_cpu_ratio = max_inflight_put_cpu_ratio
    manager.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=True,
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
# P0-1a: Separate Mooncake read/write worker processes in TransferEngine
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

    def fake_gpucpu_worker(**kwargs):
        del kwargs
        return SimpleNamespace(
            worker_id=1,
            ready_event=SimpleNamespace(wait=lambda timeout=None: True),
            process=SimpleNamespace(is_alive=lambda: True, pid=1),
        )

    monkeypatch.setattr(
        transfer_engine_mod.MooncakeStoreTransferWorker, "create_worker", fake_mooncake_worker
    )
    monkeypatch.setattr(
        transfer_engine_mod.GPUCPUTransferWorker, "create_worker", fake_gpucpu_worker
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
    swa_cpu_handle = SimpleNamespace(
        get_worker_tensor=lambda: "swa_cpu_tensor",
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
    te._swa_cpu_handle = swa_cpu_handle
    te._swa_ssd_handle = None
    te._swa_remote_handle = None
    te._swa_layer_groups = None
    te._swa_gpu_blocks_per_group = None
    te._swa_gpu_layouts_per_group = None
    te._compressors = {"gpu_cpu": None, "gpu_cpu_tp": None, "cpu_ssd": None}
    te._scheduler_loop = lambda: None

    fake_thread = SimpleNamespace(start=Mock())
    monkeypatch.setattr(transfer_engine_mod.threading, "Thread", lambda target: fake_thread)

    te._init_workers()

    kv_write = te._worker_map[TransferType.H2REMOTE]
    kv_read = te._worker_map[TransferType.REMOTE2H]
    swa_write = te._swa_worker_map[TransferType.H2REMOTE]
    swa_read = te._swa_worker_map[TransferType.REMOTE2H]

    if isolate == "1":
        assert kv_write is not kv_read
        assert swa_write is not swa_read
        assert kv_write.kwargs.get("pool_kind") == PoolKind.KV
        assert "override_global_segment_size" not in kv_write.kwargs
        assert kv_read.kwargs.get("pool_kind") == PoolKind.KV
        assert kv_read.kwargs.get("override_global_segment_size") == 0
        assert swa_write.kwargs.get("override_global_segment_size") == 0
        assert swa_read.kwargs.get("override_global_segment_size") == 0
    else:
        assert kv_write is kv_read
        assert swa_write is swa_read


# ---------------------------------------------------------------------------
# P0-1b: Early CPU L2 publication upon D2H completion while H2REMOTE hangs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail_outcome", ["complete", "abort"])
def test_put_publishes_cpu_l2_on_d2h_before_hung_h2remote_drains(tail_outcome):
    manager = _make_manager()
    seq = SequenceMeta(np.asarray([10, 20, 30], dtype=np.int64), tokens_per_block=1)

    graph, _, callback, op_callbacks, _ = _put(manager, 1, [10, 20, 30])
    d2h = _ops_of_type(graph, TransferType.D2H)[0]
    h2remote = _ops_of_type(graph, TransferType.H2REMOTE)[0]
    assert d2h.op_id in op_callbacks
    assert h2remote.op_id not in op_callbacks

    # Before D2H finishes, nothing is published in CPU L2.
    assert manager.cpu_cache_engine.match(seq).num_ready_matched_blocks == 0

    # D2H finishes in ~1ms while H2REMOTE remains stuck on a dead Decode node.
    op_callbacks[d2h.op_id]()

    # Subsequent multi-turn requests immediately hit local CPU L2!
    matched = manager.cpu_cache_engine.match(seq)
    assert matched.num_ready_matched_blocks == 3
    np.testing.assert_array_equal(matched.physical_blocks, d2h.dst_block_ids)
    # Inserted node stays locked while H2REMOTE still reads its blocks via RDMA.
    assert matched.last_node.lock_cnt == 1
    assert manager._inflight_mooncake_put_ops == 1

    # Once H2REMOTE eventually drains (success or failure), locks release cleanly
    # and the published CPU L2 entry survives for normal reuse/eviction.
    if tail_outcome == "complete":
        callback()
    else:
        callback.abort()

    matched_after = manager.cpu_cache_engine.match(seq)
    assert matched_after.num_ready_matched_blocks == 3
    assert matched_after.last_node.lock_cnt == 0
    assert manager._inflight_mooncake_put_ops == 0
    assert manager._inflight_mooncake_put_cpu_blocks == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3


def test_duplicate_early_d2h_quarantines_loser_buffers_until_h2remote_drains():
    manager = _make_manager()
    seq = SequenceMeta(np.asarray([1, 2, 3], dtype=np.int64), tokens_per_block=1)

    g1, _, cb1, op_cb1, _ = _put(manager, 1, [1, 2, 3], gpu_start=100)
    g2, _, cb2, op_cb2, _ = _put(manager, 2, [1, 2, 3], gpu_start=200)
    d2h_1 = _ops_of_type(g1, TransferType.D2H)[0]
    d2h_2 = _ops_of_type(g2, TransferType.D2H)[0]
    blocks_1 = d2h_1.dst_block_ids.copy()
    blocks_2 = d2h_2.dst_block_ids.copy()

    # Request 2's D2H finishes first and wins publication; Request 1's D2H finishes
    # second while BOTH H2REMOTE tails are still reading blocks_1 and blocks_2!
    op_cb2[d2h_2.op_id]()
    op_cb1[d2h_1.op_id]()

    # Loser's physical blocks MUST remain quarantined (not free!) until g1's H2REMOTE drains.
    assert not manager.cpu_cache_engine.mempool._free_mask[blocks_1].any()
    assert not manager.cpu_cache_engine.mempool._free_mask[blocks_2].any()
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 6

    # Request 1's H2REMOTE fails/aborts -> quarantined blocks_1 are now safely recycled.
    cb1.abort()
    assert manager.cpu_cache_engine.mempool._free_mask[blocks_1].all()
    assert not manager.cpu_cache_engine.mempool._free_mask[blocks_2].any()

    # Request 2's H2REMOTE completes -> winner stays cached and unlocked.
    cb2()
    matched = manager.cpu_cache_engine.match(seq)
    assert matched.num_ready_matched_blocks == 3
    np.testing.assert_array_equal(matched.physical_blocks, blocks_2)
    assert matched.last_node.lock_cnt == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3


def test_put_early_d2h_waits_for_both_full_and_swa_d2h_and_pins_swa():
    manager = _make_manager()
    freed_swa = []
    manager.cpu_cache_engine._alloc_swa_slot = Mock(return_value=4)
    manager.cpu_cache_engine._free_swa_slot = lambda slot: freed_swa.append(int(slot))

    def swa_chain(graph, **kwargs):
        del kwargs
        d2h = TransferOp(
            graph_id=graph.graph_id,
            transfer_type=TransferType.D2H,
            src_block_ids=np.array([0], dtype=np.int64),
            dst_block_ids=np.array([4], dtype=np.int64),
            is_swa=True,
        )
        remote = TransferOp(
            graph_id=graph.graph_id,
            transfer_type=TransferType.H2REMOTE,
            src_block_ids=np.array([4], dtype=np.int64),
            dst_block_ids=np.array([0], dtype=np.int64),
            is_swa=True,
        )
        graph.add_transfer_op(d2h)
        graph.add_transfer_op(remote)
        graph.add_dependency(remote.op_id, d2h.op_id)
        return SimpleNamespace(
            d2h_id=d2h.op_id, h2disk_id=None, h2remote_id=remote.op_id
        )

    manager.swa_op_constructor = SimpleNamespace(enabled=True, build_put_chain=swa_chain)
    seq = SequenceMeta(np.asarray([7, 8], dtype=np.int64), tokens_per_block=1)

    graph, _, callback, op_callbacks, _ = _put(manager, 1, [7, 8])
    full_d2h = _ops_of_type(graph, TransferType.D2H, is_swa=False)[0]
    swa_d2h = _ops_of_type(graph, TransferType.D2H, is_swa=True)[0]

    # Full D2H alone must wait for SWA D2H before publishing joint CPU state.
    op_callbacks[full_d2h.op_id]()
    assert manager.cpu_cache_engine.match(seq).num_ready_matched_blocks == 0

    # Once SWA D2H completes, both Full and SWA are published and pinned against eviction.
    op_callbacks[swa_d2h.op_id]()
    matched = manager.cpu_cache_engine.match(seq)
    assert matched.num_ready_matched_blocks == 2
    assert matched.last_node.has_swa()
    assert matched.last_node.swa_host_slot == 4
    assert matched.last_node.lock_cnt == 1
    assert matched.last_node.swa_lock_ref == 1

    callback()
    assert matched.last_node.lock_cnt == 0
    assert matched.last_node.swa_lock_ref == 0
    assert freed_swa == []


# ---------------------------------------------------------------------------
# P0-1c: Bounded in-flight H2REMOTE write-through sheds L3 under congestion
# ---------------------------------------------------------------------------


def test_congested_mooncake_put_lane_sheds_h2remote_while_keeping_cpu_l2_alive():
    manager = _make_manager(max_inflight_put_ops=2)

    g1, _, cb1, op_cb1, _ = _put(manager, 1, [1, 2], gpu_start=100)
    g2, _, cb2, op_cb2, _ = _put(manager, 2, [3, 4], gpu_start=200)
    assert len(_ops_of_type(g1, TransferType.H2REMOTE)) == 1
    assert len(_ops_of_type(g2, TransferType.H2REMOTE)) == 1
    assert manager.remote_cache_engine.match_calls == 2
    assert manager._inflight_mooncake_put_ops == 2

    # 3rd PUT arrives while the 2 H2REMOTE graphs are stuck: sheds H2REMOTE AND
    # skips remote.match() completely, executing pure D2H -> CPU L2!
    g3, _, cb3, _, _ = _put(manager, 3, [5, 6], gpu_start=300)
    assert len(_ops_of_type(g3, TransferType.D2H)) == 1
    assert len(_ops_of_type(g3, TransferType.H2REMOTE)) == 0
    assert manager.remote_cache_engine.match_calls == 2
    assert manager._inflight_mooncake_put_ops == 2
    cb3()
    assert (
        manager.cpu_cache_engine.match(
            SequenceMeta(np.asarray([5, 6], dtype=np.int64), tokens_per_block=1)
        ).num_ready_matched_blocks
        == 2
    )

    # Once one stuck H2REMOTE drains, H2REMOTE write-through automatically resumes!
    op_cb1[_ops_of_type(g1, TransferType.D2H)[0].op_id]()
    cb1()
    assert manager._inflight_mooncake_put_ops == 1

    g4, _, cb4, op_cb4, _ = _put(manager, 4, [7, 8], gpu_start=400)
    assert len(_ops_of_type(g4, TransferType.H2REMOTE)) == 1
    assert manager.remote_cache_engine.match_calls == 3

    op_cb2[_ops_of_type(g2, TransferType.D2H)[0].op_id]()
    cb2()
    op_cb4[_ops_of_type(g4, TransferType.D2H)[0].op_id]()
    cb4()
    assert manager._inflight_mooncake_put_ops == 0
    assert manager._inflight_mooncake_put_cpu_blocks == 0


# ---------------------------------------------------------------------------
# P0-2: Bounded metadata RPC timeout + 0ms busy-bypass + L2-only PUT fallback
# ---------------------------------------------------------------------------


def test_mooncake_metadata_timeout_fast_bypasses_master_stw_and_recovers():
    entered = threading.Event()
    release_stw = threading.Event()
    rpc_calls = 0

    class _StallableClient:
        def batch_exists(self, keys):
            nonlocal rpc_calls
            rpc_calls += 1
            if not release_stw.is_set():
                entered.set()
                release_stw.wait(timeout=5.0)
                return 0
            return len(keys)

    engine = object.__new__(MooncakeStoreCacheEngine)
    engine.tokens_per_block = 1
    engine.pp_rank = 0
    engine.pp_size = 1
    engine.node_layer_start = 0
    engine.node_layer_end = 0
    engine.total_layers = 0
    engine._swa_enabled = False
    engine._metadata_timeout_s = 0.04  # 40ms timeout
    engine._meta_guard_lock = threading.Lock()
    engine._meta_lanes = {}
    engine._meta_closing = False
    engine.mooncake_store_client = _StallableClient()

    seq = SequenceMeta(np.asarray([11, 12, 13], dtype=np.int64), tokens_per_block=1)
    try:
        # 1st call hits Master STW and times out after ~40ms instead of hanging 65.8s.
        t0 = time.monotonic()
        first = engine.match(seq)
        first_elapsed = time.monotonic() - t0
        assert entered.is_set()
        assert first.remote_unavailable is True
        assert first.num_matched_blocks == 0
        assert first_elapsed < 0.5
        assert rpc_calls == 1

        # Subsequent calls while the 1st RPC is STILL hung bypass in ~0ms without queueing!
        t1 = time.monotonic()
        for _ in range(5):
            bypassed = engine.match(seq)
            assert bypassed.remote_unavailable is True
        bypass_elapsed = time.monotonic() - t1
        assert bypass_elapsed < 0.03
        assert rpc_calls == 1  # Never called the busy client concurrently!

        # End Master STW: once the stuck RPC drains, normal L3 matching resumes automatically.
        release_stw.set()
        deadline = time.monotonic() + 1.0
        recovered = None
        while time.monotonic() < deadline:
            candidate = engine.match(seq)
            if not candidate.remote_unavailable:
                recovered = candidate
                break
            time.sleep(0.005)
        assert recovered is not None
        assert recovered.num_matched_blocks == 3
        assert recovered.kv_matched_blocks == 3
    finally:
        release_stw.set()
        engine.stop()


def test_put_falls_back_to_local_l2_when_remote_metadata_is_unavailable():
    manager = _make_manager()
    manager.remote_cache_engine.remote_unavailable = True
    manager.remote_cache_engine.swa_enabled = True

    # Remote metadata timed out during Master STW -> PUT skips H2REMOTE and
    # writes exclusively to local CPU L2.
    graph, _, callback, _, _ = _put(manager, 1, [21, 22, 23])
    assert len(_ops_of_type(graph, TransferType.D2H)) == 1
    assert len(_ops_of_type(graph, TransferType.H2REMOTE)) == 0
    callback()

    seq = SequenceMeta(np.asarray([21, 22, 23], dtype=np.int64), tokens_per_block=1)
    assert manager.cpu_cache_engine.match(seq).num_ready_matched_blocks == 3

    # A second PUT for the already-resident L2 prefix while Master is still in STW
    # returns an empty plan instead of hanging or attempting remote SWA repair.
    empty_graph, _, _, _, _ = _put(manager, 2, [21, 22, 23])
    assert empty_graph.num_ops == 0
