"""Unit tests for FlexKV HA PR 2: core correctness, IPC safety, and resource leaks.

Covers:
- P0-6a: Idempotent SWA read reservation release (prevents double-release / UAF)
- P0-6b: Guard KVTaskManager._mark_completed against non-deferred callbacks on failed tasks
- P0-5: KVServer error replies, KVDPClient RPC dispatch, timeout and close(),
        UnregisterDPClient unlaunched task cleanup, and safe client re-registration
- P1-1: take() try/finally unlock, RadixTreeIndex unready interior node rollback/eviction,
        KVTaskEngine.shutdown() try/finally subprocess cleanup, and abandoned unlaunched task TTL reaping
"""

import ctypes
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import zmq


# Allow running on macOS/CPU-only environments without compiled flexkv.c_ext or libcudart.so.
if "flexkv.c_ext" not in sys.modules and find_spec("flexkv.c_ext") is None:
    from tests.flexkv_cpu_test_support import Hasher, NativeOnly, gen_hashes

    _orig_cdll = ctypes.CDLL

    def _patched_cdll(name, *args, **kwargs):
        if name == "libc.so.6":
            return _orig_cdll(None, *args, **kwargs)
        if name in ("libcudart.so", "libamdhip64.so"):
            return object()
        return _orig_cdll(name, *args, **kwargs)

    _shim = ModuleType("flexkv.c_ext")
    _shim.Hasher = Hasher
    _shim.gen_hashes = gen_hashes
    _shim.get_hash_size = lambda: 16
    for _name in (
        "CRadixNode",
        "CRadixTreeIndex",
        "CMatchResult",
        "transfer_kv_blocks",
        "transfer_kv_blocks_ssd",
        "TPTransferThreadGroup",
        "LayerwiseTransferGroup",
    ):
        setattr(_shim, _name, NativeOnly)
    try:
        sys.modules["flexkv.c_ext"] = _shim
        ctypes.CDLL = _patched_cdll
        import flexkv as _flexkv_pkg

        _flexkv_pkg.c_ext = _shim
        import flexkv.common.memory_handle  # noqa: F401
        import flexkv.storage.allocator  # noqa: F401
        import flexkv.cache.cache_engine  # noqa: F401
        import flexkv.cache.hie_cache_engine  # noqa: F401
        import flexkv.cache.radixtree  # noqa: F401
        import flexkv.kvtask  # noqa: F401
        import flexkv.server.client  # noqa: F401
        import flexkv.server.server  # noqa: F401
    finally:
        ctypes.CDLL = _orig_cdll
        sys.modules.pop("flexkv.c_ext", None)

from flexkv.cache.cache_engine import (
    CacheEngine,
    CacheEngineAccel,
    GlobalCacheEngine,
    SWAReadReservation,
    SWAReadSource,
)
from flexkv.cache.hie_cache_engine import HierarchyLRCacheEngine
from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig, SWAPoolConfig
from flexkv.common.request import KVLaunchPreDispatchError, KVResponse, KVResponseStatus
from flexkv.common.transfer import CompletedOp, DeviceType, TransferOpGraph, TransferType
from flexkv.kvmanager import KVManager
from flexkv.kvtask import KVTask, KVTaskEngine, KVTaskManager, TaskStatus, TaskType
from flexkv.prefetch.handoff import HandoffRuntime
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.server.client import KVDPClient, _get_server_rpc_timeout_ms
from flexkv.server.request import (
    CancelTaskRequest,
    DP_TASK_SEQUENCE_BITS,
    GetMatchRequest,
    GetRequest,
    PutRequest,
    LaunchTaskRequest,
    IsReadyRequest,
    PutMatchRequest, PutMatchBatchRequest,
    RegisterDPClientRequest,
    Response,
    ShutdownRequest,
    StartRequest,
    TryWaitRequest,
    UnregisterDPClientRequest,
    WaitRequest,
)
from flexkv.server.server import ClientManager, KVServer

pytestmark = pytest.mark.unit

TPB = 16


def _tokens(num_blocks: int, seed: int, tpb: int = TPB) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 50000, num_blocks * tpb, dtype=np.int64)


def _seq(tokens: np.ndarray, tpb: int = TPB) -> SequenceMeta:
    return SequenceMeta(token_ids=tokens, tokens_per_block=tpb)


def _make_global_engine(
    monkeypatch,
    tmp_path,
    *,
    num_cpu_blocks: int = 64,
    num_ssd_blocks: int = 128,
    enable_ssd: bool = True,
    swa_enabled: bool = False,
) -> GlobalCacheEngine:
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    swa_cfg = (
        SWAPoolConfig(
            enabled=True,
            num_slots=8,
            num_ssd_slots=16 if enable_ssd else 0,
            tokens_per_block=TPB,
            pin_memory=False,
        )
        if swa_enabled
        else None
    )
    model_cfg = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    cache_cfg = CacheConfig(
        tokens_per_block=TPB,
        enable_cpu=True,
        enable_ssd=enable_ssd,
        num_cpu_blocks=num_cpu_blocks,
        num_ssd_blocks=num_ssd_blocks,
        ssd_cache_dir=str(tmp_path / "ssd"),
        swa=swa_cfg,
        enable_swa_transfer=swa_enabled,
    )
    return GlobalCacheEngine(cache_cfg, model_cfg)


def _make_task_manager(cache_engine: GlobalCacheEngine) -> KVTaskManager:
    manager = KVTaskManager.__new__(KVTaskManager)
    manager.cache_engine = cache_engine
    manager.cache_config = cache_engine.cache_config
    manager.tasks = {}
    manager.prefetch_tasks = {}
    manager._gen_prefetch_key = lambda token_ids, namespace: (tuple(token_ids.tolist()), tuple(namespace or ()))
    manager.graph_to_task = {}
    manager._terminal_tasks = OrderedDict()
    manager._unlaunched_task_ttl_s = 300.0
    manager.transfer_handles = []
    manager.required_completed_count = 1
    manager.uncompleted_ops = {}
    manager.uncompleted_op_results = {}
    manager.uncompleted_graphs = {}
    manager.max_inflight_prefetches = 0
    return manager


# ==========================================================================
# P0-6a: SWA Read Reservation Idempotent Release (No Double-Release / UAF)
# ==========================================================================


def test_swa_read_reservation_double_release_preserves_concurrent_pin_and_staging_slot(
    monkeypatch, tmp_path
):
    engine = _make_global_engine(monkeypatch, tmp_path, swa_enabled=True)
    cpu = engine.cpu_cache_engine
    ssd = engine.ssd_cache_engine
    assert cpu.swa_enabled and ssd.swa_enabled

    # Mount a node with SWA on SSD only (so GET allocates a CPU staging slot).
    toks = _tokens(4, seed=101)
    ssd_blocks = ssd.take(4)
    ssd_node = ssd.insert(_seq(toks), ssd_blocks, is_ready=True)
    ssd_swa_slot = ssd._alloc_swa_slot()
    assert ssd_swa_slot >= 0
    ssd.index.set_swa(ssd_node, ssd_swa_slot)

    # Plan a GET (swa_aware=True) from SSD -> reserves SSD SWA pin + CPU staging slot.
    mask = np.ones_like(toks, dtype=np.bool_)
    slots = np.arange(toks.size, dtype=np.int64)
    graph, return_mask, callback, op_callbacks, _end_op = engine.get(
        request_id=1,
        token_ids=toks,
        token_mask=mask,
        slot_mapping=slots,
        dp_client_id=0,
        swa_aware=True,
    )
    assert return_mask.any()
    swa_reservation: SWAReadReservation = callback._abort.keywords["swa_reservation"]
    assert swa_reservation is not None
    assert swa_reservation.released is False
    assert swa_reservation.staging_slot >= 0
    assert ssd_node.swa_lock_ref == 1

    staging_slot_req1 = swa_reservation.staging_slot
    lock_before_swa_done = ssd_node.lock_cnt

    # 1) SWA H2D completes first -> releases req1's SWA pin and CPU staging slot.
    op_callbacks[swa_reservation.h2d_id]()
    assert swa_reservation.released is True
    assert ssd_node.swa_lock_ref == 0
    assert ssd_node.lock_cnt == lock_before_swa_done - 1

    # 2) Concurrent req2 pins the SAME SSD node and allocates a CPU staging slot
    #    (reusing staging_slot_req1 from the free list).
    ssd._pin_swa_node(ssd_node)
    reallocated_slot = cpu._alloc_swa_slot()
    assert reallocated_slot >= 0
    # Force checking whether staging_slot_req1 is free or allocated.
    # If LIFO/FIFO returned a different slot, allocate until we hold staging_slot_req1.
    held_slots = [reallocated_slot]
    while staging_slot_req1 not in held_slots:
        nxt = cpu._alloc_swa_slot()
        assert nxt >= 0
        held_slots.append(nxt)
    free_before_abort = cpu.swa_pool.num_free
    lock_before_abort = ssd_node.lock_cnt
    swa_ref_before_abort = ssd_node.swa_lock_ref
    assert swa_ref_before_abort == 1

    # 3) Full H2D subsequently fails -> _abort_transfer_plan calls _release_swa_read_reservation.
    #    Must be a safe no-op for the already-released SWA reservation!
    callback.abort()

    assert ssd_node.swa_lock_ref == swa_ref_before_abort
    # Full-plan lock on ssd_node is dropped by node_to_unlock (1), NOT by SWA double-release.
    assert ssd_node.lock_cnt == lock_before_abort - 1
    assert cpu.swa_pool.num_free == free_before_abort

    # Cleanup req2's pin and held slots cleanly.
    ssd_node.dec_swa_lock_ref()
    ssd.unlock(ssd_node)
    for slot in held_slots:
        cpu._free_swa_slot(slot)
    assert ssd_node.lock_cnt == 0
    assert ssd_node.swa_lock_ref == 0


def test_swa_read_reservation_abort_before_op_callback_makes_late_callback_noop(
    monkeypatch, tmp_path
):
    engine = _make_global_engine(monkeypatch, tmp_path, swa_enabled=True)
    cpu = engine.cpu_cache_engine

    toks = _tokens(3, seed=102)
    cpu_blocks = cpu.take(3)
    cpu_node = cpu.insert(_seq(toks), cpu_blocks, is_ready=True)
    swa_slot = cpu._alloc_swa_slot()
    cpu.index.set_swa(cpu_node, swa_slot)

    mask = np.ones_like(toks, dtype=np.bool_)
    slots = np.arange(toks.size, dtype=np.int64)
    _graph, _rmask, callback, op_callbacks, _end_op = engine.get(
        request_id=2,
        token_ids=toks,
        token_mask=mask,
        slot_mapping=slots,
        dp_client_id=0,
        swa_aware=True,
    )
    swa_reservation = callback._abort.keywords["swa_reservation"]
    assert swa_reservation is not None
    assert cpu_node.swa_lock_ref == 1

    # Abort first (e.g., cancelled before launch).
    callback.abort()
    assert swa_reservation.released is True
    assert cpu_node.swa_lock_ref == 0
    assert cpu_node.lock_cnt == 0

    # Another request pins cpu_node, then a stray late callback fires.
    cpu._pin_swa_node(cpu_node)
    op_callbacks[swa_reservation.h2d_id]()
    assert cpu_node.swa_lock_ref == 1
    assert cpu_node.lock_cnt == 1

    cpu_node.dec_swa_lock_ref()
    cpu.unlock(cpu_node)


# ==========================================================================
# P0-6b: Guard _mark_completed Against Running Non-Deferred Callbacks on Failure
# ==========================================================================


def test_mark_completed_aborts_non_deferred_put_when_op_callback_fails(
    monkeypatch, tmp_path
):
    engine = _make_global_engine(monkeypatch, tmp_path, enable_ssd=True)
    manager = _make_task_manager(engine)
    cpu = engine.cpu_cache_engine
    ssd = engine.ssd_cache_engine
    cpu_free_before = cpu.mempool.num_free_blocks
    ssd_free_before = ssd.mempool.num_free_blocks

    toks = _tokens(4, seed=201)
    mask = np.ones_like(toks, dtype=np.bool_)
    slots = np.arange(toks.size, dtype=np.int64)
    manager.create_put_task(
        task_id=10,
        token_ids=toks,
        slot_mapping=slots,
        dp_client_id=0,
        token_mask=mask,
    )
    task = manager.tasks[10]
    task.status = TaskStatus.RUNNING
    assert cpu.mempool.num_free_blocks < cpu_free_before
    assert ssd.mempool.num_free_blocks < ssd_free_before

    # Inject an exception into one of the op callbacks -> sets task.transfer_failed=True.
    first_op_id = next(iter(task.op_callback_dict.keys()))
    task.op_callback_dict[first_op_id] = Mock(side_effect=RuntimeError("op callback boom"))

    manager._get_completed_ops = lambda _timeout: [
        CompletedOp(graph_id=task.graph.graph_id, op_id=first_op_id),
        CompletedOp.completed_graph(task.graph.graph_id),
    ]
    manager._update_tasks(timeout=0)

    assert task.transfer_failed is True
    assert task.status == TaskStatus.FAILED
    # Unwritten blocks must NOT be marked ready; they must be rolled back & recycled.
    assert cpu.index.total_ready_blocks() == 0
    assert cpu.index.total_unready_blocks() == 0
    assert ssd.index.total_ready_blocks() == 0
    assert ssd.index.total_unready_blocks() == 0
    assert cpu.mempool.num_free_blocks == cpu_free_before
    assert ssd.mempool.num_free_blocks == ssd_free_before


def test_mark_completed_skips_plain_callable_on_transfer_failed():
    called = []
    graph = TransferOpGraph.create_empty_graph()
    task = KVTask(
        task_id=11,
        task_type=TaskType.GET,
        task_end_op_id=-1,
        task_end_op_finished=False,
        status=TaskStatus.RUNNING,
        token_ids=np.zeros(TPB, dtype=np.int64),
        slot_mapping=np.zeros(TPB, dtype=np.int64),
        token_mask=np.ones(TPB, dtype=np.bool_),
        graph=graph,
        return_mask=np.ones(TPB, dtype=np.bool_),
        callback=lambda: called.append("ran"),
        op_callback_dict={},
        transfer_failed=True,
    )
    manager = KVTaskManager.__new__(KVTaskManager)
    manager.tasks = {11: task}
    manager.graph_to_task = {graph.graph_id: 11}
    manager.prefetch_tasks = {}
    manager._terminal_tasks = OrderedDict()

    manager._mark_completed(11)

    assert called == []
    assert task.status == TaskStatus.FAILED


def test_mark_completed_runs_deferred_remote2h_partial_commit_on_transfer_failed(
    monkeypatch, tmp_path
):
    """Deferred REMOTE2H must still commit valid prefix and recycle failed tail."""
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    cpu = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    global_eng = object.__new__(GlobalCacheEngine)
    global_eng._cache_tree_lock = threading.RLock()
    global_eng._metrics_collector = None
    global_eng.tokens_per_block = 1
    global_eng.index_accel = False
    global_eng.use_mooncake_store_backend = True
    global_eng.enable_kv_sharing = False
    global_eng.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=True,
        enable_gds=False,
        enable_kv_sharing=False,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    global_eng.cpu_cache_engine = cpu
    global_eng.ssd_cache_engine = None

    class _RemoteStub:
        swa_enabled = False

        def match(self, seq):
            return SimpleNamespace(
                num_ready_matched_blocks=seq.num_blocks,
                num_matched_blocks=seq.num_blocks,
                last_ready_node=None,
                last_node=None,
                last_node_matched_length=0,
                physical_blocks=np.arange(seq.num_blocks, dtype=np.int64),
                block_node_ids=None,
                swa_hit_blocks=0,
                last_swa_node=None,
            )

    global_eng.remote_cache_engine = _RemoteStub()
    global_eng.cache_engines = {
        DeviceType.CPU: cpu,
        DeviceType.REMOTE: global_eng.remote_cache_engine,
    }
    global_eng.swa_op_constructor = SimpleNamespace(enabled=False)

    manager = _make_task_manager(global_eng)
    toks = np.array([10, 20, 30], dtype=np.int64)
    manager.create_prefetch_task(task_id=12, token_ids=toks, dp_client_id=0)
    task = manager.tasks[12]
    assert task.allow_partial_commit_callback is True
    assert getattr(task.callback, "allow_partial_commit", False) is True
    task.status = TaskStatus.RUNNING

    # Find the REMOTE2H op id and deliver partial success (1/3) + force transfer_failed=True.
    remote_op = next(
        op for op in task.graph._op_map.values() if op.transfer_type == TransferType.REMOTE2H
    )
    task.transfer_failed = True
    manager._get_completed_ops = lambda _timeout: [
        CompletedOp(
            graph_id=task.graph.graph_id,
            op_id=remote_op.op_id,
            transfer_type=TransferType.REMOTE2H.value,
            num_blocks=3,
            block_results=(True, False, False),
        ),
        CompletedOp.completed_graph(task.graph.graph_id),
    ]
    manager._update_tasks(timeout=0)

    assert task.status == TaskStatus.FAILED
    # Valid 1-block prefix was committed as ready; 2 failed tail blocks recycled!
    match = cpu.match(SequenceMeta(token_ids=toks, tokens_per_block=1))
    assert match.num_ready_matched_blocks == 1
    assert cpu.index.total_unready_blocks() == 0
    assert cpu.mempool.num_used_blocks == 1


def test_mark_completed_aborts_deferred_put_on_transfer_failed(monkeypatch):
    """Deferred PUT has load_result=None and must abort (not publish) on transfer_failed."""
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    cpu = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    global_eng = object.__new__(GlobalCacheEngine)
    global_eng._cache_tree_lock = threading.RLock()
    global_eng._metrics_collector = None
    global_eng.tokens_per_block = 1
    global_eng.index_accel = False
    global_eng.use_mooncake_store_backend = True
    global_eng.enable_kv_sharing = False
    global_eng._cache_reset_epoch = 0
    global_eng._mooncake_put_epoch = 0
    global_eng._inflight_put_plans = 0
    global_eng._inflight_mooncake_put_ops = 0
    global_eng._inflight_mooncake_put_cpu_blocks = 0
    global_eng.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=True,
        enable_gds=False,
        enable_kv_sharing=False,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    global_eng.cpu_cache_engine = cpu
    global_eng.ssd_cache_engine = None

    class _RemoteStub:
        swa_enabled = False

        def match(self, _seq):
            return SimpleNamespace(
                num_ready_matched_blocks=0,
                num_matched_blocks=0,
                kv_matched_blocks=0,
                last_ready_node=None,
                last_node=None,
                last_node_matched_length=0,
                physical_blocks=np.array([], dtype=np.int64),
                block_node_ids=None,
                swa_hit_blocks=0,
                last_swa_node=None,
            )

        def take(self, num_required_blocks, protected_node=None, strict=True):
            return np.zeros(num_required_blocks, dtype=np.int64)

        def recycle(self, blocks):
            return None

    global_eng.remote_cache_engine = _RemoteStub()
    global_eng.cache_engines = {
        DeviceType.CPU: cpu,
        DeviceType.REMOTE: global_eng.remote_cache_engine,
    }
    global_eng.swa_op_constructor = SimpleNamespace(enabled=False)

    manager = _make_task_manager(global_eng)
    toks = np.array([1, 2, 3], dtype=np.int64)
    manager.create_put_task(
        task_id=13,
        token_ids=toks,
        slot_mapping=np.arange(3, dtype=np.int64),
        dp_client_id=0,
        token_mask=np.ones(3, dtype=np.bool_),
    )
    task = manager.tasks[13]
    assert getattr(task.callback, "allow_partial_commit", False) is False
    assert cpu.mempool.num_used_blocks == 3

    task.status = TaskStatus.RUNNING
    task.transfer_failed = True
    manager._mark_completed(13)

    assert task.status == TaskStatus.FAILED
    assert cpu.index.total_ready_blocks() == 0
    assert cpu.mempool.num_used_blocks == 0


# ==========================================================================
# P0-5: KVServer / KVDPClient IPC Hardening, Error Replies & Cleanup
# ==========================================================================


def _short_ipc_endpoint(tag: str) -> tuple[str, str]:
    path = os.path.join("/tmp", f"fkv-{tag}-{uuid.uuid4().hex[:12]}.ipc")
    return f"ipc://{path}", path


def _start_test_kvserver(mock_engine, max_clients: int = 2, endpoint=None):
    model_cfg = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    server_port, server_path = endpoint or _short_ipc_endpoint("srv")
    server = object.__new__(KVServer)
    server.model_config = model_cfg
    server._prefetch_clients = {}
    server._pending_waits = []
    server._sockets_closed = False
    server.context = zmq.Context(2)
    server.context.setsockopt(zmq.LINGER, 0)
    server.recv_from_client = server.context.socket(zmq.PULL)
    server.recv_from_client.bind(server_port)
    server.recv_from_client.setsockopt(zmq.LINGER, 0)
    server.client_manager = ClientManager(max_num_dp_client=max_clients)
    server.kv_task_engine = mock_engine
    server.req_counter = 0
    server._is_ready = False
    server._running = False
    server.request_handlers = {
        StartRequest: server._handle_start_request,
        RegisterDPClientRequest: server._handle_register_dp_client_request,
        IsReadyRequest: server._handle_is_ready_request,
        LaunchTaskRequest: server._handle_launch_task_request,
        CancelTaskRequest: server._handle_cancel_task_request,
        GetMatchRequest: server._handle_get_match_request,
        GetRequest: server._handle_get_request,
        PutRequest: server._handle_put_request,
        PutMatchRequest: server._handle_put_match_request,
        PutMatchBatchRequest: server._handle_put_match_batch_request,
        WaitRequest: server._handle_wait_request,
        TryWaitRequest: server._handle_try_wait_request,
        ShutdownRequest: server._handle_shutdown_request,
        UnregisterDPClientRequest: server._handle_unregister_dp_client_request,
    }
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, server_port, server_path, model_cfg, thread


def test_kvserver_handler_exception_wakes_dp_client_without_deadlock(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "3000")
    mock_engine = MagicMock()
    mock_engine._runtime = None
    mock_engine.get_match.side_effect = RuntimeError("get_match exploded")
    mock_engine.put_match.side_effect = ValueError("put_match invalid")
    mock_engine.try_wait.side_effect = RuntimeError("try_wait failed")
    mock_engine.is_ready.side_effect = [RuntimeError("is_ready failed"), True]

    server, port, server_path, model_cfg, thread = _start_test_kvserver(mock_engine)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    try:
        client.start_server_and_register()

        with pytest.raises(RuntimeError, match="is_ready failed"):
            client.is_ready()

        toks = _tokens(2, seed=301)
        mask = np.ones_like(toks, dtype=np.bool_)
        with pytest.raises(RuntimeError, match="get_match exploded"):
            client.get_match(toks, mask)

        with pytest.raises(RuntimeError, match="put_match invalid"):
            client.put_match(toks, mask)

        with pytest.raises(RuntimeError, match="try_wait failed"):
            client.try_wait([client._get_task_id()])

        # Server loop remained healthy and answers subsequent RPCs cleanly.
        assert client.is_ready() is True

        client.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        client.close()
        if os.path.exists(server_path):
            os.unlink(server_path)


def test_layerwise_launch_rpc_reports_server_dispatch_outcome(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "3000")
    engine = MagicMock()
    engine._runtime = None
    outcomes = iter((
        KVLaunchPreDispatchError("slot mapping rejected"),
        RuntimeError("transfer submit failed"),
        [0],  # An acknowledged launch must identify the requested batch.
        ValueError("legacy one-way launch failed"),
        None,
    ))

    def launch(**kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return [kwargs["batch_id"]] if outcome is None else outcome

    engine.launch_tasks.side_effect = launch

    server, port, server_path, model_cfg, thread = _start_test_kvserver(engine)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    try:
        client.start_server_and_register()
        params = {
            "task_ids": [client._get_task_id()],
            "slot_mappings": [np.arange(4, dtype=np.int64)],
            "as_batch": True,
            "layerwise_transfer": True,
            "counter_id": 1,
        }

        with pytest.raises(KVLaunchPreDispatchError, match="slot mapping rejected"):
            client.launch_tasks(**params, wait_for_dispatch=True)
        with pytest.raises(RuntimeError, match="transfer submit failed"):
            client.launch_tasks(**params, wait_for_dispatch=True)
        with pytest.raises(RuntimeError, match="unexpected task IDs"):
            client.launch_tasks(**params, wait_for_dispatch=True)

        # Existing asynchronous callers still get the allocated batch ID.
        queued = client.launch_tasks(**params)
        assert len(queued) == 1

        launched = client.launch_tasks(**params, wait_for_dispatch=True)
        assert launched == [engine.launch_tasks.call_args.kwargs["batch_id"]]
        assert launched != queued
    finally:
        client.shutdown()
        thread.join(timeout=5)
        client.close()
        if os.path.exists(server_path):
            os.unlink(server_path)
    assert not thread.is_alive()


def test_kvdpclient_rcvtimeo_timeout_and_infinite_env(monkeypatch):
    # 0 and -1 map to infinite (-1) in ZMQ.
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "0")
    assert _get_server_rpc_timeout_ms() == -1
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "-1")
    assert _get_server_rpc_timeout_ms() == -1

    # Short finite timeout raises TimeoutError when server never replies.
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "150")
    ctx = zmq.Context(1)
    ctx.setsockopt(zmq.LINGER, 0)
    port, server_path = _short_ipc_endpoint("silent")
    sock = ctx.socket(zmq.PULL)
    sock.bind(port)
    sock.setsockopt(zmq.LINGER, 0)
    model_cfg = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            client.is_ready()
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0

        t1 = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            client.wait([42], wait_timeout=0.05)
        assert time.monotonic() - t1 < 2.0
    finally:
        client.close()
        sock.close(linger=0)
        ctx.destroy(linger=0)
        if os.path.exists(server_path):
            os.unlink(server_path)


def test_kvdpclient_wait_respects_larger_caller_timeout(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "100")
    mock_engine = MagicMock()
    mock_engine._runtime = None

    started = time.monotonic()

    def slow_wait(task_ids, **kwargs):
        if time.monotonic() - started < 0.25:
            return {}
        return {tid: KVResponse(KVResponseStatus.SUCCESS, tid, None) for tid in task_ids}

    mock_engine._wait_impl.side_effect = slow_wait
    server, port, server_path, model_cfg, thread = _start_test_kvserver(mock_engine)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    try:
        client.start_server_and_register()
        task_id = client._get_task_id()
        res = client.wait([task_id], wait_timeout=1.0)
        assert res is not None and res[task_id].status == KVResponseStatus.SUCCESS
        assert not client._receiver._pending
        client.shutdown()
        thread.join(timeout=5)
    finally:
        client.close()
        if os.path.exists(server_path):
            os.unlink(server_path)


def test_kvdpclient_dispatches_concurrent_replies_by_rpc_id(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "5000")
    mock_engine = MagicMock()
    mock_engine._runtime = None
    mock_engine.is_ready.return_value = True

    def fake_get_match(token_ids, token_mask, dp_client_id, cpu_only, task_id, namespace, swa_aware):
        time.sleep(0.01)
        return task_id, np.ones(len(token_ids), dtype=np.bool_)

    mock_engine.get_match.side_effect = fake_get_match
    server, port, server_path, model_cfg, thread = _start_test_kvserver(mock_engine)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    try:
        client.start_server_and_register()
        toks = _tokens(2, seed=302)
        mask = np.ones_like(toks, dtype=np.bool_)

        def call_is_ready():
            for _ in range(15):
                assert client.is_ready() is True

        def call_get_match():
            for _ in range(15):
                tid, rmask = client.get_match(toks, mask)
                assert isinstance(tid, int)
                assert isinstance(rmask, np.ndarray) and rmask.all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(call_is_ready)
            f2 = pool.submit(call_get_match)
            f1.result(timeout=10)
            f2.result(timeout=10)

        client.shutdown()
        thread.join(timeout=5)
    finally:
        client.close()
        if os.path.exists(server_path):
            os.unlink(server_path)


def test_kvdpclient_discards_late_reply_after_timeout(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "150")
    release_reply = threading.Event()
    engine = MagicMock()
    engine._runtime = None
    engine.is_ready.return_value = True

    def delayed_match(**kwargs):
        release_reply.wait(5)
        return kwargs["task_id"], np.ones_like(kwargs["token_ids"], dtype=np.bool_)

    engine.get_match.side_effect = delayed_match
    _, port, path, model, thread = _start_test_kvserver(engine)
    client = KVDPClient(port, model, dp_client_id=0)
    try:
        client.start_server_and_register()
        with pytest.raises(TimeoutError, match="get_match recv timed out"):
            client.get_match(_tokens(2, seed=303), None)
        release_reply.set()
        # The server sends the expired match reply before the is_ready reply.
        assert client.is_ready() is True
        assert engine.get_match.call_count == engine.is_ready.call_count == 1
    finally:
        release_reply.set()
        client.shutdown()
        thread.join(timeout=5)
        client.close()
        if os.path.exists(path):
            os.unlink(path)
    assert not thread.is_alive()


def test_restarted_dp_client_cannot_use_old_registration_or_task_ids():
    engine = MagicMock()
    engine._runtime = None
    engine.is_ready.return_value = True
    engine.get_match.side_effect = lambda **req: (req["task_id"], None)
    server, port, path, model, thread = _start_test_kvserver(engine)
    old = KVDPClient(port, model, dp_client_id=0)
    current = KVDPClient(port, model, dp_client_id=0)
    slots = np.arange(16, dtype=np.int64)
    tokens = _tokens(1, seed=304)
    try:
        old.start_server_and_register()
        old_gen = old._client_generation
        old_task, _ = old.get_match(tokens, None)
        current.start_server_and_register()
        new_gen = current._client_generation
        new_task, _ = current.get_match(tokens, None)
        assert new_gen > old_gen
        assert old_task == old_gen << DP_TASK_SEQUENCE_BITS
        assert new_task == new_gen << DP_TASK_SEQUENCE_BITS
        engine.cancel_unlaunched_tasks_for_client.assert_called_once_with(0, old_gen)

        old.launch_tasks([new_task], [slots])
        old.cancel_tasks([new_task])
        old._send_rpc(UnregisterDPClientRequest(0), "stale unregister")
        # A synchronous request on the old socket fences its preceding commands.
        with pytest.raises(RuntimeError, match="stale DP client registration"):
            old.register_to_server(model, old.client_recv_port)

        current.launch_tasks([old_task], [slots])
        current.cancel_tasks([old_task])
        with pytest.raises(RuntimeError, match="another DP client registration"):
            current.try_wait([old_task])
        assert current.is_ready()
        assert server.client_manager.client_dict[0].generation == new_gen
        engine.launch_tasks.assert_not_called()
        engine.cancel_tasks.assert_not_called()
        engine.try_wait.assert_not_called()

        current.launch_tasks([new_task], [slots], as_batch=True)
        current.cancel_tasks([new_task])
        assert current.is_ready()
        assert engine.launch_tasks.call_args.kwargs["task_ids"] == [new_task]
        engine.cancel_tasks.assert_called_once_with([new_task])
    finally:
        current.shutdown()
        thread.join(timeout=5)
        old.close()
        current.close()
        if os.path.exists(path):
            os.unlink(path)
    assert not thread.is_alive()


def test_server_restart_rejects_old_requests_and_bare_int64_task_ids():
    old_engine = MagicMock()
    old_engine._runtime = None
    old_engine.get_match.side_effect = lambda **kw: (kw["task_id"], None)
    endpoint = _short_ipc_endpoint("restart")
    _, port, path, model, old_thread = _start_test_kvserver(old_engine, endpoint=endpoint)
    old = KVDPClient(port, model, dp_client_id=0)
    current = None
    thread = None
    tokens = _tokens(1, seed=305)
    slots = np.arange(len(tokens), dtype=np.int64)
    try:
        old.start_server_and_register()
        old_task, _ = old.get_match(tokens, None)
        old.shutdown()
        old_thread.join(timeout=5)
        assert not old_thread.is_alive()

        engine = MagicMock()
        engine._runtime = None
        engine.is_ready.return_value = True
        engine.get_match.side_effect = lambda **kw: (kw["task_id"], None)
        server, _, _, _, thread = _start_test_kvserver(engine, endpoint=endpoint)
        current = KVDPClient(port, model, dp_client_id=0)
        stale = dict(client_generation=old._client_generation, server_instance_id=old._server_instance_id)
        # Simulate old messages queued on the endpoint before and after startup.
        current.send_to_server.send_pyobj(CancelTaskRequest(0, [old_task], **stale))
        current.start_server_and_register()
        new_task, _ = current.get_match(tokens, None)
        assert current._server_instance_id != old._server_instance_id
        assert 0 < old_task < 1 << 63
        assert 0 < new_task < 1 << 63
        assert new_task != old_task

        for req in (
            GetRequest(0, tokens, slots, None, old_task, **stale),
            PutRequest(0, tokens, slots, None, old_task, **stale),
            LaunchTaskRequest(0, [old_task], [slots], **stale),
            CancelTaskRequest(0, [old_task], **stale),
            WaitRequest(0, [old_task], **stale),
            TryWaitRequest(0, [old_task], **stale),
            UnregisterDPClientRequest(0, **stale),
        ):
            current.send_to_server.send_pyobj(req)
        # These requests carry the *current* registration, as a real caller
        # would when retaining a bare int64 across server restarts.
        current.cancel_tasks([np.int64(old_task)])
        current.cancel_tasks([np.int64(4294967296)])
        with pytest.raises(RuntimeError, match="another DP client registration"):
            current.try_wait([old_task])
        assert current.is_ready()
        assert server.client_manager.is_current(SimpleNamespace(
            dp_client_id=0, client_generation=current._client_generation,
            server_instance_id=current._server_instance_id,
        ))
        for method in (engine.get_async, engine.put_async, engine.launch_tasks, engine.cancel_tasks,
                       engine.wait, engine.try_wait, engine.clear_client_task_results):
            method.assert_not_called()
        current.cancel_tasks([new_task])
        assert current.is_ready()
        engine.cancel_tasks.assert_called_once_with([new_task])
    finally:
        if current is not None:
            current.shutdown()
            thread.join(timeout=5)
            current.close()
        old.close()
        if os.path.exists(path):
            os.unlink(path)


@pytest.mark.parametrize("has_runtime", [False, True])
def test_long_wait_allows_same_client_to_submit_and_receive_another_reply(has_runtime):
    engine = MagicMock()
    waiting = threading.Event()
    release = threading.Event()
    if has_runtime:
        engine._runtime.call.side_effect = lambda fn, *args, **kw: fn(*args, **kw)
    else:
        engine._runtime = None

    def poll_wait(task_ids, **kw):
        waiting.set()
        if not release.is_set():
            return {}
        return {tid: KVResponse(KVResponseStatus.SUCCESS, tid, None) for tid in task_ids}

    engine._wait_impl.side_effect = poll_wait
    engine.is_ready.return_value = True
    _, port, path, model, thread = _start_test_kvserver(engine)
    client = KVDPClient(port, model, dp_client_id=0)
    try:
        client.start_server_and_register()
        waiting_task = client._get_task_id()
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending_wait = pool.submit(client.wait, [waiting_task], 3.0)
            try:
                assert waiting.wait(1)
                tokens = _tokens(1, seed=306)
                slots = np.arange(len(tokens), dtype=np.int64)

                def submit_independent_work():
                    get_id = client.get_async(tokens, slots, None)
                    put_id = client.put_async(tokens, slots, None)
                    client.launch_tasks([get_id], [slots])
                    client.cancel_tasks([put_id])
                    assert client.is_ready()
                    return get_id, put_id

                get_id, put_id = pool.submit(submit_independent_work).result(timeout=1)
                assert not pending_wait.done()
                assert engine.get_async.call_args.kwargs["task_id"] == get_id
                assert engine.put_async.call_args.kwargs["task_id"] == put_id
                assert engine.launch_tasks.call_args.kwargs["task_ids"] == [get_id]
                engine.cancel_tasks.assert_called_once_with([put_id])
            finally:
                release.set()
            assert pending_wait.result(timeout=1)[waiting_task].status == KVResponseStatus.SUCCESS
    finally:
        client.shutdown()
        thread.join(timeout=5)
        client.close()
        if os.path.exists(path):
            os.unlink(path)
    assert not thread.is_alive()


def test_close_wakes_infinite_wait_and_joins_receiver(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "0")
    port, path = _short_ipc_endpoint("wait")
    ctx = zmq.Context()
    silent = ctx.socket(zmq.PULL)
    silent.bind(port)
    client = KVDPClient(port, ModelConfig(), dp_client_id=0)
    receiver = client._receiver
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.wait, [42])
            try:
                assert silent.poll(1000)
                assert isinstance(silent.recv_pyobj(), WaitRequest)
            finally:
                client.close()
            with pytest.raises(RuntimeError, match="closed"):
                pending.result(timeout=1)
        assert not receiver.thread.is_alive() and not receiver._pending
    finally:
        client.close()
        silent.close(linger=0)
        ctx.term()
        if os.path.exists(path):
            os.unlink(path)


@pytest.mark.parametrize("acknowledged", [True, False])
def test_kvmanager_shutdown_closes_infinite_timeout_rpc(monkeypatch, acknowledged):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "0")
    monkeypatch.setattr("flexkv.server.client._SHUTDOWN_RPC_TIMEOUT_MS", 100)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", True)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_launch_mode", "external")
    engine = MagicMock()
    engine.cache_config = CacheConfig()
    engine._runtime = None
    waiting = threading.Event()

    def pending_wait(*args, **kwargs):
        waiting.set()
        return {}

    engine._wait_impl.side_effect = pending_wait
    server, port, path, model, thread = _start_test_kvserver(engine)
    admin = KVDPClient(port, model, dp_client_id=1)
    manager = KVManager(model, CacheConfig(), dp_client_id=0, server_recv_port=port)
    client = manager.dp_client
    receiver = client._receiver
    original_reply = server._reply

    def reply(req, response):
        if acknowledged or not isinstance(req, UnregisterDPClientRequest):
            original_reply(req, response)

    server._reply = reply
    try:
        admin.start_server_and_register()
        manager.start()
        generation = client._client_generation
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.wait, [client._get_task_id()], 30)
            try:
                assert waiting.wait(timeout=2)
                if acknowledged:
                    manager.shutdown()
                else:
                    with pytest.raises(TimeoutError, match="unregister recv timed out"):
                        manager.shutdown()
                with pytest.raises(RuntimeError, match="DP client is closed"):
                    pending.result(timeout=1)
                assert not receiver.thread.is_alive()
                assert client.send_to_server is None and client.recv_from_server is None
            finally:
                client.close()
        engine.cancel_unlaunched_tasks_for_client.assert_called_once_with(0, generation)
        assert server._running
    finally:
        client.close()
        admin.shutdown()
        thread.join(timeout=5)
        admin.close()
        if os.path.exists(path):
            os.unlink(path)
    assert not thread.is_alive()


def _finished_task(task_id, status=TaskStatus.COMPLETED):
    mask = np.array([True, False], dtype=np.bool_)
    return KVTask(task_id, TaskType.GET, -1, True, status, None, None, None,
                  None, mask, None, {})


def _wait_test_engine():
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine._runtime = None
    engine.tasks = {}
    engine.graph_to_task = {}
    engine.start = Mock()
    engine.shutdown = Mock()
    engine._update_tasks = Mock()
    engine.tracer = Mock()
    return engine


def test_early_d2h_wait_does_not_hide_later_graph_failure(monkeypatch, tmp_path):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=True)
    engine = _wait_test_engine()
    engine.__dict__.update(_make_task_manager(cache).__dict__)
    engine._update_tasks = KVTaskEngine._update_tasks.__get__(engine)
    tokens = _tokens(2, seed=412)
    engine.create_put_task(10, tokens, np.arange(tokens.size, dtype=np.int64), dp_client_id=0)
    task = engine.tasks[10]
    graph = engine.check_task_ready(10)
    assert graph.num_ops > 1
    assert graph._op_map[task.task_end_op_id].transfer_type == TransferType.D2H
    completions = [CompletedOp(graph_id=graph.graph_id, op_id=task.task_end_op_id)]

    def get_completed_ops(timeout):
        result, completions[:] = completions[:], []
        return result

    engine._get_completed_ops = get_completed_ops
    early = engine.wait(10, completely=False)[10]
    assert early.status == KVResponseStatus.SUCCESS
    assert task.status == TaskStatus.RUNNING
    assert 10 not in getattr(engine, "_wait_results", {})

    completions.append(CompletedOp.failed_graph(graph.graph_id))
    final = engine.wait(10, completely=True)[10]
    assert final.status == KVResponseStatus.FAILED
    assert 10 not in engine.tasks
    assert engine.try_wait(10)[10].status == KVResponseStatus.FAILED


def test_lost_wait_reply_preserves_terminal_mask_for_retry(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "100")
    engine = _wait_test_engine()
    server, port, path, model, thread = _start_test_kvserver(engine)
    client = KVDPClient(port, model, dp_client_id=0)
    original_reply = server._reply
    dropped = threading.Event()

    def drop_first_wait_reply(req, response):
        if isinstance(req, WaitRequest) and not dropped.is_set():
            dropped.set()
            return
        original_reply(req, response)

    server._reply = drop_first_wait_reply
    try:
        client.start_server_and_register()
        tid = client._get_task_id()
        engine.tasks[tid] = _finished_task(tid, TaskStatus.FAILED)
        with pytest.raises(TimeoutError, match="wait recv timed out"):
            client.wait([tid], wait_timeout=0.01)
        assert dropped.is_set() and tid not in engine.tasks
        for response in (client.try_wait([tid]), client.wait([tid])):
            assert response[tid].status == KVResponseStatus.FAILED
            np.testing.assert_array_equal(response[tid].return_mask, [True, False])
    finally:
        client.shutdown()
        thread.join(timeout=5)
        client.close()
        if os.path.exists(path):
            os.unlink(path)


def test_wait_result_cap_ttl_and_generation_cleanup(monkeypatch):
    engine = _wait_test_engine()
    engine._WAIT_RESULT_MAX_ENTRIES = 2
    engine._WAIT_RESULT_TTL_S = 10
    now = time.monotonic()
    monkeypatch.setattr("flexkv.kvtask.time.monotonic", lambda: now)
    first, second, third = (1 << DP_TASK_SEQUENCE_BITS, 2 << DP_TASK_SEQUENCE_BITS,
                            (1 << DP_TASK_SEQUENCE_BITS) + 1)
    for tid in (first, second, third):
        engine.tasks[tid] = _finished_task(tid)
        assert engine.wait(tid)[tid].status == KVResponseStatus.SUCCESS
    assert engine.try_wait(first)[first].status == KVResponseStatus.NOTFOUND
    assert engine.try_wait(second)[second].status == KVResponseStatus.SUCCESS
    engine.clear_client_task_results(2)
    assert engine.try_wait(second)[second].status == KVResponseStatus.NOTFOUND
    assert engine.try_wait(third)[third].status == KVResponseStatus.SUCCESS
    now += 10
    engine._reap_completed_tasks()
    assert not engine._wait_results
    assert engine.try_wait(third)[third].status == KVResponseStatus.NOTFOUND


def test_kvdpclient_close_cleans_ipc_file_and_is_idempotent():
    port, _ = _short_ipc_endpoint("dummy")
    model_cfg = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    client = KVDPClient(port, model_cfg, dp_client_id=0)
    ipc_path = client._client_recv_path
    assert ipc_path is not None and os.path.exists(ipc_path)

    client.close()
    assert not os.path.exists(ipc_path)
    assert client.send_to_server is None
    assert client.recv_from_server is None
    # Idempotent second call must not raise.
    client.close()


def test_kvserver_unregister_and_reregister_clean_unlaunched_tasks_and_replace_socket(
    monkeypatch, tmp_path
):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=False)
    cpu = cache.cpu_cache_engine
    free_before = cpu.mempool.num_free_blocks

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_engine = cache
    engine.cache_config = cache.cache_config
    engine.tasks = {}
    engine.prefetch_tasks = {}
    engine.graph_to_task = {}
    engine._terminal_tasks = OrderedDict()
    engine._runtime = None
    engine._unlaunched_task_ttl_s = 300.0
    engine.transfer_handles = []
    engine.max_inflight_prefetches = 0

    ctx = zmq.Context(1)
    ctx.setsockopt(zmq.LINGER, 0)
    try:
        cm = ClientManager(max_num_dp_client=2)
        p0_a, _ = _short_ipc_endpoint("c0a")
        p0_b, _ = _short_ipc_endpoint("c0b")
        p1, _ = _short_ipc_endpoint("c1")
        generation0 = cm.register_dp_client(ctx, 0, p0_a)
        generation1 = cm.register_dp_client(ctx, 1, p1)
        assert generation1 == generation0 + 1
        old_sock_0 = cm.get_zmq(0)

        task0 = (generation0 << DP_TASK_SEQUENCE_BITS) + 100
        task1 = (generation1 << DP_TASK_SEQUENCE_BITS) + 200
        for client_id, task_id in enumerate((task0, task1)):
            tokens = _tokens(4, seed=401 + client_id)
            engine.create_put_task(
                task_id=task_id,
                token_ids=tokens,
                slot_mapping=np.arange(tokens.size, dtype=np.int64),
                dp_client_id=client_id,
                is_fake_slot_mapping=True,
            )
        assert cpu.mempool.num_free_blocks == free_before - 8

        server = object.__new__(KVServer)
        server.context = ctx
        server.model_config = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
        server.client_manager = cm
        server.kv_task_engine = engine
        server._prefetch_clients = {}
        server._pending_waits = []
        server._sockets_closed = False

        # Re-registering client 0 (crashed & restarted) even at full capacity (2/2) must:
        # 1) cancel client 0's stale unlaunched task (leaving client 1 intact),
        # 2) close old_sock_0 and install a new socket without raising RuntimeError.
        server._handle_register_dp_client_request(
            RegisterDPClientRequest(dp_client_id=0, model_config=server.model_config, client_recv_port=p0_b)
        )
        assert old_sock_0.closed
        assert task0 not in engine.tasks
        assert task1 in engine.tasks
        assert cpu.mempool.num_free_blocks == free_before - 4

        # Unregister client 1 -> cancels client 1's unlaunched task & closes its socket.
        sock_1 = cm.get_zmq(1)
        server._handle_unregister_dp_client_request(
            UnregisterDPClientRequest(dp_client_id=1, client_generation=generation1)
        )
        assert sock_1.closed
        assert task1 not in engine.tasks
        assert cpu.mempool.num_free_blocks == free_before
        assert cpu.index.total_unready_blocks() == 0

        cm.close_all()
        assert len(cm.client_dict) == 0
    finally:
        ctx.destroy(linger=0)


# ==========================================================================
# P1-1: take() Exception Unlock, RadixTree Unready Rollback, Shutdown, TTL Reap
# ==========================================================================


def test_cache_engine_take_unlocks_protected_node_on_evict_exception():
    # 1) CacheEngine.take
    eng = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=8,
        tokens_per_block=TPB,
        evict_ratio=0.5,
    )
    toks = _tokens(8, seed=501)
    node = eng.insert(_seq(toks), eng.take(8), is_ready=True)
    assert node.lock_cnt == 0
    eng.index.evict = Mock(side_effect=RuntimeError("evict boom"))

    with pytest.raises(RuntimeError, match="evict boom"):
        eng.take(2, protected_node=node)
    assert node.lock_cnt == 0

    # 2) CacheEngineAccel.take (mocked index & mempool to run without native c_ext)
    accel = object.__new__(CacheEngineAccel)
    accel.device_type = DeviceType.CPU
    accel.mempool = Mempool(8)
    accel.mempool.allocate_blocks(8)
    accel.evict_start_threshold = 1.0
    accel.evict_ratio = 0.5
    accel._metrics_collector = None
    accel.event_collector = None
    accel.swa_pool = None
    accel.index = MagicMock()
    accel.index.evict.side_effect = RuntimeError("accel evict boom")
    sentinel_node = object()

    with pytest.raises(RuntimeError, match="accel evict boom"):
        accel.take(2, protected_node=sentinel_node)
    accel.index.lock.assert_called_once_with(sentinel_node)
    accel.index.unlock.assert_called_once_with(sentinel_node)

    # 3) HierarchyLRCacheEngine.take
    hie = object.__new__(HierarchyLRCacheEngine)
    hie.device_type = DeviceType.CPU
    hie.mempool = Mempool(8)
    hie.mempool.allocate_blocks(8)
    hie.evict_start_threshold = 1.0
    hie.evict_ratio = 0.5
    hie.local_index = MagicMock()
    hie.local_index.evict.side_effect = RuntimeError("hie evict boom")

    with pytest.raises(RuntimeError, match="hie evict boom"):
        hie.take(2, protected_node=sentinel_node)
    hie.local_index.lock.assert_called_once_with(sentinel_node)
    hie.local_index.unlock.assert_called_once_with(sentinel_node)


@pytest.fixture(params=["python", "native"])
def radix_engine(request):
    if request.param == "native":
        pytest.importorskip("flexkv.c_ext")
        return CacheEngineAccel
    return CacheEngine


def test_radixtree_split_unready_both_aborted_frees_all_blocks(radix_engine):
    eng = radix_engine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    free_before = eng.mempool.num_free_blocks
    seq1 = SequenceMeta(np.array([1, 2, 3, 4], dtype=np.int64), tokens_per_block=1)
    seq2 = SequenceMeta(np.array([1, 2, 30, 40], dtype=np.int64), tokens_per_block=1)

    node1 = eng.insert(seq1, eng.take(4), is_ready=False)
    # Concurrent PUT splits unready node1 into prefix [1,2] + suffix [3,4] + branch [30,40].
    m2 = eng.match(seq2)
    assert m2.num_matched_blocks == 2
    node2 = eng.insert(seq2, eng.take(2), is_ready=False, match_result=m2)
    assert eng.mempool.num_free_blocks == free_before - 6

    # Both transfers fail/cancel -> rollback both leaves.
    freed1 = eng.rollback_unready_insert(node1)
    assert freed1 == 2  # branch node2 is still active unready; prefix marked aborted
    freed2 = eng.rollback_unready_insert(node2)
    assert freed2 == 4  # branch (2) + cascaded aborted split-prefix (2)!

    assert eng.mempool.num_free_blocks == free_before
    assert eng.index.total_cached_blocks() == 0
    assert eng.index.total_unready_blocks() == 0
    # Prefix is no longer shadowed; fresh insert succeeds cleanly.
    fresh = eng.insert(seq1, eng.take(4), is_ready=True)
    assert fresh is not None
    assert eng.match(seq1).num_ready_matched_blocks == 4


def test_radixtree_split_unready_aborted_prunes_dead_ready_sibling_immediately(radix_engine):
    eng = radix_engine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
    )
    free_before = eng.mempool.num_free_blocks
    seq1 = SequenceMeta(np.array([1, 2, 3, 4], dtype=np.int64), tokens_per_block=1)
    seq2 = SequenceMeta(np.array([1, 2, 30, 40], dtype=np.int64), tokens_per_block=1)

    node1 = eng.insert(seq1, eng.take(4), is_ready=False)
    m2 = eng.match(seq2)
    node2 = eng.insert(seq2, eng.take(2), is_ready=False, match_result=m2)
    # Branch 2 finishes first and is unlocked, but prefix [1,2] is still unready (owned by node1).
    eng.set_ready(node2, True, 2)
    assert eng.match(seq2).num_ready_matched_blocks == 0

    # Now node1 fails and rolls back -> prefix [1,2] will NEVER become ready, so dead sibling
    # node2 + prefix [1,2] + node1 are all reclaimed immediately with zero shadowing!
    freed = eng.rollback_unready_insert(node1)
    assert freed == 6
    assert eng.mempool.num_free_blocks == free_before
    assert eng.index.total_cached_blocks() == 0
    assert eng.index.total_unready_blocks() == 0
    # Re-inserting seq1 now succeeds and is immediately readable!
    fresh = eng.insert(seq1, eng.take(4), is_ready=True)
    assert fresh is not None
    assert eng.match(seq1).num_ready_matched_blocks == 4


@pytest.mark.parametrize("locked", [False, True])
def test_radixtree_reinserts_aborted_interior_prefix_without_eviction(radix_engine, locked):
    eng = radix_engine(DeviceType.CPU, 16, 1, 0.1)
    prefix = _seq(np.array([1], dtype=np.int64), tpb=1)
    extension = _seq(np.array([1, 2], dtype=np.int64), tpb=1)
    parent = eng.insert(prefix, eng.take(1), is_ready=False)
    child = eng.insert(extension, eng.take(1), is_ready=False)
    eng.set_ready(child, True, 1)
    assert eng.match(extension).num_matched_blocks == 2
    assert eng.match(extension).num_ready_matched_blocks == 0

    if locked:
        eng.lock_node(parent)
        eng.lock_node(child)
        assert eng.rollback_unready_insert(parent) == 0
        eng.unlock(parent)
        assert eng.match(extension).num_matched_blocks == 2
        assert eng.mempool.num_free_blocks == 14
        eng.unlock(child)
    else:
        assert eng.rollback_unready_insert(parent) == 2

    assert eng.match(extension).num_matched_blocks == 0
    assert eng.mempool.num_free_blocks == 16
    fresh = eng.insert(extension, eng.take(2), is_ready=True)
    assert fresh is not None
    assert eng.match(extension).num_ready_matched_blocks == 2


@pytest.mark.parametrize("insert_via_index", [False, True])
def test_radix_insert_rematches_reclaimable_aborted_conflict(radix_engine, insert_via_index):
    eng = radix_engine(DeviceType.CPU, 16, 1, 0.1)
    prefix = _seq(np.array([1], dtype=np.int64), tpb=1)
    extension = _seq(np.array([1, 2], dtype=np.int64), tpb=1)
    parent = eng.insert(prefix, eng.take(1), is_ready=False)
    child = eng.insert(extension, eng.take(1), is_ready=False)
    assert eng.rollback_unready_insert(parent) == 0  # The child still owns a write.
    eng.set_ready(child, True, 1)
    # Exercise the index-level insert conflict with the old physical match.
    before = eng.match(extension)
    assert before.num_matched_blocks == 2 and before.num_ready_matched_blocks == 0
    blocks = eng.take(2)
    if not insert_via_index:
        node = eng.insert(extension, blocks, match_result=before)
        assert len(eng.index.drain_pruned_blocks()) == 0
    else:
        if radix_engine is CacheEngineAccel:
            import torch

            node = eng.index.insert(torch.from_numpy(blocks), extension.block_hashes_i64(), 2, 2,
                                    True, before.last_node, 2, before.last_node_matched_length)
        else:
            node = eng.index.insert(extension, blocks, match_result=before)
        eng.recycle(np.asarray(eng.index.drain_pruned_blocks(), dtype=np.int64))
    assert node is not None
    assert eng.mempool.num_free_blocks == 14
    assert eng.match(extension).num_ready_matched_blocks == 2


def test_swa_eviction_cascades_across_alternating_tombstone_and_aborted_leaves(radix_engine):
    eng = radix_engine(DeviceType.CPU, 16, 1, 0.1)
    nodes = []
    for count in range(1, 5):
        seq = _seq(np.arange(1, count + 1, dtype=np.int64), tpb=1)
        nodes.append(eng.insert(seq, eng.take(1), is_ready=count != 2))
    _, aborted, _, swa_leaf = nodes
    eng.index.set_swa(swa_leaf, 7)
    eng.lock_node(swa_leaf)
    assert eng.rollback_unready_insert(aborted) == 0
    # Stage a reclaimable branch inside the low-level tree without its unlock
    # hook to exercise SWA eviction's independent upwards cleanup.
    swa_leaf.unlock()
    if radix_engine is CacheEngineAccel:
        import torch

        full = torch.empty(0, dtype=torch.int64)
        freed_slots = eng.index.evict_swa(full, 1)
        freed_blocks = full.numpy()
    else:
        freed_blocks, freed_slots = eng.index.evict_swa(1)
    assert freed_slots == 1
    assert eng.index.drain_freed_swa_slots() == [7]
    assert sorted(freed_blocks.tolist()) == [0, 1, 2, 3]
    eng.recycle(freed_blocks)
    assert eng.index.total_cached_blocks() == 0
    assert eng.mempool.num_free_blocks == 16


def test_kvtaskengine_shutdown_always_calls_super_shutdown_on_runtime_error_and_timeout(
    monkeypatch,
):
    # Case 1: runtime.error is set -> RuntimeError still raised, super().shutdown() still runs!
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine._store_lookup_executor = None
    engine.cache_engine = SimpleNamespace(remote_cache_engine=None)
    handle = MagicMock()
    engine.transfer_handles = [handle]
    runtime = MagicMock()
    runtime.error = RuntimeError("background crash")
    engine._runtime = runtime
    engine._prefetch = MagicMock()
    engine._prefetch_backend = MagicMock()

    with pytest.raises(RuntimeError, match="runtime failed"):
        engine.shutdown()

    runtime.stop.assert_called_once()
    engine._prefetch_backend.shutdown.assert_called_once()
    handle.shutdown.assert_called_once()
    assert engine._runtime is None

    # Case 2: drain timeout -> TimeoutError still raised, super().shutdown() still runs!
    engine2 = KVTaskEngine.__new__(KVTaskEngine)
    engine2._store_lookup_executor = None
    engine2.cache_engine = SimpleNamespace(remote_cache_engine=None)
    handle2 = MagicMock()
    engine2.transfer_handles = [handle2]
    engine2.tasks = {
        1: KVTask(
            task_id=1,
            task_type=TaskType.GET,
            task_end_op_id=-1,
            task_end_op_finished=False,
            status=TaskStatus.RUNNING,
            token_ids=np.zeros(TPB, dtype=np.int64),
            slot_mapping=np.zeros(TPB, dtype=np.int64),
            token_mask=np.ones(TPB, dtype=np.bool_),
            graph=TransferOpGraph.create_empty_graph(),
            return_mask=np.ones(TPB, dtype=np.bool_),
            callback=None,
            op_callback_dict={},
        )
    }
    runtime2 = MagicMock()
    runtime2.error = None
    runtime2.changed = threading.Condition()
    runtime2.call.side_effect = lambda fn, *a, **kw: fn(*a, **kw)
    engine2._runtime = runtime2

    # Advance monotonic clock immediately past the 30s drain deadline.
    times = iter([100.0, 200.0, 200.0])
    monkeypatch.setattr("flexkv.kvtask.time.monotonic", lambda: next(times))

    with pytest.raises(TimeoutError, match="shutdown drain timed out"):
        engine2.shutdown()

    runtime2.stop.assert_called_once()
    handle2.shutdown.assert_called_once()
    assert engine2._runtime is None


def test_abandoned_unlaunched_task_ttl_reaping(monkeypatch, tmp_path):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=False)
    cpu = cache.cpu_cache_engine
    free_before = cpu.mempool.num_free_blocks

    manager = _make_task_manager(cache)
    manager._unlaunched_task_ttl_s = 10.0

    class LookupOnlyTasks(dict):
        def items(self):
            raise AssertionError("TTL reaping must not scan the task table")

    manager.tasks = LookupOnlyTasks()
    created_at = time.monotonic()
    now = created_at
    monkeypatch.setattr(time, "monotonic", lambda: now)
    # The dataclass captures the original monotonic function at definition time.
    # Supply creation timestamps explicitly while preserving real task creation.
    make_task = KVTask
    monkeypatch.setattr("flexkv.kvtask.KVTask", lambda **kw: make_task(**kw, created_at=now))
    for tid, seed, is_fake in [(1, 601, True), (2, 602, False), (3, 603, True), (4, 604, False)]:
        now = created_at + (24 if tid >= 3 else 0)
        toks = _tokens(2, seed=seed)
        manager.create_put_task(
            task_id=tid,
            token_ids=toks,
            slot_mapping=np.arange(toks.size, dtype=np.int64),
            dp_client_id=0,
            token_mask=np.ones_like(toks, dtype=np.bool_),
            is_fake_slot_mapping=is_fake,
        )
    assert cpu.mempool.num_free_blocks == free_before - 8
    manager.check_task_ready(4)
    now = created_at + 25

    manager._reap_completed_tasks()

    assert 1 not in manager.tasks
    assert 2 not in manager.tasks
    assert 3 in manager.tasks
    assert 4 in manager.tasks
    # 4 blocks from reaped tasks 1 and 2 were returned to the CPU mempool!
    assert cpu.mempool.num_free_blocks == free_before - 4

    # TTL == 0 disables reaping completely.
    manager._unlaunched_task_ttl_s = 0.0
    now += 1000
    manager._reap_completed_tasks()
    assert 3 in manager.tasks


def test_unlaunched_ttl_head_does_not_retain_launched_merged_or_released_tasks(monkeypatch, tmp_path):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=False)
    manager = _make_task_manager(cache)
    engine = _wait_test_engine()
    engine.__dict__.update(manager.__dict__)

    def create(tid, *, fake=False):
        tokens = _tokens(1, seed=700 + tid)
        engine.create_put_task(
            task_id=tid, token_ids=tokens, slot_mapping=np.arange(len(tokens), dtype=np.int64),
            dp_client_id=0, token_mask=None, is_fake_slot_mapping=fake,
        )

    create(1, fake=True)
    for task_id in range(2, 22):
        create(task_id)
        engine._launch_task(task_id)
        engine._mark_completed(task_id)
        assert engine.wait(task_id)[task_id].status == KVResponseStatus.SUCCESS
        assert list(engine._unlaunched_tasks) == [1]

    create(22)
    create(23)
    engine.merge_to_batch_kvtask(24, [22, 23], TaskType.BATCH_PUT)
    assert not ({22, 23} & engine.tasks.keys())
    create(25, fake=True)
    engine.cancel_tasks(25)
    create(26, fake=True)
    engine._abort_task_plans(engine.tasks[26])
    engine._release_task(26)
    engine._reap_completed_tasks()
    assert list(engine._unlaunched_tasks) == [1]
    assert set(engine.tasks) == {1, 24}
    engine.cancel_tasks([1, 24])
    assert not engine._unlaunched_tasks


def _create_unlaunched_put(engine):
    tokens = _tokens(2, seed=844)
    engine.create_put_task(
        1, tokens, np.arange(tokens.size, dtype=np.int64),
        dp_client_id=0, is_fake_slot_mapping=True,
    )


def test_idle_chunked_runtime_wakes_at_inline_unlaunched_task_expiry(monkeypatch, tmp_path):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=False)
    engine = _wait_test_engine()
    engine.__dict__.update(_make_task_manager(cache).__dict__)
    engine._unlaunched_task_ttl_s = 0.05
    engine._prefetch = SimpleNamespace(sessions={}, next_wakeup=lambda _: None, tick=lambda: 0)
    monkeypatch.setenv("FLEXKV_INLINE_RUNTIME_CALL", "1")
    runtime = engine._runtime = TaskRuntime(engine)
    idle = threading.Event()
    reaped = threading.Event()
    original_wait = runtime.wake.wait
    cancel_task = engine._cancel_task
    caller = threading.get_ident()
    cpu = cache.cpu_cache_engine
    free = cpu.mempool.num_free_blocks

    def wait_for_wakeup(timeout):
        if timeout is None:
            idle.set()
        return original_wait(timeout)

    def cancel_and_signal(task_id):
        cancel_task(task_id)
        reaped.set()

    def inline_create():
        assert threading.get_ident() == caller
        _create_unlaunched_put(engine)
        assert cpu.mempool.num_free_blocks == free - 2

    inline_create._flexkv_inline_ok = True
    runtime.wake.wait = wait_for_wakeup
    engine._cancel_task = cancel_and_signal
    runtime.start()
    try:
        assert idle.wait(timeout=2)
        runtime.call(inline_create)
        # No follow-up commands or graph completions can wake the runtime.
        assert reaped.wait(timeout=2)
        assert not engine.tasks and not engine._unlaunched_tasks
        assert cpu.mempool.num_free_blocks == free
    finally:
        runtime.stop()


@pytest.mark.parametrize("entrypoint", ["sync_command", "sync_wait", "handoff", "handoff_try"])
def test_unlaunched_ttl_reaps_on_sync_and_handoff_entrypoints(monkeypatch, tmp_path, entrypoint):
    cache = _make_global_engine(monkeypatch, tmp_path, enable_ssd=False)
    engine = _wait_test_engine()
    engine.__dict__.update(_make_task_manager(cache).__dict__)
    cpu = cache.cpu_cache_engine
    free = cpu.mempool.num_free_blocks
    _create_unlaunched_put(engine)
    assert cpu.mempool.num_free_blocks == free - 2
    task = engine.tasks[1]
    task.created_at -= engine._unlaunched_task_ttl_s + 1
    engine._unlaunched_tasks[1] = task.created_at

    if entrypoint == "sync_wait":
        assert engine.wait(1, completely=True)[1].status == KVResponseStatus.NOTFOUND
    elif entrypoint == "handoff_try":
        engine._runtime = HandoffRuntime(engine)
        assert engine._runtime.try_call(lambda: not engine.tasks) == (True, True)
    else:
        if entrypoint == "handoff":
            engine._runtime = HandoffRuntime(engine)
        engine.cancel_tasks([])

    assert not engine.tasks and not engine._unlaunched_tasks
    assert cpu.mempool.num_free_blocks == free

def test_server_store_reservation_acknowledges_batch_launch_and_cancel(monkeypatch):
    monkeypatch.setenv("FLEXKV_SERVER_RPC_TIMEOUT_MS", "2000")
    engine = MagicMock()
    engine._runtime = None
    engine.cache_config = CacheConfig()
    tokens = np.arange(4)
    engine.put_match_batch.side_effect = lambda records, dp_client_id: [
        (r["task_id"], np.ones(len(r["token_ids"]), dtype=bool), True) for r in records
    ]
    engine.launch_tasks.side_effect = lambda **kwargs: kwargs["task_ids"]
    server, port, path, model, thread = _start_test_kvserver(engine)
    client = KVDPClient(port, model, dp_client_id=0)
    try:
        client.start_server_and_register()
        records = client.put_match_batch([dict(token_ids=tokens, mamba_aware=True), dict(token_ids=tokens)])
        ids = [r[0] for r in records]
        assert len(set(ids)) == 2
        assert all(tid >> DP_TASK_SEQUENCE_BITS == client.registration_identity[0] for tid in ids)
        assert engine.put_match_batch.call_args.args[0][0]["mamba_aware"]
        slots = [np.array([13])]
        assert client.launch_tasks(ids[:1], [tokens], mamba_slot_mappings=slots, wait_for_dispatch=True) == ids[:1]
        np.testing.assert_array_equal(engine.launch_tasks.call_args.kwargs["mamba_slot_mappings"][0], slots[0])
        client.cancel_tasks(ids[1:], wait_for_reply=True)
        engine.cancel_tasks.assert_called_with(ids[1:])
        engine.put_match_batch.side_effect = ValueError("reservation collision")
        with pytest.raises(RuntimeError, match="reservation collision"):
            client.put_match_batch([dict(token_ids=tokens)])
    finally:
        client.shutdown()
        thread.join(timeout=5)
        client.close()
        if os.path.exists(path):
            os.unlink(path)
    assert not thread.is_alive()
