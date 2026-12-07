"""Regression tests for lookup_kv fastpath, shm ring, and TaskRuntime concurrency safety."""

import ctypes
import datetime
import mmap
import multiprocessing as mp
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.block import PreparedPrefix
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.integration.sglang.local_lookup import (
    LocalLookupChannel,
    shm_ring_bytes,
    shm_ring_publish,
    shm_ring_wait,
)
from flexkv.kvmanager import KVManager
from flexkv.kvtask import TaskStatus
from flexkv.prefetch.coordinator import PrefetchCoordinator, PrefetchOptions
from flexkv.prefetch.handoff import HandoffRuntime
from flexkv.prefetch.runtime import TaskRuntime, on_runtime
from flexkv.transfer_manager import TransferManagerInterProcessHandle


pytestmark = pytest.mark.unit


def _run_startup_rank(rank: int, init_path: str, result_queue):
    dist.init_process_group(
        "gloo",
        init_method="file://" + init_path,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=3),
    )
    real_open = os.open

    def fail_on_follower(path, *args, **kwargs):
        if rank == 1 and str(path).startswith("/dev/shm/fkv_lkp_"):
            raise PermissionError("test: follower cannot open ring read-write")
        return real_open(path, *args, **kwargs)

    try:
        with patch.object(os, "open", fail_on_follower):
            ch = LocalLookupChannel.create(dist.group.WORLD, 2.0, writer=(rank == 0))
        result_queue.put((rank, ch is None, None))
    except Exception as exc:  # pragma: no cover
        result_queue.put((rank, False, repr(exc)))
    finally:
        dist.destroy_process_group()


def test_coordinator_never_double_commits_after_publication_failure():
    attempts = []

    class _Chunk:
        def __init__(self):
            self.begin = 0
            self.end = 32
            self.nbytes = 64
            self.done = True
            self.graph = SimpleNamespace(graph_id=7)

    class _Backend:
        def begin(self, *args, **kwargs):
            return {}

        def resolve(self, ctx):
            return 0, 32

        def reserve(self, *args):
            return _Chunk()

        def submit_batch(self, batch):
            pass

        def complete(self, chunk, completion):
            chunk.done = True

        def commit(self, ctx, chunk):
            attempts.append(len(attempts))
            raise RuntimeError("publication started, acknowledgement failed")

        def discard(self, ctx, chunk):
            pass

        def release(self, ctx):
            pass

        def result_end(self, ctx, committed):
            return committed

    coord = PrefetchCoordinator(_Backend(), max_sessions=4, max_reserved_bytes=1024)
    handle = coord.start([1] * 32, PrefetchOptions())
    coord.tick()
    with pytest.raises(RuntimeError, match="publication started"):
        coord.tick()
    with pytest.raises(RuntimeError, match="halted after publication failure"):
        coord.tick()
    assert attempts == [0]
    assert coord.snapshot(handle).loaded_tokens == 0


def test_transfer_handle_wait_zero_reports_child_exit_and_error_pipe():
    ctx = mp.get_context("spawn")

    # 1. Subprocess exited with non-zero exitcode while error pipe remains open
    h1 = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    h1._worker_error = None
    h1.result_parent_conn, h1.result_child_conn = ctx.Pipe()
    h1.error_parent_conn, h1.error_child_conn = ctx.Pipe(duplex=False)
    h1.process = ctx.Process(target=os._exit, args=(23,))
    h1.process.start()
    h1.process.join(3)
    try:
        with pytest.raises(RuntimeError, match=r"exited \(code=23\)"):
            h1.wait(0)
    finally:
        for conn in (h1.result_parent_conn, h1.result_child_conn, h1.error_parent_conn, h1.error_child_conn):
            conn.close()

    # 2. Error message on error_parent_conn while process has not exited
    h2 = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    h2._worker_error = None
    h2.process = None
    h2.result_parent_conn, h2.result_child_conn = ctx.Pipe()
    h2.error_parent_conn, h2.error_child_conn = ctx.Pipe(duplex=False)
    try:
        assert h2.wait(0) == []
        h2.error_child_conn.send("fatal worker error")
        with pytest.raises(RuntimeError, match="fatal worker error"):
            h2.wait(0)
    finally:
        for conn in (h2.result_parent_conn, h2.result_child_conn, h2.error_parent_conn, h2.error_child_conn):
            conn.close()


def test_handoff_runtime_compatible_with_kvmanager_get_match():
    tokens = np.arange(1, 17, dtype=np.int64)

    class _Leaf:
        def get_match(self, **kwargs):
            return 12, 3

    leaf = _Leaf()
    leaf._runtime = HandoffRuntime(leaf)
    mgr = SimpleNamespace(server_client_mode=False, kv_task_engine=leaf)
    res = KVManager.get_match(mgr, tokens, prepared_prefix=PreparedPrefix(tokens, 16, None))
    assert res == (12, 3)


def test_task_runtime_maintenance_and_background_progress_under_load():
    class _Engine:
        transfer_handles = ()

        def __init__(self):
            self.pumps = 0

        def _update_tasks(self, timeout=0):
            self.pumps += 1

        def _reap_completed_tasks(self):
            pass

        def _next_runtime_wakeup(self, poll):
            return poll

    eng = _Engine()
    rt = TaskRuntime(eng)
    rt.start()
    barrier = threading.Barrier(9)
    stop = threading.Event()

    def load_worker():
        barrier.wait()
        while not stop.is_set():
            rt.call(lambda: time.sleep(0.001))

    threads = [threading.Thread(target=load_worker) for _ in range(8)]
    for th in threads:
        th.start()
    try:
        barrier.wait()
        time.sleep(0.08)
        p0 = eng.pumps
        bg = rt.submit_background(lambda: True)
        time.sleep(0.35)
        assert bg.done() and bg.result() is True
        assert eng.pumps - p0 >= 3
    finally:
        stop.set()
        for th in threads:
            th.join(3)
        rt.stop()
    assert rt._callers_waiting == 0


def test_concurrent_inline_mutations_and_runtime_wakeup_race():
    """Stress inline @on_runtime(inline=True) mutations against _run wakeup iteration."""

    class _RaceEngine:
        transfer_handles = ()

        def __init__(self):
            self.tasks = {}
            self.graph_to_task = {}
            self._terminal_tasks = {}
            self._seq = 0
            self._prefetch = SimpleNamespace(
                sessions={},
                tick=self._tick,
            )

        def _tick(self):
            # Mutate sessions dict from control thread
            k = self._seq & 7
            self._prefetch.sessions[k] = SimpleNamespace(
                reason=None,
                target=32,
                cursor=16,
                chunks={},
                options=SimpleNamespace(max_inflight_chunks=2),
            )
            if (k + 4) & 7 in self._prefetch.sessions:
                self._prefetch.sessions.pop((k + 4) & 7, None)
            return 1

        def _update_tasks(self, timeout=0):
            pass

        def _reap_completed_tasks(self):
            pass

        def _next_runtime_wakeup(self, poll):
            # Exact iteration pattern of KVTaskEngine._next_runtime_wakeup
            if any(
                self.tasks[tid].status == TaskStatus.RUNNING
                for tid in self.graph_to_task.values()
            ):
                return poll
            for _ in self._prefetch.sessions.values():
                pass
            if self._terminal_tasks:
                _ = next(iter(self._terminal_tasks.values()))
            return 0.0005

        @on_runtime(inline=True)
        def fast_mutate(self):
            self._seq += 1
            tid = self._seq
            gid = tid + 100000
            self.tasks[tid] = SimpleNamespace(status=TaskStatus.UNREADY)
            self.graph_to_task[gid] = tid
            if len(self.graph_to_task) > 16:
                old_gid = next(iter(self.graph_to_task))
                old_tid = self.graph_to_task.pop(old_gid)
                self.tasks.pop(old_tid, None)
                self._terminal_tasks[old_tid] = time.monotonic()
                if len(self._terminal_tasks) > 16:
                    self._terminal_tasks.pop(next(iter(self._terminal_tasks)), None)
            return tid

        @on_runtime
        def slow_rpc(self):
            return self._seq

    eng = _RaceEngine()
    rt = TaskRuntime(eng, poll_s=0.0005)
    eng._runtime = rt
    rt.start()
    stop = threading.Event()
    errors = []

    def inline_hammer():
        try:
            while not stop.is_set():
                eng.fast_mutate()
                rt.notify()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def slow_hammer():
        try:
            while not stop.is_set():
                eng.slow_rpc()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    workers = [threading.Thread(target=inline_hammer) for _ in range(4)] + [
        threading.Thread(target=slow_hammer) for _ in range(4)
    ]
    for w in workers:
        w.start()
    try:
        time.sleep(0.35)
    finally:
        stop.set()
        for w in workers:
            w.join(3)
        rt.stop()

    assert not errors, f"Worker raised: {errors}"
    assert rt.error is None, f"TaskRuntime crashed with: {rt.error!r}"
    assert rt._callers_waiting == 0


@pytest.mark.skipif(
    not hasattr(pytest.importorskip("flexkv.c_ext"), "CRadixTreeIndex"),
    reason="requires flexkv.c_ext",
)
def test_count_only_matches_dense_mask_across_queries():
    mc = ModelConfig(
        num_layers=4,
        num_kv_heads=1,
        head_size=128,
        kv_dim=1,
        dtype=torch.bfloat16,
        tp_size=1,
        dp_size=1,
    )
    cc = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=False,
        num_cpu_blocks=32,
    )
    cc.swa = SWAPoolConfig(
        enabled=True,
        num_slots=8,
        num_swa_layers=1,
        bytes_per_token_per_layer=64,
    )
    cc.enable_swa_transfer = True

    eng = GlobalCacheEngine(cc, mc)
    rng = np.random.default_rng(197)
    tokens = rng.integers(1, 50000, 128, dtype=np.int64)
    put_mask = np.ones(64, dtype=np.int64)
    put_slots = np.arange(64, dtype=np.int64)
    _g, _rm, put_cb, put_opcb, _ = eng.put(1, tokens[:64], put_mask, put_slots, dp_client_id=0)
    for c in put_opcb.values():
        c()
    put_cb()

    for n in (0, 15, 16, 32, 63, 64, 65, 81, 127):
        for miss in (False, True):
            for start in (0, 16, 48):
                for swa in (False, True):
                    for ns in (None, ["other_ns"]):
                        q = tokens[:n].copy()
                        if miss and n > 0:
                            q[0] ^= 1

                        mask_dense = np.arange(n) >= start
                        slots_dense = np.arange(int(mask_dense.sum()), dtype=np.int64)
                        g_ref, ret_ref, cb_ref, opcb_ref, _ = eng.get(
                            10, q, mask_dense.copy(), slots_dense, 0, namespace=ns, swa_aware=swa
                        )
                        hit_ref = int(np.sum(ret_ref))
                        ops_ref = []
                        if g_ref is not None and hit_ref:
                            g_ref.set_gpu_blocks(
                                np.arange(12, 12 + hit_ref // 16, dtype=np.int64),
                                np.array([97], dtype=np.int64),
                            )
                            ops_ref = [
                                (op.transfer_type.name, bool(op.is_swa), op.src_block_ids.tolist(), op.dst_block_ids.tolist())
                                for op in g_ref._op_map.values()
                                if op.transfer_type.name != "VIRTUAL"
                            ]
                        for c in opcb_ref.values():
                            c()
                        if cb_ref:
                            cb_ref()

                        mask_fast = np.arange(n) >= start
                        mask_fast.flags.writeable = False
                        g_opt, ret_opt, cb_opt, opcb_opt, _ = eng.get(
                            10,
                            q,
                            mask_fast,
                            np.empty(0, dtype=np.int64),
                            0,
                            namespace=ns,
                            swa_aware=swa,
                            unbound_gpu_slots=True,
                            count_only=True,
                        )
                        hit_opt = (
                            ret_opt
                            if type(ret_opt) is int
                            else (ret_opt.stop - ret_opt.start if hasattr(ret_opt, "stop") else int(np.sum(ret_opt)))
                        )
                        ops_opt = []
                        if g_opt is not None and hit_opt:
                            g_opt.set_gpu_blocks(
                                np.arange(12, 12 + hit_opt // 16, dtype=np.int64),
                                np.array([97], dtype=np.int64),
                            )
                            ops_opt = [
                                (op.transfer_type.name, bool(op.is_swa), op.src_block_ids.tolist(), op.dst_block_ids.tolist())
                                for op in g_opt._op_map.values()
                                if op.transfer_type.name != "VIRTUAL"
                            ]
                        for c in opcb_opt.values():
                            c()
                        if cb_opt:
                            cb_opt()

                        assert hit_opt == hit_ref
                        assert ops_opt == ops_ref


def test_fallback_env_switches(monkeypatch):
    monkeypatch.setenv("FLEXKV_INLINE_RUNTIME_CALL", "0")
    rt = TaskRuntime(SimpleNamespace(transfer_handles=()))
    assert rt.can_run_inline() is False

    monkeypatch.setenv("FLEXKV_LOOKUP_COUNT_ONLY", "0")
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 16
    conn._swa_kv_pool = None
    conn._chunked_prefetch = False
    conn._sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
    conn._new_op_context = lambda *a, **k: SimpleNamespace(task_id=-1)
    conn._log_cache_op = lambda *a, **k: None
    conn._prepared_prefix_for = lambda rid: None
    conn.kv_manager = MagicMock()
    conn.kv_manager.get_match.return_value = (-1, np.zeros(16, dtype=np.bool_))
    assert conn.lookup_kv([1] * 16, torch.ones(16, dtype=torch.bool)) == (-1, 0)
    assert conn.kv_manager.get_match.call_args.kwargs["count_only"] is False


@pytest.mark.skipif(shm_ring_bytes is None, reason="native shm_ring bindings unavailable")
def test_shm_ring_full_boundary_check_tag_and_concurrent_close():
    mm = mmap.mmap(-1, shm_ring_bytes())
    buf = ctypes.c_char.from_buffer(mm)
    addr = ctypes.addressof(buf)
    del buf

    # 1. Full 1024-slot boundary + check_tag verification
    for seq in range(1, 1025):
        shm_ring_publish(addr, 2, seq, seq, seq * 2, 0.2, seq * 7)
    assert shm_ring_wait(addr, 1, 1, 0.2, 7) == (1, 2)
    shm_ring_publish(addr, 2, 1025, 1025, 2050, 0.05, 1025 * 7)
    for seq in range(2, 1026):
        assert shm_ring_wait(addr, 1, seq, 0.2, seq * 7) == (seq, seq * 2)

    # 2. Mismatched check_tag raises desync error and closes ring
    shm_ring_publish(addr, 2, 1026, 9, 16, 0.2, 111)
    with pytest.raises(RuntimeError, match="check_tag mismatch"):
        shm_ring_wait(addr, 1, 1026, 0.2, 222)
    mm.close()

    # 3. Concurrent close() while follower is spinning in shm_ring_wait must not segfault
    mm2 = mmap.mmap(-1, shm_ring_bytes())
    buf2 = ctypes.c_char.from_buffer(mm2)
    addr2 = ctypes.addressof(buf2)
    del buf2
    ch = LocalLookupChannel(mm2, addr2, rank=1, world_size=2, timeout=5.0)
    caught = []

    def waiter():
        try:
            ch.share(-1, 0, check_tag=1)
        except RuntimeError as exc:
            caught.append(str(exc))

    th = threading.Thread(target=waiter)
    th.start()
    time.sleep(0.015)
    ch.close()
    th.join(2)
    assert not th.is_alive()
    assert len(caught) == 1 and "closed" in caught[0]
    assert ch._mm is None and ch._addr == 0


@pytest.mark.skipif(shm_ring_bytes is None, reason="native shm_ring bindings unavailable")
def test_local_lookup_channel_collective_fallback_on_single_rank_open_failure():
    before = set(p for p in os.listdir("/dev/shm") if p.startswith("fkv_lkp_")) if os.path.isdir("/dev/shm") else set()
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_run_startup_rank, args=(r, tmpdir + "/rdzv", q)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(15)
            assert p.exitcode == 0
        results = dict((r, (fallback, err)) for r, fallback, err in [q.get(timeout=2), q.get(timeout=2)])
        assert results == {0: (True, None), 1: (True, None)}
    if os.path.isdir("/dev/shm"):
        after = set(p for p in os.listdir("/dev/shm") if p.startswith("fkv_lkp_"))
        assert after - before == set()


def test_runtime_is_owner_unconditional_for_control_thread():
    """M1: control thread remains is_owner even while an inline caller holds _gate."""
    entered_inline = threading.Event()
    checked_control = threading.Event()
    control_saw_owner = []

    class _Engine:
        transfer_handles = ()

        def _update_tasks(self, timeout=0):
            pass

        def _reap_completed_tasks(self):
            pass

        def _next_runtime_wakeup(self, poll):
            return poll

    rt = TaskRuntime(_Engine())

    def _control_probe():
        assert entered_inline.wait(2)
        control_saw_owner.append(rt.is_owner)
        checked_control.set()

    rt.thread = threading.Thread(target=_control_probe, name="flexkv-task-control-test")
    rt.thread.start()

    @on_runtime(inline=True)
    def _inline_fn(_self):
        assert rt.is_owner is True
        entered_inline.set()
        assert checked_control.wait(2)
        return "ok"

    holder = SimpleNamespace(_runtime=rt)
    assert _inline_fn(holder) == "ok"
    rt.thread.join(2)
    assert control_saw_owner == [True]
    # Once _gate is released, even if _inline_owner_ident were stale, is_owner must be False.
    rt._inline_owner_ident = threading.get_ident()
    try:
        assert rt.is_owner is False
    finally:
        rt._inline_owner_ident = None


def test_count_only_input_validation_and_early_return_guards(monkeypatch):
    """M2: explicit ValueError validation (active under python -O) and plan callback/op guards."""
    from flexkv.cache.cache_engine import GlobalCacheEngine

    with pytest.raises(ValueError, match="token_ids must be a 1-D int64 ndarray"):
        GlobalCacheEngine._check_unbound_input(np.ones(16, dtype=np.int32), np.ones(16, dtype=np.bool_))
    with pytest.raises(ValueError, match="token_mask must be a 1-D ndarray"):
        GlobalCacheEngine._check_unbound_input(np.ones(16, dtype=np.int64), np.ones(8, dtype=np.bool_))
    GlobalCacheEngine._check_unbound_input(np.ones(16, dtype=np.int64), None)

    cache_cfg = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        enable_ssd=False,
        enable_remote=False,
        num_cpu_blocks=32,
    )
    model_cfg = ModelConfig(
        num_layers=4,
        num_kv_heads=1,
        head_size=128,
        kv_dim=1,
        dtype=torch.bfloat16,
        tp_size=1,
        dp_size=1,
    )
    eng = GlobalCacheEngine(cache_cfg, model_cfg)
    tok = np.arange(32, dtype=np.int64)
    # token_mask=None on unbound_gpu_slots + count_only
    g, ret, cb, opcb, _ = eng.get(
        request_id=1,
        token_ids=tok,
        token_mask=None,
        slot_mapping=np.empty(0, dtype=np.int64),
        dp_client_id=0,
        unbound_gpu_slots=True,
        count_only=True,
    )
    assert g is None and ret == 0 and cb is None and opcb == {}

    # Non-empty op_callback_dict must NOT bypass callback/graph construction
    orig_local = eng._get_impl_local

    def _plan_with_op_cb(*args, **kwargs):
        plan = orig_local(*args, **kwargs)
        plan.op_callback_dict[999] = lambda: None
        return plan

    monkeypatch.setattr(eng, "_get_impl_local", _plan_with_op_cb)
    g2, ret2, cb2, opcb2, _ = eng.get(
        request_id=2,
        token_ids=tok,
        token_mask=np.ones(32, dtype=np.bool_),
        slot_mapping=np.empty(0, dtype=np.int64),
        dp_client_id=0,
        unbound_gpu_slots=True,
        count_only=True,
    )
    assert g2 is not None and 999 in opcb2


def test_main_thread_uses_nogil_hash_for_long_sequences(monkeypatch):
    """M3: main thread must also take _gen_hashes_nogil when token_ids.size >= 4096."""
    from flexkv import c_ext
    from flexkv.common import hash_utils

    assert threading.current_thread() is threading.main_thread()
    called = []
    orig = c_ext.gen_hashes

    def _fake_nogil(hasher, t_in, tpb, out):
        called.append(int(t_in.numel()))
        orig(hasher, t_in, tpb, out)

    monkeypatch.setattr(hash_utils, "_gen_hashes_nogil", lambda: _fake_nogil)
    tokens = np.arange(4096, dtype=np.int64)
    hashes = hash_utils.gen_hashes(tokens, 16)
    assert called == [4096]
    assert hashes.shape == (256, 2)
