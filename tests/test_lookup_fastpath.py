"""Regression tests for DSV4.1 lookup_kv fastpath, shm ring, and TaskRuntime safety."""

import ctypes
import datetime
import mmap
import multiprocessing as mp
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch.distributed as dist

from flexkv.common.block import PreparedPrefix
from flexkv.integration.sglang.local_lookup import (
    LocalLookupChannel,
    shm_ring_bytes,
    shm_ring_publish,
    shm_ring_wait,
)
from flexkv.kvmanager import KVManager
from flexkv.prefetch.coordinator import PrefetchCoordinator, PrefetchOptions
from flexkv.prefetch.handoff import HandoffRuntime
from flexkv.prefetch.runtime import TaskRuntime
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


@pytest.mark.skipif(shm_ring_bytes is None, reason="native shm_ring bindings unavailable")
def test_shm_ring_full_boundary_and_close_safety():
    mm = mmap.mmap(-1, shm_ring_bytes())
    buf = ctypes.c_char.from_buffer(mm)
    addr = ctypes.addressof(buf)
    del buf
    for seq in range(1, 1025):
        shm_ring_publish(addr, 2, seq, seq, seq * 2, 0.2)
    assert shm_ring_wait(addr, 1, 1, 0.2) == (1, 2)
    shm_ring_publish(addr, 2, 1025, 1025, 2050, 0.05)
    for seq in range(2, 1026):
        assert shm_ring_wait(addr, 1, seq, 0.2) == (seq, seq * 2)
    mm.close()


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
