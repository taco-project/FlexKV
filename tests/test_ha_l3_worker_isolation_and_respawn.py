"""Real scheduler, pipes and spawned processes with CPU memory and a gated fake SDK."""

import ctypes
import os
import pickle
import queue
import struct
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

# Reuse the CPU import shim in both pytest and the spawn interpreter.
from tests.test_mooncake_p0_isolation_and_fallback import transfer_engine_mod, worker_mod

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType, WorkerKey
from flexkv.external import mooncake_store_utils
from flexkv.external.mooncake_store_keys import PoolKind, format_hash_key
from flexkv.transfer.worker_op import TransferWorkerError, WorkerTransferOp, WorkerTransferResult

pytestmark = pytest.mark.unit

_MISSING_BLOCK_HASH = 99
_SHORT_READ_BLOCK_HASH = 98


def _wait(predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for worker state"
        time.sleep(0.005)


class _Store(mooncake_store_utils.MooncakeStoreClient):
    def __init__(self, path, finished):
        self.path = path
        self.finished = finished
        super().__init__(SimpleNamespace(max_get_batch_bytes=0))

    def setup(self):
        self._store = self
        self._is_setup = True

    def register_buffer(self, tensor_or_ptr, size=0):
        if isinstance(tensor_or_ptr, torch.Tensor):
            ptr = tensor_or_ptr.data_ptr()
            size = tensor_or_ptr.numel() * tensor_or_ptr.element_size()
        else:
            ptr = int(tensor_or_ptr)
        self.region = (ptr, ptr + size)
        (self.path / f"register-{os.getpid()}").write_text(str(threading.get_ident()))
        if (self.path / "wedge-init-once").exists():
            (self.path / "wedge-init-once").unlink()
            threading.Event().wait()
        if (self.path / "exit-init-once").exists():
            (self.path / "exit-init-once").unlink()
            os._exit(2)
        fail_once = self.path / "fail-init-once"
        if fail_once.exists():
            fail_once.unlink()
            raise RuntimeError("injected registration failure")
        if (self.path / "hold-init").exists():
            _wait(lambda: not (self.path / "hold-init").exists())

    def unregister_buffer(self, buffer_or_ptr):
        ptr = buffer_or_ptr.data_ptr() if isinstance(buffer_or_ptr, torch.Tensor) else int(buffer_or_ptr)
        assert ptr == self.region[0]
        if (self.path / "slow-unregister").exists():
            time.sleep(4.2)
        (self.path / f"unregister-{os.getpid()}").touch()

    def _lookup_key_peers(self, keys):
        return {key: [key] for key in keys}

    def _access(self, keys, ptrs, sizes):
        with (self.path / "calls").open("a") as out:
            print(os.getpid(), threading.get_ident(), *keys, file=out)
        if (self.path / "truncate-completion").exists():
            (self.path / "truncate-completion").unlink()
            writer = self.finished._writer
            os.write(writer.fileno(), struct.pack("!i", 4096) + b"partial")
            # Keep the truncated frame open until the test explicitly closes
            # it or kills this process. Local copies must still make progress.
            _wait(lambda: not (self.path / "hold-frame").exists())
            writer.close()
        _wait(lambda: not (self.path / "hold-sdk").exists())
        for ptr, size in zip(ptrs, sizes, strict=True):
            assert self.region[0] <= ptr < ptr + size <= self.region[1]
            _ = ctypes.c_ubyte.from_address(ptr).value  # The SDK still owns the page here.
        missing_hash = format_hash_key(_MISSING_BLOCK_HASH)
        return [key.partition("_")[0] != missing_hash for key in keys]

    def batch_put(self, key_strs, buffer_ptrs, buffer_sizes):
        return self._access(key_strs, buffer_ptrs, buffer_sizes)

    def batch_get_into(self, keys, ptrs, sizes):
        short_read_hash = format_hash_key(_SHORT_READ_BLOCK_HASH)
        result = []
        for key, size, ok in zip(keys, sizes, self._access(keys, ptrs, sizes), strict=True):
            if key.partition("_")[0] == short_read_hash:
                result.append(size - 1)
            else:
                result.append(size if ok else -704)
        return result


class _CpuMooncake(worker_mod.MooncakeStoreTransferWorker):
    def __init__(self, worker_id, conn, finished, op_buffer, path, **kwargs):
        self.path = path
        layout = KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, 1, 16, 1, 1, 1)
        with patch.object(mooncake_store_utils, "MooncakeStoreClient", return_value=_Store(path, finished)), \
             patch.object(mooncake_store_utils.MooncakeStoreConfig, "from_file", return_value=None):
            super().__init__(worker_id, conn, finished, op_buffer,
                             torch.zeros(layout.kv_shape, dtype=torch.uint8),
                             layout, torch.uint8, SimpleNamespace(mooncake_mr_split_policy="strict"),
                             **kwargs)

    def _control_barrier(self, payload):
        return True

    def _run_read_item_on_lane(self, item):
        if (self.path / "observe-read-lanes").exists():
            first = item[0] if isinstance(item, list) else item
            (self.path / f"admitted-{first.transfer_op_id}").touch()
        super()._run_read_item_on_lane(item)

    def shutdown(self):
        # Keep the worker alive after the ready pipe closes on failed init.
        # This makes the parent observe the EOF before the process sentinel.
        if not self._mooncake_registered_regions and (self.path / "hold-failed-cleanup").exists():
            _wait(lambda: not (self.path / "hold-failed-cleanup").exists())
        super().shutdown()


class _CpuCopy(worker_mod.TransferWorkerBase):
    def __init__(self, worker_id, conn, finished, op_buffer, pages):
        super().__init__(worker_id, conn, finished, op_buffer)
        self.pages = pages

    def launch_transfer(self, op):
        src = self.op_buffer_tensor[op.src_slot_id, :op.valid_block_num].long()
        dst = self.op_buffer_tensor[op.dst_slot_id, :op.valid_block_num].long()
        self.pages[dst] = self.pages[src]
        return True

    def _transfer_impl(self, *args):
        raise AssertionError("unexpected transfer")


def _graph(kind, key=1, *, swa=False):
    graph = TransferOpGraph.create_empty_graph()
    op = TransferOp(graph_id=graph.graph_id, transfer_type=kind,
                    src_block_ids=np.asarray([1]), dst_block_ids=np.asarray([2]),
                    mooncake_store_block_hashes=[key],
                    mooncake_store_swa_block_hashes=[key] if swa else None, is_swa=swa)
    graph.add_transfer_op(op)
    return graph, op


@contextmanager
def _engine(path, kind=TransferType.H2REMOTE, *, swa=False, shared=False, joint=False):
    gpu = SimpleNamespace(kv_layout=SimpleNamespace(num_layer=1), gpu_device_id=None)
    engine = transfer_engine_mod.TransferEngine(
        {WorkerKey(): [gpu]}, SimpleNamespace(num_layers=1, token_size_in_bytes=2),
        SimpleNamespace(num_cpu_blocks=16, tokens_per_block=1, enable_kv_sharing=False),
    )
    engine._init_remote_recovery()
    pages = torch.arange(32).share_memory_()
    pages[1:3] = torch.tensor([37, 0])
    args = engine.mp_ctx, engine.finished_ops_queue, engine.pin_buffer.get_buffer()
    local = _CpuCopy.create_worker(*args, pages=pages)
    remote = _CpuMooncake.create_worker(*args, path=path, pool_kind=PoolKind.SWA if swa else PoolKind.KV,
                                        read_only=kind == TransferType.REMOTE2H and not shared)
    engine._worker_map = {TransferType.H2D: local, TransferType.D2H: local}
    engine._swa_worker_map = {}
    if swa:
        engine._swa_worker_map[TransferType.D2H] = _CpuCopy.create_worker(*args, pages=pages.clone().share_memory_())
    mapping = engine._swa_worker_map if swa else engine._worker_map
    mapping[kind] = remote
    if shared:
        mapping[TransferType.REMOTE2H] = remote
    engine.mooncake_store_worker = remote
    if joint:
        full_path = path / "full"
        full_path.mkdir()
        engine._worker_map[kind] = _CpuMooncake.create_worker(*args, path=full_path, read_only=True)
    try:
        for handle in engine._collect_worker_handles():
            assert handle.ready_event.wait(12)
        engine._running = True
        engine._scheduler_thread = threading.Thread(target=engine._scheduler_loop, daemon=True)
        engine._scheduler_thread.start()
        yield engine, pages, remote
    finally:
        if engine._running:
            engine.shutdown()
        elif not hasattr(engine, "_scheduler_thread"):
            engine._shutdown_worker_handles(engine._collect_worker_handles())
        for q in (engine.finished_ops_queue, engine.completed_queue, engine.task_queue):
            q.close()
            q.join_thread()


def _success(engine, kind, *, swa=False):
    graph, op = _graph(kind, swa=swa)
    engine.submit_transfer_graph(graph)
    first = engine.completed_queue.get(timeout=2)
    assert (first.op_id, first.graph_id) == (op.op_id, graph.graph_id)
    assert engine.completed_queue.get(timeout=2).is_graph_completed()
    return first.block_results


def test_remote_get_completion_preserves_cache_miss_vs_short_read(tmp_path):
    with _engine(tmp_path, TransferType.REMOTE2H) as (engine, _, _):
        for key, expected in ((_MISSING_BLOCK_HASH, True), (_SHORT_READ_BLOCK_HASH, False)):
            graph, op = _graph(TransferType.REMOTE2H, key)
            engine.submit_transfer_graph(graph)
            result = engine.completed_queue.get(timeout=2)
            assert result.to_tuple() == (graph.graph_id, op.op_id)
            assert result.block_results == (False,)
            assert result.clean_cache_miss is expected
            assert engine.completed_queue.get(timeout=2).is_graph_completed()


@pytest.mark.parametrize("fan_out", [False, True])
@pytest.mark.parametrize(("completions", "expected_miss"), [
    ((((False,), True), ((True,), False)), True),
    ((((True,), False), ((False,), True)), True),
    ((((False,), True), ((False,), False)), False),
    ((((False,), False), ((False,), True)), False),
    ((((), True), ((False,), True)), False),
])
def test_remote_completion_merge_preserves_faults(tmp_path, fan_out, completions, expected_miss):
    kind = TransferType.REMOTE2H
    with _engine(tmp_path, kind) as (engine, _, worker):
        accepted = queue.Queue()
        if fan_out:
            engine._worker_map[kind] = {
                WorkerKey(pp_rank=rank): SimpleNamespace(submit_transfer=accepted.put)
                for rank in range(2)
            }
        else:
            def submit_twice(op):
                op.pending_count += 1
                accepted.put(op)
                accepted.put(op)

            engine._worker_map[kind] = SimpleNamespace(submit_transfer=submit_twice)
        try:
            graph, op = _graph(kind)
            engine.submit_transfer_graph(graph)
            for bitmap, clean_miss in completions:
                replica = accepted.get(timeout=2)
                engine.finished_ops_queue.put(
                    WorkerTransferResult(replica.op_id, bitmap, clean_cache_miss=clean_miss)
                )
            result = engine.completed_queue.get(timeout=2)
            assert result.to_tuple() == (graph.graph_id, op.op_id)
            assert result.block_results == (False,)
            assert result.clean_cache_miss is expected_miss
            assert engine.completed_queue.get(timeout=2).is_graph_completed()
        finally:
            engine._worker_map[kind] = worker


@pytest.mark.parametrize("kind,swa,shared", [
    (TransferType.REMOTE2H, True, False),  # External crash on a SWA GET.
    (TransferType.H2REMOTE, False, True),  # Both directions share a dead process.
    (TransferType.H2REMOTE, False, False),  # Permanent PUT hang triggers its own exit.
])
def test_exit_fences_leases_and_respawn_restores_only_dead_slot(tmp_path, monkeypatch, kind, swa, shared):
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "0.01")
    monkeypatch.setenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", "0" if shared else "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_TIMEOUT_S", "0.08")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_WEDGED_EXIT_S", "0.5")
    with _engine(tmp_path, kind, swa=swa, shared=shared) as (engine, pages, dead):
        old_pid = dead.process.pid
        (tmp_path / "hold-sdk").touch()
        (tmp_path / "hold-init").touch()
        if swa or shared:
            (tmp_path / "hold-frame").touch()
            (tmp_path / "truncate-completion").touch()
        if shared:
            (tmp_path / "fail-init-once").touch()
        graph, op = _graph(kind, swa=swa)
        engine.submit_transfer_graph(graph)
        _wait((tmp_path / "calls").exists)
        pending_graphs = {graph.graph_id}
        if swa:
            # A second lane takes its own lease on the very same blocks.
            second, _ = _graph(kind, 2, swa=True)
            engine.submit_transfer_graph(second)
            _wait(lambda: len((tmp_path / "calls").read_text().splitlines()) == 2)
            pending_graphs.add(second.graph_id)
        _success(engine, TransferType.H2D)
        assert pages[2] == 37
        assert engine.pin_buffer.status()["used_slots"] == 2
        with pytest.raises(queue.Empty):
            engine.completed_queue.get(timeout=0.02)
        assert dead.process.is_alive()
        if swa:
            (tmp_path / "hold-frame").unlink()
            # EOF without process exit still cannot release the SDK's pages.
            _success(engine, TransferType.H2D)
            with pytest.raises(queue.Empty):
                engine.completed_queue.get(timeout=0.05)
            assert engine.pin_buffer.status()["used_slots"] == 2
            dead.process.kill()
        # Both shared and dedicated PUT workers have to exit without new traffic.
        messages = [engine.completed_queue.get(timeout=3) for _ in range(2 * len(pending_graphs))]
        assert {m.graph_id for m in messages if m.block_results == (False,)} == pending_graphs
        assert {m.graph_id for m in messages if m.is_graph_completed()} == pending_graphs
        with pytest.raises(ProcessLookupError):
            os.kill(old_pid, 0)
        assert op.op_id not in engine.op_id_to_op
        assert engine.pin_buffer.status()["used_slots"] == 0

        registration_timeout = 12.0
        if shared:
            # The first replacement fails registration on purpose. The test
            # waits for two child startups plus retry and scheduling overhead.
            init_timeout = float(os.environ.get("FLEXKV_TEST_REMOTE_INIT_TIMEOUT_S", "4"))
            registration_timeout = max(registration_timeout, 2 * init_timeout + 1.0)
        _wait(
            lambda: len(list(tmp_path.glob("register-*"))) == (3 if shared else 2),
            timeout=registration_timeout,
        )
        # The replacement is still inside MR registration. No request may go
        # into either generation's pipe during this potentially long handshake.
        graph, _ = _graph(TransferType.REMOTE2H if shared else kind, swa=swa)
        started = time.monotonic()
        engine.submit_transfer_graph(graph)
        failed = engine.completed_queue.get(timeout=0.25)
        assert failed.graph_id == graph.graph_id
        if swa or not shared:
            assert failed.block_results == (False,)
            assert engine.completed_queue.get(timeout=0.25).is_graph_completed()
        else:
            assert failed.is_graph_failed()
        assert time.monotonic() - started < 0.25
        assert len((tmp_path / "calls").read_text().splitlines()) == len(pending_graphs)
        assert dead.transfer_conn.closed and dead.finished_ops_queue._reader.closed
        assert dead._remote_sender.join(0)
        pages[2] = 0
        _success(engine, TransferType.H2D)
        assert pages[2] == 37

        (tmp_path / "hold-sdk").unlink()
        (tmp_path / "hold-frame").unlink(missing_ok=True)
        (tmp_path / "hold-init").unlink()
        _wait(lambda: not engine._degraded_remote_workers)
        mapping = engine._swa_worker_map if swa else engine._worker_map
        assert mapping[kind] is engine.mooncake_store_worker
        assert mapping[kind].process.pid != old_pid
        assert _success(engine, kind, swa=swa) == (True,)
        if shared:
            assert mapping[TransferType.REMOTE2H] is mapping[kind]
            assert _success(engine, TransferType.REMOTE2H) == (True,)
        assert not engine._fatal_error
        assert engine.pin_buffer.status()["used_slots"] == 0


def test_slow_put_unwinds_in_grace_and_watchdog_spares_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_TIMEOUT_S", "0.05")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_WEDGED_EXIT_S", "0.3")
    with _engine(tmp_path) as (engine, _, handle):
        (tmp_path / "hold-sdk").touch()
        slow, _ = _graph(TransferType.H2REMOTE)
        engine.submit_transfer_graph(slow)
        _wait((tmp_path / "calls").exists)
        assert (tmp_path / "calls").read_text().split()[1] == (tmp_path / f"register-{handle.process.pid}").read_text()
        _wait(lambda: handle._put_overdue.value)
        assert _success(engine, TransferType.H2REMOTE) == (False,)
        assert engine.pin_buffer.status()["used_slots"] == 2
        (tmp_path / "hold-sdk").unlink()
        result = engine.completed_queue.get(timeout=1)
        assert result.graph_id == slow.graph_id and result.block_results == (True,)
        assert engine.completed_queue.get(timeout=1).is_graph_completed()
        time.sleep(0.32)
        assert engine.mooncake_store_worker is handle and handle.process.is_alive()
        assert _success(engine, TransferType.H2REMOTE) == (True,)


def test_shutdown_cancels_replacement_inside_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "0.01")
    with _engine(tmp_path) as (engine, _, dead):
        pid = dead.process.pid
        (tmp_path / "hold-init").touch()
        dead.process.kill()
        _wait(lambda: len(list(tmp_path.glob("register-*"))) == 2)
        candidate = next(p for p in tmp_path.glob("register-*") if p.name != f"register-{pid}")
        threads = list(engine._respawn_threads)
        start = time.monotonic()
        engine.shutdown()
        assert time.monotonic() - start < 3
        assert threads and not any(t.is_alive() for t in threads)
        with pytest.raises(ProcessLookupError):
            os.kill(int(candidate.name.split("-")[1]), 0)


@pytest.mark.parametrize("local", [True, False])
def test_local_crash_and_opt_out_still_latch_fatal(tmp_path, monkeypatch, local):
    monkeypatch.setenv("FLEXKV_ISOLATE_REMOTE_WORKER_FAULTS", "1" if local else "0")
    with _engine(tmp_path) as (engine, _, remote):
        if local:
            engine._worker_map[TransferType.H2D].process.kill()
        else:
            # A partial request write is ambiguous even in fail-stop mode.
            remote._fail_unsent(_wire(TransferType.H2REMOTE, 1), BrokenPipeError())
        assert isinstance(engine.completed_queue.get(timeout=2), TransferWorkerError)
        with pytest.raises(TransferWorkerError):
            engine.check_health()


def test_dispatch_error_drains_accepted_replica_and_runs_sibling_graph(tmp_path):
    with _engine(tmp_path) as (engine, pages, _):
        _success(engine, TransferType.H2D)
        accepted = queue.Queue()
        engine._worker_map[TransferType.D2H] = {
            WorkerKey(pp_rank=0): SimpleNamespace(submit_transfer=accepted.put),
            WorkerKey(pp_rank=1): Mock(submit_transfer=Mock(side_effect=BrokenPipeError())),
        }
        doomed, _ = _graph(TransferType.D2H)
        missing, _ = _graph(TransferType.H2DISK)
        healthy, _ = _graph(TransferType.H2D)
        try:
            engine.submit_transfer_graph([doomed, missing, healthy])
            replica = accepted.get(timeout=2)
            messages = [engine.completed_queue.get(timeout=2) for _ in range(3)]
            assert {m.graph_id for m in messages if m.is_graph_failed()} == {missing.graph_id}
            assert {m.graph_id for m in messages if m.is_graph_completed()} == {healthy.graph_id}
            assert pages[2] == 37 and engine.pin_buffer.status()["used_slots"] == 2
            engine.finished_ops_queue.put(replica.op_id)
            failed = engine.completed_queue.get(timeout=2)
            assert failed.is_graph_failed() and failed.graph_id == doomed.graph_id
            assert not engine._child_id_to_child and not engine.op_id_to_op
            assert engine.pin_buffer.status()["used_slots"] == 0
        finally:
            del engine._worker_map[TransferType.D2H]


def _wire(kind, key):
    return WorkerTransferOp(_graph(kind, key)[1])


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("timeout", ["0", "15"])
def test_put_runs_inline_and_preserves_block_results(tmp_path, monkeypatch, merged, timeout):
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_TIMEOUT_S", timeout)
    results = queue.Queue()
    worker = _CpuMooncake(1, None, results, None, tmp_path)
    ops = [_wire(TransferType.H2REMOTE, _MISSING_BLOCK_HASH)]
    if merged:
        ops.append(_wire(TransferType.H2REMOTE, 2))
    try:
        worker._dispatch_transfer_item(ops if merged else ops[0])
        for index, op in enumerate(ops):
            result, ok, _ = results.get_nowait()
            assert ok and result.transfer_op_id == op.transfer_op_id
            assert result.block_results == (index != 0,)
        calls = (tmp_path / "calls").read_text().splitlines()
        assert len(calls) == 1 and int(calls[0].split()[1]) == threading.get_ident()
    finally:
        worker.shutdown()


def test_wedged_read_rejects_control_and_shutdown_retains_mrs(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_CONTROL_DRAIN_TIMEOUT_S", "0.04")
    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", "2")
    q, conn = queue.Queue(), Mock()
    worker = _CpuMooncake(1, conn, q, None, tmp_path, read_only=True)
    (tmp_path / "hold-sdk").touch()
    try:
        worker._dispatch_transfer_item(_wire(TransferType.REMOTE2H, 17))
        _wait((tmp_path / "calls").exists)
        start = time.monotonic()
        worker._dispatch_transfer_item(dict(type="control", command="barrier", request_id="test"))
        assert conn.send.call_args.args[0]["request_id"] == "test"
        assert "error" in conn.send.call_args.args[0]
        worker.shutdown()
        assert time.monotonic() - start < 0.4
        assert q.empty() and worker._mooncake_registered_regions
        assert not (tmp_path / f"unregister-{os.getpid()}").exists()
    finally:
        (tmp_path / "hold-sdk").unlink()
        assert q.get(timeout=2)[0].block_results == (True,)
        worker.shutdown()
        assert (tmp_path / f"unregister-{os.getpid()}").exists()


def test_shutdown_bounds_sdk_internal_drain(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_CONTROL_DRAIN_TIMEOUT_S", "0.04")
    worker = _CpuMooncake(1, Mock(), queue.Queue(), None, tmp_path, read_only=True)
    release = threading.Event()
    worker.mooncake_client.shutdown_get_workers = release.wait
    try:
        start = time.monotonic()
        worker.shutdown()
        assert time.monotonic() - start < 0.4
        assert worker._mooncake_registered_regions
        assert not (tmp_path / f"unregister-{os.getpid()}").exists()
    finally:
        release.set()
        worker.shutdown()
        assert (tmp_path / f"unregister-{os.getpid()}").exists()


def test_failed_respawns_back_off_and_cap(monkeypatch):
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "2")
    engine = object.__new__(transfer_engine_mod.TransferEngine)
    engine._init_remote_recovery()
    delays = []

    def wait(delay):
        delays.append(delay)
        return len(delays) == 6

    engine._stop_event.wait = wait
    dead = Mock(worker_id=1, _backoff_reset_at=0, respawn=Mock(side_effect=OSError("spawn failed")))
    engine._respawn_remote_worker(dead, rejected=None)
    assert delays == [2, 4, 8, 16, 30, 30]
    assert dead.respawn.call_count == 5


@pytest.mark.parametrize("gate", ["wedge-init-once", "exit-init-once"])
def test_failed_init_attempt_is_reaped_and_retried(tmp_path, monkeypatch, gate):
    init_timeout = os.environ.get("FLEXKV_TEST_REMOTE_INIT_TIMEOUT_S", "4")
    wait_budget = max(12.0, float(init_timeout) * 3.0)
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "0.02")
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_INIT_TIMEOUT_S", init_timeout)
    with _engine(tmp_path) as (engine, _, remote):
        pid = remote.process.pid
        (tmp_path / gate).touch()
        remote.process.kill()
        _wait(lambda: len(list(tmp_path.glob("register-*"))) == 2, timeout=wait_budget)
        failed_pid, = [int(p.name.split("-")[1]) for p in tmp_path.glob("register-*")
                       if p.name != f"register-{pid}"]
        _success(engine, TransferType.H2D)
        _wait(lambda: not engine._degraded_remote_workers, timeout=wait_budget)
        with pytest.raises(ProcessLookupError):
            os.kill(failed_pid, 0)
        assert _success(engine, TransferType.H2REMOTE) == (True,)


def _joint_get_graph():
    kind = TransferType.REMOTE2H
    graph = TransferOpGraph.create_empty_graph()
    full = TransferOp(graph_id=graph.graph_id, transfer_type=kind,
                      src_block_ids=np.arange(3), dst_block_ids=np.arange(3),
                      mooncake_store_block_hashes=[1, 2, _MISSING_BLOCK_HASH])
    swa = TransferOp(graph_id=graph.graph_id, transfer_type=kind,
                     src_block_ids=np.arange(2), dst_block_ids=np.arange(2),
                     is_swa=True, mooncake_store_swa_block_hashes=[3, 4])
    for op in (full, swa):
        graph.add_transfer_op(op)
    return graph, full, swa


def test_degraded_swa_preserves_joint_full_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "30")
    kind = TransferType.REMOTE2H
    with _engine(tmp_path, kind, swa=True, joint=True) as (engine, _, remote):
        remote.process.kill()
        _wait(lambda: bool(engine._degraded_remote_workers))
        graph, full, swa = _joint_get_graph()
        engine.submit_transfer_graph(graph)
        messages = [engine.completed_queue.get(timeout=2) for _ in range(3)]
        assert messages[2].is_graph_completed()
        assert {m.op_id: m.block_results for m in messages[:2]} == {
            full.op_id: (True, True, False), swa.op_id: (False, False)}
        assert engine.pin_buffer.status()["used_slots"] == 0

        opaque, op = _graph(kind, swa=True)
        op.mooncake_store_swa_block_hashes = None
        engine.submit_transfer_graph(opaque)
        assert engine.completed_queue.get(timeout=2).is_graph_failed()


@pytest.mark.parametrize("swa", [False, True])
def test_read_lane_admission_timeout_preserves_remote_failure_semantics(tmp_path, monkeypatch, swa):
    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "0")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_WEDGED_EXIT_S", "0")
    monkeypatch.setenv("FLEXKV_MOONCAKE_CONTROL_DRAIN_TIMEOUT_S", "0.05")
    kind = TransferType.REMOTE2H
    with _engine(tmp_path, kind, swa=swa, joint=swa) as (engine, pages, remote):
        hold = tmp_path / "hold-sdk"
        calls = tmp_path / "calls"
        hold.touch()
        (tmp_path / "observe-read-lanes").touch()
        try:
            graph, first = _graph(kind, 5, swa=swa)
            engine.submit_transfer_graph(graph)
            _wait(calls.exists)
            graph, queued = _graph(kind, 6, swa=swa)
            engine.submit_transfer_graph(graph)
            _wait((tmp_path / f"admitted-{queued.op_id}").exists)

            if swa:
                graph, full, swa_op = _joint_get_graph()
                engine.submit_transfer_graph(graph)
                messages = [engine.completed_queue.get(timeout=2) for _ in range(3)]
                assert messages[2].graph_id == graph.graph_id and messages[2].is_graph_completed()
                assert {m.op_id: m.block_results for m in messages[:2]} == {
                    full.op_id: (True, True, False), swa_op.op_id: (False, False),
                }
            else:
                graph, _ = _graph(kind, 7)
                engine.submit_transfer_graph(graph)
                failed = engine.completed_queue.get(timeout=2)
                assert failed.graph_id == graph.graph_id and failed.is_graph_failed()

            # The first GET holds the SDK and the second holds a worker lane
            # while waiting for the client's single active outer GET slot.
            assert len(calls.read_text().splitlines()) == 1
            assert remote.process.is_alive()
            assert len(engine.op_id_to_op) == engine.pin_buffer.status()["used_slots"] == 2
            _success(engine, TransferType.H2D)
            assert pages[2] == 37
        finally:
            hold.unlink()

        drained = [engine.completed_queue.get(timeout=2) for _ in range(4)]
        assert sum(m.is_graph_completed() for m in drained) == 2
        assert {m.op_id: m.block_results for m in drained if not m.is_graph_completed()} == {
            first.op_id: (True,), queued.op_id: (True,),
        }
        assert engine.pin_buffer.status()["used_slots"] == 0
        assert _success(engine, kind, swa=swa) == (True,)


def test_shutdown_and_respawn_thread_registration_are_atomic(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    start = threading.Thread.start

    def gated_start(thread):
        if thread.name.startswith("flexkv-respawn-"):
            entered.set()
            assert release.wait(3)
        start(thread)

    with _engine(tmp_path) as (engine, _, remote):
        local = engine._worker_map[TransferType.H2D]
        monkeypatch.setattr(threading.Thread, "start", gated_start)
        remote.process.kill()
        assert entered.wait(3)
        shutdown = threading.Thread(target=engine.shutdown)
        shutdown.start()
        try:
            assert not engine._respawn_threads
            assert not engine._stop_event.wait(0.05)
        finally:
            release.set()
        shutdown.join(4)
        assert not shutdown.is_alive()
        assert remote._closed and local._closed and not engine._respawn_threads
        assert not engine._start_respawn(remote)


def test_shutdown_continues_through_candidate_cleanup_error(tmp_path):
    with _engine(tmp_path) as (engine, _, remote):
        local = engine._worker_map[TransferType.H2D]
        bad, other = Mock(), Mock()
        bad.process.is_alive.side_effect = OSError("injected cleanup error")
        other.process.is_alive.return_value = False
        engine._ready_replacements.put((remote, bad))
        engine._ready_replacements.put((remote, other))
        engine.shutdown()
        other.close_exited_worker.assert_called_once()
        assert local._closed and remote._closed


def test_shutdown_allows_configured_unregister_budget(tmp_path):
    with _engine(tmp_path) as (engine, _, remote):
        pid = remote.process.pid
        (tmp_path / "slow-unregister").touch()
        with patch.object(worker_mod.GLOBAL_CONFIG_FROM_ENV, "worker_shutdown_timeout_s", 8.0):
            engine.shutdown()
        assert (tmp_path / f"unregister-{pid}").exists()


def test_completion_reader_resumes_fragmented_headers_and_payloads():
    from multiprocessing import Pipe

    conn, writer = Pipe(duplex=False)
    capacity = threading.Semaphore(0)
    reader = transfer_engine_mod._RemoteCompletionReader(SimpleNamespace(_reader=conn, _sem=capacity))
    data = pickle.dumps(("complete", True))
    header = struct.pack("!iQ", -1, len(data))
    try:
        for fragment in (header[:2], header[2:6], header[6:], data[:3]):
            os.write(writer.fileno(), fragment)
            with pytest.raises(queue.Empty):
                reader.get_nowait()
        os.write(writer.fileno(), data[3:] + struct.pack("!i", len(data)) + data)
        assert reader.get_nowait() == reader.get_nowait() == ("complete", True)
        assert capacity.acquire(False) and capacity.acquire(False) and not capacity.acquire(False)
        writer.close()
        with pytest.raises(EOFError):
            reader.get_nowait()
    finally:
        conn.close()
        writer.close()


@pytest.mark.parametrize("lanes", ["1", "2"])
def test_shutdown_reaps_process_with_stuck_get(tmp_path, monkeypatch, lanes):
    monkeypatch.setenv("FLEXKV_MOONCAKE_READ_LANES", lanes)
    monkeypatch.setenv("FLEXKV_MOONCAKE_CONTROL_DRAIN_TIMEOUT_S", "0.05")
    with _engine(tmp_path, TransferType.REMOTE2H) as (engine, _, remote):
        pid = remote.process.pid
        (tmp_path / "hold-sdk").touch()
        engine.submit_transfer_graph(_graph(TransferType.REMOTE2H)[0])
        _wait((tmp_path / "calls").exists)
        start = time.monotonic()
        engine.shutdown()
        assert time.monotonic() - start < (5.5 if lanes == "1" else 2)
        assert not (tmp_path / f"unregister-{pid}").exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        remote.shutdown()  # Idempotent after the handle has closed its process.
