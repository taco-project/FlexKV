"""Round 1 regressions using the real scheduler and CPU-backed workers."""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from tests.test_ha_l3_worker_isolation_and_respawn import (
    _CpuCopy,
    _CpuMooncake,
    _Store,
    _engine,
    _graph,
    _success,
    _wait,
    mooncake_store_utils,
    transfer_engine_mod,
    worker_mod,
)
from tests.test_mooncake_p0_isolation_and_fallback import SequenceMeta, _make_manager

from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.config import SWAPoolConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType, TransferType, WorkerKey
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext

pytestmark = pytest.mark.unit


def test_sdk_get_age_tracks_individual_calls_until_return_or_exception(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "0")
    client = _Store(tmp_path, None)
    entered = {key: threading.Event() for key in ("first", "second", "queued")}
    release = {key: threading.Event() for key in entered}

    def sdk_get(keys, ptrs, sizes):
        key = keys[0]
        entered[key].set()
        assert release[key].wait(5)
        if key == "second":
            raise OSError("SDK error")
        return sizes

    client.batch_get_into = sdk_get
    with ThreadPoolExecutor(max_workers=3) as executor:
        try:
            first = executor.submit(client._invoke_sdk_get, ["first"], [0], [1], 1)
            assert entered["first"].wait(2)
            second = executor.submit(client._invoke_sdk_get, ["second"], [0], [1], 1)
            assert entered["second"].wait(2)
            queued = executor.submit(client._invoke_sdk_get, ["queued"], [0], [1], 1)
            first_id, first_age = client.oldest_active_get_age()
            assert first_age > 0
            assert not entered["queued"].is_set()
            release["first"].set()
            assert first.result(timeout=2) == [1]
            assert entered["queued"].wait(2)
            second_id, second_age = client.oldest_active_get_age()
            assert second_id == first_id + 1
            assert second_age > 0
            release["second"].set()
            with pytest.raises(OSError, match="SDK error"):
                second.result(timeout=2)
            assert client.oldest_active_get_age()[0] == second_id + 1
            release["queued"].set()
            assert queued.result(timeout=2) == [1]
            assert client.oldest_active_get_age() is None
        finally:
            for event in release.values():
                event.set()
    client.shutdown_get_workers()


@pytest.mark.parametrize("peer_suspect_ms", [None, "0"])
def test_single_wedged_sdk_get_exits_with_default_lanes(tmp_path, monkeypatch, peer_suspect_ms):
    monkeypatch.delenv("FLEXKV_MOONCAKE_READ_LANES", raising=False)
    monkeypatch.delenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", raising=False)
    if peer_suspect_ms is None:
        monkeypatch.delenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", raising=False)
    else:
        monkeypatch.setenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", peer_suspect_ms)
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_WEDGED_EXIT_S", "0.4")
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "0.01")
    with _engine(tmp_path, TransferType.REMOTE2H) as (engine, _, remote):
        old_pid = remote.process.pid
        for _ in range(4):
            assert _success(engine, TransferType.REMOTE2H) == (True,)
        (tmp_path / "hold-sdk").touch()
        graph, op = _graph(TransferType.REMOTE2H, 7)
        engine.submit_transfer_graph(graph)
        _wait(lambda: len((tmp_path / "calls").read_text().splitlines()) == 5)
        assert engine.pin_buffer.status()["used_slots"] == 2
        local_graph, local_op = _graph(TransferType.H2D)
        engine.submit_transfer_graph(local_graph)
        results = [engine.completed_queue.get(timeout=2) for _ in range(3)]
        failure, = [result for result in results if result.graph_id == graph.graph_id]
        assert failure.graph_id == graph.graph_id and failure.is_graph_failed()
        assert any(result.op_id == local_op.op_id for result in results)
        assert any(result.graph_id == local_graph.graph_id and result.is_graph_completed() for result in results)
        with pytest.raises(ProcessLookupError):
            os.kill(old_pid, 0)
        assert op.op_id not in engine.op_id_to_op
        assert engine.pin_buffer.status()["used_slots"] == 0
        (tmp_path / "hold-sdk").unlink()
        _wait(lambda: not engine._degraded_remote_workers)
        assert _success(engine, TransferType.REMOTE2H) == (True,)


@pytest.mark.parametrize("swa", [False, True])
@pytest.mark.parametrize("fault", ["worker-exit", "degraded-route", "sender-full"])
def test_put_failure_bitmap_preserves_completed_cpu_radix_insert(tmp_path, monkeypatch, swa, fault):
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "30")
    monkeypatch.setenv("FLEXKV_MOONCAKE_PUT_TIMEOUT_S", "0")
    manager = _make_manager(remote_hit=3 if swa else 0)
    if swa:
        manager.cache_config.enable_swa_transfer = True
        manager.remote_cache_engine.swa_enabled = True
        manager.cpu_cache_engine = type(manager.cpu_cache_engine)(
            device_type=DeviceType.CPU, num_total_blocks=32, tokens_per_block=1, evict_ratio=0.1,
            swa_config=SWAPoolConfig(enabled=True, num_slots=2),
        )
        manager.cache_engines[DeviceType.CPU] = manager.cpu_cache_engine
        manager.swa_op_constructor = SWAOpConstructor(manager)
    cpu = manager.cpu_cache_engine
    sequence = SequenceMeta(token_ids=np.array([11, 12, 13]), tokens_per_block=1)
    gpu_blocks = np.array([20, 21, 22])
    graph, _, plan, callbacks, _ = manager.put(
        request_id=1, token_ids=sequence.token_ids, token_mask=None,
        slot_mapping=gpu_blocks, dp_client_id=0,
    )
    if swa:
        graph.set_swa_gpu_blocks(np.array([23]))
    d2h = next(op for op in graph._op_map.values() if op.transfer_type == TransferType.D2H and op.is_swa == swa)
    remote_op, = [op for op in graph._op_map.values() if op.transfer_type == TransferType.H2REMOTE]
    assert remote_op.is_swa == swa
    assert cpu.match(sequence).num_ready_matched_blocks == 0

    with _engine(tmp_path, TransferType.H2REMOTE, swa=swa) as (engine, pages, remote):
        if fault == "degraded-route":
            remote.process.kill()
            _wait(lambda: remote in engine._degraded_remote_workers)
        elif fault == "sender-full":
            def reject(_payload):
                raise worker_mod.SenderFull("injected full sender")
            monkeypatch.setattr(remote._remote_sender, "submit", reject)
        else:
            (tmp_path / "hold-sdk").touch()
        engine.submit_transfer_graph(graph)
        if fault == "worker-exit":
            _wait((tmp_path / "calls").exists)
            assert engine.pin_buffer.status()["used_slots"] >= 2
            remote.process.kill()
        completions = {}
        while True:
            completion = engine.completed_queue.get(timeout=3)
            assert completion.graph_id == graph.graph_id
            if completion.is_graph_failed():
                plan.abort()
                pytest.fail("failed remote PUT aborted the CPU insert")
            if completion.is_graph_completed():
                plan()
                break
            completions[completion.op_id] = completion
            if completion.op_id in callbacks:
                callbacks[completion.op_id]()
        assert d2h.op_id in completions
        assert completions[remote_op.op_id].block_results == (False,) * len(remote_op.src_block_ids)
        assert (tmp_path / "calls").exists() == (fault == "worker-exit")
        assert engine.pin_buffer.status()["used_slots"] == 0
        assert not engine.op_id_to_op

        match = cpu.match(sequence)
        assert match.num_ready_matched_blocks == sequence.num_blocks
        assert cpu.mempool.num_used_blocks == cpu.index.total_cached_blocks() == sequence.num_blocks
        assert cpu.index.total_unready_blocks() == 0
        assert manager._inflight_mooncake_put_ops == manager._inflight_mooncake_put_cpu_blocks == 0
        assert manager._inflight_put_plans == 0
        assert match.last_ready_node.lock_cnt == 0
        assert pages[match.physical_blocks].tolist() == gpu_blocks.tolist()
        if swa:
            assert match.last_ready_node.has_swa()
            assert match.last_ready_node.swa_host_slot == d2h.dst_block_ids[0]
            assert cpu.swa_pool.num_used == 1


@pytest.mark.parametrize("swa, shared, fault", [
    (False, False, "wedge-init-once"),
    (True, False, "wedge-init-once"),
    (False, True, "wedge-init-once"),
    (False, False, "fail-init-once"),
    (True, False, "fail-init-once"),
    (False, True, "exit-init-once"),
])
def test_initial_remote_init_failure_keeps_local_scheduler_available(tmp_path, monkeypatch, swa, shared, fault):
    init_timeout = os.environ.get("FLEXKV_TEST_REMOTE_INIT_TIMEOUT_S", "5")
    wait_budget = max(12.0, float(init_timeout) * 3.0)
    monkeypatch.setenv("FLEXKV_ISOLATE_REMOTE_WORKER_FAULTS", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", "0" if shared else "1")
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_INIT_TIMEOUT_S", init_timeout)
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "0.02")
    monkeypatch.setattr(transfer_engine_mod.GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", False)
    layout = KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, 1, 16, 1, 1, 1)
    pages = torch.tensor([0, 37, 0]).share_memory_()
    gpu = SimpleNamespace(kv_layout=layout, dtype=torch.uint8, gpu_device_id=None,
                          get_tensor_handle_list=lambda: [])
    cpu = SimpleNamespace(kv_layout=layout, dtype=torch.uint8, get_worker_tensor=lambda: pages)
    groups = {WorkerKey(): [gpu]}
    model = SimpleNamespace(num_layers=1, token_size_in_bytes=2, effective_tp_size_per_node=1, layer_groups=None)
    cache = SimpleNamespace(num_cpu_blocks=16, tokens_per_block=1, enable_kv_sharing=False,
                            use_mooncake_store_backend=True, enable_gds=False)
    engine = transfer_engine_mod.TransferEngine(
        groups, model, cache, cpu_handle=cpu,
        swa_gpu_handles=groups if swa else None, swa_cpu_handle=cpu if swa else None,
    )
    monkeypatch.setattr(
        transfer_engine_mod, "GPUCPUTransferWorker",
        SimpleNamespace(create_worker=lambda mp_ctx, finished_ops_queue, op_buffer_tensor, **_: (
            _CpuCopy.create_worker(mp_ctx, finished_ops_queue, op_buffer_tensor, pages=pages))),
    )

    direction = TransferType.H2REMOTE if swa or shared else TransferType.REMOTE2H
    initial = {}

    def create_remote(mp_ctx, finished_ops_queue, op_buffer_tensor, pool_kind, read_only=False, **_):
        path = tmp_path / f"{pool_kind.name}-{read_only}"
        path.mkdir()
        should_fail = (pool_kind == (PoolKind.SWA if swa else PoolKind.KV)
                        and read_only == (direction == TransferType.REMOTE2H))
        if should_fail:
            (path / fault).touch()
            if fault == "fail-init-once":
                (path / "hold-failed-cleanup").touch()
            (path / "hold-init").touch()
        handle = _CpuMooncake.create_worker(
            mp_ctx, finished_ops_queue, op_buffer_tensor, path=path, pool_kind=pool_kind, read_only=read_only,
        )
        if should_fail:
            initial.update(handle=handle, pid=handle.process.pid, path=path)
        return handle

    monkeypatch.setattr(
        transfer_engine_mod, "MooncakeStoreTransferWorker", SimpleNamespace(create_worker=create_remote),
    )
    try:
        engine.start()
        dead, pid, path = initial["handle"], initial["pid"], initial["path"]
        mapping = engine._swa_worker_map if swa else engine._worker_map
        assert mapping[direction] is dead
        assert engine._degraded_remote_workers == {dead}
        assert (path / f"register-{pid}").exists()
        assert dead.transfer_conn.closed
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        for local_direction in (TransferType.D2H, TransferType.H2D):
            pages[2] = 0
            _success(engine, local_direction)
            assert pages[2] == 37
        if shared or direction == TransferType.REMOTE2H:
            graph, _ = _graph(TransferType.REMOTE2H)
            engine.submit_transfer_graph(graph)
            failed = engine.completed_queue.get(timeout=2)
            assert failed.graph_id == graph.graph_id and failed.is_graph_failed()
        if direction == TransferType.H2REMOTE:
            assert _success(engine, TransferType.H2REMOTE, swa=swa) == (False,)
        if not shared:
            healthy_direction = TransferType.REMOTE2H if swa else TransferType.H2REMOTE
            assert _success(engine, healthy_direction, swa=swa) == (True,)

        _wait(lambda: len(list(path.glob("register-*"))) >= 2, timeout=wait_budget)
        (path / "hold-init").unlink()
        _wait(lambda: not engine._degraded_remote_workers, timeout=wait_budget)
        assert mapping[direction] is not dead
        if shared:
            assert mapping[TransferType.REMOTE2H] is mapping[direction]
            assert _success(engine, TransferType.REMOTE2H) == (True,)
        assert _success(engine, direction, swa=swa) == (True,)
        assert engine.pin_buffer.status()["used_slots"] == 0
        engine.check_health()
    finally:
        engine.shutdown()
        for pipe_queue in (engine.finished_ops_queue, engine.completed_queue, engine.task_queue):
            pipe_queue.close()
            pipe_queue.join_thread()


@pytest.mark.parametrize("fault", ["failure", "timeout", "shutdown"])
def test_query_client_init_degrades_and_reuses_one_setup(tmp_path, monkeypatch, fault):
    monkeypatch.setenv("FLEXKV_ISOLATE_REMOTE_WORKER_FAULTS", "1")
    monkeypatch.setenv("FLEXKV_REMOTE_WORKER_INIT_TIMEOUT_S", "0.05")
    # A nonpositive metadata timeout cannot disable the setup deadline.
    monkeypatch.setenv("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS", "0")
    entered, release = threading.Event(), threading.Event()
    setup_calls = []

    class Sdk:
        def setup(self, *args):
            assert args[2:5] == (0, 0, "rpc_only")
            setup_calls.append(self)
            if len(setup_calls) == 1:
                entered.set()
                if fault == "failure":
                    return -1
                assert release.wait(12)
            return 0

        def batch_is_exist(self, keys):
            return [1] * len(keys)

    sdk = ModuleType("mooncake.store")
    sdk.MooncakeDistributedStore = Sdk
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    config = mooncake_store_utils.MooncakeStoreConfig(master_addr="query-init-test:50051")
    monkeypatch.setattr(mooncake_store_utils.MooncakeStoreConfig, "from_file", lambda *_: config)

    start = time.monotonic()
    remote = mooncake_store_utils.MooncakeStoreCacheEngine(
        SimpleNamespace(tokens_per_block=1, swa=SimpleNamespace(enabled=True)),
    )
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.cache = SimpleNamespace(remote_cache_engine=remote)
    planner.block_size = 1
    planner._init_query_workers()
    tokens = np.asarray([11, 12])
    sequence = SequenceMeta(tokens, 1)
    try:
        assert time.monotonic() - start < 0.75
        assert entered.is_set()
        assert remote.mooncake_store_client is None
        assert remote.match(sequence).remote_unavailable
        assert remote.swa_tail_key_status("11") is None
        assert planner._query(PrefetchContext(tokens, None, 0))[1] == 0
        assert planner._fallback_client is None
        assert len(setup_calls) == 1

        if fault == "shutdown":
            remote.stop()
            assert remote._query_init_thread.is_alive()
        else:
            with _engine(tmp_path) as (engine, pages, _):
                for kind in (TransferType.D2H, TransferType.H2D):
                    pages[2] = 0
                    _success(engine, kind)
                    assert pages[2] == 37
                assert len(setup_calls) == 1
        release.set()

        if fault == "shutdown":
            remote._query_init_thread.join(2)
            assert not remote._query_init_thread.is_alive()
            assert remote.mooncake_store_client is None
            assert remote.match(sequence).remote_unavailable
        else:
            _wait(lambda: planner._query(PrefetchContext(tokens, None, 0))[1] == 2, timeout=3)
            assert remote.match(sequence).num_ready_matched_blocks == 2
            assert remote.swa_tail_key_status("11") is True
            assert len(setup_calls) == (2 if fault == "failure" else 1)
    finally:
        release.set()
        remote.stop()
        remote._query_init_thread.join(2)
        planner.shutdown()
