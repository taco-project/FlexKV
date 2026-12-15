import fcntl
import json
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

rsm = pytest.importorskip("radixshmem")
c_ext = pytest.importorskip("flexkv.c_ext")
from flexkv.cache.radix_shmem_planner import RadixShmemCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import (CacheConfig, GLOBAL_CONFIG_FROM_ENV as env, LayerGroupSpec,
                                  ModelConfig, SWAPoolConfig)
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayoutType
from flexkv.common.transfer import DeviceType, TransferType as T
from flexkv.server import shm_radix_bootstrap as boot, ssd_persistence
from flexkv.server.ssd_persistence import SSDWriter, prepare
from flexkv.storage.storage_engine import StorageEngine
from flexkv.transfer.worker_op import WorkerTransferOp
from flexkv.transfer.workers.cpu_ssd import CPUSSDDiskTransferWorker as Worker


def wait_for(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for the SSD index"
        time.sleep(0.03)


@pytest.fixture
def cfg(tmp_path):
    name = "/fkv_persist_" + uuid.uuid4().hex[:12]
    config = rsm.ServerConfig(name=name, persist_dir=str(tmp_path / "ckpt"),
                              persist_interval_s=1, background_evict_ratio=0)
    yield config
    for suffix in ("", ".sock", ".lock", ".peer.lock"):
        Path("/dev/shm" + name + suffix).unlink(missing_ok=True)


@contextmanager
def server(config):
    srv = rsm.RadixServer(config).start()
    try:
        yield srv
    finally:
        srv.close()


@contextmanager
def planner(cfg, directory, count=32, swa=16, head_size=128):
    cpu_name = "/fkv_cpu_" + uuid.uuid4().hex[:12]
    with patch.multiple(env, enable_radixshmem=True, radixshmem_server_name=cpu_name,
                        radixshmem_ssd_server_name=cfg.name, hash_scheme="", ssd_write_mode="local",
                        cpu_layout_type=KVCacheLayoutType.BLOCKFIRST,
                        ssd_layout_type=KVCacheLayoutType.BLOCKFIRST):
        config = CacheConfig(tokens_per_block=4, enable_cpu=True, enable_ssd=True,
                             enable_remote=False, num_cpu_blocks=64, num_ssd_blocks=count,
                             ssd_cache_dir=str(directory))
        config.swa = SWAPoolConfig(enabled=True, num_slots=16, num_ssd_slots=swa,
                                   num_swa_layers=1, bytes_per_token_per_layer=1024,
                                   window_blocks=4, pages_per_slot=2)
        config.enable_swa_transfer = True
        model = ModelConfig(num_layers=2, num_kv_heads=4, head_size=head_size, dtype=torch.float16)
        geo = boot.expected_geometry(model, config)
        size = 64 * geo.full_slot_bytes + 16 * geo.swa_slot_bytes
        with server(rsm.ServerConfig(name=cpu_name, data_bytes=size, prefault=False,
                                     swa_ratio=16 * geo.swa_slot_bytes / size)):
            engine = RadixShmemCacheEngine(config, model)
            try:
                yield engine
            finally:
                engine.close_ssd()
                engine.ssd_cache_engine.close()
                engine.cpu_cache_engine.close()


def request(base=0):
    tokens = np.arange(base, base + 24, dtype=np.int64)
    return tokens, np.ones_like(tokens, dtype=bool), tokens - base


def test_staged_abort(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine:
        free = engine.ssd_cache_engine.num_free_blocks
        _, _, handle, _, _ = engine.put(1, *request(), 0)
        assert engine._slot_meta is not None
        assert engine.ssd_cache_engine.num_free_blocks < free
        handle.abort()
        assert engine.ssd_cache_engine.num_free_blocks == free
        assert engine.ssd_cache_engine.client.total_blocks() == 0


@contextmanager
def workers(engine):
    config = engine.cache_config
    store = StorageEngine(engine.model_config, config, 2, radix_client=engine.cpu_cache_engine.client)
    handles = {p: store.get_storage_handle(DeviceType.SSD, pool_id=p)
               for p in (PoolId.FULL_KV, PoolId.SWA)}
    boot.claim_ssd_files(config, {"full": handles[PoolId.FULL_KV], "swa": handles[PoolId.SWA]})
    disk = {}
    try:
        for pool, handle in handles.items():
            cpu = store.get_storage_handle(DeviceType.CPU, pool_id=pool)
            data = cpu.get_tensor().view(cpu.kv_layout.num_block, -1)
            # Bypass CUDA registration while exercising native SSD I/O.
            with patch.object(Worker, "_pin_op_buffer"), patch.object(
                    Worker, "_get_layer_ptrs", return_value=torch.tensor([data.data_ptr()])):
                disk[pool] = Worker(0, None, None, torch.empty((2, 128), dtype=torch.int64),
                                    data, handle.get_file_list(), cpu.kv_layout, handle.kv_layout,
                                    cpu.dtype, handle.num_blocks_per_file, config)
        yield disk
    finally:
        for w in disk.values():
            w.shutdown()


def transfer(worker, op):
    assert op.ssd_index_id is None
    n = op.valid_block_num
    worker.op_buffer_tensor[0, :n].copy_(torch.from_numpy(op.src_block_ids))
    worker.op_buffer_tensor[1, :n].copy_(torch.from_numpy(op.dst_block_ids))
    op.src_slot_id, op.dst_slot_id = 0, 1
    with patch.object(worker._ssd_writer.client, "status") as status:
        assert worker.launch_transfer(WorkerTransferOp(op))
        status.assert_not_called()


def put(engine, disk, base):
    graph, _, handle, callbacks, _ = engine.put(1, *request(base), 0)
    ops = list(graph._op_map.values())
    original = {}
    for op in ops:
        if op.transfer_type == T.D2H:
            pages = disk[op.pool_id].cpu_blocks.view(torch.uint8)
            payload = torch.randint(0, 256, (op.valid_block_num, pages.shape[1]), dtype=torch.uint8)
            pages[op.dst_block_ids] = payload
            original[op.pool_id] = payload.numpy().tobytes()
            callbacks[op.op_id]()
    writes = [op for op in ops if op.transfer_type == T.H2DISK]
    assert len(writes) >= 2
    for op in reversed(writes):
        transfer(disk[op.pool_id], op)
        callbacks[op.op_id]()
    handle()
    assert engine.ssd_cache_engine.client.total_blocks() > 0
    return original


def read(engine, disk, base, original):
    engine.cpu_cache_engine.reset()
    for w in disk.values():
        w.cpu_blocks.zero_()
    graph, hits, handle, _, _ = engine.get(2, *request(base), 0, swa_aware=True)
    assert hits.all()
    actual = {}
    for op in graph._op_map.values():
        if op.transfer_type == T.DISK2H:
            w = disk[op.pool_id]
            transfer(w, op)
            actual[op.pool_id] = w.cpu_blocks.view(torch.uint8)[op.dst_block_ids].numpy().tobytes()
    handle()
    assert set(actual) == set(original) == {PoolId.FULL_KV, PoolId.SWA}
    for pool in original:
        assert actual[pool] == original[pool]


def test_native_roundtrip(cfg, tmp_path):
    with (server(cfg), planner(cfg, tmp_path) as engine,
          patch.object(env, "iouring_entries", 64),
          patch.object(c_ext, "SSDIOCTX", wraps=c_ext.SSDIOCTX) as ioctx,
          workers(engine) as disk):
        assert [call.args[2] for call in ioctx.call_args_list] == [64, 64]
        read(engine, disk, 0, put(engine, disk, 0))
        engine.reset()
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        with patch.object(env, "enable_layerwise_transfer", True):
            engine.cache_config.layer_granularity = 1
            payload = put(engine, disk, 100)
        read(engine, disk, 100, payload)


@contextmanager
def cli_server(cfg, directory, interval=1):
    log = directory / "ssd.log"
    with log.open("wb") as out:
        proc = subprocess.Popen([sys.executable, "-m", "radixshmem.cli", "--name", cfg.name,
                                 "--persist-dir", cfg.persist_dir, "--persist-interval-s", str(interval),
                                 "--background-evict-ratio", "0", "--transfer-log", ""],
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            def ready():
                assert proc.poll() is None, log.read_text()
                return "Waiting for a client" in log.read_text()
            wait_for(ready)
            yield
        finally:
            if proc.poll() is None:
                proc.kill()
            assert proc.wait(timeout=10) == -signal.SIGKILL, log.read_text()


BASES = (0, 100)


def seed(engine, disk):
    return {base: put(engine, disk, base) for base in BASES}


def verify(engine, disk, originals):
    for base in BASES:
        read(engine, disk, base, originals[base])
    size = sum(len(value) for group in originals.values() for value in group.values())
    print(f"verified {len(originals)} prefixes, 12 FULL blocks, 8 SWA slots, {size} bytes, bad 0")


def checkpoint_ready(cfg):
    result = rsm._core.load_checkpoint(cfg.persist_dir, cfg.name[1:])
    return result.checkpoint is not None and result.checkpoint.header.block_count == 12


def test_server_restart_requires_new_planner(cfg, tmp_path):
    with ExitStack() as stack:
        with cli_server(cfg, tmp_path):
            engine = stack.enter_context(planner(cfg, tmp_path))
            disk = stack.enter_context(workers(engine))
            originals = seed(engine, disk)
            wait_for(lambda: checkpoint_ready(cfg))
            old_id = engine.ssd_cache_engine.client.info.index_id
            geometry = boot.ssd_index_geometry(engine.cache_config)
            handle = engine.put(7, *request(200), 0)[2]
        with server(cfg) as fresh:
            fresh.configure(geometry)
            with pytest.raises(TimeoutError):
                fresh.wait_ready(0.1)
            handle.abort()
            stack.close()
            assert fresh.wait_ready(5).mode == "ready"
            with planner(cfg, tmp_path) as engine, workers(engine) as disk:
                assert fresh.describe().index_id.split(".")[0] != old_id.split(".")[0]
                verify(engine, disk, originals)
                read(engine, disk, 300, put(engine, disk, 300))


def write_in_child(cfg, directory):
    with planner(cfg, directory) as engine, workers(engine) as disk:
        for base, group in seed(engine, disk).items():
            for pool, payload in group.items():
                (directory / f"{base}-{pool.name}").write_bytes(payload)
        (directory / "index_id").write_text(engine.ssd_cache_engine.client.info.index_id)


@pytest.mark.parametrize("both", [False, True], ids=["client", "server-and-client"])
def test_client_restart(cfg, tmp_path, both):
    with ExitStack() as stack:
        first = stack.enter_context(ExitStack())
        first.enter_context(cli_server(cfg, tmp_path))
        subprocess.run([sys.executable, __file__, cfg.name, str(tmp_path)], check=True, timeout=60)
        old_id = (tmp_path / "index_id").read_text()
        if both:
            wait_for(lambda: checkpoint_ready(cfg))
            first.close()
            stack.enter_context(server(cfg))
        originals = {b: {p: (tmp_path / f"{b}-{p.name}").read_bytes()
                         for p in (PoolId.FULL_KV, PoolId.SWA)} for b in BASES}
        with planner(cfg, tmp_path) as engine, workers(engine) as disk:
            assert (old_id != engine.ssd_cache_engine.client.info.index_id) == both
            verify(engine, disk, originals)


@pytest.mark.parametrize("result", ["missing", "abort", "replaced", "meta_error", "success"])
def test_layer_write_publication(cfg, tmp_path, result):
    with (server(cfg), planner(cfg, tmp_path) as engine,
          patch.object(env, "enable_layerwise_transfer", True),
          patch.object(engine, "_slot_meta", wraps=engine._slot_meta) as meta):
        engine.cache_config.layer_granularity = 1
        graph, _, handle, callbacks, _ = engine.put(1, *request(), 0)
        writes = [op for op in graph._op_map.values() if op.transfer_type == T.H2DISK]
        assert len(writes) == 3  # two FULL layers, one multi-page SWA write
        slot = int(next(op for op in writes if op.pool_id == PoolId.FULL_KV).dst_block_ids[0])
        for op in writes[:-1]:
            callbacks[op.op_id]()
            callbacks[op.op_id]()
        meta.publish.assert_not_called()
        last = writes[-1].op_id
        if result == "replaced":
            with patch.object(engine._segments, "replaced", return_value=cfg.name):
                callbacks[last]()
        elif result == "meta_error":
            meta.publish.side_effect = OSError("slot metadata write failed")
            callbacks[last]()
        elif result == "success":
            callbacks[last]()
        if result == "abort":
            handle.abort()
        else:
            handle()
        callbacks[last]()  # Late or duplicate completion cannot publish again.
        if result == "success":
            assert meta.publish.call_count == meta.invalidate.call_count
            assert meta.read(rsm.ComponentType.FULL, slot) != 0
            assert engine.ssd_cache_engine.client.total_blocks() > 0
        else:
            assert meta.publish.call_count == (1 if result == "meta_error" else 0)
            assert meta.read(rsm.ComponentType.FULL, slot) == 0
            assert engine.ssd_cache_engine.client.total_blocks() == 0


def test_reused_swa_slots(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path, swa=8) as engine, workers(engine) as disk:
        seed(engine, disk)
    with cli_server(cfg, tmp_path, interval=600), planner(cfg, tmp_path, swa=8) as engine:
        # Planning invalidates four reused SWA slots before dispatch.
        engine.put(3, *request(200), 0)[2].abort()
    with server(cfg) as srv, planner(cfg, tmp_path, swa=8) as engine:
        assert engine.ssd_cache_engine.client.total_blocks() == 12
        assert srv.stats()["persist"]["restore_dropped_blocks"] == 4


def test_disable_then_reenable(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path, count=12) as engine, workers(engine) as disk:
        originals = seed(engine, disk)
        sid = engine._slot_meta.storage_id
    with server(replace(cfg, persist_dir="")), planner(cfg, tmp_path, count=12) as engine, workers(engine) as disk:
        assert engine._slot_meta.storage_id == sid
        put(engine, disk, 200)
    with server(cfg) as srv, planner(cfg, tmp_path, count=12) as engine, workers(engine) as disk:
        assert srv.stats()["persist"]["restore_dropped_blocks"] > 0
        retained = []
        for base in (*BASES, 200):
            match = engine.ssd_cache_engine.match(SequenceMeta(request(base)[0], 4))
            retained.append(match.num_matched_blocks)
            match.release()
        assert sorted(retained[:2]) == [0, 6] and retained[-1] == 0
        base = BASES[retained.index(6)]
        read(engine, disk, base, originals[base])


def test_replaced_ssd_segment_disables_old_planner(cfg, tmp_path):
    with ExitStack() as stack:
        with cli_server(cfg, tmp_path):
            engine = stack.enter_context(planner(cfg, tmp_path))
            handle = engine.put(9, *request(), 0)[2]
        fresh = stack.enter_context(server(replace(cfg, persist_dir="")))
        fresh.configure(boot.ssd_index_geometry(engine.cache_config))
        fresh.wait_ready(5)
        wait_for(engine._segments.replaced)
        handle.abort()
        assert not engine.get(10, *request(), 0)[0].num_ops
        assert not engine.put(11, *request(100), 0)[0].num_ops
        with pytest.raises(RuntimeError, match="SSD index changed during attach"):
            engine.cache_config._ssd_storage.check_attachment(engine.ssd_cache_engine.client)


@pytest.mark.parametrize("checkpoint_after_reboot", [True, False])
def test_reboot_discards_stale_slot_hashes(cfg, tmp_path, monkeypatch, checkpoint_after_reboot):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        old = engine.cache_config._ssd_storage
    checkpoint = rsm._core.load_checkpoint(cfg.persist_dir, cfg.name[1:]).checkpoint
    assert checkpoint.header.block_count == 6
    marker = Path(old.marker)
    current_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert json.loads(marker.read_text())["boot_id"] == current_boot

    # Simulate new KV bytes reaching disk while the old meta and checkpoint survive.
    for path, size in old.files():
        with open(path, "r+b") as f:
            f.write(bytes(size))
    boot_file = tmp_path / "boot_id"
    boot_file.write_text(str(uuid.uuid4()))
    monkeypatch.setattr(ssd_persistence, "_BOOT_ID_PATH", boot_file)
    restarted = cfg if checkpoint_after_reboot else replace(cfg, persist_dir="")
    with server(restarted), planner(restarted, tmp_path) as engine, workers(engine) as disk:
        meta = engine._slot_meta
        assert meta.storage_id != old.storage_id
        assert json.loads(marker.read_text())["boot_id"] == boot_file.read_text()
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        for kind, count in zip((rsm.ComponentType.FULL, rsm.ComponentType.SWA), meta.num_slots):
            assert all(meta.read(kind, i) == 0 for i in range(count))
        original = put(engine, disk, 100)
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        assert engine._slot_meta.storage_id == meta.storage_id
        if checkpoint_after_reboot:
            read(engine, disk, 100, original)
        else:
            assert engine.ssd_cache_engine.client.total_blocks() == 0


@pytest.mark.parametrize("value", [None, "", "invalid", str(uuid.UUID(int=0))])
def test_boot_id_unavailable(tmp_path, monkeypatch, value):
    path = tmp_path / "boot_id"
    if value is not None:
        path.write_text(value)
    monkeypatch.setattr(ssd_persistence, "_BOOT_ID_PATH", path)
    with pytest.raises(RuntimeError, match="boot ID"):
        ssd_persistence._read_boot_id()


def test_lost_ssd_file(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        storage = engine.cache_config._ssd_storage
    path, _ = next(storage.files())
    Path(path).unlink()
    with server(cfg), planner(cfg, tmp_path) as engine:
        assert engine._slot_meta.storage_id != storage.storage_id
        assert engine.ssd_cache_engine.client.total_blocks() == 0


def test_worker_does_not_lock_an_unconfigured_server(cfg):
    with server(cfg), patch("flexkv.server.ssd_persistence.WriterLock") as lock:
        with pytest.raises(RuntimeError, match="not ready"):
            SSDWriter(cfg.name, None)
        lock.assert_not_called()


def test_failed_worker_init_releases_writer_lock(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine:
        storage = engine.cache_config._ssd_storage
        with (patch.object(storage, "check", side_effect=ValueError("bad metadata")),
              pytest.raises(ValueError, match="bad metadata") as error):
            SSDWriter(cfg.name, storage)
    # Keep the traceback alive so garbage collection cannot mask a leaked lock.
    assert error.traceback
    with server(replace(cfg, persist_fence_wait_s=0)), planner(cfg, tmp_path, head_size=64) as fresh:
        assert fresh._slot_meta.storage_id != storage.storage_id


def test_restore_waits_for_last_idle_worker(cfg, tmp_path):
    with ExitStack() as stack:
        with server(cfg), planner(cfg, tmp_path) as engine:
            disk = stack.enter_context(workers(engine))
            original = put(engine, disk, 0)
            geometry = boot.ssd_index_geometry(engine.cache_config)
        with server(cfg) as fresh:
            fresh.configure(geometry)
            with pytest.raises(TimeoutError):
                fresh.wait_ready(0.1)
            disk[PoolId.FULL_KV].shutdown()
            with pytest.raises(TimeoutError):
                fresh.wait_ready(0.1)
            stack.close()
            assert fresh.wait_ready(5).mode == "ready"
            with planner(cfg, tmp_path) as engine, workers(engine) as disk:
                read(engine, disk, 0, original)


def test_planner_and_workers_leave_marker_unlocked(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        marker = engine.cache_config._ssd_storage.marker
        assert not Path(marker + ".users").exists()
        with open(marker, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            put(engine, disk, 0)


def test_storage_rebuild_after_worker_shutdown(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine):
        storage = engine.cache_config._ssd_storage
    with server(cfg), planner(cfg, tmp_path, head_size=64) as fresh:
        assert fresh._slot_meta.storage_id != storage.storage_id
        with pytest.raises(RuntimeError, match="Wrong SSD storage"):
            SSDWriter(cfg.name, storage)
        with pytest.raises(ValueError, match="SSD storage changed during attach"):
            storage.check_attachment(fresh.ssd_cache_engine.client)


def test_missing_meta_still_requires_preparation_with_checkpoints_off(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine:
        storage = engine.cache_config._ssd_storage
    Path(storage.meta_path).unlink()
    with server(replace(cfg, persist_dir="")), planner(cfg, tmp_path) as engine:
        assert engine._slot_meta.storage_id != storage.storage_id
        assert engine.ssd_cache_engine.client.total_blocks() == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_prepare_reuses_marker_once_and_rechecks_on_attach(tmp_path, monkeypatch, legacy):
    for tier in ("cpu_layout_type", "ssd_layout_type"):
        monkeypatch.setattr(env, tier, KVCacheLayoutType.BLOCKFIRST)
    model = ModelConfig(num_layers=2, dtype=torch.float16, layer_groups=[
        LayerGroupSpec(1, 1, 8, [0]), LayerGroupSpec(1, 1, 4, [1], torch.uint8, compress_ratio=2)])
    config = CacheConfig(enable_ssd=True, num_ssd_blocks=8, ssd_cache_dir=str(tmp_path))
    path = tmp_path / "flexkv_rsm_ssd.json"
    args = (model, config, SimpleNamespace(mode="waiting"), "test", str(path), 2, "xxh64-v1")
    meta = prepare(*args)
    marker = json.loads(path.read_text())
    layout = marker["layout"][PoolId.FULL_KV.name]
    assert "_kv_shape" not in layout[0]
    if legacy:
        layout[0] = asdict(config._ssd_storage.handles[PoolId.FULL_KV].kv_layout)
        del marker["boot_id"]
        path.write_text(json.dumps(marker, default=str))
        original_id = meta.storage_id
        meta = prepare(*args)
        assert meta.storage_id != original_id
        marker = json.loads(path.read_text())
        layout = marker["layout"][PoolId.FULL_KV.name]

    with patch("flexkv.server.ssd_persistence.open", wraps=open) as opened:
        reused = prepare(*args)
    assert reused.storage_id == meta.storage_id
    assert sum(call.args[0] == str(path) for call in opened.call_args_list) == 1
    # The same byte count can describe incompatible data. A fresh check must notice.
    layout[0]["layer_groups"][0]["dtype"] = "torch.bfloat16"
    path.write_text(json.dumps(marker, default=str))
    with pytest.raises(ValueError, match="SSD storage changed"):
        config._ssd_storage.check()


def test_storage_layout(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        sid = engine._slot_meta.storage_id
        with pytest.raises(ValueError, match="Cannot change SSD storage"), planner(cfg, tmp_path, head_size=64):
            pass
    with server(cfg), planner(cfg, tmp_path, head_size=64) as engine:
        assert engine._slot_meta.storage_id != sid
        assert engine.ssd_cache_engine.client.total_blocks() == 0


if __name__ == "__main__":
    write_in_child(rsm.ServerConfig(name=sys.argv[1]), Path(sys.argv[2]))
