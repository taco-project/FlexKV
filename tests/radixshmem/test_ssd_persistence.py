import json
import runpy
import signal
import struct
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

rsm = pytest.importorskip("radixshmem")
pytest.importorskip("flexkv.c_ext")
from flexkv.cache.cache_engine import CacheStrategy
from flexkv.cache.radix_shmem_planner import RadixShmemCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV as env, ModelConfig, SWAPoolConfig
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayoutType
from flexkv.common.transfer import CompletedOp, DeviceType, TransferType as T
from flexkv.server import shm_radix_bootstrap as boot, ssd_persistence
from flexkv.storage.storage_engine import StorageEngine
from flexkv.transfer.worker_op import WorkerTransferOp
from flexkv.transfer.workers.cpu_ssd import CPUSSDDiskTransferWorker as Worker
from flexkv.transfer.workers.peer_ssd import PeerSSDReadWorker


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


def server(config):
    return closing(rsm.RadixServer(config).start())


def slot_hashes(engine, kind):
    data = Path(engine.cache_config._ssd_storage.meta_path).read_bytes()
    assert struct.unpack_from("<8sII", data) == (b"RSSLMETA", 1, 4096)
    count, offset = struct.unpack_from("<QQ", data, 280 + 16 * int(kind))
    assert count == engine._slot_meta.num_slots[int(kind)]
    return np.frombuffer(data, dtype="<u8", count=count, offset=offset)


@contextmanager
def planner(cfg, directory, count=32, swa=16, head_size=128, write_mode="local"):
    cpu_name = "/fkv_cpu_" + uuid.uuid4().hex[:12]
    with patch.multiple(env, enable_radixshmem=True, radixshmem_server_name=cpu_name,
                        radixshmem_ssd_server_name=cfg.name, hash_scheme="", ssd_write_mode=write_mode,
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
            with closing(engine.cpu_cache_engine), closing(engine.ssd_cache_engine):
                yield engine


def request(base=0, blocks=6):
    tokens = np.arange(base, base + blocks * 4, dtype=np.int64)
    return tokens, np.ones_like(tokens, dtype=bool), tokens - base


@contextmanager
def workers(engine, peer=False):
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
                cls = PeerSSDReadWorker if peer else Worker
                opts = dict(pool_id=pool, ssd_server_name=config._ssd_storage.name) if peer else {}
                disk[pool] = cls(0, None, None, torch.empty((2, 128), dtype=torch.int64),
                                 data, handle.get_file_list(), cpu.kv_layout, handle.kv_layout,
                                 cpu.dtype, handle.num_blocks_per_file, cache_config=config, **opts)
        yield disk
    finally:
        for w in disk.values():
            w.shutdown()


def transfer(worker, op):
    n = op.valid_block_num
    worker.op_buffer_tensor[0, :n].copy_(torch.from_numpy(op.src_block_ids))
    worker.op_buffer_tensor[1, :n].copy_(torch.from_numpy(op.dst_block_ids))
    op.src_slot_id, op.dst_slot_id = 0, 1
    result = worker.launch_transfer(WorkerTransferOp(op))
    assert result
    return result


def put(engine, disk, base, blocks=6, remote=False):
    graph, _, handle, callbacks, _ = engine.put(1, *request(base, blocks), 0)
    original = {}
    for op in graph._op_map.values():
        if op.transfer_type == T.D2H:
            pages = disk[op.pool_id].cpu_blocks.view(torch.uint8)
            seed = base + (blocks if op.pool_id is PoolId.SWA else 0)
            payload = torch.randint(0, 256, (op.valid_block_num, pages.shape[1]), dtype=torch.uint8,
                                    generator=torch.Generator().manual_seed(seed))
            pages[op.dst_block_ids] = payload
            original[op.pool_id] = payload
            callbacks[op.op_id]()
    for op in reversed(graph._op_map.values()):
        if op.transfer_type == (T.H2PEERSSD if remote else T.H2DISK):
            result = transfer(disk[op.pool_id], op)
            if remote:
                assert all(result.block_results)
                callbacks[op.op_id](CompletedOp(graph.graph_id, op.op_id, block_results=result.block_results))
            else:
                callbacks[op.op_id]()
    handle()
    return original


def check_read(engine, disk, base, original, remote=False):
    engine.cpu_cache_engine.reset()
    for worker in disk.values():
        worker.cpu_blocks.zero_()
    blocks = len(original[PoolId.FULL_KV])
    graph, hits, handle, _, _ = engine.get(2, *request(base, blocks), 0,
                                         CacheStrategy(ignore_gpu=remote), swa_aware=True)
    assert hits.all()
    actual = {}
    for op in graph._op_map.values():
        if op.transfer_type == (T.PEERSSD2H if remote else T.DISK2H):
            worker = disk[op.pool_id]
            transfer(worker, op)
            actual[op.pool_id] = worker.cpu_blocks.view(torch.uint8)[op.dst_block_ids]
    handle()
    assert set(actual) == set(original) == {PoolId.FULL_KV, PoolId.SWA}
    for pool in original:
        assert torch.equal(actual[pool], original[pool]), pool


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


def test_crash_recovery_restores_kv(cfg, tmp_path):
    with ExitStack() as old_workers:
        with cli_server(cfg, tmp_path), planner(cfg, tmp_path) as engine:
            disk = old_workers.enter_context(workers(engine))
            geometry = boot.ssd_index_geometry(engine.cache_config)
            with patch.object(env, "enable_layerwise_transfer", True):
                engine.cache_config.layer_granularity = 1
                original = put(engine, disk, 0)

            def checkpoint_ready():
                ckpt = rsm._core.load_checkpoint(cfg.persist_dir, cfg.name[1:]).checkpoint
                return ckpt is not None and ckpt.header.block_count == 6

            wait_for(checkpoint_ready)

        with server(cfg) as fresh:
            fresh.configure(geometry)
            disk[PoolId.FULL_KV].shutdown()
            with pytest.raises(TimeoutError):
                fresh.wait_ready(0.1)  # The SWA worker still holds the recovery lock.
            old_workers.close()
            fresh.wait_ready(5)
            with planner(cfg, tmp_path) as engine, workers(engine) as disk:
                check_read(engine, disk, 0, original)
                check_read(engine, disk, 100, put(engine, disk, 100))


def check_surviving_prefix(engine, disk, originals, mask):
    retained = []
    for base in (*originals, 200):
        match = engine.ssd_cache_engine.match(SequenceMeta(request(base)[0], 4), component_mask=mask)
        if match.num_matched_blocks:
            retained.append(base)
        match.release()
    assert len(retained) == 1 and retained[0] in originals
    check_read(engine, disk, retained[0], originals[retained[0]])


def test_unpublished_swa_slots_are_not_restored(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path, swa=8) as engine, workers(engine) as disk:
        originals = {base: put(engine, disk, base) for base in (0, 100)}
    with (cli_server(cfg, tmp_path, interval=600), planner(cfg, tmp_path, swa=8) as engine,
          workers(engine) as disk):
        # Overwrite a reused SWA window without publishing it or taking another checkpoint.
        graph, _, handle, _, _ = engine.put(3, *request(200), 0)
        op = next(op for op in graph._op_map.values()
                  if op.transfer_type == T.H2DISK and op.pool_id == PoolId.SWA)
        transfer(disk[PoolId.SWA], op)
        handle.abort()
    with server(cfg), planner(cfg, tmp_path, swa=8) as engine, workers(engine) as disk:
        assert engine.ssd_cache_engine.client.total_blocks() == 12
        check_surviving_prefix(engine, disk, originals, rsm.COMPONENT_MASK_FULL | rsm.COMPONENT_MASK_SWA)


@pytest.mark.parametrize("checkpointing", [True, False])
def test_reset_disallows_restore_from_old_checkpoint(cfg, tmp_path, checkpointing):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        storage = engine.cache_config._ssd_storage
    path = Path(cfg.persist_dir) / (cfg.name.lstrip("/") + ".ckpt")
    old_checkpoint = path.read_bytes()
    assert rsm._core.load_checkpoint(cfg.persist_dir, cfg.name[1:]).checkpoint.header.block_count == 6

    active = cfg if checkpointing else replace(cfg, persist_dir="")
    with server(active), planner(active, tmp_path) as engine, workers(engine):
        storage.check()
        assert engine.ssd_cache_engine.client.total_blocks() == (6 if checkpointing else 0)
        engine.reset()
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        for kind in (rsm.ComponentType.FULL, rsm.ComponentType.SWA):
            assert not slot_hashes(engine, kind).any()

    # Reproduce a crash before replacement without racing the checkpoint thread.
    if checkpointing:
        path.write_bytes(old_checkpoint)
    else:
        assert path.read_bytes() == old_checkpoint
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        assert engine._slot_meta.storage_id == storage.storage_id
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        check_read(engine, disk, 0, put(engine, disk, 0))


def test_reset_stops_before_clearing_trees_on_meta_error(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        cpu, ssd = engine.cpu_cache_engine.client, engine.ssd_cache_engine.client
        with patch.object(engine, "_slot_meta") as meta:
            meta.invalidate_all.side_effect = OSError("meta write failed")
            with pytest.raises(OSError, match="meta write failed"):
                engine.reset()
        assert cpu.total_blocks() == ssd.total_blocks() == 6
        engine.reset()
        assert cpu.total_blocks() == ssd.total_blocks() == 0
        check_read(engine, disk, 100, put(engine, disk, 100))


def test_overwrite_with_checkpoints_disabled(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path, count=12) as engine, workers(engine) as disk:
        originals = {base: put(engine, disk, base) for base in (0, 100)}
    with (server(replace(cfg, persist_dir="")), planner(cfg, tmp_path, count=12) as engine,
          workers(engine) as disk):
        put(engine, disk, 200)
    with server(cfg), planner(cfg, tmp_path, count=12) as engine, workers(engine) as disk:
        check_surviving_prefix(engine, disk, originals, rsm.COMPONENT_MASK_FULL)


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
        for kind in (rsm.ComponentType.FULL, rsm.ComponentType.SWA):
            assert not slot_hashes(engine, kind).any()
        original = put(engine, disk, 100)
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        assert engine._slot_meta.storage_id == meta.storage_id
        if checkpoint_after_reboot:
            check_read(engine, disk, 100, original)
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


def test_nonpersistent_peer_writer(monkeypatch):
    info = SimpleNamespace(mode="ready", data_plane=False, index_name="/ssd", index_id="id")
    monkeypatch.setattr(rsm, "RadixClient", lambda _: Mock(info=info, status=lambda: info))
    monkeypatch.setitem(sys.modules, "radixshmem.persist", None)
    writer_cls = runpy.run_path(ssd_persistence.__file__)["SSDWriter"]
    with closing(writer_cls("/ssd", None)) as writer:
        assert writer.meta is writer._lock is None
    info.persist_enabled = False
    persist = Mock()
    monkeypatch.setitem(sys.modules, "radixshmem.persist", persist)
    with closing(writer_cls("/ssd", None)):
        persist.WriterLock.assert_called_once_with("/ssd.peer")


@pytest.mark.parametrize("change", ["missing_file", "missing_meta", "layout", "missing_boot_id"])
def test_incompatible_storage_starts_empty(cfg, tmp_path, change):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        put(engine, disk, 0)
        storage = engine.cache_config._ssd_storage
    if change == "missing_file":
        Path(next(storage.files())[0]).unlink()
    elif change == "missing_meta":
        Path(storage.meta_path).unlink()
    elif change == "missing_boot_id":
        marker = Path(storage.marker)
        previous = json.loads(marker.read_text())
        del previous["boot_id"]
        marker.write_text(json.dumps(previous))
    elif change == "layout":
        lock = ssd_persistence.shared_ssd_files_lock

        def configure_before_lock(marker):
            index.configure(boot.ssd_index_geometry(engine.cache_config))
            index.wait_ready(5)
            return lock(marker)

        with (server(cfg) as index, patch.object(ssd_persistence, "shared_ssd_files_lock", configure_before_lock),
              pytest.raises(ValueError, match="Cannot change SSD storage"),
              planner(cfg, tmp_path, head_size=64)):
            pass
        storage.check()
    head_size = 64 if change == "layout" else 128
    with server(cfg), planner(cfg, tmp_path, head_size=head_size) as engine, workers(engine) as disk:
        assert engine._slot_meta.storage_id != storage.storage_id
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        check_read(engine, disk, 100, put(engine, disk, 100))
