"""Persistent SSD index (#381): checkpoint + slot metadata restore KV byte-exact after a
crash, never KV that a reset, a reboot or lost metadata made stale."""
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

rsm = pytest.importorskip("radixshmem", reason="radixshmem not on PYTHONPATH")
pytest.importorskip("radixshmem.persist", reason="radixshmem without persistent SSD index")
pytest.importorskip("flexkv.c_ext", reason="needs flexkv.c_ext (build FlexKV)")
from flexkv.cache.radix_shmem_planner import RadixShmemCacheEngine  # noqa: E402
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig  # noqa: E402
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV as env  # noqa: E402
from flexkv.common.pool import PoolId  # noqa: E402
from flexkv.common.transfer import DeviceType, TransferType as T  # noqa: E402
from flexkv.server import shm_radix_bootstrap as boot, ssd_persistence  # noqa: E402
from flexkv.storage.storage_engine import StorageEngine  # noqa: E402
from flexkv.transfer.worker_op import WorkerTransferOp  # noqa: E402
from flexkv.transfer.workers.cpu_ssd import CPUSSDDiskTransferWorker as Worker  # noqa: E402


@pytest.fixture
def ssd(tmp_path):
    name = "/fkv_persist_" + uuid.uuid4().hex[:12]
    yield rsm.ServerConfig(name=name, persist_dir=str(tmp_path / "ckpt"), persist_interval_s=1,
                           background_evict_ratio=0)
    for suffix in ("", ".sock", ".lock", ".peer.lock"):
        Path("/dev/shm" + name + suffix).unlink(missing_ok=True)


def _blocks(ssd):
    ckpt = rsm._core.load_checkpoint(ssd.persist_dir, ssd.name[1:]).checkpoint
    return None if ckpt is None else ckpt.header.block_count


@contextmanager
def session(ssd, directory, start_server=True):
    """SSD server (unless running elsewhere) + CPU server + planner + real SSD workers."""
    cpu_name = "/fkv_cpu_" + uuid.uuid4().hex[:12]
    config = CacheConfig(tokens_per_block=4, enable_cpu=True, enable_ssd=True, num_cpu_blocks=64,
                         num_ssd_blocks=32, ssd_cache_dir=str(directory))
    config.swa = SWAPoolConfig(enabled=True, num_slots=16, num_ssd_slots=16, num_swa_layers=1,
                               bytes_per_token_per_layer=1024, window_blocks=4, pages_per_slot=2)
    config.enable_swa_transfer = True
    model = ModelConfig(num_layers=2, num_kv_heads=4, head_size=128, dtype=torch.float16)
    geo = boot.expected_geometry(model, config)
    size = 64 * geo.full_slot_bytes + 16 * geo.swa_slot_bytes
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(env, enable_radixshmem=True, hash_scheme="",
                                           radixshmem_server_name=cpu_name,
                                           radixshmem_ssd_server_name=ssd.name))
        for server in ([ssd] if start_server else []) + [rsm.ServerConfig(
                name=cpu_name, data_bytes=size, prefault=False,
                swa_ratio=16 * geo.swa_slot_bytes / size)]:
            stack.enter_context(closing(rsm.RadixServer(server).start()))
        engine = RadixShmemCacheEngine(config, model)
        stack.callback(engine.ssd_cache_engine.close)
        stack.callback(engine.cpu_cache_engine.close)
        store = StorageEngine(model, config, 2, radix_client=engine.cpu_cache_engine.client)
        ssd_h = {p: store.get_storage_handle(DeviceType.SSD, pool_id=p)
                 for p in (PoolId.FULL_KV, PoolId.SWA)}
        boot.claim_ssd_files(config, {"full": ssd_h[PoolId.FULL_KV], "swa": ssd_h[PoolId.SWA]})
        disk = {}
        for pool, h in ssd_h.items():
            cpu = store.get_storage_handle(DeviceType.CPU, pool_id=pool)
            data = cpu.get_tensor().view(cpu.kv_layout.num_block, -1)
            with patch.object(Worker, "_pin_op_buffer"), patch.object(   # no CUDA here
                    Worker, "_get_layer_ptrs", return_value=torch.tensor([data.data_ptr()])):
                disk[pool] = Worker(0, None, None, torch.empty((2, 128), dtype=torch.int64),
                                    data, h.get_file_list(), cpu.kv_layout, h.kv_layout,
                                    cpu.dtype, h.num_blocks_per_file, cache_config=config)
            stack.callback(disk[pool].shutdown)
        yield engine, disk


def _run(worker, op):
    n = op.valid_block_num
    worker.op_buffer_tensor[0, :n].copy_(torch.from_numpy(op.src_block_ids))
    worker.op_buffer_tensor[1, :n].copy_(torch.from_numpy(op.dst_block_ids))
    op.src_slot_id, op.dst_slot_id = 0, 1
    assert worker.launch_transfer(WorkerTransferOp(op))


def _tokens(base):
    tokens = np.arange(base, base + 24, dtype=np.int64)
    return tokens, np.ones_like(tokens, dtype=bool), tokens - base


def put(engine, disk, base):
    graph, _, done, callbacks, _ = engine.put(1, *_tokens(base), 0)
    written = {}
    for op in graph._op_map.values():
        if op.transfer_type == T.D2H:
            pages = disk[op.pool_id].cpu_blocks.view(torch.uint8)
            written[op.pool_id] = torch.randint(0, 256, (op.valid_block_num, pages.shape[1]),
                                                dtype=torch.uint8)
            pages[op.dst_block_ids] = written[op.pool_id]
            callbacks[op.op_id]()
    for op in reversed(graph._op_map.values()):
        if op.transfer_type == T.H2DISK:
            _run(disk[op.pool_id], op)
            callbacks[op.op_id]()
    done()
    return written


def check_read(engine, disk, base, written):
    engine.cpu_cache_engine.reset()
    for worker in disk.values():
        worker.cpu_blocks.zero_()
    graph, hits, done, _, _ = engine.get(2, *_tokens(base), 0, swa_aware=True)
    assert hits.all()
    read = {}
    for op in graph._op_map.values():
        if op.transfer_type == T.DISK2H:
            _run(disk[op.pool_id], op)
            read[op.pool_id] = disk[op.pool_id].cpu_blocks.view(torch.uint8)[op.dst_block_ids]
    done()
    assert set(read) == set(written) and all(torch.equal(read[p], written[p]) for p in read)


def test_a_crashed_ssd_server_restores_the_kv(ssd, tmp_path):
    log = tmp_path / "ssd.log"
    proc = subprocess.Popen([sys.executable, "-m", "radixshmem.cli", "--name", ssd.name,
                             "--persist-dir", ssd.persist_dir, "--persist-interval-s", "1",
                             "--background-evict-ratio", "0", "--transfer-log", ""],
                            stdout=log.open("wb"), stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 30
        while "Waiting for a client" not in log.read_text():
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.05)
        with session(ssd, tmp_path, start_server=False) as (engine, disk):
            written = put(engine, disk, 0)
            while _blocks(ssd) != 6:
                assert time.monotonic() < deadline + 30, "no checkpoint"
                time.sleep(0.05)
    finally:
        proc.kill()                                   # no final checkpoint
        proc.wait(10)
    with session(ssd, tmp_path) as (engine, disk):
        check_read(engine, disk, 0, written)
        check_read(engine, disk, 100, put(engine, disk, 100))


@pytest.mark.parametrize("change", ["reset", "reboot", "missing_meta"])
def test_stale_kv_is_not_restored(ssd, tmp_path, monkeypatch, change):
    with session(ssd, tmp_path) as (engine, disk):
        put(engine, disk, 0)
        storage = engine.cache_config._ssd_storage
    ckpt = Path(ssd.persist_dir) / (ssd.name[1:] + ".ckpt")
    shutil.copy(ckpt, tmp_path / "old.ckpt")
    assert _blocks(ssd) == 6
    if change == "reset":         # new weights; then a crash before the next checkpoint
        with session(ssd, tmp_path) as (engine, _):
            engine.reset()
        shutil.copy(tmp_path / "old.ckpt", ckpt)
    elif change == "reboot":      # the files may hold anything written since
        (tmp_path / "boot_id").write_text(str(uuid.uuid4()))
        monkeypatch.setattr(ssd_persistence, "_BOOT_ID_PATH", tmp_path / "boot_id")
    else:
        Path(storage.meta_path).unlink()
    with session(ssd, tmp_path) as (engine, disk):
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        assert (engine._slot_meta.storage_id == storage.storage_id) == (change == "reset")
        check_read(engine, disk, 100, put(engine, disk, 100))
