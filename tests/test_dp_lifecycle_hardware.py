# SPDX-License-Identifier: Apache-2.0
"""Opt in with FLEXKV_DP_SSD_ROOT pointing to an approved SSD test directory."""
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.request import KVResponseStatus
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.kvtask import KVTaskEngine, TaskStatus
from flexkv.server.request import RegisterTPClientRequest
from flexkv.transfer_manager import TransferManagerIntraProcessHandle

pytestmark = pytest.mark.e2e
TPB = 16
TIMEOUT = 30


def _launch(engine, batch, *, dp=0, read=False):
    # DP 0 restarts its client-side counter at 0. Each request occupies one
    # block. Sources and destinations are disjoint across all registrations.
    first_id = dp * 10_000_000 + (3 * (batch + 1) if read else 0)
    ids = [first_id, first_id + 1]
    slots = []
    match = engine.get_match if read else engine.put_match
    for i, tid in enumerate(ids):
        block = batch * 2 + i
        tokens = np.arange(TPB) + block * TPB
        _, mask = match(tokens, dp_client_id=dp, task_id=tid)
        assert mask.all()
        slots.append(np.arange(TPB) + (block + (8 if read else 0)) * TPB)
    key = first_id + 2
    assert engine.launch_tasks(ids, slots, as_batch=True, batch_id=key) == [key]
    return key, engine.tasks[key], engine.tasks[key].graph.graph_id


def _wait(engine, key):
    result = engine.wait(key, timeout=TIMEOUT, completely=True)
    assert result[key].status == KVResponseStatus.SUCCESS


def _overlapping_puts(engine, writer, completed, monkeypatch):
    # Park real writes *before* sending them to the SSD worker. Both D2Hs can
    # finish, but neither graph can commit its SSD blocks until we release it.
    pending = []
    arrived = Event()

    def hold(op):
        pending.append(op)
        arrived.set()

    try:
        with monkeypatch.context() as gate:
            gate.setattr(writer, "submit_transfer", hold)
            _, old, old_id = _launch(engine, 0)
            assert arrived.wait(TIMEOUT), "old PUT did not reach the SSD worker"
            arrived.clear()
            engine.unregister_dp_client(0)
            key, new, new_id = _launch(engine, 1)
            assert arrived.wait(TIMEOUT), "new PUT did not reach the SSD worker"

        put_graphs = [old_id, new_id]
        assert old_id != new_id
        assert [op.graph_id for op in pending] == put_graphs
        deadline = time.monotonic() + TIMEOUT
        while not all(completed[gid]["D2H"] for gid in put_graphs):
            assert time.monotonic() < deadline, "missing D2H completion"
            engine._update_tasks(timeout=0.01)
        assert old.status == new.status == TaskStatus.RUNNING
        assert all(completed[gid]["H2DISK"] == 0 for gid in put_graphs)
        evidence = dict(put_graphs=put_graphs, overlap=True,
                        pending_writes=[op.op_id for op in pending],
                        d2h_bytes_at_overlap=[completed[gid]["D2H"] for gid in put_graphs])
        if engine.model_config.dp_size == 2:
            other, _, other_id = _launch(engine, 2, dp=1)
            _wait(engine, other)
            put_graphs.append(other_id)

        writer.submit_transfer(pending.pop(0))
        deadline = time.monotonic() + TIMEOUT
        while engine.poll_detached_tasks():
            assert time.monotonic() < deadline, "old PUT did not drain"
            time.sleep(0.001)
        assert old.status == TaskStatus.COMPLETED
        assert engine.tasks[key] is new and new.status == TaskStatus.RUNNING
    finally:
        for op in pending:
            writer.submit_transfer(op)
    _wait(engine, key)
    assert new.status == TaskStatus.COMPLETED
    return evidence


def _roundtrip(engine, pools, monkeypatch):
    manager = engine.transfer_handles[0].transfer_manager
    completed = defaultdict(Counter)
    wait = manager.wait

    def record_io(timeout):
        results = wait(timeout)
        for op in results:
            if op.transfer_type:
                completed[op.graph_id][op.transfer_type] += op.num_bytes
        return results

    monkeypatch.setattr(manager, "wait", record_io)
    batches = [0, 0] + ([1] if len(pools) == 2 else [])
    originals = []
    for batch, dp in enumerate(batches):
        src = pools[dp][batch * 2:batch * 2 + 2]
        data = torch.randint(1, 256, src.shape, dtype=torch.uint8,
                             generator=torch.Generator().manual_seed(379 + batch))
        src.copy_(data)
        torch.cuda.synchronize(dp)
        originals.append(data.numpy().tobytes())

    report = _overlapping_puts(engine, manager.transfer_engine.cpussd_write_worker,
                               completed, monkeypatch)
    assert len(set(report["put_graphs"])) == len(batches)
    cpu, ssd = engine.cache_engine.cpu_cache_engine, engine.cache_engine.ssd_cache_engine
    cpu.reset()
    # Reusing a physically unchanged host slot must not hide a missing disk read.
    manager.storage_engine.get_storage_handle(DeviceType.CPU).get_tensor().zero_()
    seqs = [SequenceMeta(token_ids=np.arange(TPB) + i * TPB, tokens_per_block=TPB)
            for i in range(len(batches) * 2)]
    cpu_hits = [cpu.match(seq).num_matched_blocks for seq in seqs]
    ssd_hits = [ssd.match(seq).num_matched_blocks for seq in seqs]
    assert cpu_hits == [0] * len(seqs)
    assert ssd_hits == [1] * len(seqs)
    verified = []
    for batch, dp in enumerate(batches):
        key, _, gid = _launch(engine, batch, dp=dp, read=True)
        _wait(engine, key)
        dest = 8 + batch * 2
        actual = pools[dp][dest:dest + 2].cpu().numpy().tobytes()
        assert len(actual) == len(originals[batch]) > 0
        assert actual == originals[batch]
        assert completed[report["put_graphs"][batch]] == {"D2H": len(actual), "H2DISK": len(actual)}
        assert completed[gid] == {"DISK2H": len(actual), "H2D": len(actual)}
        verified.append(len(actual))
    assert not engine.tasks and not engine.graph_to_task and not engine._terminal_tasks
    report.update(cpu_hits=cpu_hits, ssd_hits=ssd_hits,
                  transfer_bytes=sum(completed.values(), Counter()), verified_bytes=verified)
    for op in ("D2H", "H2DISK", "DISK2H", "H2D"):
        assert report["transfer_bytes"][op] == sum(verified)
    return report


@pytest.mark.parametrize("dp_count", [1, 2], ids=["one-dp", "two-dp"])
def test_dp_restart_ssd_roundtrip(dp_count, monkeypatch, record_property):
    raw = os.environ.get("FLEXKV_DP_SSD_ROOT")
    if raw is None:
        pytest.skip("set FLEXKV_DP_SSD_ROOT for the hardware suite")
    assert raw and Path(raw).is_dir()
    root = Path(raw).resolve()
    assert torch.cuda.device_count() >= dp_count, f"requires {dp_count} CUDA devices"
    model = ModelConfig(num_layers=4, num_kv_heads=1, head_size=64,
                        dtype=torch.uint8, kv_dim=2, dp_size=dp_count)
    layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=4, num_block=16,
                           tokens_per_block=TPB, num_head=1, head_size=64, kv_dim=2,
                           num_kv_heads=1)
    with TemporaryDirectory(dir=root, prefix="dp-restart-") as directory:
        cache = CacheConfig(tokens_per_block=TPB, enable_ssd=True, ssd_cache_dir=directory,
                            num_cpu_blocks=64, num_ssd_blocks=128)
        port = "inproc://dp-restart"
        engine = KVTaskEngine(model, cache, gpu_register_port=port)
        handle = TransferManagerIntraProcessHandle(model, cache, port)
        engine.transfer_handles = [handle]
        manager = handle.transfer_manager
        pools = []
        try:
            for dp in range(dp_count):
                pool = torch.zeros(layout.kv_shape, device=f"cuda:{dp}", dtype=torch.uint8)
                pools.append(pool)
                manager._handle_gpu_blocks_registration(RegisterTPClientRequest(
                    dp_client_id=dp, pp_rank=0, intra_client_id=0, device_id=dp,
                    handles=[TensorSharedHandle(pool, dp)], gpu_layout=layout))
            assert len(manager.all_gpu_blocks) == manager.expected_gpus == dp_count
            engine.start()
            device = os.stat(directory).st_dev
            assert device == root.stat().st_dev
            files = manager.storage_engine.get_storage_handle(DeviceType.SSD).get_file_list()
            assert files[0] and all(os.stat(path).st_dev == device for path in files[0])
            report = _roundtrip(engine, pools, monkeypatch)
        finally:
            engine.shutdown()
            manager.context.destroy(linger=0)
    report.update(ssd_root=str(root), device=f"{os.major(device)}:{os.minor(device)}",
                  gpus=[torch.cuda.get_device_name(dp) for dp in range(dp_count)])
    evidence = json.dumps(report, sort_keys=True)
    record_property("flexkv_dp_hardware", evidence)
    print("FLEXKV_DP_HARDWARE " + evidence, flush=True)
