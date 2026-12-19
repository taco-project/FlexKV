"""CE and SM copies span several separately registered host chunks."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import LayerwiseTransferOp, TransferOp, TransferType
from flexkv.transfer.ce_replay import load_trace
from flexkv.transfer.worker_op import WorkerLayerwiseTransferOp, WorkerTransferOp
from flexkv.transfer.workers import gpu_cpu
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("use_ce", [False, True])
@pytest.mark.parametrize("completion", ["whole", "per_layer"])
def test_pitched_copy_across_registered_chunks(monkeypatch, use_ce, completion):
    # Registration uses 60 KiB chunks after the alignment cushion. Each CPU
    # layer's 8-row pitched copy spans 120 KiB, and some rows straddle a chunk.
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(64 / 1024**2))
    cpu_layout = KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, num_layer=2,
                              num_block=8, tokens_per_block=1,
                              num_head=1, head_size=8192, kv_dim=1)
    gpu_layout = KVCacheLayout(KVCacheLayoutType.LAYERFIRST, num_layer=2,
                              num_block=8, tokens_per_block=1,
                              num_head=1, head_size=8192, kv_dim=1)
    cpu = (torch.arange(8 * 2 * 8192, dtype=torch.int64) % 251).to(torch.uint8).share_memory_()
    expected = cpu.reshape(8, 2, 8192).clone()
    gpu = [torch.zeros((1, 8, 1, 8192), dtype=torch.uint8, device="cuda") for _ in range(2)]
    shared = torch.zeros((2, 16), dtype=torch.int64).share_memory_()
    shared[:, :8] = torch.arange(8)
    handles = [[SimpleNamespace(device=t.device, get_tensor=lambda t=t: t) for t in gpu]]
    fds = [os.eventfd(0, os.EFD_NONBLOCK) for _ in range(2)]
    monkeypatch.setattr(gpu_cpu, "receive_layer_eventfds", lambda *a, **k: torch.tensor(fds, dtype=torch.int32))
    worker = GPUCPUTransferWorker(0, Mock(), Mock(), shared, handles, cpu,
        [gpu_layout], cpu_layout, torch.uint8, 1,
        use_ce_transfer_h2d=use_ce, use_ce_transfer_d2h=use_ce,
        completion=completion, layerwise_eventfd_socket="test" if completion == "per_layer" else None)
    try:
        # The worker uses a separate stream from the test's GPU writes.
        torch.cuda.synchronize()
        ids = np.arange(8, dtype=np.int64)
        if completion == "per_layer":
            worker.launch_transfer(WorkerLayerwiseTransferOp(LayerwiseTransferOp(0, ids, ids)))
            assert [os.eventfd_read(fd) for fd in fds] == [1, 1]
        else:
            op = TransferOp(0, TransferType.H2D, ids, ids)
            op.src_slot_id, op.dst_slot_id, op.valid_block_num = 0, 1, 8
            worker.launch_transfer(WorkerTransferOp(op))
        torch.cuda.synchronize()
        for layer in range(2):
            assert torch.equal(gpu[layer].cpu().reshape(8, 8192), expected[:, layer])
            gpu[layer].copy_(((gpu[layer].to(torch.int16) + 7) % 251).to(torch.uint8))
        torch.cuda.synchronize()
        expected = ((expected.to(torch.int16) + 7) % 251).to(torch.uint8)
        cpu.zero_()
        op = TransferOp(1, TransferType.D2H, ids, ids)
        op.src_slot_id, op.dst_slot_id, op.valid_block_num = 0, 1, 8
        worker.launch_transfer(WorkerTransferOp(op))
        torch.cuda.synchronize()
        assert torch.equal(cpu.reshape_as(expected), expected)
    finally:
        worker.shutdown()
        for fd in fds:
            os.close(fd)


def test_sm_copy_with_block_ids_spanning_registered_chunks(monkeypatch):
    # Each 4 KiB registration holds 512 IDs. Slots 1 and 2 start two and
    # four IDs before a boundary, so both eight-ID views cross chunks.
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(8 / 1024**2))
    shared = torch.zeros((3, 510), dtype=torch.int64).share_memory_()
    cpu_ids, gpu_ids = torch.arange(8).roll(1), torch.arange(8).roll(-2)
    shared[1, :8], shared[2, :8] = cpu_ids, gpu_ids

    # 1032-byte rows use the 8-byte kernel and straddle registrations too.
    layout = KVCacheLayout(KVCacheLayoutType.LAYERFIRST, num_layer=1, num_block=8,
                           tokens_per_block=1, num_head=1, head_size=1032, kv_dim=2)
    expected = (torch.arange(layout.kv_shape.numel()) % 251).to(torch.uint8).reshape(layout.kv_shape)
    cpu = expected.clone().share_memory_()
    gpu = torch.empty(layout.kv_shape[1:], dtype=torch.uint8, device="cuda")
    handles = [[SimpleNamespace(device=gpu.device, get_tensor=lambda: gpu)]]
    worker = GPUCPUTransferWorker(0, Mock(), Mock(), shared, handles, cpu,
                                  [layout], layout, torch.uint8, 1,
                                  use_ce_transfer_h2d=False, use_ce_transfer_d2h=False)
    try:
        # Identity IDs preserve the count but cannot satisfy the permutation:
        # both directions must consume the shared slots.
        ids = np.arange(8, dtype=np.int64)
        h2d = TransferOp(0, TransferType.H2D, ids, ids, src_slot_id=1, dst_slot_id=2)
        worker.launch_transfer(WorkerTransferOp(h2d))
        torch.cuda.synchronize()
        assert torch.equal(gpu.cpu()[:, gpu_ids], expected[0][:, cpu_ids])
        gpu.add_(1)
        torch.cuda.synchronize()
        cpu.zero_()
        d2h = TransferOp(1, TransferType.D2H, ids, ids, src_slot_id=2, dst_slot_id=1)
        worker.launch_transfer(WorkerTransferOp(d2h))
        torch.cuda.synchronize()
        assert torch.equal(cpu, expected + 1)
    finally:
        worker.shutdown()


def _trace_chunked_copy(tmp_path, use_ce, completion):
    prefix = tmp_path / "chunked-copy"
    script = f'''
import pytest
from flexkv import c_ext
from test_ce_chunked_registration_cuda import test_pitched_copy_across_registered_chunks
with pytest.MonkeyPatch.context() as patch:
    test_pitched_copy_across_registered_chunks(patch, {use_ce!r}, {completion!r})
assert c_ext.ce_trace_shutdown() == 0
'''
    env = dict(os.environ, OMP_NUM_THREADS="2", FLEXKV_CE_TRACE="1",
               FLEXKV_CE_TRACE_FILE=str(prefix), FLEXKV_CE_TRACE_MAX_BLOCKS="0")
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent), str(Path(__file__).parents[1])])
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    paths = list(tmp_path.glob("chunked-copy.*.jsonl"))
    assert len(paths) == 1
    records = [entry.record for entry in load_trace(paths[0])]
    h2d = [("H2D", 0, 1), ("H2D", 1, 1)] if completion == "per_layer" else [("H2D", 0, 2)]
    assert [(r["direction"], r["start_layer_id"], r["num_layers"]) for r in records] == [
        *h2d, ("D2H", 0, 2)
    ]
    return records


def test_partial_h2d_selects_direct_pitched_copy(tmp_path):
    records = _trace_chunked_copy(tmp_path, use_ce=True, completion="per_layer")
    assert all(r["transfer_backend"] == "copy_engine" for r in records)
    assert [r["ce_path_id"] for r in records if r["direction"] == "H2D"] == [2, 2]


@pytest.mark.parametrize("completion", ["whole", "per_layer"])
def test_chunked_copy_keeps_sm_backend(tmp_path, completion):
    records = _trace_chunked_copy(tmp_path, use_ce=False, completion=completion)
    assert all(r["transfer_backend"] == "sm_kernel" for r in records)
