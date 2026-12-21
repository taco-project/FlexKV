"""GPUCPUTransferWorker through its real constructor and ``launch_transfer``.

Only the IPC edges are local: GPU tensors are handed over as in-process
handles, and the consumer's per-layer eventfds come from a local table instead
of the UDS handshake.  Host registration, region compilation, the cached
layerwise request plan and the native copies are production code on CUDA.
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from _support.env import requires_c_ext, requires_cuda
from _support.eventfd_probe import Fds
from flexkv.common.config import LayerGroupSpec
from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import LayerwiseTransferOp, TransferOp, TransferType
from flexkv.transfer.worker_op import WorkerLayerwiseTransferOp, WorkerTransferOp
from flexkv.transfer.workers import gpu_cpu
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker

pytestmark = [requires_cuda(), requires_c_ext]

LF, BF = KVCacheLayoutType.LAYERFIRST, KVCacheLayoutType.BLOCKFIRST


def _handles(tensors):
    return [[SimpleNamespace(device=t.device, get_tensor=lambda t=t: t) for t in tensors]]


def _ids(*values):
    return np.array(values, dtype=np.int64)


def _make_worker(monkeypatch, fds, gpu, cpu, gpu_layout, cpu_layout, completion, **kw):
    monkeypatch.setattr(gpu_cpu, "receive_layer_eventfds", lambda *a, **k: fds.tensor())
    shared = kw.pop("shared", torch.zeros((2, 16), dtype=torch.int64).share_memory_())
    use_ce = kw.pop("use_ce", True)
    return GPUCPUTransferWorker(
        0, Mock(), Mock(), shared, _handles(gpu), cpu, [gpu_layout], cpu_layout,
        torch.uint8, 1, use_ce_transfer_h2d=use_ce, use_ce_transfer_d2h=use_ce,
        completion=completion,
        layerwise_eventfd_socket="local" if completion == "per_layer" else None, **kw)


def _launch(worker, kind, src, dst, pool_id=PoolId.FULL_KV, slots=None):
    op = TransferOp(0, kind, src, dst, pool_id=pool_id)
    if slots is not None:
        op.src_slot_id, op.dst_slot_id, op.valid_block_num = 0, 1, slots
    worker.launch_transfer(WorkerTransferOp(op))
    torch.cuda.synchronize()


def _launch_layerwise(worker, src, dst, swa_src=None, swa_dst=None):
    worker.launch_transfer(WorkerLayerwiseTransferOp(
        LayerwiseTransferOp(0, src, dst, swa_src, swa_dst)))
    torch.cuda.synchronize()


@pytest.mark.parametrize("use_ce", [False, True])
@pytest.mark.parametrize("completion", ["whole", "per_layer"])
@pytest.mark.parametrize("with_swa", [False, True])
def test_constructor_registration_and_copy(monkeypatch, use_ce, completion, with_swa):
    layout = KVCacheLayout(LF, num_layer=2, num_block=8, tokens_per_block=1,
                           num_head=1, head_size=32, kv_dim=1)
    cpu = (torch.arange(np.prod(layout.kv_shape)) % 251).to(torch.uint8)
    cpu = cpu.reshape(layout.kv_shape)
    swa_cpu = (cpu + 3).clone()
    gpu = [torch.zeros(layout.kv_shape[1:], dtype=torch.uint8, device="cuda") for _ in range(2)]
    swa_gpu = [torch.zeros_like(t) for t in gpu]
    shared = torch.zeros((2, 16), dtype=torch.int64).share_memory_()
    shared[0, 0], shared[1, 0] = 2, 5
    kw = {}
    if with_swa:
        kw = dict(swa_gpu_blocks=_handles(swa_gpu), swa_cpu_blocks=swa_cpu,
                  swa_gpu_kv_layouts=[layout], swa_cpu_kv_layout=layout,
                  swa_dtype=torch.uint8)
    with Fds(1, 1, 2) as fds:
        worker = _make_worker(monkeypatch, fds, gpu, cpu, layout, layout, completion,
                              shared=shared, use_ce=use_ce, **kw)
        try:
            assert worker._op_buffer_pinned == (completion == "whole")
            if completion == "per_layer":
                _launch_layerwise(worker, _ids(2), _ids(5),
                                  _ids(1) if with_swa else None, _ids(6) if with_swa else None)
                assert not worker._op_buffer_pinned
                assert [fds.units(layer) for layer in range(2)] == [[1], [1]]
                if with_swa:
                    for layer in range(2):
                        assert torch.equal(swa_gpu[layer][:, 6].cpu(), swa_cpu[layer, :, 1])
            else:
                _launch(worker, TransferType.H2D, _ids(2), _ids(5), slots=1)
            for layer in range(2):
                assert torch.equal(gpu[layer][:, 5].cpu(), cpu[layer, :, 2])
                assert torch.count_nonzero(gpu[layer][:, :5]) == 0
                assert torch.count_nonzero(gpu[layer][:, 6:]) == 0
            # A whole op on a per-layer worker still reads the shared id slots.
            shared[0, 0], shared[1, 0] = 5, 3
            _launch(worker, TransferType.D2H, _ids(5), _ids(3), slots=1)
            assert worker._op_buffer_pinned
            assert torch.equal(cpu[:, :, 3], cpu[:, :, 2])
        finally:
            worker.shutdown()
    assert worker._host_registered == []


@pytest.mark.parametrize("use_ce", [False, True])
@pytest.mark.parametrize("completion", ["whole", "per_layer"])
def test_pitched_copy_across_registered_chunks(monkeypatch, use_ce, completion):
    """#323: host registration in 60 KiB chunks; every 8-row pitched copy per
    layer spans 120 KiB, so some rows straddle two registrations."""
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(64 / 1024**2))
    cpu_layout = KVCacheLayout(BF, num_layer=2, num_block=8, tokens_per_block=1,
                               num_head=1, head_size=8192, kv_dim=1)
    gpu_layout = KVCacheLayout(LF, num_layer=2, num_block=8, tokens_per_block=1,
                               num_head=1, head_size=8192, kv_dim=1)
    cpu = (torch.arange(8 * 2 * 8192) % 251).to(torch.uint8).share_memory_()
    expected = cpu.reshape(8, 2, 8192).clone()
    gpu = [torch.zeros((1, 8, 1, 8192), dtype=torch.uint8, device="cuda") for _ in range(2)]
    shared = torch.zeros((2, 16), dtype=torch.int64).share_memory_()
    shared[:, :8] = torch.arange(8)
    ids = np.arange(8, dtype=np.int64)
    with Fds(1, 1, 2) as fds:
        worker = _make_worker(monkeypatch, fds, gpu, cpu, gpu_layout, cpu_layout,
                              completion, shared=shared, use_ce=use_ce)
        try:
            if completion == "per_layer":
                _launch_layerwise(worker, ids, ids)
                assert [fds.units(layer) for layer in range(2)] == [[1], [1]]
            else:
                _launch(worker, TransferType.H2D, ids, ids, slots=8)
            for layer in range(2):
                assert torch.equal(gpu[layer].cpu().reshape(8, 8192), expected[:, layer])
                gpu[layer].copy_(((gpu[layer].to(torch.int16) + 7) % 251).to(torch.uint8))
            expected = ((expected.to(torch.int16) + 7) % 251).to(torch.uint8)
            cpu.zero_()
            _launch(worker, TransferType.D2H, ids, ids, slots=8)
            assert torch.equal(cpu.reshape_as(expected), expected)
        finally:
            worker.shutdown()


def test_partial_h2d_selects_direct_pitched_copy(tmp_path):
    """The per-layer H2D above must take the direct pitched path (CE path 2)."""
    from flexkv.transfer.ce_replay import load_trace
    script = '''
import pytest
from flexkv import c_ext
from test_gpu_cpu_worker import test_pitched_copy_across_registered_chunks as run
with pytest.MonkeyPatch.context() as patch:
    run(patch, True, "per_layer")
assert c_ext.ce_trace_shutdown() == 0
'''
    here = Path(__file__).resolve()
    env = dict(os.environ, OMP_NUM_THREADS="2", FLEXKV_CE_TRACE="1",
               FLEXKV_CE_TRACE_FILE=str(tmp_path / "direct-h2d"),
               FLEXKV_CE_TRACE_MAX_BLOCKS="0",
               PYTHONPATH=os.pathsep.join(str(p) for p in here.parents[:3]))
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    entries = [e.record for path in tmp_path.glob("direct-h2d.*.jsonl")
               for e in load_trace(path) if e.record["direction"] == "H2D"]
    assert entries and all(e["ce_path_id"] == 2 for e in entries)


# ---- multi-group + SWA, per-layer completion ----

def _group(layers, head, ratio=1):
    return LayerGroupSpec(num_layers=len(layers), num_kv_heads=1, head_size=head,
                          layer_indices=layers, dtype=torch.uint8, compress_ratio=ratio)


# (original layers, tokens_per_block, groups, SWA bytes per token)
GEOMETRIES = {
    # Every layer has a main and (but layer 0) an indexer member; one post each.
    "main+indexer": (4, 16, [_group([0, 1, 2, 3], 32), _group([1, 2, 3], 16)], 64),
    # Layer 0 has SWA state only: empty in an op that carries no SWA blocks.
    "swa-only-layer0": (4, 16, [_group([1, 2, 3], 32)], 64),
    "dsv4": (8, 128, [_group([0, 1, 2, 3], 64, 4), _group([4, 5, 6, 7], 32, 128),
                      _group([0, 1, 2, 3], 40, 4)], 128),
}
NUM_BLOCKS = 8


class MultiGroup:
    def __init__(self, monkeypatch, fds, geometry, with_swa_pool=True):
        layers, tpb, self.groups, swa_bytes = GEOMETRIES[geometry]
        self.layers = layers
        gpu_layouts, self.gpu = [], []
        for g in self.groups:
            gpu_layouts.append(KVCacheLayout(LF, num_layer=g.num_layers, num_block=NUM_BLOCKS,
                                             tokens_per_block=tpb // g.compress_ratio,
                                             num_head=1, head_size=g.head_size, kv_dim=1))
            self.gpu.append([self._random(tpb // g.compress_ratio, g.head_size)
                             for _ in range(g.num_layers)])
        cpu_layout = KVCacheLayout(BF, num_layer=layers, num_block=NUM_BLOCKS,
                                   tokens_per_block=tpb, num_head=1, head_size=32, kv_dim=1,
                                   layer_groups=self.groups, tp_size=1)
        cpu = torch.zeros((NUM_BLOCKS, cpu_layout.get_block_stride()), dtype=torch.uint8)
        kw = {}
        self.swa = []
        if with_swa_pool:
            swa_layout = KVCacheLayout(LF, num_layer=layers, num_block=NUM_BLOCKS,
                                       tokens_per_block=tpb, num_head=1,
                                       head_size=swa_bytes, kv_dim=1)
            self.swa = [self._random(tpb, swa_bytes) for _ in range(layers)]
            kw = dict(swa_gpu_blocks=_handles(self.swa),
                      swa_cpu_blocks=torch.zeros(tuple(swa_layout.kv_shape), dtype=torch.uint8),
                      swa_gpu_kv_layouts=[swa_layout], swa_cpu_kv_layout=swa_layout,
                      swa_dtype=torch.uint8)
        # Like the connectors: the primary layout spans the stage's layers,
        # each group's layout only its own.
        primary = KVCacheLayout(LF, num_layer=layers, num_block=NUM_BLOCKS,
                                tokens_per_block=tpb, num_head=1, head_size=32, kv_dim=1)
        self.worker = _make_worker(
            monkeypatch, fds, [t for ts in self.gpu for t in ts], cpu, primary, cpu_layout,
            "per_layer",
            layer_groups=self.groups, gpu_blocks_per_group=[_handles(t) for t in self.gpu],
            gpu_layouts_per_group=[[layout] for layout in gpu_layouts], **kw)

    @staticmethod
    def _random(tpb, width):
        return torch.randint(0, 256, (NUM_BLOCKS, tpb, 1, width), dtype=torch.uint8,
                             device="cuda")

    def put(self, gpu_block, cpu_block, swa_gpu, swa_cpu):
        """Fresh random bytes in the source blocks, D2H'd; returns them."""
        for t in [t for ts in self.gpu for t in ts]:
            t[gpu_block].random_(0, 256)
        for t in self.swa:
            t[swa_gpu].random_(0, 256)
        _launch(self.worker, TransferType.D2H, _ids(gpu_block), _ids(cpu_block))
        if self.swa:
            _launch(self.worker, TransferType.D2H, _ids(swa_gpu), _ids(swa_cpu), PoolId.SWA)
        return ([[t[gpu_block].clone() for t in ts] for ts in self.gpu],
                [t[swa_gpu].clone() for t in self.swa])

    def assert_block(self, gpu_block, swa_block, main, swa):
        for ts, want in zip(self.gpu, main):
            for t, w in zip(ts, want):
                assert torch.equal(t[gpu_block], w)
        for t, w in zip(self.swa, swa):
            assert torch.equal(t[swa_block], w)

    def zero(self):
        for t in [t for ts in self.gpu for t in ts] + self.swa:
            t.zero_()


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
def test_multi_group_swa_layerwise_roundtrip(monkeypatch, geometry):
    """D2H every region, zero the GPU, per-layer H2D back: bytes and one
    eventfd unit per original layer.  Twice with different block ids, checked
    after both ran, so a cached request plan that kept the first op's id
    binding (one request reading another's KV) cannot pass."""
    with Fds(1, 1, GEOMETRIES[geometry][0]) as fds:
        mg = MultiGroup(monkeypatch, fds, geometry)
        try:
            rounds = [(5, 6, *mg.put(1, 2, 6, 3)), (4, 2, *mg.put(0, 1, 7, 0))]
            mg.zero()
            assert all(fds.units(layer) == [0] for layer in range(mg.layers))
            for (gpu_dst, swa_dst, _, _), cpu, swa_cpu in zip(rounds, (2, 1), (3, 0)):
                _launch_layerwise(mg.worker, _ids(cpu), _ids(gpu_dst), _ids(swa_cpu),
                                  _ids(swa_dst))
                got = [fds.units(layer)[0] for layer in range(mg.layers)]
                assert got == [1] * mg.layers
            for gpu_dst, swa_dst, main, swa in rounds:
                mg.assert_block(gpu_dst, swa_dst, main, swa)
            assert list(mg.worker._request_cache) == [True]

            # Without SWA blocks, layers with no main member are posted up front.
            no_main = [layer for layer in range(mg.layers)
                       if not any(layer in g.layer_indices for g in mg.groups)]
            assert mg.worker._compiled_requests(False).empty_layers == no_main
            assert mg.worker._compiled_requests(True).empty_layers == []
            main, _ = mg.put(3, 4, 1, 1)
            mg.zero()
            _launch_layerwise(mg.worker, _ids(4), _ids(3))
            assert all(fds.units(layer) == [1] for layer in range(mg.layers))
            mg.assert_block(3, 0, main, [])
        finally:
            mg.worker.shutdown()


def test_swa_op_at_a_worker_without_swa_pool_raises(monkeypatch):
    """SWA slot ids are valid integers in the main pool's space too, so nothing
    downstream could catch them being used there."""
    with Fds(1, 1, 4) as fds:
        mg = MultiGroup(monkeypatch, fds, "main+indexer", with_swa_pool=False)
        try:
            with pytest.raises(RuntimeError, match="no SWA pool registered"):
                _launch_layerwise(mg.worker, _ids(2), _ids(5), _ids(3), _ids(6))
        finally:
            mg.worker.shutdown()
