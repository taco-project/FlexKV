"""Cross-process GPU owner-aware D2H -> clear -> H2D, including packed Index-K."""

import gc
import multiprocessing as mp
import os
import select
import traceback
from unittest.mock import patch

import numpy as np
import pytest
import torch

from flexkv.common.config import CacheConfig
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferOp, TransferType
from flexkv.integration.sglang.layer_split import append_layer_split_drafts, build_layer_split_registration
from flexkv.transfer.layerwise import LayerwiseTransferWorker
from flexkv.transfer.worker import tpGPUCPUTransferWorker
from flexkv.transfer.worker_op import WorkerTransferOp
from test_sglang_layer_split_registration import make_draft, make_pool, make_rank

SRC = [6, 1, 4]
HOST = [2, 5, 0]
BACK = [3, 7, 2]


def pattern(rank, group, layer, block):
    return (group * 13 + layer * 17 + block * 3 + rank * 7) % 251


def _owner(rank, cp, pipe, register_port=None, draft_kind=None):
    try:
        torch.cuda.set_device(rank)
        pool = make_pool(rank, cp, device=f"cuda:{rank}")
        reg = build_layer_split_registration(
            pool,
            make_rank(rank, cp),
            CacheConfig(),
            64,
        )
        if draft_kind:
            draft = make_draft(device=f"cuda:{rank}", dtype=torch.bfloat16 if draft_kind == "packed" else torch.uint8)
            reg, _ = append_layer_split_drafts(reg, pool, [draft], make_rank(rank, cp), 64, {})
        for gi, group in enumerate(reg.buffers):
            for li, tensor in enumerate(group):
                if tensor.numel():
                    view = tensor.view(8, -1).view(torch.uint8)
                    for block in range(8):
                        view[block].fill_(pattern(rank, gi, li, block))
        torch.cuda.synchronize(rank)
        if register_port is not None:
            from flexkv.server.client import KVTPClient

            client = KVTPClient(
                register_port,
                dp_client_id=0,
                pp_rank=0,
                intra_client_id=rank,
                device_id=rank,
            )
            reg.register(client)
            pipe.send("ok")
        else:
            handles = [[TensorSharedHandle(t, rank) for t in group] for group in reg.buffers]
            pipe.send((reg.groups, reg.layouts, handles))
        while True:
            command = pipe.recv()
            if command == "stop":
                break
            if command == "clear":
                for group in reg.buffers:
                    for tensor in group:
                        tensor.zero_()
                torch.cuda.synchronize(rank)
            elif command == "verify":
                torch.cuda.synchronize(rank)
                for gi, group in enumerate(reg.buffers):
                    for li, tensor in enumerate(group):
                        if tensor.numel():
                            view = tensor.view(8, -1).view(torch.uint8).cpu()
                            for src, back in zip(SRC, BACK, strict=True):
                                assert torch.all(view[back] == pattern(rank, gi, li, src)), (rank, gi, li)
                            assert not torch.count_nonzero(view[0])
            pipe.send("ok")
    except BaseException:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def _recv(pipe):
    assert pipe.poll(90), "GPU owner process did not respond"
    result = pipe.recv()
    assert not isinstance(result, str) or result == "ok", result
    return result


@pytest.mark.parametrize("cp", [2, 4, 8])
@pytest.mark.parametrize("notify_mode", [None, "hostfunc", "polling"])
@pytest.mark.parametrize("use_ce", [False, True])
def test_owner_aware_roundtrip(cp, notify_mode, use_ce, draft_kind=None, batch_d2h=False):
    if torch.cuda.device_count() < cp:
        pytest.skip(f"requires {cp} GPUs")
    ctx = mp.get_context("spawn")
    pipes, processes = [], []
    writer = reader = None
    eventfds = []
    layers = 78 + (cp if draft_kind else 0)
    try:
        for rank in range(cp):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_owner, args=(rank, cp, child, None, draft_kind))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        registrations = [_recv(pipe) for pipe in pipes]
        groups = registrations[0][0]
        handles = [reg[2] for reg in registrations]
        gpu_ids = torch.tensor(SRC, dtype=torch.int64).pin_memory()
        host_ids = torch.tensor(HOST, dtype=torch.int64).pin_memory()
        back_ids = torch.tensor(BACK, dtype=torch.int64).pin_memory()
        layout = KVCacheLayout(
            type=KVCacheLayoutType.BLOCKFIRST,
            num_layer=layers,
            num_block=8,
            tokens_per_block=64,
            num_head=1,
            head_size=576,
            kv_dim=1,
            num_kv_heads=1,
            layer_groups=groups,
            tp_size=1,
        )
        cpu = torch.zeros(layout.kv_shape, dtype=torch.uint8)
        common = dict(
            worker_id=0,
            transfer_conn=None,
            finished_ops_queue=ctx.Queue(),
            op_buffer_tensor=torch.zeros(1024 * 1024, dtype=torch.uint8),
            gpu_blocks=[sum(rank_groups, []) for rank_groups in handles],
            cpu_blocks=cpu,
            gpu_kv_layouts=[reg[1][0] for reg in registrations],
            cpu_kv_layout=layout,
            dtype=torch.bfloat16,
            tp_group_size=cp,
            use_ce_transfer_h2d=use_ce,
            use_ce_transfer_d2h=use_ce,
            layer_groups=groups,
            gpu_blocks_per_group=[[handles[rank][gi] for rank in range(cp)] for gi in range(len(groups))],
            gpu_layouts_per_group=[[reg[1][gi] for reg in registrations] for gi in range(len(groups))],
        )
        writer = tpGPUCPUTransferWorker(**common)
        if batch_d2h:
            operations = [
                WorkerTransferOp(TransferOp(
                    i, TransferType.D2H, np.asarray([src]), np.asarray([host]),
                    valid_block_num=1,
                ))
                for i, (src, host) in enumerate(zip(SRC, HOST, strict=True))
            ]
            assert writer._batch_classic_d2h
            merged, = writer._merge_ready_d2h(operations)
            assert writer.launch_transfer(merged)
        else:
            writer._transfer_impl(gpu_ids, host_ids, TransferType.D2H)
        oracle = []
        for gi, group in enumerate(groups):
            chunk = (64 // group.compress_ratio) * group.head_size * group.dtype.itemsize
            for li, layer in enumerate(group.layer_indices):
                oracle.append(
                    torch.stack(
                        [
                            torch.full(
                                (chunk,),
                                pattern((layer if layer < 78 else layer - 78) % cp, gi, li, block),
                                dtype=torch.uint8,
                            )
                            for block in SRC
                        ]
                    )
                )
        assert torch.equal(cpu[host_ids], torch.cat(oracle, dim=1))
        for pipe in pipes:
            pipe.send("clear")
        for pipe in pipes:
            assert _recv(pipe) == "ok"
        if notify_mode:
            writer.shutdown()
            writer = None
            gc.collect()
            eventfds = [os.eventfd(0, os.EFD_NONBLOCK | os.EFD_SEMAPHORE) for _ in range(cp * layers)]
            fd_tensor = torch.tensor(eventfds, dtype=torch.int32).reshape(1, cp, layers)
            with patch.object(
                LayerwiseTransferWorker,
                "_receive_eventfds_from_sglang",
                return_value=fd_tensor,
            ):
                reader = LayerwiseTransferWorker(
                    **common,
                    ssd_files={},
                    ssd_kv_layout=None,
                    layerwise_eventfd_socket="",
                    num_blocks_per_file=0,
                    enable_eventfd=True,
                )
            reader.layerwise_notify_mode = notify_mode
            assert not select.select(eventfds, [], [], 0)[0]
            reader._transfer_impl(host_ids, back_ids, None, None)
            if os.environ.get("FLEXKV_ROCM_LAYERWISE_HSA") == "1":
                assert reader._hsa_backend is not None
                assert reader._hsa_backend.last_result["backend"] == "hsa_layerwise"
                assert reader._hsa_backend.last_result["status"] == "complete"
            for fd in eventfds:
                assert select.select([fd], [], [], 10)[0], "missing completion for a rank/layer"
                assert os.eventfd_read(fd) == 1
            assert not select.select(eventfds, [], [], 0)[0], "duplicate layer notification"
        else:
            writer._transfer_impl(host_ids, back_ids, TransferType.H2D)
        for rank in range(cp):
            torch.cuda.synchronize(rank)
        for pipe in pipes:
            pipe.send("verify")
        for pipe in pipes:
            assert _recv(pipe) == "ok"
    finally:
        if reader is not None:
            reader.shutdown()
        if writer is not None:
            writer.shutdown()
        reader = writer = None
        gc.collect()
        for fd in eventfds:
            os.close(fd)
        for pipe, process in zip(pipes, processes, strict=False):
            if process.is_alive():
                pipe.send("stop")
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join(5)
            pipe.close()


@pytest.mark.parametrize("draft_kind", ["packed", "sidecar"])
@pytest.mark.parametrize("notify_mode", [None, "hostfunc", "polling"])
def test_replicated_draft_roundtrip(draft_kind, notify_mode):
    # Each CP replica has different bytes. A rank0 broadcast or shared host
    # draft slot would fail this poisoned, nonidentity source/destination test.
    test_owner_aware_roundtrip(4, notify_mode, True, draft_kind)


def test_batched_classic_d2h_roundtrip(monkeypatch):
    if not torch.version.hip:
        pytest.skip("requires the ROCm classic transfer worker")
    monkeypatch.setenv("FLEXKV_BATCH_CLASSIC_D2H", "1")
    test_owner_aware_roundtrip(4, "hostfunc", False, batch_d2h=True)
