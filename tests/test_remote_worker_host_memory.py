"""CPU regressions for L3 workers with the storage backends stubbed out."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.config import CacheConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferOp, TransferType
from flexkv.external import mooncake_store_utils
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.transfer import worker
from flexkv.transfer.worker_op import WorkerTransferOp

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def forbid_gpu_pinning(monkeypatch):
    zeros = torch.zeros

    def reject_pinning(*args, **kwargs):
        pytest.fail("L3 worker requested GPU host pinning")

    def pageable_zeros(*args, **kwargs):
        if kwargs.get("pin_memory"):
            reject_pinning()
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", pageable_zeros)
    monkeypatch.setattr(torch.Tensor, "pin_memory", reject_pinning)
    monkeypatch.setattr(worker, "cudaHostRegister", reject_pinning)


@pytest.fixture
def cpu_pool():
    layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=1,
        num_block=4,
        tokens_per_block=2,
        num_head=1,
        head_size=4,
        kv_dim=1,
    )
    return torch.empty(layout.kv_shape, dtype=torch.uint8), layout


@pytest.mark.parametrize("pool_kind", [PoolKind.KV, PoolKind.SWA])
def test_mooncake_uses_the_cpu_pool_without_gpu_pinning(monkeypatch, cpu_pool, pool_kind):
    cpu_blocks, layout = cpu_pool
    client = Mock()
    client.batch_get.return_value = [True]
    client.batch_put.return_value = [True]
    monkeypatch.setattr(mooncake_store_utils.MooncakeStoreConfig, "from_file", Mock())
    monkeypatch.setattr(mooncake_store_utils, "MooncakeStoreClient", Mock(return_value=client))
    remote = worker.MooncakeStoreTransferWorker(
        1, Mock(), Mock(), torch.empty(0, dtype=torch.int64), cpu_blocks,
        layout, cpu_blocks.dtype, CacheConfig(mooncake_store_config_path="unused"), pool_kind,
    )
    try:
        client.register_buffer.assert_called_once_with(cpu_blocks.data_ptr(), cpu_blocks.nbytes)
        expected_hash = f"{42:032x}" if pool_kind == PoolKind.KV else "42"
        for direction, cpu_id, store_call in (
            (TransferType.REMOTE2H, 2, client.batch_get),
            (TransferType.H2REMOTE, 1, client.batch_put),
        ):
            op = TransferOp(
                graph_id=1,
                transfer_type=direction,
                src_block_ids=np.array([1], dtype=np.int64),
                dst_block_ids=np.array([2], dtype=np.int64),
                mooncake_store_block_hashes=np.array([42], dtype=np.uint64) if pool_kind == PoolKind.KV else None,
                mooncake_store_swa_block_hashes=["42"] if pool_kind == PoolKind.SWA else None,
            )
            assert remote.launch_transfer(WorkerTransferOp(op)).block_results == (True,)
            block = cpu_blocks[cpu_id]
            store_call.assert_called_once_with(
                [f"{expected_hash}_{pool_kind.value}"], [block.data_ptr()], [block.nbytes],
            )
    finally:
        remote.shutdown()
    client.unregister_buffer.assert_called_once_with(cpu_blocks.data_ptr())


def test_mooncake_first_native_registration_failure_retains_backing_pool(monkeypatch, cpu_pool):
    cpu_blocks, layout = cpu_pool
    client = Mock()
    client.register_buffer.side_effect = RuntimeError("native registration and rollback failed")
    monkeypatch.setattr(mooncake_store_utils.MooncakeStoreConfig, "from_file", Mock())
    monkeypatch.setattr(mooncake_store_utils, "MooncakeStoreClient", Mock(return_value=client))
    retained = set()
    monkeypatch.setattr(worker, "_retained_mooncake_workers", retained)

    with pytest.raises(RuntimeError, match="native registration and rollback failed"):
        worker.MooncakeStoreTransferWorker(
            1, Mock(), Mock(), torch.empty(0, dtype=torch.int64), cpu_blocks,
            layout, cpu_blocks.dtype, CacheConfig(mooncake_store_config_path="unused"),
        )

    remote, = retained
    assert remote._cpu_buffer is cpu_blocks
    assert not remote._mooncake_registered_regions
    remote.shutdown()
    assert remote in retained
    client.unregister_buffer.assert_not_called()


def test_mooncake_shutdown_retains_backing_pool_until_unregister_succeeds(monkeypatch, cpu_pool):
    cpu_blocks, layout = cpu_pool
    client = Mock()
    client.unregister_buffer.side_effect = [RuntimeError("injected cleanup failure"), None]
    monkeypatch.setattr(mooncake_store_utils.MooncakeStoreConfig, "from_file", Mock())
    factory = Mock(return_value=client)
    monkeypatch.setattr(mooncake_store_utils, "MooncakeStoreClient", factory)
    remote = worker.MooncakeStoreTransferWorker(
        1, Mock(), Mock(), torch.empty(0, dtype=torch.int64), cpu_blocks,
        layout, cpu_blocks.dtype, CacheConfig(mooncake_store_config_path="unused"),
        read_only=True,
    )
    assert factory.call_args.kwargs == {"read_only": True}
    try:
        remote.shutdown()
        assert remote._mooncake_registered_regions == [(cpu_blocks.data_ptr(), cpu_blocks.nbytes)]
        assert remote._cpu_buffer is cpu_blocks
        assert remote in worker._retained_mooncake_workers
        assert not remote._shutdown_done
    finally:
        remote.shutdown()
    assert remote._shutdown_done
    assert remote._mooncake_registered_regions == []
    assert remote not in worker._retained_mooncake_workers



@pytest.mark.parametrize("use_shared_slots", [False, True])
def test_pcfs_reads_pageable_block_ids(monkeypatch, cpu_pool, use_shared_slots):
    cpu_blocks, layout = cpu_pool
    transfer = Mock()
    monkeypatch.setattr(worker, "transfer_kv_blocks_remote", transfer)
    pcfs = Mock()
    pcfs.lookup_or_create_file.return_value = 1
    monkeypatch.setattr(worker, "c_ext", SimpleNamespace(Pcfs=Mock(return_value=pcfs), set_pcfs_instance=Mock()))
    remote = worker.CPURemoteTransferWorker(
        1, Mock(), Mock(), torch.tensor([[1], [2]], dtype=torch.int64), cpu_blocks,
        ["cache"], layout, layout, cpu_blocks.dtype,
        {"pcfs_fsid": 1, "pcfs_port": 1, "pcfs_ip": "127.0.0.1", "pcfs_parent_nodeid": 1},
    )
    op = TransferOp(
        graph_id=1,
        transfer_type=TransferType.REMOTE2H,
        src_block_ids=np.array([1], dtype=np.int64),
        dst_block_ids=np.array([2], dtype=np.int64),
        src_slot_id=0 if use_shared_slots else -1,
        dst_slot_id=1 if use_shared_slots else -1,
    )
    try:
        remote.launch_transfer(WorkerTransferOp(op))
        assert transfer.call_count == 1
        _, _, base_ptr, remote_ids, cpu_ids, *_ = transfer.call_args.args
        assert base_ptr == cpu_blocks.data_ptr()
        assert remote_ids.tolist() == [1]
        assert cpu_ids.tolist() == [2]
    finally:
        remote.shutdown()
