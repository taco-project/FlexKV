"""PoolId keys the storage registry and the worker's pools (#295). Each case here
would otherwise write the right bytes into the wrong pool without raising."""
import pytest
import torch

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.pool import PoolEndpoint, PoolId
from flexkv.common.transfer import DeviceType
from flexkv.storage.storage_engine import StorageEngine
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker, _Pool


def test_two_pools_coexist_on_one_device_id():
    model_config = ModelConfig(num_layers=2, num_kv_heads=1, head_size=8, kv_dim=1,
                               dtype=torch.uint8, tp_size=1, pp_size=1, dp_size=1, cp_size=1)
    cache_config = CacheConfig(tokens_per_block=16, enable_cpu=False, enable_ssd=False,
                               enable_3rd_remote=False)
    engine = StorageEngine(model_config, cache_config, num_layers_per_pp_stage=2)
    main, swa = object(), object()
    engine._handles[(PoolEndpoint(PoolId.FULL_KV, DeviceType.GPU), 0)] = main
    engine._handles[(PoolEndpoint(PoolId.SWA, DeviceType.GPU), 0)] = swa
    assert engine.get_storage_handle(DeviceType.GPU, 0) is main
    assert engine.get_storage_handle(DeviceType.GPU, 0, pool_id=PoolId.SWA) is swa
    assert engine.get_swa_storage_handle(0) is swa
    assert not engine.has_storage_handle(DeviceType.GPU, 1, pool_id=PoolId.SWA)


def test_unserved_pool_raises_rather_than_falling_through_to_full_kv():
    w = object.__new__(GPUCPUTransferWorker)
    w.worker_id = 0
    w._pools = {PoolId.FULL_KV: _Pool(pool_id=PoolId.FULL_KV, name="full_kv")}
    full = type("Op", (), {"pool_id": PoolId.FULL_KV, "is_swa": False})()
    swa = type("Op", (), {"pool_id": PoolId.SWA, "is_swa": True})()
    assert w._pool_for(full).pool_id is PoolId.FULL_KV
    with pytest.raises(RuntimeError, match="no SWA pool registered"):
        w._pool_for(swa)
