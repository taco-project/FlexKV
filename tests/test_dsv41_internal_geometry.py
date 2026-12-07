import pickle
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from flexkv.common.config import (
    GLOBAL_CONFIG_FROM_ENV,
    CacheConfig,
    LayerGroupSpec,
    ModelConfig,
    RankInfo,
    SWAPoolConfig,
    UserConfig,
    update_default_config_from_user_config,
)
from flexkv.common.storage import KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.integration.config import _is_sglang_dsv4
from flexkv.integration.sglang.connector import FlexKVConnector
from test_dsv41_layer_groups import _connector_for_resolve, _FakePool


@pytest.mark.parametrize('architecture', [
    'DeepseekV4ForCausalLM', 'DeepseekV4ForCausalLMNextN',
    'DeepseekV4ForCausalLMDSpark',
])
@pytest.mark.parametrize('legacy', [False, True])
def test_current_model_configs(architecture, legacy):
    assert _is_sglang_dsv4(NS(is_deepseek_v4_arch=legacy,
                             hf_config=NS(architectures=[architecture])))


def test_other_model_is_not_dsv4():
    assert not _is_sglang_dsv4(NS(hf_config=NS(architectures=['DeepseekV3ForCausalLM'])))


@pytest.mark.parametrize('ratio', [1, 2])
def test_rocm_fp4_payload_and_scales_both_registered(ratio):
    c = _connector_for_resolve(swa_multi_group=2)
    # Two layers, four 64-slot physical rows per full page at ratio 1.
    payload = [torch.arange(8*64*64, dtype=torch.int32).to(torch.uint8).view(8, 64*64)
               for _ in range(2)]
    scales = [torch.arange(8*64*4, dtype=torch.int32).to(torch.uint8).view(8, 64*4)
              for _ in range(2)]
    indexer = NS(page_size=64, uses_aiter_fp4_layout=True,
                 contiguous_page_row_buffers=lambda: payload + scales)
    pool = _FakePool(2, 2, 256//ratio, 288)
    cache = NS(compression_ratios=[ratio, ratio], kv_pools={ratio: pool},
               index_pools={ratio: indexer})
    c._resolve_kv_buffers(cache)
    groups = {g['name']: g for g in c._dsv4_layer_groups}
    for suffix, originals in [('payload', payload), ('scale', scales)]:
        g = groups[f'c{ratio}_indexer_{suffix}']
        assert g['layer_ids'] == [0, 1]
        assert g['sub_page_size'] == 256//ratio
        assert g['buffers'][0].data_ptr() == originals[0].data_ptr()
        assert torch.equal(g['buffers'][1].flatten(), originals[1].flatten())
        assert g['bytes_per_token'] == (64 if suffix == 'payload' else 4)


@pytest.mark.parametrize('width', [288, 528, 585])
def test_host_swa_uses_actual_gpu_stride(width):
    pool = _FakePool(3, 2, 256, width)
    c = _connector_for_resolve(swa_multi_group=2, swa_kv_pool=pool)
    c._resolve_dsv4_swa_geometry()
    assert c.cache_config.swa.bytes_per_token_per_layer == width
    assert c.cache_config.swa.num_swa_layers == 3
    assert c.cache_config.swa.tokens_per_block == 256


def test_missing_swa_disables_host_plane():
    c = _connector_for_resolve(swa_multi_group=2)
    c._resolve_dsv4_swa_geometry()
    assert c.cache_config.swa is None
    assert c.cache_config.enable_swa_transfer is False


def test_internal_enum_zero_preserved():
    c = _connector_for_resolve(swa_multi_group=0, swa_kv_pool=_FakePool(1, 2, 256, 288))
    c.cache_config.swa = None
    c.cache_config.enable_swa_transfer = True
    c._resolve_dsv4_swa_geometry()
    assert c._swa_kv_pool is None
    assert c.cache_config.enable_swa_transfer is False


@pytest.mark.parametrize("size_before_registration", [True, False])
def test_transfer_storage_uses_finalized_counts_or_sizes_late_groups(monkeypatch, size_before_registration):
    pytest.importorskip("flexkv.c_ext", reason="storage sizing uses the native cache engine")
    from flexkv.kvtask import KVTaskEngine
    from flexkv.storage.storage_engine import StorageEngine
    from flexkv.transfer_manager import TransferManager

    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "cpu_layout_type", KVCacheLayoutType.BLOCKFIRST)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", "sharded")
    monkeypatch.delenv("FLEXKV_USE_MOONCAKE_STORE_BACKEND", raising=False)
    layer_groups = [LayerGroupSpec(2, 1, 16, [0, 1], compress_ratio=4, dtype=torch.uint8)]
    model = ModelConfig(
        num_layers=2, num_kv_heads=1, head_size=16, kv_dim=1, dtype=torch.uint8,
        layer_groups=layer_groups if size_before_registration else None,
    )
    budget_bytes = 1024**2
    cache = CacheConfig(tokens_per_block=256)
    update_default_config_from_user_config(RankInfo(model), cache, UserConfig(cpu_cache_gb=1 / 1024))
    if size_before_registration:
        cache.swa = SWAPoolConfig(
            enabled=True, num_swa_layers=2, bytes_per_token_per_layer=16, snapshot_bytes=2 * 256 * 16,
        )
        cache.enable_swa_transfer = True
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector.model_config = model
        connector.cache_config = cache
        connector._is_dsv4 = True
        connector._sync_ctx = NS(needs_sync=True, all_reduce_min=lambda value: value - 1)
        connector._apply_layer_groups_for_cache_sizing([], None)

    handle = Mock()
    monkeypatch.setattr("flexkv.kvtask.TransferManagerHandle", handle)
    task_engine = KVTaskEngine(model, cache)
    index = task_engine.cache_engine.cpu_cache_engine
    # The process-mode handle serializes these arguments to the storage worker.
    worker_model, worker_cache = pickle.loads(pickle.dumps(handle.call_args.args))
    transfer_manager = TransferManager.__new__(TransferManager)
    transfer_manager.model_config = worker_model
    transfer_manager.cache_config = worker_cache
    transfer_manager.expected_gpus = 1
    transfer_manager.all_gpu_layouts = {0: NS(num_layer=2)}
    transfer_manager.all_gpu_blocks = {0: []}
    transfer_manager.gpu_device_id_mapping = {0: 0}
    transfer_manager.swa_layer_groups = None

    def finish_registration():
        if worker_model.layer_groups is None:
            worker_model.layer_groups = layer_groups

    transfer_manager._register_gpu_blocks_via_socket = finish_registration

    class CPUStorageReady(Exception):
        pass

    def stop_before_gpu_import(*args, **kwargs):
        raise CPUStorageReady

    monkeypatch.setattr(StorageEngine, "register_gpu_blocks", stop_before_gpu_import)
    with pytest.raises(CPUStorageReady):
        transfer_manager.initialize_transfer_engine()
    storage = transfer_manager.storage_engine
    full = storage.get_storage_handle(DeviceType.CPU)
    if size_before_registration:
        swa = storage.get_storage_handle(DeviceType.CPU, is_swa=True)
        assert full.kv_layout.num_block == index.mempool.num_total_blocks
        assert swa.kv_layout.num_block == index.swa_pool.num_slots
        assert full.data.nbytes + swa.data.nbytes <= budget_bytes
    else:
        assert full.kv_layout.num_block == budget_bytes // (2 * (256 // 4) * 16)
        assert full.data.nbytes == budget_bytes
