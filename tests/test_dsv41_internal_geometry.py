from types import SimpleNamespace as NS

import pytest
import torch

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
