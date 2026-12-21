"""vLLM integration: the KV layout FlexKVConfig derives from vLLM (vLLM faked in
sys.modules), and what the scheduler connector stores for a finished request."""
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from flexkv.common.config import RankInfo
from flexkv.integration.config import FlexKVConfig


@pytest.fixture
def config():
    config = FlexKVConfig()
    config.cache_config.tokens_per_block = 16
    return config


@pytest.mark.parametrize("tp_size", [1, 8])
@pytest.mark.parametrize("shape,requested,physical,head_size,kv_dim,shared,dtype", [
    pytest.param((1, 16, 576), 1, 1, 576, 1, True, torch.bfloat16, id="mla"),
    pytest.param((1, 1, 16, 128), 1, 1, 128, 1, False, torch.bfloat16, id="packed-1-head"),
    pytest.param((1, 4, 16, 128), 4, 4, 128, 1, False, torch.bfloat16, id="packed-4-heads"),
    pytest.param((1, 2, 16, 4, 64), 4, 4, 64, 2, False, torch.bfloat16, id="split-4-heads"),
    pytest.param((1, 2, 16, 36), 1, 2, 36, 1, False, torch.uint8, id="packed-nvfp4"),
    pytest.param((2, 1, 16, 1, 36), 1, 1, 36, 2, False, torch.uint8, id="split-nvfp4"),
])
def test_backend_kv_cache_shape_gives_the_storage_layout(
        monkeypatch, config, tp_size, shape, requested, physical, head_size, kv_dim, shared,
        dtype):
    config.model_config.tp_size, config.model_config.dtype = tp_size, dtype
    backend = SimpleNamespace(get_kv_cache_shape=Mock(return_value=shape))
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer.kv_connector.utils",
                        SimpleNamespace(get_current_attn_backend=lambda vllm_config: backend))
    monkeypatch.setitem(sys.modules, "vllm.config",
                        SimpleNamespace(set_current_vllm_config=nullcontext))
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        model_config=SimpleNamespace(get_num_kv_heads=lambda parallel_config: requested,
                                     get_head_size=lambda: 64))
    cache_dtype = "nvfp4" if dtype == torch.uint8 else "auto"

    config._configure_kv_layout_from_vllm_backend(vllm_config, cache_dtype)

    model = config.model_config
    assert model.num_kv_heads == physical * (1 if shared else tp_size)
    assert (model.head_size, model.kv_dim) == (head_size, kv_dim)
    backend.get_kv_cache_shape.assert_called_once_with(1, 16, requested, 64, cache_dtype)


@pytest.fixture
def spec(monkeypatch):
    class AttentionSpec(SimpleNamespace):
        pass

    class MLAAttentionSpec(AttentionSpec):
        pass

    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", SimpleNamespace(
        AttentionSpec=AttentionSpec, MLAAttentionSpec=MLAAttentionSpec,
        SlidingWindowSpec=type("SlidingWindowSpec", (AttentionSpec,), {}),
        iter_layer_specs=lambda specs: specs))
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_layout", SimpleNamespace(KVCacheLayout={}))

    def make(shared=True, heads=1, head_size=576, dtype=torch.bfloat16):
        return (MLAAttentionSpec if shared else AttentionSpec)(
            num_heads=heads, state_content_size_bytes=head_size * dtype.itemsize, dtype=dtype,
            block_size=16, tokens_per_state=1, page_size_padded=None)
    return make


def kv_cache_config(*group_specs, prefix_cacheable=None):
    groups = []
    for g, specs in enumerate(group_specs):
        names = [f"g{g}.layers.{i}.attn" for i in range(len(specs))]
        by_name = dict(zip(names, specs, strict=True))
        groups.append(SimpleNamespace(layer_names=names, kv_cache_specs=by_name))
    return SimpleNamespace(num_blocks=8, kv_cache_groups=groups, prefix_cacheable_group_ids=(
        tuple(range(len(groups))) if prefix_cacheable is None else prefix_cacheable))


def test_only_the_prefix_cacheable_group_must_be_uniform(config, spec):
    config.model_config.tp_size = 2
    mixed = [spec(shared=True), spec(shared=False)]
    with pytest.raises(ValueError, match="one uniform vLLM attention storage layout"):
        config._configure_kv_layout_from_vllm_cache_config(kv_cache_config(mixed))

    config._configure_kv_layout_from_vllm_cache_config(
        kv_cache_config(mixed, [spec()], prefix_cacheable=(1,)))
    group = config.vllm_kv_group
    assert (group.group_id, group.cache_layer_names) == (1, ("g1.layers.0.attn",))
    assert config.model_config.num_kv_heads == 1

    with pytest.raises(ValueError, match="--disable-hybrid-kv-cache-manager"):
        config._configure_kv_layout_from_vllm_cache_config(kv_cache_config([spec()], [spec()]))


@pytest.mark.parametrize("reason,offload,blocks,put_tokens", [
    ("STOP", False, [0, 1], 32),
    ("ABORT", False, [0, 1], None),  # vLLM did not ask to keep an aborted request
    ("ABORT", True, [4, 5], 32),     # only the blocks it computed
    ("ABORT", True, [], None),
])
def test_a_finished_request_stores_only_what_vllm_asks_for(
        monkeypatch, reason, offload, blocks, put_tokens):
    reason = getattr(pytest.importorskip("vllm.v1.engine").FinishReason, reason)
    from flexkv.integration.vllm import vllm_v1_adapter as adapter
    monkeypatch.setattr(adapter, "KVManager", MagicMock())
    config = FlexKVConfig()
    connector = adapter.FlexKVSchedulerConnector(
        config, RankInfo(model_config=config.model_config), enable_layerwise_transfer=False)
    connector.__dict__.update(maybe_skip_put=False, block_size=16, flexkv_stats=MagicMock(),
                              _put_match=MagicMock(return_value=(-1, 0, 0)))
    request = SimpleNamespace(request_id="r", num_tokens=80, offload_kv_on_finish=offload,
                              is_finished=lambda: True, get_finished_reason=lambda: reason)
    assert connector.request_finished(request, blocks) is False
    if put_tokens is None:
        connector._put_match.assert_not_called()
    else:
        connector._put_match.assert_called_once_with(request=request, num_tokens_to_put=put_tokens)
