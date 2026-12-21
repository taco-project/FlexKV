"""User config from env/file into CacheConfig, `flexkv config validate`, host
block sizing for multi-group layouts, and the radixshmem topology gate."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

import flexkv.server.shm_radix_bootstrap as bootstrap
from flexkv.common.config import (
    GLOBAL_CONFIG_FROM_ENV, CacheConfig, LayerGroupSpec, ModelConfig, RankInfo, UserConfig,
    block_size_in_bytes_for_cache,     load_user_config_from_file, recompute_cache_block_counts,
    update_default_config_from_user_config)
from flexkv.cli.commands.config import ConfigCommand
from flexkv.cli.main import main
from flexkv.common.storage import align_host_block_bytes
from flexkv.kvmanager import KVManager

HUGEPAGE_FIELDS = {
    "use_hugepage_cpu_buffer": True, "use_hugepage_tmp_buffer": True,
    "hugepage_size_bytes": 1 << 30, "mooncake_max_mr_size_bytes": 2 << 30,
    "mooncake_mr_split_policy": "block_boundary",
}


def test_file_and_user_config_reach_cache_config(tmp_path):
    path = tmp_path / "flexkv.yaml"
    path.write_text("cpu_cache_gb: 16\nmooncake_max_mr_size_bytes: 2147483648\n"
                    "mooncake_mr_split_policy: block_boundary\n")
    user = load_user_config_from_file(str(path))
    assert (user.mooncake_max_mr_size_bytes, user.mooncake_mr_split_policy) == (
        2 << 30, "block_boundary")
    cache = CacheConfig()
    assert cache.mooncake_mr_split_policy == UserConfig().mooncake_mr_split_policy == "strict"
    update_default_config_from_user_config(
        RankInfo(model_config=ModelConfig(num_layers=1, num_kv_heads=1, head_size=128, kv_dim=2)),
        cache, UserConfig(cpu_cache_gb=16, ssd_cache_gb=0, **HUGEPAGE_FIELDS))
    assert {k: getattr(cache, k) for k in HUGEPAGE_FIELDS} == HUGEPAGE_FIELDS


@pytest.mark.parametrize("kwargs,match", [
    ({"mooncake_max_mr_size_bytes": 0}, "must be positive"),
    ({"mooncake_mr_split_policy": "registration_aligned"}, "mooncake_mr_split_policy"),
    ({"swa_multi_group": "false"}, "swa_multi_group must be a boolean"),
])
def test_invalid_user_config_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        UserConfig(**kwargs)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["flexkv", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code


@pytest.mark.parametrize("bad,message", [("ssd_dir", "SSD cache directory does not exist"),
                                         ("env", "Config load failed")])
def test_config_validate_fails_with_exit_code_1(tmp_path, capsys, monkeypatch, bad, message):
    if bad == "env":
        monkeypatch.setenv("FLEXKV_CPU_CACHE_GB", "not-a-number")
    else:
        path = tmp_path / "flexkv.json"
        path.write_text(json.dumps({"cpu_cache_gb": 1, "ssd_cache_gb": 2,
                                    "ssd_cache_dir": str(tmp_path / "missing")}))
        monkeypatch.setenv("FLEXKV_CONFIG_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        ConfigCommand().execute(SimpleNamespace(action="validate", format="terminal", quiet=True))
    assert exc.value.code == 1 and message in capsys.readouterr().err
    # Common arguments are accepted after the action.
    assert _run(monkeypatch, "config", "validate", "--quiet") == 1
    assert _run(monkeypatch, "--help") == 0


def _group(n, head, layers, ratio, dtype=torch.uint8, heads=1):
    return LayerGroupSpec(num_layers=n, num_kv_heads=heads, head_size=head,
                          layer_indices=list(layers), compress_ratio=ratio, dtype=dtype)


def test_deferred_sizing_uses_the_compact_multi_group_block():
    model = ModelConfig(num_layers=8, num_kv_heads=1, head_size=576, kv_dim=1, tp_size=4,
                        dtype=torch.bfloat16)
    cache = CacheConfig(tokens_per_block=64)
    update_default_config_from_user_config(RankInfo(model_config=model), cache,
                                           UserConfig(cpu_cache_gb=1, ssd_cache_gb=0))
    model.layer_groups = [_group(8, 576, range(8), 1, torch.bfloat16),
                          _group(3, 8448, [0, 3, 7], 64)]
    assert recompute_cache_block_counts(model, cache) is True
    # Sized after the groups are known; rank-shared KV is one copy whatever tp_size is.
    assert cache.num_cpu_blocks == (1 << 30) // align_host_block_bytes(8 * 64 * 576 * 2 + 3 * 8448)


@pytest.mark.parametrize("num_kv_heads,tp_size,nnodes,copies", [
    (1, 4, 1, 1),    # MLA-style KV is identical on every rank: stored once (was tp_size times)
    (8, 4, 1, 4),    # head-sharded KV keeps a slice per rank
    (8, 8, 1, 8),
    (16, 16, 2, 8),  # ... per rank on this node
])
def test_host_block_holds_one_copy_per_distinct_rank_slice(num_kv_heads, tp_size, nnodes, copies):
    heads = max(1, num_kv_heads // tp_size)
    group = _group(4, 512, range(4), 1, torch.bfloat16, heads)
    model = ModelConfig(num_layers=4, num_kv_heads=num_kv_heads, head_size=512, kv_dim=1,
                        tp_size=tp_size, nnodes=nnodes, dtype=torch.bfloat16, layer_groups=[group])
    one_copy = 4 * 64 * heads * 512 * 2
    assert model.host_rank_copies == copies
    assert model.token_size_in_bytes * 64 == copies * one_copy
    assert block_size_in_bytes_for_cache(model, CacheConfig(tokens_per_block=64)) == \
        copies * one_copy


@pytest.fixture
def radixshmem(monkeypatch):
    class Attached(Exception):
        pass

    def attach(*args, **kwargs):
        raise Attached
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_radixshmem", True)
    monkeypatch.setattr(bootstrap, "adopt_radix_server", attach)
    return Attached


@pytest.mark.parametrize("tp_size,pp_size", [(16, 1), (8, 2)])
def test_radixshmem_refuses_a_replica_spanning_nodes(radixshmem, tp_size, pp_size):
    with pytest.raises(ValueError, match="replica spanning nodes"):
        KVManager(ModelConfig(tp_size=tp_size, pp_size=pp_size, nnodes=2), CacheConfig(),
                  dp_client_id=0)
    with pytest.raises(radixshmem):  # node-local DP ranks do reach the radix server
        KVManager(ModelConfig(dp_size=2, nnodes=2, local_dp_size=1, enable_dp_attention=True),
                  CacheConfig(), dp_client_id=0)
