from __future__ import annotations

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
    block_size_in_bytes_for_cache,
    convert_to_block_num,
    recompute_cache_block_counts,
    update_default_config_from_user_config,
)
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType


def test_recompute_matches_heterogeneous_layout_block_size() -> None:
    """Deferred sizing must use the same bytes per block as KVCacheLayout."""
    model_config = ModelConfig(
        num_layers=62,
        num_kv_heads=8,
        head_size=128,
        kv_dim=1,
        tp_size=8,
        dtype=torch.bfloat16,
    )
    cache_config = CacheConfig(tokens_per_block=256)
    user_config = UserConfig(cpu_cache_gb=100, ssd_cache_gb=0)

    rank_info = RankInfo(model_config=model_config)
    update_default_config_from_user_config(rank_info, cache_config, user_config)
    uniform_blocks = cache_config.num_cpu_blocks

    model_config.layer_groups = [
        LayerGroupSpec(
            num_layers=21,
            num_kv_heads=1,
            head_size=585,
            layer_indices=list(range(21)),
            compress_ratio=4,
            dtype=torch.uint8,
        ),
        LayerGroupSpec(
            num_layers=20,
            num_kv_heads=1,
            head_size=9,
            layer_indices=list(range(21, 41)),
            compress_ratio=128,
            dtype=torch.uint8,
        ),
        LayerGroupSpec(
            num_layers=21,
            num_kv_heads=1,
            head_size=44,
            layer_indices=list(range(21)),
            compress_ratio=4,
            dtype=torch.uint8,
        ),
    ]

    layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=model_config.num_layers,
        num_block=1,
        tokens_per_block=cache_config.tokens_per_block,
        num_head=model_config.num_kv_heads,
        head_size=model_config.head_size,
        kv_dim=model_config.kv_dim,
        layer_groups=model_config.layer_groups,
        tp_size=model_config.tp_size,
    )
    expected_blocks = convert_to_block_num(
        user_config.cpu_cache_gb, layout.kv_shape[1])

    assert recompute_cache_block_counts(model_config, cache_config) is True
    assert cache_config.num_cpu_blocks == expected_blocks
    assert cache_config.num_cpu_blocks != uniform_blocks


def test_hy4_compact_indexer_reclaims_capacity_at_fixed_bytes() -> None:
    num_layers = 78
    active_indexer_layers = [0, 1] + list(range(5, num_layers, 4))
    model_config = ModelConfig(
        num_layers=num_layers,
        num_kv_heads=1,
        head_size=576,
        kv_dim=1,
        tp_size=4,
        dtype=torch.bfloat16,
    )
    cache_config = CacheConfig(tokens_per_block=64)
    user_config = UserConfig(
        # Existing 19,265-block full-indexer HY4 pool.
        cpu_cache_gb=460.0115489959717,
        ssd_cache_gb=0,
    )
    rank_info = RankInfo(model_config=model_config)
    update_default_config_from_user_config(rank_info, cache_config, user_config)
    model_config.layer_groups = [
        LayerGroupSpec(
            num_layers=num_layers,
            num_kv_heads=1,
            head_size=576,
            layer_indices=list(range(num_layers)),
            compress_ratio=1,
            dtype=torch.bfloat16,
        ),
        LayerGroupSpec(
            num_layers=len(active_indexer_layers),
            num_kv_heads=1,
            head_size=8448,
            layer_indices=active_indexer_layers,
            compress_ratio=64,
            dtype=torch.uint8,
        ),
    ]

    assert recompute_cache_block_counts(model_config, cache_config) is True
    assert cache_config.num_cpu_blocks == 20_829


@pytest.mark.parametrize("mode,replicas", [("sharded", 1), ("all_write", 4)])
def test_reserve_cpu_swa_from_total_budget(monkeypatch, mode, replicas) -> None:
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", mode)
    model_config = ModelConfig(num_layers=43, num_kv_heads=1, tp_size=4, kv_dim=1)
    model_config.layer_groups = [
        LayerGroupSpec(
            num_layers=43,
            num_kv_heads=1,
            head_size=585,
            layer_indices=list(range(43)),
            compress_ratio=4,
            dtype=torch.uint8,
        )
    ]
    # Include a state sidecar in the registered SWA snapshot.
    snapshot_bytes = 43 * 256 * 585 + 16_384
    cache_config = CacheConfig(
        tokens_per_block=256, swa=SWAPoolConfig(enabled=True, snapshot_bytes=snapshot_bytes),
    )
    update_default_config_from_user_config(
        RankInfo(model_config), cache_config,
        UserConfig(cpu_cache_gb=464, ssd_cache_gb=1024, ssd_cache_dir=["./ssd_cache"]),
    )
    assert not recompute_cache_block_counts(model_config, cache_config)
    original_ssd_blocks = cache_config.num_ssd_blocks
    assert cache_config.swa.num_slots == 1024

    assert recompute_cache_block_counts(model_config, cache_config, reserve_cpu_swa=True)
    budget_bytes = 464 * 1024**3
    slot_bytes = snapshot_bytes * replicas
    block_bytes = block_size_in_bytes_for_cache(model_config, cache_config) * replicas
    swa_bytes = cache_config.swa.num_slots * slot_bytes
    total_bytes = swa_bytes + cache_config.num_cpu_blocks * block_bytes
    assert 0 <= budget_bytes // 5 - swa_bytes < slot_bytes
    assert 0 <= budget_bytes - total_bytes < block_bytes
    assert cache_config.num_ssd_blocks == original_ssd_blocks
    assert not recompute_cache_block_counts(model_config, cache_config, reserve_cpu_swa=True)
