"""CPU-only unit tests for single-node PP adaptation of PoolId.MAMBA."""
import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    LayerGroupSpec,
    ModelConfig,
    configure_mamba_pool,
    recompute_cache_block_counts,
)

pytestmark = pytest.mark.unit


def _make_pp2_mamba_configs(stage_counts=(2, 2)):
    full_groups = [
        LayerGroupSpec(num_layers=2, num_kv_heads=2, head_size=64, layer_indices=[0, 2], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=2, head_size=64, layer_indices=[4, 6], dtype=torch.bfloat16),
    ]
    model_cfg = ModelConfig(
        num_layers=8,
        num_kv_heads=4,
        head_size=64,
        kv_dim=2,
        dtype=torch.bfloat16,
        tp_size=2,
        pp_size=2,
        dp_size=1,
        cp_size=1,
        nnodes=1,
        layer_groups=full_groups,
        pp_stage_group_counts=(1, 1),
        pp_stage_num_layers=(4, 4),
    )
    model_cfg.freeze()

    stage0_mamba = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=128, layer_indices=[1, 3], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=64, layer_indices=[1, 3], dtype=torch.float32),
    ][: stage_counts[0]]
    stage1_mamba = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=128, layer_indices=[5, 7], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=64, layer_indices=[5, 7], dtype=torch.float32),
    ][: stage_counts[1]]
    mamba_groups = stage0_mamba + stage1_mamba

    cache_cfg = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        num_cpu_blocks=64,
        _user_cpu_cache_gb=1.0,
        cpu_mamba_cache_ratio=0.1,
    )
    configure_mamba_pool(
        model_cfg,
        cache_cfg,
        mamba_groups,
        pp_stage_group_counts=stage_counts,
    )
    return model_cfg, cache_cfg, stage0_mamba, stage1_mamba


def test_configure_mamba_pool_pp2_and_recompute_idempotent():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 2))
    mcfg = cache_cfg.mamba
    assert mcfg is not None and mcfg.enabled
    assert mcfg.has_pp_stage_layout
    assert mcfg.pp_stage_group_counts == (2, 2)
    assert mcfg.pp_stage_layer_groups(0) == s0
    assert mcfg.pp_stage_layer_groups(1) == s1

    expected_per_rank = sum(g.num_layers * g.num_kv_heads * g.head_size * g.dtype.itemsize for g in s0 + s1)
    assert mcfg.snapshot_bytes == model_cfg.tp_size * expected_per_rank

    # Idempotent recompute must preserve pp_stage_group_counts and slot counts
    changed = recompute_cache_block_counts(model_cfg, cache_cfg)
    assert not changed
    assert cache_cfg.mamba.pp_stage_group_counts == (2, 2)


def test_configure_mamba_pool_pp2_empty_stage():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 0))
    mcfg = cache_cfg.mamba
    assert mcfg.pp_stage_layer_groups(0) == s0
    assert mcfg.pp_stage_layer_groups(1) == []


def test_mamba_pp2_rejects_bad_group_counts():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 2))
    with pytest.raises(ValueError, match="Invalid Mamba pp_stage_group_counts"):
        configure_mamba_pool(model_cfg, cache_cfg, s0 + s1, pp_stage_group_counts=(2, 1))


def test_glm53_pp4_pp1_stage_local_full_and_indexer_mapping():
    """PP1 (global layers 11..21, DSA [11, 15, 19]) must map FULL + indexer to [0, 4, 8] in 11 buckets."""
    from flexkv.common.config import build_layer_member_map

    pp1_num_layers = 11
    pp1_start = 11
    global_dsa_ids = [11, 15, 19]
    indexer_raw_indices = [0, 1, 2]  # positions within full_kv_pool

    full_local = [i - pp1_start for i in global_dsa_ids]
    indexer_local = [global_dsa_ids[idx] - pp1_start for idx in indexer_raw_indices]
    assert full_local == [0, 4, 8]
    assert indexer_local == [0, 4, 8]

    full_specs = [
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=576,
            layer_indices=full_local, dtype=torch.float8_e4m3fn,
        ),
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=8448,
            layer_indices=indexer_local, compress_ratio=64, dtype=torch.uint8,
        ),
    ]
    member_map = build_layer_member_map(full_specs, pp1_num_layers)
    buckets = member_map.members
    assert len(buckets) == 11
    assert buckets[0] == ((0, 0), (1, 0))
    assert buckets[4] == ((0, 1), (1, 1))
    assert buckets[8] == ((0, 2), (1, 2))
    for i in range(11):
        if i not in (0, 4, 8):
            assert buckets[i] == ()

    # Global layer indices must be rejected strictly rather than silently expanding buckets.
    bad_specs = [
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=576,
            layer_indices=global_dsa_ids, dtype=torch.float8_e4m3fn,
        ),
    ]
    with pytest.raises(IndexError):
        build_layer_member_map(bad_specs, pp1_num_layers)
