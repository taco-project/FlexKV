from types import SimpleNamespace

import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    ModelConfig,
    RankInfo,
    block_size_in_bytes_for_cache,
)
from flexkv.integration.sglang.layer_split import build_layer_split_registration


def make_pool(rank, cp, count=78, device="cpu", blocks=8):
    page = 64
    active = [i for i in range(count) if i in (0, 1) or (i >= 5 and i % 4 == 1)]
    return SimpleNamespace(
        layer_shard_enabled=True,
        layer_shard_rank=rank,
        layer_shard_size=cp,
        start_layer=0,
        size=(blocks - 1) * page,
        index_buf_size=(blocks - 1) * page,
        skip_topk_layers=[i not in active for i in range(count)],
        kv_buffer=[
            torch.zeros(
                (blocks * page if i % cp == rank else 0, 1, 576),
                dtype=torch.bfloat16,
                device=device,
            )
            for i in range(count)
        ],
        index_k_with_scale_buffer=[
            torch.zeros(
                (blocks if i in active and i % cp == rank else 0, 8448),
                dtype=torch.uint8,
                device=device,
            )
            for i in range(count)
        ],
    )


def make_rank(rank, cp, count=78):
    return RankInfo(
        ModelConfig(num_layers=count, num_kv_heads=1, kv_dim=1, tp_size=1, cp_size=cp),
        cp_rank=rank,
        local_rank=rank,
    )


@pytest.mark.parametrize("cp,count", [(2, 78), (4, 78), (8, 78), (4, 3)])
def test_global_metadata_matches_and_each_layer_has_one_owner(cp, count):
    registrations = [
        build_layer_split_registration(
            make_pool(rank, cp, count), make_rank(rank, cp, count), CacheConfig(), 64
        )
        for rank in range(cp)
    ]
    assert all(reg.groups == registrations[0].groups for reg in registrations)
    for gi, group in enumerate(registrations[0].groups):
        for local, layer in enumerate(group.layer_indices):
            owners = [
                rank
                for rank, reg in enumerate(registrations)
                if reg.buffers[gi][local].numel()
            ]
            assert owners == [layer % cp]
    model = make_rank(0, cp, count).model_config
    model.layer_groups = registrations[0].groups
    expected = (
        count * 64 * 576 * 2 + len(registrations[0].groups[1].layer_indices) * 8448
    )
    assert (
        block_size_in_bytes_for_cache(model, CacheConfig(tokens_per_block=64))
        == expected
    )


def test_nonowned_active_indexer_is_not_aliased_to_previous_layer():
    pool = make_pool(0, 4)
    reg = build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)
    assert reg.groups[1].layer_indices == [0, 1] + list(range(5, 78, 4))
    assert reg.buffers[1][1].numel() == 0
    assert reg.buffers[1][0] is pool.index_k_with_scale_buffer[0]


@pytest.mark.parametrize("layer", [0, 1])
def test_wrong_physical_ownership_rejected_before_registration(layer):
    pool = make_pool(0, 4)
    pool.kv_buffer[layer] = torch.zeros(
        (0 if layer == 0 else 512, 1, 576), dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="expected shape"):
        build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)


def test_unsupported_mixed_tp_cp_is_explicit():
    rank = make_rank(0, 4)
    rank.model_config.tp_size = 2
    with pytest.raises(NotImplementedError, match="attention TP=1"):
        build_layer_split_registration(make_pool(0, 4), rank, CacheConfig(), 64)
