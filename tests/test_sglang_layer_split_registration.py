from types import SimpleNamespace

import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    ModelConfig,
    RankInfo,
    block_size_in_bytes_for_cache,
)
from flexkv.integration.sglang.layer_split import (
    append_layer_split_drafts,
    build_layer_split_registration,
)


@pytest.fixture(autouse=True)
def layer_split_capability_for_cpu_tests(monkeypatch):
    from flexkv import c_ext
    from tests.flexkv_cpu_test_support import Hasher

    # These tests validate CPU layout and mocked registration. Leave native
    # scatter tests and production capability detection on the real extension.
    if c_ext.Hasher is Hasher:
        monkeypatch.setattr(c_ext, "supports_layer_sharded_kv", True, raising=False)


def make_pool(rank, cp, count=78, device="cpu", blocks=8, owners=None):
    page = 64
    active = [i for i in range(count) if i in (0, 1) or (i >= 5 and i % 4 == 1)]
    plan = owners if owners is not None else [i % cp for i in range(count)]
    pool = SimpleNamespace(
        layer_shard_enabled=True,
        layer_shard_rank=rank,
        layer_shard_size=cp,
        start_layer=0,
        size=(blocks - 1) * page,
        index_buf_size=(blocks - 1) * page,
        skip_topk_layers=[i not in active for i in range(count)],
        kv_buffer=[
            torch.zeros(
                (blocks * page if plan[i] == rank else 0, 1, 576),
                dtype=torch.bfloat16,
                device=device,
            )
            for i in range(count)
        ],
        index_k_with_scale_buffer=[
            torch.zeros(
                (blocks if i in active and plan[i] == rank else 0, 8448),
                dtype=torch.uint8,
                device=device,
            )
            for i in range(count)
        ],
    )

    if owners is not None:
        pool.layer_owner_ranks = owners
    return pool


def make_rank(rank, cp, count=78):
    return RankInfo(
        ModelConfig(num_layers=count, num_kv_heads=1, kv_dim=1, tp_size=1, cp_size=cp),
        cp_rank=rank,
        local_rank=rank,
    )


@pytest.mark.parametrize("cp,count", [(2, 78), (4, 78), (8, 78), (4, 3)])
def test_global_metadata_matches_and_each_layer_has_one_owner(cp, count):
    registrations = [
        build_layer_split_registration(make_pool(rank, cp, count), make_rank(rank, cp, count), CacheConfig(), 64)
        for rank in range(cp)
    ]
    assert all(reg.groups == registrations[0].groups for reg in registrations)
    for gi, group in enumerate(registrations[0].groups):
        for local, layer in enumerate(group.layer_indices):
            owners = [rank for rank, reg in enumerate(registrations) if reg.buffers[gi][local].numel()]
            assert owners == [layer % cp]
    model = make_rank(0, cp, count).model_config
    model.layer_groups = registrations[0].groups
    expected = count * 64 * 576 * 2 + len(registrations[0].groups[1].layer_indices) * 8448
    assert block_size_in_bytes_for_cache(model, CacheConfig(tokens_per_block=64)) == expected


def test_nonowned_active_indexer_is_not_aliased_to_previous_layer():
    pool = make_pool(0, 4)
    reg = build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)
    assert reg.groups[1].layer_indices == [0, 1] + list(range(5, 78, 4))
    assert reg.buffers[1][1].numel() == 0
    assert reg.buffers[1][0] is pool.index_k_with_scale_buffer[0]


@pytest.mark.parametrize("layer", [0, 1])
def test_wrong_physical_ownership_rejected_before_registration(layer):
    pool = make_pool(0, 4)
    pool.kv_buffer[layer] = torch.zeros((0 if layer == 0 else 512, 1, 576), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expected shape"):
        build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)


def test_unsupported_mixed_tp_cp_is_explicit():
    rank = make_rank(0, 4)
    rank.model_config.tp_size = 2
    with pytest.raises(NotImplementedError, match="attention TP=1"):
        build_layer_split_registration(make_pool(0, 4), rank, CacheConfig(), 64)


@pytest.mark.parametrize("cp", [4, 8])
def test_explicit_owner_plan_preserves_logical_ids_and_unique_owners(cp):
    # Alternate permutations across CP-sized groups: active Index-K layers
    # no longer all land on their original modulo owner.
    count = 78
    owners = [(i + i // cp) % cp for i in range(count)]
    regs = [
        build_layer_split_registration(
            make_pool(rank, cp, count, owners=owners),
            make_rank(rank, cp, count),
            CacheConfig(),
            64,
        )
        for rank in range(cp)
    ]
    assert all(reg.groups == regs[0].groups for reg in regs)
    for gi, group in enumerate(regs[0].groups):
        for local, layer in enumerate(group.layer_indices):
            assert [rank for rank, reg in enumerate(regs) if reg.buffers[gi][local].numel()] == [owners[layer]]


@pytest.mark.parametrize("owners", [[0] * 77, [4] * 78, [-1] * 78, [False] * 78, [0.0] * 78])
def test_invalid_explicit_owner_plan_rejected(owners):
    pool = make_pool(0, 4)
    pool.layer_owner_ranks = owners
    with pytest.raises(ValueError, match="owner plan"):
        build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)


def test_physical_buffers_must_match_explicit_owner_plan():
    pool = make_pool(0, 4)
    pool.layer_owner_ranks = [(i + 1) % 4 for i in range(78)]
    with pytest.raises(ValueError, match="expected shape"):
        build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("rank", range(4))
def test_real_client_registration_accepts_owner_plan(monkeypatch, explicit, rank):
    # Run the production client validation and request construction. Only CUDA
    # IPC export/socket I/O are replaced; this caught a second modulo check
    # missed by builder-only tests during the full HY4 model startup.
    from unittest.mock import Mock
    from flexkv.server import client as client_module

    owners = [(i + i // 4) % 4 for i in range(78)] if explicit else None
    reg = build_layer_split_registration(make_pool(rank, 4, owners=owners), make_rank(rank, 4), CacheConfig(), 64)
    reg.buffers = [[SimpleNamespace(numel=t.numel, is_cuda=True) for t in group] for group in reg.buffers]
    monkeypatch.setattr(client_module, "TensorSharedHandle", lambda tensor, device: tensor)
    client = client_module.KVTPClient.__new__(client_module.KVTPClient)
    client.pp_rank = client.dp_client_id = 0
    client.intra_client_id = client.device_id = rank
    client.send_to_server = Mock()
    reg.register(client)
    request = client.send_to_server.send_pyobj.call_args.args[0]
    assert request.handles_per_group == reg.buffers

    # Omitting the explicit plan must preserve the old modulo validation.
    if explicit:
        with pytest.raises(ValueError, match="ownership mismatch"):
            client.register_to_server(
                [t for group in reg.buffers for t in group],
                reg.layouts[0],
                layer_groups=reg.groups,
                gpu_layouts=reg.layouts,
                handles_per_group=reg.buffers,
            )

    bad_plan = reg.owner_ranks[: len(reg.owner_ranks) - 1]
    with pytest.raises(ValueError, match="owner plan"):
        client.register_to_server(
            [t for group in reg.buffers for t in group],
            reg.layouts[0],
            layer_groups=reg.groups,
            gpu_layouts=reg.layouts,
            handles_per_group=reg.buffers,
            layer_owner_ranks=bad_plan,
        )


def make_draft(device="cpu", dtype=torch.bfloat16, blocks=8):
    return SimpleNamespace(
        layer_num=1,
        start_layer=78,
        kv_buffer=[torch.zeros(blocks * 64, 1, 576, dtype=dtype, device=device)],
        index_k_with_scale_buffer=[torch.zeros(blocks, 8448, dtype=torch.uint8, device=device)],
        skip_topk_layers=[False],
    )


@pytest.mark.parametrize("dtype,mode", [(torch.bfloat16, "packed"), (torch.uint8, "sidecar")])
def test_cp_draft_replicas_have_unique_owners_and_exact_host_budget(dtype, mode):
    regs, plans = [], []
    for rank in range(4):
        pool = make_pool(rank, 4)
        target = build_layer_split_registration(pool, make_rank(rank, 4), CacheConfig(), 64)
        draft = make_draft(dtype=dtype)
        reg, plan = append_layer_split_drafts(target, pool, [draft], make_rank(rank, 4), 64, {"model": "test"})
        regs.append(reg)
        plans.append(plan)
        assert plan.modes == [mode, "packed"]
        assert plan.target_layers == 78 and plan.transfer_layers == 82
        assert reg.owner_ranks == [i % 4 for i in range(78)] + list(range(4))
        for group, tensors in zip(reg.groups, reg.buffers, strict=True):
            for layer, tensor in zip(group.layer_indices, tensors, strict=True):
                assert bool(tensor.numel()) == (reg.owner_ranks[layer] == rank)
                if layer == 78 + rank:
                    expected = draft.kv_buffer[0] if group.compress_ratio == 1 else draft.index_k_with_scale_buffer[0]
                    assert tensor is expected  # export the real arena, no GPU repacking
        # Sidecars must not truncate the primary registration namespace.
        from unittest.mock import Mock

        client = Mock()
        reg.register(client)
        assert client.register_to_server.call_args.kwargs["kv_layout"].num_layer == 82
    assert all(reg.groups == regs[0].groups for reg in regs)
    assert len({plan.fingerprint for plan in plans}) == 1
    original = make_rank(0, 4).model_config
    base = build_layer_split_registration(make_pool(0, 4), make_rank(0, 4), CacheConfig(), 64)
    original.layer_groups = base.groups
    before = block_size_in_bytes_for_cache(original, CacheConfig(tokens_per_block=64))
    original.layer_groups = regs[0].groups
    after = block_size_in_bytes_for_cache(original, CacheConfig(tokens_per_block=64))
    assert after - before == 4 * (64 * 576 * dtype.itemsize + 8448)


@pytest.mark.parametrize("member", ["kv", "indexer"])
def test_cp_draft_cannot_reference_a_smaller_slot_space(member):
    pool = make_pool(0, 4)
    reg = build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)
    draft = make_draft()
    if member == "kv":
        draft.kv_buffer[0] = draft.kv_buffer[0][: len(draft.kv_buffer[0]) - 64]
    else:
        rows = draft.index_k_with_scale_buffer[0]
        draft.index_k_with_scale_buffer[0] = rows[: len(rows) - 1]
    with pytest.raises(ValueError, match="physical slot space"):
        append_layer_split_drafts(reg, pool, [draft], make_rank(0, 4), 64, {})


def test_cp_draft_format_includes_owner_plan_but_excludes_capacity():
    def fingerprint(blocks=8, owners=None):
        pool = make_pool(0, 4, blocks=blocks, owners=owners)
        reg = build_layer_split_registration(pool, make_rank(0, 4), CacheConfig(), 64)
        return append_layer_split_drafts(reg, pool, [make_draft(blocks=blocks)], make_rank(0, 4), 64, {})[1].fingerprint

    assert fingerprint() == fingerprint(blocks=16)
    assert fingerprint() != fingerprint(owners=[(i + 1) % 4 for i in range(78)])


@pytest.mark.parametrize("rank", range(4))
def test_cp_draft_skip_topk_alias_is_backed_up_only_by_its_active_layer(rank):
    pool = make_pool(rank, 4)
    reg = build_layer_split_registration(pool, make_rank(rank, 4), CacheConfig(), 64)
    draft = make_draft()
    draft.layer_num = 2
    draft.kv_buffer.append(torch.zeros_like(draft.kv_buffer[0]))
    draft.index_k_with_scale_buffer.append(draft.index_k_with_scale_buffer[0])
    draft.skip_topk_layers = [False, True]
    reg, plan = append_layer_split_drafts(reg, pool, [draft], make_rank(rank, 4), 64, {})
    assert plan.transfer_layers == 86
    assert plan.modes == ["packed", "packed", "packed"]
    indexer_ids = [layer for group in reg.groups if group.compress_ratio == 64 for layer in group.layer_indices]
    assert [layer for layer in indexer_ids if layer >= 78] == list(range(78, 82))


@pytest.mark.parametrize("rank", range(4))
def test_cp_draft_sidecar_uses_production_client_owner_validation(monkeypatch, rank):
    from unittest.mock import Mock
    from flexkv.server import client as client_module

    pool = make_pool(rank, 4)
    reg = build_layer_split_registration(pool, make_rank(rank, 4), CacheConfig(), 64)
    reg, _ = append_layer_split_drafts(reg, pool, [make_draft(dtype=torch.uint8)], make_rank(rank, 4), 64, {})
    reg.buffers = [[SimpleNamespace(numel=t.numel, is_cuda=True) for t in group] for group in reg.buffers]
    monkeypatch.setattr(client_module, "TensorSharedHandle", lambda tensor, device: tensor)
    client = client_module.KVTPClient.__new__(client_module.KVTPClient)
    client.pp_rank = client.dp_client_id = 0
    client.intra_client_id = client.device_id = rank
    client.send_to_server = Mock()
    reg.register(client)
    request = client.send_to_server.send_pyobj.call_args.args[0]
    assert request.layer_groups == reg.groups
    assert request.gpu_layout.num_layer == 82


@pytest.mark.parametrize("role", ["target", "draft"])
def test_cp_draft_keys_include_raw_weight_generations(tmp_path, monkeypatch, role):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "memo"))
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "canonical-target")
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", "immutable-v1")
    monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)
    monkeypatch.delenv("SGLANG_DRAFT_MODEL_WEIGHTS_DIGEST", raising=False)
    pool = make_pool(0, 4)
    rank = make_rank(0, 4)
    reg = build_layer_split_registration(pool, rank, CacheConfig(), 64)
    draft = make_draft()
    paths = {}
    for name in ("target", "draft"):
        root = tmp_path / name
        root.mkdir()
        (root / "config.json").write_text("{}")
        paths[name] = root / "model.safetensors"
        paths[name].write_bytes(b"generation 1")
    identity = dict(
        model_path=str(paths["target"].parent),
        revision=None,
        speculative_draft_model_path=str(paths["draft"].parent),
    )

    def fingerprint():
        _, plan = append_layer_split_drafts(reg, pool, [draft], rank, 64, identity)
        return plan.fingerprint

    before = fingerprint()
    paths[role].write_bytes(b"generation 2 with changed bytes")
    assert fingerprint() != before
    assert identity["model_path"] == str(paths["target"].parent)
