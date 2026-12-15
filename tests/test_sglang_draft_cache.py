"""Draft members must survive slot reuse with their own physical dtype/layout."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.unit

spec = importlib.util.spec_from_file_location(
    "flexkv_draft_plan_under_test", Path(__file__).parents[1] / "flexkv/integration/sglang/draft_cache.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def mla(layers, dtype=torch.uint8, pages=4):
    return NS(
        layer_num=layers,
        kv_buffer=[torch.arange(pages * 4 * 8).reshape(pages * 4, 1, 8).to(dtype) + i for i in range(layers)],
    )


def plan(target, draft, identity=None):
    return module.build_draft_cache_plan(
        target_pool=target,
        draft_pools=(draft,),
        target_layers=target.layer_num,
        page_size=4,
        target_groups=module.standard_target_groups(target, 4, target.layer_num),
        is_dsv4=False,
        identity=identity or {"model": "fixture", "algorithm": "EAGLE"},
    )


@pytest.mark.parametrize("draft_dtype,mode", [(torch.uint8, "packed"), (torch.bfloat16, "sidecar")])
def test_target_and_draft_roundtrip_after_reusing_different_slots(draft_dtype, mode):
    target, draft = mla(2), mla(1, draft_dtype)
    p = plan(target, draft)
    assert p.modes == [mode]
    source, destination = torch.tensor([2, 0]), torch.tensor([1, 3])
    buffers = [b for g in p.full_groups for b in g["buffers"]]
    saved = [b[source].clone() for b in buffers]
    for b in buffers:
        b.fill_(37)  # a different request took every old device slot
    for b, host in zip(buffers, saved):
        b[destination] = host
    for b, host in zip(buffers, saved):
        assert torch.equal(b[destination], host)
        assert bool((b[source] == 37).all())
    assert buffers[-1].dtype == draft_dtype
    assert p.transfer_layers == 3


def test_layout_identity_distinguishes_dtype_and_draft_model():
    target = mla(2)
    first = plan(target, mla(1))
    assert first.fingerprint != plan(target, mla(1, torch.bfloat16)).fingerprint
    # Buffer capacity is not part of the serialized page's identity.
    assert first.fingerprint == plan(mla(2, pages=8), mla(1, pages=8)).fingerprint
    assert plan(target, mla(1), {"model": "one"}).fingerprint != plan(target, mla(1), {"model": "two"}).fingerprint
    assert plan(target, mla(1), {"tp_size": 4}).fingerprint != plan(target, mla(1), {"tp_size": 8}).fingerprint
    draft = mla(1)
    draft.start_layer = 78
    first_stage = plan(target, draft).fingerprint
    draft.start_layer = 79
    assert first_stage != plan(target, draft).fingerprint


def test_fully_skipped_indexer_is_not_a_transfer_group():
    target, draft = mla(2), mla(1)
    target.index_k_with_scale_buffer = [torch.empty(0, 8) for _ in range(2)]
    draft.index_k_with_scale_buffer = [torch.empty(0, 8)]
    p = plan(target, draft)
    assert len(p.full_groups) == 1
    assert p.full_groups[0]["layer_ids"] == [0, 1, 2]
    assert p.modes == ["packed", "empty"]


def test_sidecar_cannot_use_a_smaller_physical_slot_space():
    with pytest.raises(ValueError, match="physical page space"):
        plan(mla(2), mla(1, pages=2))
    # A larger arena can safely address every target slot, but does not join
    # the target's same-capacity group.
    assert plan(mla(2), mla(1, pages=8)).modes == ["sidecar"]


@pytest.mark.parametrize("draft_dtype,mode", [(torch.uint8, "packed"), (torch.bfloat16, "sidecar")])
def test_deepseek_swa_keeps_three_draft_layers_with_target_mapping(draft_dtype, mode):
    mapping = torch.arange(16)
    target = NS(
        layer_num=2,
        swa_size=16,
        full_to_swa_index_mapping=mapping,
        swa_kv_pool=NS(page_size=4, kv_buffer=[torch.zeros(4, 32, dtype=torch.uint8) for _ in range(2)]),
    )
    draft = NS(
        layer_num=3,
        compression_ratios=[0, 0, 0],
        swa_size=16,
        full_to_swa_index_mapping=mapping,
        swa_kv_pool=NS(page_size=4, kv_buffer=[torch.ones(4, 32, dtype=draft_dtype) for _ in range(3)]),
    )
    groups = module.standard_target_groups(mla(2), 4, 2)
    p = module.build_draft_cache_plan(
        target_pool=target,
        draft_pools=(draft,),
        target_layers=2,
        page_size=4,
        target_groups=groups,
        is_dsv4=True,
        identity={},
    )
    assert [layer for group in p.swa_groups for layer in group["layer_ids"]] == [0, 1, 2, 3, 4]
    assert sum(len(group["buffers"]) for group in p.swa_groups) == 5
    assert p.modes == [mode]
    assert p.transfer_layers == 5
    draft.full_to_swa_index_mapping = mapping.flip(0)
    with pytest.raises(ValueError, match="mapping"):
        module.build_draft_cache_plan(
            target_pool=target,
            draft_pools=(draft,),
            target_layers=2,
            page_size=4,
            target_groups=groups,
            is_dsv4=True,
            identity={},
        )


@pytest.mark.parametrize(
    "mapping_kind", ["target_missing", "draft_missing", "both_missing", "dtype_alias", "shape_alias"]
)
def test_swa_mapping_contract_rejects_missing_or_reinterpreted_aliases(mapping_kind):
    source = torch.arange(16)
    target_map, draft_map = source, source
    if mapping_kind == "target_missing":
        target_map = None
    elif mapping_kind == "draft_missing":
        draft_map = None
    elif mapping_kind == "both_missing":
        target_map = draft_map = None
    elif mapping_kind == "dtype_alias":
        draft_map = source.view(torch.int32)
    else:
        draft_map = source.view(4, 4)
    target = NS(
        layer_num=2,
        swa_size=16,
        full_to_swa_index_mapping=target_map,
        swa_kv_pool=NS(page_size=4, kv_buffer=[torch.zeros(4, 32, dtype=torch.uint8) for _ in range(2)]),
    )
    draft = NS(
        layer_num=1,
        compression_ratios=[0],
        swa_size=16,
        full_to_swa_index_mapping=draft_map,
        swa_kv_pool=NS(page_size=4, kv_buffer=[torch.ones(4, 32, dtype=torch.uint8)]),
    )
    with pytest.raises(ValueError, match="mapping"):
        module.build_draft_cache_plan(
            target_pool=target,
            draft_pools=(draft,),
            target_layers=2,
            page_size=4,
            target_groups=module.standard_target_groups(mla(2), 4, 2),
            is_dsv4=True,
            identity={},
        )


def test_request_ring_does_not_become_a_prefix_sidecar():
    target, draft = mla(2), mla(1)
    draft.swa_req_ring_size = 256
    with pytest.raises(NotImplementedError, match="request rings"):
        plan(target, draft)


@pytest.mark.parametrize("aliases", [False, True])
def test_partial_skip_topk_preserves_target_and_draft_logical_layer_ids(aliases):
    target, draft = mla(2), mla(3)
    target.index_k_with_scale_buffer = [torch.zeros(4, 8, dtype=torch.uint8), torch.empty(0, 8, dtype=torch.uint8)]
    target.skip_topk_layers = [False, True]
    draft.index_k_with_scale_buffer = [
        torch.empty(0, 8, dtype=torch.uint8), torch.ones(4, 8, dtype=torch.uint8), torch.empty(0, 8, dtype=torch.uint8)
    ]
    draft.skip_topk_layers = [True, False, True]
    if aliases:
        target.index_k_with_scale_buffer[1] = target.index_k_with_scale_buffer[0]
        draft.index_k_with_scale_buffer[0] = draft.index_k_with_scale_buffer[1]
        draft.index_k_with_scale_buffer[2] = draft.index_k_with_scale_buffer[1]
    p = plan(target, draft)
    assert p.modes == ["packed", "packed"]
    assert p.full_groups[1]["layer_ids"] == [0, 3]
    assert p.full_groups[1]["buffers"][1] is draft.index_k_with_scale_buffer[1]
    assert p.transfer_layers == 5


@pytest.mark.parametrize("kind", ["missing_active", "mask_count", "count"])
def test_draft_indexer_metadata_cannot_drop_a_required_member(kind):
    target, draft = mla(2), mla(2)
    draft.index_k_with_scale_buffer = [torch.empty(0, 8), torch.ones(4, 8)]
    draft.skip_topk_layers = [True, False]
    if kind == "missing_active":
        draft.skip_topk_layers = [False, False]
    elif kind == "mask_count":
        draft.skip_topk_layers = [True]
    else:
        draft.index_k_with_scale_buffer.pop()
    with pytest.raises(ValueError, match="indexer"):
        plan(target, draft)


@pytest.mark.parametrize("sharded", ["target", "draft"])
def test_generic_draft_planner_requires_explicit_owners_for_sharded_pools(sharded):
    target, draft = mla(2), mla(1)
    (target if sharded == "target" else draft).layer_shard_enabled = True
    with pytest.raises(NotImplementedError, match="owner-aware"):
        plan(target, draft)


@pytest.mark.parametrize("kind", ["smaller_arena", "different_page"])
def test_draft_swa_cannot_reinterpret_target_physical_slots(kind):
    mapping = torch.arange(16)
    target = NS(layer_num=2, swa_size=16, full_to_swa_index_mapping=mapping,
        swa_kv_pool=NS(page_size=4, kv_buffer=[torch.zeros(4, 32) for _ in range(2)]))
    draft = NS(layer_num=1, compression_ratios=[0], swa_size=16, full_to_swa_index_mapping=mapping,
        swa_kv_pool=NS(page_size=4 if kind == "smaller_arena" else 2,
            kv_buffer=[torch.zeros(2 if kind == "smaller_arena" else 8, 32)]))
    with pytest.raises(ValueError, match="physical"):
        module.build_draft_cache_plan(target_pool=target, draft_pools=(draft,), target_layers=2,
            page_size=4, target_groups=module.standard_target_groups(mla(2), 4, 2), is_dsv4=True, identity={})


def test_last_target_layer_fences_every_draft_depth():
    waits = []
    counter = NS(wait_until=waits.append)
    target = module.TargetDraftTransferCounter(counter, 3, 6)
    target.wait_until(0)
    assert waits == [0]
    target.wait_until(2)
    assert waits == [0, 2, 0, 1, 2, 3, 4, 5]
    module.DraftTransferCounter(counter, 6).wait_until(1)
    assert waits[-6:] == [0, 1, 2, 3, 4, 5]


def test_draft_plan_isolates_fp8_fn_vs_fnuz_over_uint8_buffers():
    def make_pair(logical_dtype):
        t, d = mla(2, torch.uint8), mla(1, torch.uint8)
        t.dtype = logical_dtype
        d.dtype = logical_dtype
        return plan(t, d, {"kv_cache_dtype": "fp8_e4m3"})

    assert make_pair(torch.float8_e4m3fn).fingerprint != make_pair(torch.float8_e4m3fnuz).fingerprint
    assert make_pair(torch.float8_e5m2).fingerprint != make_pair(torch.float8_e5m2fnuz).fingerprint


def test_hybrid_target_keeps_sparse_layer_ids_and_groups_heterogeneous_draft():
    target, draft = mla(3), mla(1, torch.bfloat16, pages=8)
    target_index = NS(buffers=[torch.zeros(4, 8, dtype=torch.uint8)], layer_indices=[2])
    draft.index_k_with_scale_buffer = [torch.ones(8, 16, dtype=torch.uint8)]
    groups = module.standard_target_groups(target, 4, 3, target_index, target_layer_ids=[3, 7, 11])
    result = module.build_draft_cache_plan(
        target_pool=target, draft_pools=(draft,), target_layers=3, page_size=4,
        target_groups=groups, is_dsv4=False, identity={}, draft_layer_start=45,
    )
    assert result.modes == ["sidecar", "sidecar"]
    assert [group["layer_ids"] for group in result.full_groups] == [[3, 7, 11], [11], [45], [45]]
    assert result.transfer_layers == 46
    assert not result.swa_groups


def test_draft_cannot_reinterpret_shared_page_ids():
    target, draft = mla(2), mla(1)
    draft.page_size = 2
    with pytest.raises(ValueError, match="same physical page size"):
        plan(target, draft)


def test_dflash2_ring_fingerprint_uses_actual_encoding_not_cli_dtype():
    target = mla(2)
    draft = NS(
        layer_num=1, page_size=4, kv_cache_layout="nhd",
        k_buffer=[torch.zeros(16, 2, 8, dtype=torch.uint8)],
        v_buffer=[torch.zeros(16, 2, 8, dtype=torch.uint8)],
        tp_replicated_draft_kv=True, draft_ring_meta=NS(window_size=8),
    )

    def build(requested):
        return module.build_draft_cache_plan(
            target_pool=target, draft_pools=(draft,), target_layers=2, page_size=4,
            target_groups=module.standard_target_groups(target, 4, 2), is_dsv4=False,
            share_tp_replicas=True, mamba_draft_window=8,
            identity={"speculative_draft_kv_cache_dtype": requested},
        )

    draft.dflash2_ring_format = '["torch.float8_e4m3fn","torch.uint8","nhd",4,8]'
    e4m3 = build(None)
    assert e4m3.mamba_draft_ring and e4m3.mamba_draft_tail_pages == 2
    assert e4m3.fingerprint == build("fp8_e4m3").fingerprint
    assert [g["bytes_per_token"] for g in e4m3.full_groups[-2:]] == [16, 16]
    draft.dflash2_ring_format = '["torch.float8_e5m2","torch.uint8","nhd",4,8]'
    assert e4m3.fingerprint != build(None).fingerprint
    draft.k_buffer = [draft.k_buffer[0].to(torch.bfloat16)]
    draft.v_buffer = [draft.v_buffer[0].to(torch.bfloat16)]
    draft.dflash2_ring_format = '["torch.bfloat16","torch.bfloat16","nhd",4,8]'
    assert [g["bytes_per_token"] for g in build(None).full_groups[-2:]] == [32, 32]
    draft.k_scale_buffer = [torch.ones(4, 2)]
    with pytest.raises(NotImplementedError, match="block scales"):
        build(None)


def test_stage_counter_drains_draft_tail_at_last_hybrid_model_layer():
    # Hybrid stage: attention 0, 2, 5; Mamba 1, 3, 4; draft tail 6, 7.
    waits = []
    counter = NS(wait_until=waits.append, consumer_index=4)
    stage = module.StageLayerCounter(counter, 5, 8)
    assert stage.consumer_index == 4
    for layer in (0, 1, 2, 3, 4):
        stage.wait_until(layer)
    assert waits == [0, 1, 2, 3, 4]
    stage.wait_until(5)
    assert waits[5:] == [5, 0, 1, 2, 3, 4, 5, 6, 7]
    draft = module.DraftTransferCounter(counter, 8)
    assert draft.consumer_index == 4
    draft.wait_until(1)
    assert waits[-8:] == list(range(8))
    with pytest.raises(ValueError, match="last model layer"):
        module.StageLayerCounter(counter, 8, 8)


def test_plan_records_first_draft_layer():
    target = mla(3)
    dense = module.build_draft_cache_plan(target_pool=target, draft_pools=(mla(1),), target_layers=3, page_size=4,
        target_groups=module.standard_target_groups(target, 4, 3), is_dsv4=False, identity={})
    assert (dense.draft_layer_start, dense.transfer_layers) == (3, 4)
    hybrid = module.build_draft_cache_plan(target_pool=target, draft_pools=(mla(2),), target_layers=3, page_size=4,
        target_groups=module.standard_target_groups(target, 4, 3, target_layer_ids=[0, 2, 5]),
        is_dsv4=False, identity={}, draft_layer_start=6)
    assert (hybrid.draft_layer_start, hybrid.transfer_layers) == (6, 8)


def test_connector_registers_one_stage_view_on_target_state_and_draft_pools():
    from flexkv.integration.sglang.connector import FlexKVConnector

    class Pool:
        def __init__(self):
            self.counter = None

        def register_layer_transfer_counter(self, counter):
            self.counter = counter

    c = FlexKVConnector.__new__(FlexKVConnector)
    c.layer_done_counter = NS(num_layers=8, consumer_index=-1, wait_until=lambda layer: None)
    c._draft_cache_plan = NS(draft_layer_start=6)
    kv, state, draft = Pool(), Pool(), Pool()
    c._draft_kv_pools = (draft,)
    c.register_layer_transfer_counter(kv, state_pool=state)
    assert type(kv.counter).__name__ == "StageLayerCounter" and state.counter is kv.counter
    assert (kv.counter.last_model_layer, kv.counter.num_layers) == (5, 8)
    assert type(draft.counter).__name__ == "DraftTransferCounter" and draft.counter.transfer_layers == 8
    # A hybrid stage without draft still fences its Mamba layers.
    c._draft_cache_plan = None
    kv, state = Pool(), Pool()
    c.register_layer_transfer_counter(kv, state_pool=state)
    assert state.counter is kv.counter and kv.counter.last_model_layer == 7
    # Dense targets keep the raw counter.
    kv = Pool()
    c.register_layer_transfer_counter(kv)
    assert kv.counter is c.layer_done_counter


def mha(layers, dtype=torch.bfloat16, pages=4, heads=2, dim=8, layout="nhd"):
    """DFLASH-style draft: per-layer K and V, rows local to this TP rank."""
    shape = (pages * 4, heads, dim) if layout == "nhd" else (pages, heads, 4, dim)

    def buffers(offset):
        return [torch.full(shape, offset + i, dtype=dtype) for i in range(layers)]

    return NS(layer_num=layers, page_size=4, kv_cache_layout=layout, k_buffer=buffers(10), v_buffer=buffers(50))


@pytest.mark.parametrize("layout", ["nhd", "hnd"])
def test_mha_draft_registers_rank_private_k_and_v_tail_groups(layout):
    target, draft = mla(3, pages=4), mha(5, layout=layout)
    groups = module.standard_target_groups(target, 4, 3, target_layer_ids=[1, 4, 9])
    p = module.build_draft_cache_plan(
        target_pool=target, draft_pools=(draft,), target_layers=3, page_size=4,
        target_groups=groups, is_dsv4=False, identity={}, draft_layer_start=12,
    )
    # K and V share a signature but never one group: a group has one member per layer.
    assert p.modes == ["sidecar", "sidecar"]
    names = [g["name"] for g in p.full_groups]
    assert names == ["kv", "draft0_k", "draft0_v"]
    assert [g["layer_ids"] for g in p.full_groups] == [[1, 4, 9], list(range(12, 17)), list(range(12, 17))]
    assert [g.get("rank_private", False) for g in p.full_groups] == [False, True, True]
    assert p.transfer_layers == 17
    k_group, v_group = p.full_groups[1:]
    # One opaque row per physical page that aliases the live pool storage.
    assert k_group["buffers"][0].shape == (4, 4 * 2 * 8)
    assert k_group["buffers"][2].data_ptr() == draft.k_buffer[2].data_ptr()
    assert v_group["buffers"][4].data_ptr() == draft.v_buffer[4].data_ptr()
    assert k_group["bytes_per_token"] == 2 * 8 * 2
    assert bool((v_group["buffers"][1] == 51).all())


def test_mha_draft_identity_tracks_privacy_layout_and_dtype():
    target = mla(2)
    base = plan(target, mha(2)).fingerprint
    assert base != plan(target, mha(2, layout="hnd")).fingerprint
    assert base != plan(target, mha(2, dtype=torch.float16)).fingerprint
    assert base != plan(target, mla(2, torch.bfloat16)).fingerprint
    assert base == plan(mla(2, pages=8), mha(2, pages=8)).fingerprint


def test_mha_draft_rejects_block_scales_and_short_arenas():
    scaled = mha(1)
    scaled.k_scale_buffer = [torch.ones(16, 2)]
    with pytest.raises(NotImplementedError, match="block scales"):
        plan(mla(2), scaled)
    with pytest.raises(ValueError, match="physical page space"):
        plan(mla(2), mha(1, pages=2))
    missing_v = mha(2)
    missing_v.v_buffer = missing_v.v_buffer[:1]
    with pytest.raises(ValueError, match="layer count mismatch"):
        plan(mla(2), missing_v)


def test_disjoint_layers_with_one_signature_still_pack():
    target = mla(2, torch.bfloat16)
    p = plan(target, mla(1, torch.bfloat16))
    assert p.modes == ["packed"]
    assert p.full_groups[0]["layer_ids"] == [0, 1, 2]
