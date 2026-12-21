"""How SGLang's KV pools become FlexKV layer groups: DSv4/V4.1 compressed KV,
indexer and state sidecars, and the GLM DSA page-packed indexer. SGLang's pool
attribute names are the contract here."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flexkv.common.config import LayerGroupSpec
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import (
    LayerwiseTransferOp, TransferOp, TransferOpGraph, TransferType, merge_to_batch_graph)
from flexkv.integration.sglang.connector import FlexKVConnector, _pack_dsv4_indexer_full_pages
from flexkv.server.client import KVTPClient
from flexkv.transfer.worker import _validate_multi_group_chunk_layout


def _pages(n_layers, n_pages, page_size, bytes_per_token, indexer=False):
    bufs = [torch.zeros(n_pages, page_size * bytes_per_token, dtype=torch.uint8)
            for _ in range(n_layers)]
    if indexer:
        return SimpleNamespace(page_size=page_size, index_k_with_scale_buffer=bufs)
    return SimpleNamespace(page_size=page_size, kv_buffer=bufs,
                           get_bytes_per_token=lambda: bytes_per_token)


def _state(ring_size, cols, request_scoped=False):
    return SimpleNamespace(ring_size=ring_size, request_scoped=request_scoped,
                           kv_score_buffer=SimpleNamespace(kv_score=torch.zeros(4, cols)))


def _dsv4_cache(ratios, kv_pools=None, index_pools=None, states=None, indexer_states=None,
                **legacy):
    sources = kv_pools and {r: [i for i, x in enumerate(ratios) if x == r][:len(p.kv_buffer)]
                            for r, p in kv_pools.items()}
    return SimpleNamespace(
        compression_ratios=ratios, _stage_start=0, _stage_end=len(ratios),
        sources_by_ratio=sources, kv_pools=kv_pools,
        index_pools=index_pools, _unified_kv=False, swa_page_size=256,
        compress_state_pools=states or [None] * len(ratios),
        indexer_compress_state_pools=indexer_states or [None] * len(ratios),
        index_k_with_scale_buffer=None, **legacy)


def _resolve(make_connector, kvcache, swa_kv_pool=None):
    c = make_connector(page_size=256, _dsv4_layer_groups=[], _dsv4_state_groups=[],
                       _is_dsv4=True, _swa_kv_pool=swa_kv_pool, _kvcache=kvcache,
                       cache_config=SimpleNamespace(swa=SimpleNamespace(multi_group=False)),
                       flexkv_config=SimpleNamespace(user_config=SimpleNamespace(
                           swa_multi_group=None if swa_kv_pool else False)))
    buffers, indexer = c._resolve_kv_buffers(kvcache)
    assert indexer is None
    assert len(buffers) == sum(len(g["buffers"]) for g in c._dsv4_layer_groups)
    return ({g["name"]: g for g in c._dsv4_layer_groups},
            [g["name"] for g in c._dsv4_state_groups])


@pytest.mark.parametrize("ratio,physical,logical,shape", [
    (4, 64, 64, (12, 80)), (1, 64, 256, (3, 320)), (2, 64, 128, (6, 160)), (1, 96, None, None)])
def test_v41_indexer_rows_are_grouped_into_full_pages(ratio, physical, logical, shape):
    buf = torch.arange(12 * 80, dtype=torch.uint8).reshape(12, 80)
    kwargs = dict(full_page_size=256, compress_ratio=ratio, physical_page_size=physical)
    if logical is None:
        with pytest.raises(RuntimeError, match="does not tile"):
            _pack_dsv4_indexer_full_pages([buf], **kwargs)
        return
    (packed,), tokens = _pack_dsv4_indexer_full_pages([buf], **kwargs)
    assert tokens == logical and packed.shape == shape
    assert torch.equal(packed.reshape(-1), buf.reshape(-1)[:packed.numel()])


def test_v41_ratio_1_and_2_kv_and_indexer_become_groups(make_connector):
    kvcache = _dsv4_cache(
        [1, 1, 2, 2, 4, 128],
        kv_pools={1: _pages(1, 4, 256, 528), 2: _pages(1, 4, 128, 288),
                  4: _pages(1, 4, 64, 528), 128: _pages(1, 4, 2, 528)},
        index_pools={1: _pages(1, 8, 64, 80, True), 2: _pages(1, 8, 64, 80, True),
                     4: _pages(1, 4, 64, 72, True)},
        # Flash's request-scoped pair state has no paged ring to snapshot.
        states=[None, None, _state(2, 8, request_scoped=True), None, None, None])
    groups, states = _resolve(make_connector, kvcache, swa_kv_pool=object())
    assert list(groups) == ["c4", "c128", "c1", "c2", "c4_indexer", "c1_indexer", "c2_indexer"]
    summary = {n: (g["sub_page_size"], g["buffers"][0].shape[0]) for n, g in groups.items()}
    assert summary["c1"][0] == 256 and summary["c2"][0] == 128
    # 8 physical indexer pages of 64 tokens -> 2 (ratio 1) / 4 (ratio 2) full pages.
    assert summary["c1_indexer"] == (256, 2) and summary["c2_indexer"] == (128, 4)
    assert summary["c4_indexer"][0] == 64 and states == []


def test_legacy_c4_c128_pool_attributes(make_connector):
    kvcache = _dsv4_cache([4, 4, 128], c4_kv_pool=_pages(2, 4, 64, 585),
                          c128_kv_pool=_pages(1, 4, 2, 585),
                          c4_indexer_kv_pool=_pages(2, 4, 64, 72, True))
    groups, _ = _resolve(make_connector, kvcache)
    assert list(groups) == ["c4", "c128", "c4_indexer"]
    assert groups["c4"]["layer_ids"] == [0, 1] and groups["c128"]["layer_ids"] == [2]


@pytest.mark.parametrize("paged_swa", [True, False])
def test_c4_state_sidecars_are_registered_with_paged_swa(make_connector, paged_swa):
    attn, pair = _state(64, 32), _state(2, 8, request_scoped=True)
    kvcache = _dsv4_cache([4, 4, 128], {4: _pages(2, 4, 64, 585), 128: _pages(1, 4, 2, 585)},
                          {4: _pages(2, 4, 64, 72, True)}, states=[attn, attn, pair],
                          indexer_states=[_state(64, 16), _state(64, 16), None])
    _, states = _resolve(make_connector, kvcache, swa_kv_pool=object() if paged_swa else None)
    assert states == (["c4_attention_state", "c4_indexer_state"] if paged_swa else [])


def test_layerwise_get_fuses_swa_state_h2d_into_the_layerwise_op():
    graph = TransferOpGraph()
    ops = [TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.H2D,
                      src_block_ids=np.array([src]), dst_block_ids=np.array([dst]), is_swa=swa)
           for src, dst, swa in ((11, 21, False), (31, 41, True))]
    for op in ops:
        graph.add_transfer_op(op)
    merged, task_end, _ = merge_to_batch_graph(
        batch_id=99, transfer_graphs=[graph], task_end_op_ids=[ops[0].op_id],
        op_callback_dict={}, layerwise_transfer=True, counter_id=2)
    (lw,) = [op for op in merged._op_map.values() if isinstance(op, LayerwiseTransferOp)]
    assert not [op for op in merged._op_map.values()
                if op.transfer_type == TransferType.H2D and op.is_swa]
    assert (lw.swa_src_block_ids_h2d.tolist(), lw.swa_dst_block_ids_h2d.tolist()) == ([31], [41])
    assert task_end == lw.op_id


# GLM DSA: the indexer is one row per page (compress_ratio == page size).
PAGE, INDEX, MAIN, LAYERS, ACTIVE = 64, 8448, 576, 8, [0, 3, 7]


def _rows(n):
    return torch.empty((n, INDEX), dtype=torch.uint8)


def test_glm_indexer_is_one_row_per_page_with_original_layer_ids(make_connector):
    c = make_connector(page_size=PAGE, rank_info=SimpleNamespace(num_layers_per_pp_stage=LAYERS))
    skip = [i not in ACTIVE for i in range(LAYERS)]
    group = c._compact_indexer_buffers([_rows(0 if s else 11) for s in skip], skip,
                                       layer_shard_enabled=False)
    assert group.logical_layer_count == LAYERS and list(group.layer_indices) == ACTIVE
    specs = c._build_indexer_layer_group_specs(
        [torch.empty((1, 1, MAIN), dtype=torch.bfloat16)], group)
    assert specs[0].layer_indices == list(range(LAYERS))
    assert (specs[1].head_size, specs[1].compress_ratio) == (INDEX, PAGE)
    assert (specs[1].num_layers, specs[1].layer_indices) == (3, ACTIVE)
    with pytest.raises(RuntimeError, match="CP DSA cache layer split"):
        c._compact_indexer_buffers([_rows(1)], [False], layer_shard_enabled=True)


@pytest.mark.parametrize("dedup", [False, True])
def test_glm_resolves_only_the_selected_indexer_layout(make_connector, dedup):
    c = make_connector(_is_dsv4=False, _deduplicate_indexer_group=dedup)
    main = torch.empty((11, 1, MAIN), dtype=torch.bfloat16)
    cache = SimpleNamespace(kv_buffer=[main] * 3, skip_topk_layers=[False, True, False],
                            index_k_with_scale_buffer=[_rows(11), _rows(0), _rows(11)],
                            layer_shard_enabled=False)
    resolved, group = c._resolve_kv_buffers(cache)
    assert resolved[0] is main and group.logical_layer_count == 3
    assert group.layer_indices == ((0, 2) if dedup else (0, 1, 2))
    if not dedup:  # skip-topk placeholders alias the previous active layer
        assert group.buffers[1] is group.buffers[0]
    assert cache.index_k_with_scale_buffer[1].shape[0] == 0
    with pytest.raises(RuntimeError, match="leading skip-topk"):
        FlexKVConnector._alias_empty_indexer_buffers([_rows(0)])


def test_tp_client_rejects_an_inconsistent_compact_group():
    spec = LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=INDEX, layer_indices=[0, 2],
                          compress_ratio=PAGE, dtype=torch.uint8)
    layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=1, num_block=11,
                           tokens_per_block=1, num_head=1, head_size=INDEX, kv_dim=1,
                           num_kv_heads=1)
    with pytest.raises(ValueError, match="multi-group layer count mismatch"):
        KVTPClient.__new__(KVTPClient).register_to_server(
            kv_caches=[torch.empty((1, 1, MAIN))], kv_layout=layout, layer_groups=[spec],
            gpu_layouts=[layout], handles_per_group=[[_rows(11)]])


def test_old_ratio_1_indexer_geometry_fails_before_transfer():
    common = dict(group_index=1, layout_tpb=1, head_size=INDEX)
    with pytest.raises(ValueError, match="group_chunk=540672.*layout_chunk=8448"):
        _validate_multi_group_chunk_layout(PAGE * INDEX, INDEX, group_tpb=PAGE,
                                           compress_ratio=1, **common)
    _validate_multi_group_chunk_layout(INDEX, INDEX, group_tpb=1, compress_ratio=PAGE, **common)
