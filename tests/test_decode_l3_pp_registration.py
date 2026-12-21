"""CPU checks of the PP registration boundary, without SGLang or a live Store."""

import hashlib
import json
import pickle
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig, RankInfo
from flexkv.common.hash_utils import gen_hashes
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.integration.sglang.draft_cache import _group, build_draft_cache_plan
from flexkv.integration.sglang.dsv41_decode_l3_common import (
    PAGE, PageLayout, full_cache_identity, namespace_hasher,
)


def test_two_index_columns():
    a = torch.arange(20, dtype=torch.uint8).view(5, 4)
    b = torch.arange(12, dtype=torch.uint8).view(3, 4)
    segments = [(a, 0, 1, 0, 2), (a, 1, 3, 2, 1), (b, 1, 2, 3, 1)]
    layout = PageLayout.from_segments(segments, num_index_columns=2)
    assert layout.row_limits == (5, 3)
    dst = torch.empty(4, 4, dtype=torch.uint8)
    valid = torch.empty(4, dtype=torch.bool)
    layout.gather(torch.tensor([[4, 2], [1, 0], [1, 3], [0, 1]]), dst, valid)
    assert dst.tolist() == [[17, 18, 11, 10], [5, 6, 0, 0], [5, 6, 0, 0], [0, 0, 7, 6]]
    assert valid.tolist() == [True, True, False, False]
    for columns in (True, 0, -1, 1, 2.0, 3):
        with pytest.raises(ValueError):
            PageLayout.from_segments(segments, num_index_columns=columns)


STAGES = ((0, 12), (12, 23), (23, 34), (34, 45))


def _register(monkeypatch, *, tp=0, pages=3, compress=False, rename=False, ring_format="nhd"):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", "sharded")
    monkeypatch.setenv("FLEXKV_MAMBA_DRAFT_TAIL", "1")
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "target")
    monkeypatch.setenv("SGLANG_DRAFT_MODEL_WEIGHTS_DIGEST", "draft")
    stages, gathered = [], []

    def capture(local):
        gathered.append(pickle.loads(pickle.dumps(local)))
        raise StopIteration

    for rank, (start, end) in enumerate(STAGES):
        c = FlexKVConnector.__new__(FlexKVConnector)
        c.page_size = PAGE
        c.model_config = ModelConfig(num_layers=45, num_kv_heads=1, head_size=8, kv_dim=1,
                                     dtype=torch.uint8, tp_size=2, pp_size=4)
        c.rank_info = RankInfo(c.model_config, tp_rank=tp, pp_rank=rank, pp_start_layer=start, pp_end_layer=end)
        c.cache_config = CacheConfig(tokens_per_block=PAGE, enable_cpu=True, num_cpu_blocks=16,
                                     _user_cpu_cache_gb=0.1)
        c.flexkv_config = NS(model_config=c.model_config)
        c._is_dsv4 = False
        c._swa_kv_pool = None
        c._pp_mamba_draft_cache = True
        c._sync_ctx = NS(needs_sync=True, all_gather_pp=capture)
        ids = c._attention_layer_ids = [start, end - 1]
        linear = list(range(start + 1, end - 1))
        c._mamba_state_groups = [
            dict(name="display" if rename else f"{part}{i}", component=part, group_index=i,
                 page_format=dict(shape=[4], dtype="torch.float32"), layer_ids=linear,
                 buffers=[torch.full((4, 4), 100 * i + 50 * tp + lid, dtype=torch.float32)
                          for lid in linear])
            for i, part in enumerate(("conv", "temporal"))
        ]
        pool = NS(page_size=PAGE, index_kpool=2, index_kpool_compress=compress,
                  kv_buffer=[torch.full((pages * PAGE, 1, 8), lid, dtype=torch.uint8) for lid in ids],
                  skip_topk_layers=[False, True],
                  index_k_with_scale_buffer=[torch.full((pages, 16), 100 + start, dtype=torch.uint8),
                                             torch.empty(0, 16, dtype=torch.uint8)])
        c._kvcache = NS(use_dsa=True, full_kv_pool=pool)
        buffers = c._resolve_kv_buffers(pool)
        if rank == 3:
            draft = NS(layer_num=1, page_size=PAGE, tp_replicated_draft_kv=True,
                       draft_ring_meta=NS(window_size=2048), dflash2_ring_format=ring_format)
            for part, marker in (("k", 200), ("v", 220)):
                rows = torch.arange(11, dtype=torch.uint8) + marker
                setattr(draft, part + "_buffer", [rows.repeat_interleave(PAGE * 8).view(-1, 1, 8)])
            c._draft_kv_pools = (draft,)
            c._draft_cache_plan = c._build_local_draft_cache_plan(NS(), buffers[1])
            if rename:
                for group in c._draft_cache_plan.full_groups[-2:]:
                    group["name"] = "display label"
        with pytest.raises(StopIteration):
            c._configure_mamba_registration(*buffers)
        stages.append((c, buffers))

    for (c, buffers), stage in zip(stages, gathered, strict=True):
        assert len(stage.full_formats) == len(stage.full_specs) == 2
        assert len(stage.state_formats) == len(stage.state_specs)
        assert stage.full_formats[1][1]["index_compress"] is compress
        if stage is gathered[-1]:
            assert stage.weight_digests == ("target", "draft") and stage.tail_pages == 8
        else:
            assert stage.weight_digests is None and not stage.tail_pages and not stage.fingerprint
        c._sync_ctx.all_gather_pp = lambda _: gathered
        c._configure_mamba_registration(*buffers)
    connectors = [c for c, _ in stages]
    assert all(c.registered_mamba_layout() == connectors[0].registered_mamba_layout() for c in connectors)
    assert len({c.cache_format_namespace for c in connectors}) == 1
    return connectors


def test_uneven_pp_blockfirst_bytes(monkeypatch):
    ranks = [_register(monkeypatch, tp=i, rename=bool(i)) for i in range(2)]
    full, size, state, snapshot = ranks[0][0].registered_mamba_layout()
    assert ranks[1][0].registered_mamba_layout() == (full, size, state, snapshot)
    actual_full, expected_full = bytearray(size), bytearray()
    actual = bytearray(snapshot)
    expected = bytearray()
    for stage, (start, end) in enumerate(STAGES):
        kv, index = full[2 * stage:2 * stage + 2]
        offset = stage * (2 * 2048 + 16)
        assert (kv["name"], kv["layers"], kv["offset"], kv["width"]) == ("kv", [start, end - 1], offset, 2048)
        assert (index["name"], index["layers"], index["offset"], index["width"]) == ("indexer", [start], offset + 4096, 16)
        assert kv["rank_stride"] == index["rank_stride"] == 0
        pool = ranks[0][stage]._kvcache.full_kv_pool
        for g, buffers in ((kv, pool.kv_buffer), (index, pool.index_k_with_scale_buffer)):
            for i, lid in enumerate(g["layers"]):
                buf = buffers[[start, end - 1].index(lid)]
                pos = g["offset"] + i * g["width"]
                actual_full[pos:pos + g["width"]] = buf.view(3, -1)[1].numpy().tobytes()
        expected_full.extend(bytes([start]) * 2048 + bytes([end - 1]) * 2048 + bytes([100 + start]) * 16)
        linear = list(range(start + 1, end - 1))
        for i, name in enumerate(("conv0", "temporal1")):
            g = state[2 * stage + i]
            assert (g["name"], g["layers"], g["row"], g["width"]) == (name, linear, 0, 16)
            assert g["rank_stride"] == len(linear) * 16
            for tp, connectors in enumerate(ranks):
                handles = connectors[stage]._mamba_registration["mamba_handles_per_group"][i]
                pos = g["offset"] + tp * g["rank_stride"]
                for lid, buf in zip(linear, handles, strict=True):
                    actual[pos:pos + g["width"]] = buf[1].numpy().tobytes()
                    expected.extend(np.full(4, 100 * i + 50 * tp + lid, dtype=np.float32).tobytes())
                    pos += g["width"]
    tail = ranks[0][-1]._mamba_registration["mamba_handles_per_group"][2:]
    for i, (g, (buf,)) in enumerate(zip(state[8:], tail, strict=True)):
        row = 1 + i // 2
        assert (g["name"], g["layers"], g["row"], g["rank_stride"]) == (
            ("draft0_k", "draft0_v")[i % 2], [45], row, 0)
        actual[g["offset"]:g["offset"] + g["width"]] = buf[row].numpy().tobytes()
        expected.extend(bytes([200 + 20 * (i % 2) + row]) * 2048)
    assert len(full) == 8 and size == 4 * (4096 + 16)
    assert actual_full == expected_full
    assert len(tail) == 16 and snapshot == len(expected)
    assert actual == expected


def _keys(namespace, kinds):
    tokens = np.arange(PAGE, dtype=np.int64)
    scope = [namespace, "tenant"]
    p, = SequenceMeta(tokens, PAGE, scope).block_hashes
    d, = gen_hashes(tokens, PAGE, namespace_hasher(scope))
    keys = tuple(build_key(p, kind, layout_version="fixed") for kind in kinds)
    assert keys == tuple(build_key(d, kind, layout_version="fixed") for kind in kinds)
    return keys


def test_joint_store_identity(monkeypatch):
    def identity(**kwargs):
        tail = _register(monkeypatch, **kwargs)[-1]
        ns = tail.cache_format_namespace
        return tail._draft_cache_plan.fingerprint, ns, *_keys(ns, (PoolKind.KV, PoolKind.MAMBA))

    base = identity()
    assert base == identity(pages=5, rename=True)
    for other in (identity(compress=True), identity(ring_format="other")):
        assert all(a != b for a, b in zip(base, other, strict=True))


def test_no_window_keeps_base_plan(monkeypatch):
    tail = _register(monkeypatch)[-1]
    draft, = tail._draft_kv_pools
    del draft.draft_ring_meta, draft.dflash2_ring_format
    pool = tail._kvcache.full_kv_pool
    _, indexer = tail._resolve_kv_buffers(pool)
    baseline = tail._build_local_draft_cache_plan(NS(), indexer)
    assert not baseline.mamba_draft_tail_pages
    pool.index_kpool_compress = True
    tail.mamba_identity_settings = {"quantization": "fp8"}
    assert tail._build_local_draft_cache_plan(NS(), indexer).fingerprint == baseline.fingerprint


def test_dsv_full_and_swa_keep_original_identity(monkeypatch):
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_ID", raising=False)
    monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)
    monkeypatch.delenv("SGLANG_DRAFT_MODEL_WEIGHTS_DIGEST", raising=False)
    buf = torch.zeros(3, PAGE, dtype=torch.uint8)
    groups = [_group("c1", [buf], [0], PAGE)]
    mapping = torch.arange(3)
    target = NS(index_kpool=2, index_kpool_compress=True, swa_kv_pool=NS(kv_buffer=[buf], page_size=PAGE),
                full_to_swa_index_mapping=mapping, swa_size=3)
    draft = NS(layer_num=1, compression_ratios=[0], swa_kv_pool=target.swa_kv_pool,
               full_to_swa_index_mapping=mapping, swa_size=3)
    full_fp, full_ns = full_cache_identity(groups, "bfloat16", NS(), target=target, weights_digest_str="")
    plan = build_draft_cache_plan(target_pool=target, draft_pools=(draft,), target_layers=1,
                                  page_size=PAGE, target_groups=groups, is_dsv4=True, identity={})
    # Baseline payloads: Index-K settings belong to neither DSV identity.
    full = dict(page_size=PAGE, resolved_kv_cache_dtype="bfloat16", model_path=None, revision=None,
                groups=[dict(name="c1", layer_ids=[0], sub_page_size=PAGE, ratio=1, bytes_per_token=1,
                             buffers=[dict(row_shape=[PAGE], dtype="torch.uint8")])])
    expected = hashlib.sha256(json.dumps(full, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    assert (full_fp, full_ns) == (expected, "sglang-full-cache-v1:" + expected)
    fmt = dict(type="SimpleNamespace", layout="None", start_layer=None, end_layer=None)
    group = dict(layers=[0], ratio=1, page=PAGE, width=PAGE, dtype="torch.uint8")
    swa = dict(version=1, identity={}, target_layers=1, transfer_layers=2, physical_formats=[fmt, fmt],
               full=[group], swa=[dict(group, layers=[0, 1])])
    expected = hashlib.sha256(json.dumps(swa, sort_keys=True).encode()).hexdigest()
    assert plan.fingerprint == expected
    kinds = (PoolKind.KV, PoolKind.SWA)
    _keys("sglang-draft-cache-v1:" + plan.fingerprint, kinds)
    _keys(full_ns, (PoolKind.KV,))
