"""Global cache geometry and rank-local buffers for SGLang DSA layer split."""

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any, List

import torch

from flexkv.integration.sglang.weights_identity import draft_cache_identity

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, LayerGroupSpec
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.debug import flexkv_logger


@dataclass
class LayerSplitRegistration:
    groups: List[LayerGroupSpec]
    layouts: List[KVCacheLayout]
    buffers: List[List[torch.Tensor]]
    owner_ranks: List[int]

    def register(self, client: Any) -> None:
        # Sidecars need the complete logical layer namespace even when the
        # first physical group does not contain the draft tail.
        primary = replace(self.layouts[0], num_layer=len(self.owner_ranks), _kv_shape=None)
        client.register_to_server(
            kv_caches=[tensor for group in self.buffers for tensor in group],
            kv_layout=primary,
            layer_groups=self.groups,
            gpu_layouts=self.layouts,
            handles_per_group=self.buffers,
            layer_owner_ranks=self.owner_ranks,
        )


def build_layer_split_registration(pool, rank_info, cache_config, page_size):
    """Keep identical group metadata on all ranks, with explicit empty owners.

    The first supported topology is one node with attention TP=1, CP>1 and
    PP=1. It covers SGLang TP4/CP4 and TP8/CP8 without inventing contiguous
    layer ranges or treating non-owned active Index-K as skip-topk aliases.
    """
    from flexkv import c_ext

    if not getattr(c_ext, "supports_layer_sharded_kv", False):
        raise RuntimeError("Rebuild FlexKV c_ext with DSA layer-split transfer support")
    model = rank_info.model_config
    shard_size = int(pool.layer_shard_size)
    if model.nnodes != 1 or model.pp_size != 1 or model.tp_size != 1 or model.cp_size != shard_size or shard_size <= 1:
        raise NotImplementedError(
            "FlexKV DSA layer split requires one node, PP=1, attention TP=1 "
            "and CP=layer_shard_size>1 (for example SGLang TP4/CP4)"
        )
    if int(pool.layer_shard_rank) != rank_info.cp_rank or int(pool.start_layer) != 0:
        raise ValueError("FlexKV layer-split rank/start-layer metadata mismatch")
    if model.kv_dim != 1 or model.num_kv_heads != 1:
        raise ValueError("FlexKV DSA layer split requires single-head combined KV")
    if cache_config.enable_gds or cache_config.enable_nixl:
        raise NotImplementedError("FlexKV DSA layer split requires CPU-staged transfers")
    if GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "all_write":
        raise ValueError("all_write is incompatible with DSA layer split")

    main = list(pool.kv_buffer)
    index = list(pool.index_k_with_scale_buffer)
    skip = list(pool.skip_topk_layers)
    count = rank_info.num_layers_per_pp_stage
    if not (len(main) == len(index) == len(skip) == count and count > 0):
        raise ValueError("FlexKV layer-split buffer/skip-topk metadata length mismatch")
    # Newer SGLang balances active Index-K layers and co-locates their KV.
    # Preserve the legacy round-robin contract when no explicit plan exists.
    owners = getattr(pool, "layer_owner_ranks", None)
    if owners is None:
        owners = [i % shard_size for i in range(count)]
    else:
        owners = list(owners)
        if len(owners) != count or any(type(owner) is not int or not 0 <= owner < shard_size for owner in owners):
            raise ValueError("FlexKV layer-split owner plan has invalid length/rank")
    active_ids = [i for i in range(count) if not skip[i]]
    if not active_ids:
        raise ValueError("FlexKV DSA layer split has no active indexer layers")
    groups, layouts, buffers = [], [], []
    for tensors, ids, rows, tpb, ratio, expected_ndim in (
        (main, list(range(count)), pool.size + page_size, page_size, 1, 3),
        (
            index,
            active_ids,
            (pool.index_buf_size + page_size + 1) // page_size,
            1,
            page_size,
            2,
        ),
    ):
        sample = tensors[ids[0]]
        expected_tail = tuple(sample.shape[1:])
        if sample.ndim != expected_ndim or (expected_ndim == 3 and expected_tail[0] != 1):
            raise ValueError("FlexKV DSA layer-split buffer shape mismatch")
        for layer_id in ids:
            tensor = tensors[layer_id]
            owned = owners[layer_id] == rank_info.cp_rank
            expected_shape = (rows if owned else 0, *expected_tail)
            if tuple(tensor.shape) != expected_shape or tensor.dtype != sample.dtype or tensor.device != sample.device:
                raise ValueError(
                    f"FlexKV layer-split layer={layer_id} owned={owned}: "
                    f"expected shape={expected_shape}, got {tuple(tensor.shape)}"
                )
        groups.append(
            LayerGroupSpec(
                num_layers=len(ids),
                num_kv_heads=1,
                head_size=expected_tail[len(expected_tail) - 1],
                layer_indices=ids,
                dtype=sample.dtype,
                compress_ratio=ratio,
                layer_shard_size=shard_size,
            )
        )
        layouts.append(
            KVCacheLayout(
                type=KVCacheLayoutType.LAYERFIRST,
                num_layer=len(ids),
                num_block=rows // tpb,
                tokens_per_block=tpb,
                num_head=1,
                head_size=expected_tail[len(expected_tail) - 1],
                kv_dim=1,
                num_kv_heads=1,
            )
        )
        buffers.append([tensors[i] for i in ids])
    flexkv_logger.info(
        "[DSA layer split] cp_rank=%d/%d main_layers=%d indexer_layers=%d "
        "transfer=layer_sharded indexer=active_layers_only",
        rank_info.cp_rank,
        shard_size,
        count,
        len(active_ids),
    )
    return LayerSplitRegistration(groups, layouts, buffers, owners)


def append_layer_split_drafts(registration, target_pool, draft_pools, rank_info, page_size, identity):
    """Append each CP draft replica to the same owner-aware cache entry.

    Target layers have one owner; draft pools are replicated across CP ranks.
    Give every replica its own transfer-only logical layer, owned by that CP
    rank. This preserves rank-local bytes without changing SGLang's GPU arena,
    introducing a collective on a model stream, or requiring equal replicas.
    Compatible physical rows join an existing group; others form sidecars.
    CPU block sizing includes all replicas, and the ordinary layer completion
    ledger fences them together. No native ABI or second cache pool is needed.
    """
    from flexkv.integration.sglang.draft_cache import DraftCachePlan

    cp = int(target_pool.layer_shard_size)
    rank = rank_info.cp_rank
    target_layers = len(registration.owner_ranks)
    groups = list(registration.groups)
    layouts = list(registration.layouts)
    buffers = [list(g) for g in registration.buffers]
    owners = list(registration.owner_ranks)
    modes, formats = [], []
    target_device = target_pool.kv_buffer[0].device

    def append(tensor, ids, *, page, ratio):
        if not tensor.is_contiguous() or tensor.device != target_device or tensor.shape[0] % page:
            raise ValueError("Draft replica must have contiguous page-aligned rows on the target device")
        width = tensor.shape[tensor.ndim - 1]
        layout = KVCacheLayout(
            type=KVCacheLayoutType.LAYERFIRST,
            num_layer=cp,
            num_block=tensor.shape[0] // page,
            tokens_per_block=page,
            num_head=1,
            head_size=width,
            kv_dim=1,
            num_kv_heads=1,
        )
        local = [tensor if owner == rank else tensor[:0] for owner in range(cp)]
        spec = LayerGroupSpec(
            num_layers=cp,
            num_kv_heads=1,
            head_size=width,
            layer_indices=ids,
            dtype=tensor.dtype,
            compress_ratio=ratio,
            layer_shard_size=cp,
        )
        # Shape, dtype and ownership semantics must all agree. Empty local
        # tensors have meaningful trailing dimensions; do not inspect numel
        # to infer the global format or silently alias non-owned buffers.
        for gi, (g, current) in enumerate(zip(groups, layouts, strict=True)):
            if (
                g.dtype == spec.dtype
                and g.compress_ratio == ratio
                and g.layer_shard_size == cp
                and current.type == layout.type
                and current.num_block == layout.num_block
                and current.tokens_per_block == page
                and current.num_head == 1
                and current.kv_dim == 1
                and current.head_size == width
                and tuple(buffers[gi][0].shape[1:]) == tuple(tensor.shape[1:])
            ):
                groups[gi] = replace(g, num_layers=g.num_layers + cp, layer_indices=g.layer_indices + ids)
                layouts[gi] = replace(current, num_layer=current.num_layer + cp, _kv_shape=None)
                buffers[gi].extend(local)
                return "packed"
        groups.append(spec)
        layouts.append(layout)
        buffers.append(local)
        return "sidecar"

    for pool in draft_pools:
        if (
            getattr(pool, "layer_shard_enabled", False)
            or getattr(pool, "_unified_kv", False)
            or getattr(pool, "swa_kv_pool", None) is not None
            or getattr(pool, "swa_req_ring_size", None) is not None
        ):
            raise NotImplementedError("Layer-split draft support requires ordinary replicated MLA/DSA pools")
        main = list(getattr(pool, "kv_buffer", ()))
        count = int(pool.layer_num)
        if count <= 0 or len(main) != count:
            raise ValueError("Draft replica KV layer count mismatch")
        index = list(getattr(pool, "index_k_with_scale_buffer", ()) or ())
        skip = list(getattr(pool, "skip_topk_layers", [not t.numel() for t in index]))
        if index and (len(index) != count or len(skip) != count):
            raise ValueError("Draft replica indexer metadata length mismatch")
        formats.append(dict(type=type(pool).__name__, layers=count, start=getattr(pool, "start_layer", None)))
        for li, tensor in enumerate(main):
            if tensor.ndim != 3 or tensor.shape[1] != 1 or tensor.shape[0] < target_pool.size + page_size:
                raise ValueError("Draft replica KV does not cover the target physical slot space")
            ids = list(range(len(owners), len(owners) + cp))
            owners.extend(range(cp))
            modes.append(append(tensor, ids, page=page_size, ratio=1))
            if index:
                idx = index[li]
                if skip[li]:
                    # Replicated drafts can expose ordinary skip-topk aliases.
                    # The active owner's logical layer already carries them.
                    continue
                if idx.ndim != 2 or idx.shape[0] < (target_pool.size + page_size) // page_size:
                    raise ValueError("Draft replica indexer does not cover the target physical slot space")
                modes.append(append(idx, ids, page=1, ratio=page_size))

    description = dict(
        version=1,
        kind="cp-draft-replicas",
        identity=draft_cache_identity(identity),
        target_layers=target_layers,
        cp=cp,
        owner_ranks=owners,
        drafts=formats,
        groups=[
            dict(
                layers=g.layer_indices,
                dtype=str(g.dtype),
                width=g.head_size,
                ratio=g.compress_ratio,
                shard_size=g.layer_shard_size,
                page=layout.tokens_per_block,
            )
            for g, layout in zip(groups, layouts, strict=True)
        ],
    )
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    plan = DraftCachePlan([], [], target_layers, len(owners), modes, fingerprint)
    return LayerSplitRegistration(groups, layouts, buffers, owners), plan
