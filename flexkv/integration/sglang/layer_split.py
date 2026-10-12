"""Global cache geometry and rank-local buffers for SGLang DSA layer split."""

from dataclasses import dataclass
from typing import Any, List

import torch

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
        client.register_to_server(
            kv_caches=[tensor for group in self.buffers for tensor in group],
            kv_layout=self.layouts[0],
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
    if (
        model.nnodes != 1
        or model.pp_size != 1
        or model.tp_size != 1
        or model.cp_size != shard_size
        or shard_size <= 1
    ):
        raise NotImplementedError(
            "FlexKV DSA layer split requires one node, PP=1, attention TP=1 "
            "and CP=layer_shard_size>1 (for example SGLang TP4/CP4)"
        )
    if int(pool.layer_shard_rank) != rank_info.cp_rank or int(pool.start_layer) != 0:
        raise ValueError("FlexKV layer-split rank/start-layer metadata mismatch")
    if model.kv_dim != 1 or model.num_kv_heads != 1:
        raise ValueError("FlexKV DSA layer split requires single-head combined KV")
    if cache_config.enable_gds or cache_config.enable_nixl:
        raise NotImplementedError(
            "FlexKV DSA layer split requires CPU-staged transfers"
        )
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
        if len(owners) != count or any(
            type(owner) is not int or not 0 <= owner < shard_size
            for owner in owners
        ):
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
        if sample.ndim != expected_ndim or (
            expected_ndim == 3 and expected_tail[0] != 1
        ):
            raise ValueError("FlexKV DSA layer-split buffer shape mismatch")
        for layer_id in ids:
            tensor = tensors[layer_id]
            owned = owners[layer_id] == rank_info.cp_rank
            expected_shape = (rows if owned else 0, *expected_tail)
            if (
                tuple(tensor.shape) != expected_shape
                or tensor.dtype != sample.dtype
                or tensor.device != sample.device
            ):
                raise ValueError(
                    f"FlexKV layer-split layer={layer_id} owned={owned}: "
                    f"expected shape={expected_shape}, got {tuple(tensor.shape)}"
                )
        groups.append(
            LayerGroupSpec(
                num_layers=len(ids),
                num_kv_heads=1,
                head_size=expected_tail[-1],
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
                head_size=expected_tail[-1],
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
