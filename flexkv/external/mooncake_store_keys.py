"""
mooncake_store_keys.py
----------------------
Single source of truth for Mooncake-store key suffixes used across the
FlexKV <-> mooncake-store integration.

Two pool kinds are defined:

* ``KV``  - full KV-cache blocks (default FlexKV traffic).
* ``SWA`` - sliding-window attention snapshot (one tail block per window).

Indexer data is stored inside the KV block payload, not as a separate key.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, List, Union

import numpy as np


class PoolKind(str, Enum):
    KV = "FlexKV"
    SWA = "FlexKV_swa"
    MAMBA = "FlexKV_mamba"


def build_layout_fingerprint(model_config: Any, cache_config: Any = None) -> str:
    """Deterministic short fingerprint isolating model/PP/layer-group/Mamba layouts."""
    parts = [
        f"L={getattr(model_config, 'num_layers', 0)}",
        f"kvd={getattr(model_config, 'kv_dim', 1)}",
        f"pp={getattr(model_config, 'pp_size', 1)}",
        f"tp={getattr(model_config, 'tp_size', 1)}",
        f"dt={getattr(model_config, 'dtype', '')}",
        f"pp_l={getattr(model_config, 'pp_stage_num_layers', None)}",
        f"pp_g={getattr(model_config, 'pp_stage_group_counts', None)}",
    ]
    lgs = getattr(model_config, "layer_groups", None) or []
    if any(getattr(g, "tp_replicated", False) for g in lgs):
        parts.append(f"cp={model_config.cp_size},replicas={[g.tp_replicated for g in lgs]}")
    parts.append(
        "lg=" + ",".join(
            f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.compress_ratio}:{g.dtype}:{g.layer_indices}"
            for g in lgs
        )
    )
    if cache_config is not None:
        parts.append(f"tpb={getattr(cache_config, 'tokens_per_block', 0)}")
        mcfg = getattr(cache_config, "mamba", None)
        if mcfg is not None and getattr(mcfg, "enabled", False):
            mlgs = getattr(mcfg, "layer_groups", None) or []
            if getattr(mcfg, "draft_tail_pages", 0):
                parts.append(f"draft={mcfg.draft_tail_pages}:{mcfg.draft_tail_fingerprint}")
            parts.append(
                f"mamba={getattr(mcfg, 'pp_stage_group_counts', None)}:"
                + ",".join(
                    f"{g.num_layers}:{g.num_kv_heads}:{g.head_size}:{g.dtype}:{g.layer_indices}"
                    for g in mlgs
                )
            )
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def format_hash_key(block_hash: Union[int, str, np.ndarray]) -> str:
    """Normalize a 128-bit ndarray/int or pre-formatted string into a Mooncake key prefix."""
    if isinstance(block_hash, str):
        return block_hash
    if isinstance(block_hash, np.ndarray):
        lo = int(block_hash[0]) & 0xFFFFFFFFFFFFFFFF
        hi = int(block_hash[1]) & 0xFFFFFFFFFFFFFFFF
        return f"{hi:016x}{lo:016x}"
    return f"{int(block_hash) & ((1 << 128) - 1):032x}"


def build_key(
    block_hash: Union[int, str, np.ndarray],
    kind: PoolKind,
    pp_rank: int = 0,
    pp_size: int = 1,
    node_layer_start: int = 0,
    node_layer_end: int = 0,
    total_layers: int = 0,
    layout_version: str = "",
) -> str:
    """Build a Mooncake-store key from a block hash and a pool kind."""
    base = f"{format_hash_key(block_hash)}_{kind.value}"
    if layout_version:
        base += f"_lv_{layout_version}"
    if total_layers > 0 and (node_layer_end - node_layer_start) == total_layers:
        return base
    if pp_size > 1:
        return f"{base}_pp_rank_{pp_rank}_of_{pp_size}"
    return base


def build_keys_batch(
    block_hashes: np.ndarray,
    kind: PoolKind,
    pp_rank: int = 0,
    pp_size: int = 1,
    node_layer_start: int = 0,
    node_layer_end: int = 0,
    total_layers: int = 0,
    layout_version: str = "",
) -> List[str]:
    """Fast vectorized key construction for a batch of 128-bit block hashes."""
    if len(block_hashes) == 0:
        return []
    suffix = f"_{kind.value}"
    if layout_version:
        suffix += f"_lv_{layout_version}"
    if not (total_layers > 0 and (node_layer_end - node_layer_start) == total_layers):
        if pp_size > 1:
            suffix = f"{suffix}_pp_rank_{pp_rank}_of_{pp_size}"
    if (
        isinstance(block_hashes, np.ndarray)
        and block_hashes.ndim == 2
        and block_hashes.shape[1] == 2
        and block_hashes.dtype in (np.uint64, np.int64)
    ):
        raw_hex = block_hashes.view(np.uint64)[:, ::-1].astype(">u8").tobytes().hex()
        return [raw_hex[i : i + 32] + suffix for i in range(0, len(raw_hex), 32)]
    if isinstance(block_hashes, np.ndarray) and block_hashes.ndim == 2 and block_hashes.shape[1] == 2:
        return [
            f"{int(hi) & 0xFFFFFFFFFFFFFFFF:016x}{int(lo) & 0xFFFFFFFFFFFFFFFF:016x}{suffix}"
            for lo, hi in block_hashes.tolist()
        ]
    return [f"{format_hash_key(h)}{suffix}" for h in block_hashes]
