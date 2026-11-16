"""Compact query metadata; transfer plans and source pins stay unchanged."""

import numpy as np
from .l2_config import Switch

FLAG = Switch("FLEXKV_L2_COMPACT_LOOKUP")


def count_mask(mask):
    if isinstance(mask, np.ndarray) and mask.dtype == np.bool_:
        return int(np.count_nonzero(mask))
    return mask.sum()


def placeholder(token_ids, token_mask):
    if (
        isinstance(token_ids, np.ndarray)
        and token_ids.dtype == np.int64
        and (token_ids.ndim == 1)
        and isinstance(token_mask, np.ndarray)
        and (token_mask.dtype == np.bool_)
        and (token_mask.ndim == 1)
        and (token_ids.shape == token_mask.shape)
    ):
        size = int(np.count_nonzero(token_mask))
        return np.broadcast_to(np.zeros(1, dtype=np.int64), (size,))
    return np.zeros_like(token_ids[token_mask])


def selected_placeholder(engine, token_ids, mask):
    if not FLAG.exists():
        return np.zeros_like(token_ids[mask])
    value = placeholder(token_ids, mask)
    engine._l2_compact_lookup_calls = getattr(engine, "_l2_compact_lookup_calls", 0) + 1
    if value.strides == (0,):
        engine._l2_compact_lookup_logical_bytes = (
            getattr(engine, "_l2_compact_lookup_logical_bytes", 0) + value.nbytes
        )
    return value


def selected_count(mask):
    return count_mask(mask) if FLAG.exists() else mask.sum()
