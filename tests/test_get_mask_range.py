from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("tokens_per_block", [1, 3, 8])
def test_block_range_preserves_sparse_and_strided_masks(tokens_per_block):
    engine = SimpleNamespace(tokens_per_block=tokens_per_block)
    for length in range(9):
        for bits in product((False, True), repeat=length):
            mask = np.array(bits, dtype=np.bool_)
            for view in (mask, mask[::-1], mask[::2], mask.astype(np.int64)):
                indices = np.flatnonzero(view)
                expected = (0, 0) if not indices.size else (
                    indices[0] // tokens_per_block, indices[-1] // tokens_per_block + 1
                )
                assert GlobalCacheEngine._get_block_range(engine, view) == expected


def test_slot_count_validation_preserves_integer_sum_and_bool_count():
    tokens = np.arange(3, dtype=np.int64)
    for mask, expected in ((np.array([True, False, True]), 2),
                           (np.array([2, 0, 1]), 3)):
        GlobalCacheEngine._check_input(None, tokens, mask, tokens[:expected])
        with pytest.raises(AssertionError, match="slot_mapping.size"):
            GlobalCacheEngine._check_input(None, tokens, mask, tokens[:expected - 1])
