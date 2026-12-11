from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.kvtask import KVTaskEngine

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("length", [0, 3, 4, 14, 131072])
def test_put_match_keeps_zero_placeholder_geometry_with_shared_storage(length):
    tokens = np.arange(length, dtype=np.int64)
    result_mask = np.ones(length, dtype=np.bool_)
    engine = SimpleNamespace(
        _runtime=None,
        _update_tasks=Mock(),
        tracer=Mock(),
        _put_match_impl=Mock(return_value=(23, result_mask)),
    )
    task_id, returned_mask = KVTaskEngine.put_match(engine, tokens)
    assert task_id == 23 and returned_mask is result_mask
    slots = engine._put_match_impl.call_args.args[1]
    assert slots.dtype == tokens.dtype and slots.shape == tokens.shape
    assert slots.strides == (0,)
    assert slots.base.nbytes == tokens.itemsize
    assert not np.any(slots)
    blocks = GlobalCacheEngine.slot_mapping_to_block_ids(slots, tokens_per_block=4)
    assert blocks.flags.writeable and not np.any(blocks)
    assert engine.tracer.trace_request.call_args.kwargs["slot_mapping"] is slots
