from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.kvtask import KVTaskEngine, TaskStatus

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


@pytest.mark.parametrize("with_swa", [False, True])
def test_put_match_replaces_read_only_mapping_when_binding_transfer_slots(with_swa):
    graph = Mock()
    task = SimpleNamespace(status=TaskStatus.UNREADY, graph=graph, swa_slot_mapping=None)
    return_mask = np.ones(8, dtype=np.bool_)

    def save_plan(token_ids, slot_mapping, **kwargs):
        task.slot_mapping = slot_mapping
        return 23, return_mask

    engine = SimpleNamespace(
        _runtime=None,
        _update_tasks=Mock(),
        _put_match_impl=save_plan,
        tracer=Mock(),
        tasks={23: task},
        cache_config=SimpleNamespace(tokens_per_block=4),
        cache_engine=GlobalCacheEngine,
    )
    task_id, _ = KVTaskEngine.put_match(engine, np.arange(8, dtype=np.int64))
    assert not task.slot_mapping.flags.writeable
    slots = np.arange(20, 28, dtype=np.int64)
    swa_slots = np.arange(40, 48, dtype=np.int64) if with_swa else None
    KVTaskEngine._set_slot_mapping_impl(engine, task_id, slots, swa_slots)

    assert task.status == TaskStatus.READY
    assert task.slot_mapping is slots
    full_blocks, swa_blocks = graph.set_gpu_blocks.call_args.args
    np.testing.assert_array_equal(full_blocks, [5, 6])
    if with_swa:
        np.testing.assert_array_equal(swa_blocks, [10, 11])
    else:
        assert swa_blocks is None
