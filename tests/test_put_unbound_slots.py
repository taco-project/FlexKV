from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.kvtask import KVTaskEngine


@pytest.mark.parametrize("length", [0, 3, 4, 14])
@pytest.mark.parametrize("compact", [False, True])
def test_put_match_placeholder_shape_and_values(length, compact):
    tokens = np.arange(length, dtype=np.int64)
    owner = SimpleNamespace(_runtime=None, _update_tasks=Mock(), tracer=Mock(),
                            _put_match_impl=Mock(return_value=(23, None)))
    KVTaskEngine.put_match(owner, tokens, compact_result=compact)
    placeholder = owner._put_match_impl.call_args.args[1]
    assert placeholder.shape == tokens.shape and placeholder.dtype == tokens.dtype
    assert np.all(placeholder == 0)
    if compact and length > 1:
        assert placeholder.strides == (0,)


@pytest.mark.parametrize("length", [0, 3, 4, 14])
@pytest.mark.parametrize("unbound", [True, False])
def test_put_plans_whole_blocks_and_keeps_real_slot_ids(length, unbound, monkeypatch):
    monkeypatch.setattr("flexkv.cache.cache_engine.SequenceMeta", Mock())
    page = 4
    tokens = np.arange(length, dtype=np.int64)
    slots = np.broadcast_to(np.int64(0), tokens.shape) if unbound else tokens + 12
    expected = (slots[::page] // page)[:length // page]

    class PlanReached(Exception):
        pass

    def plan(request_id, seq, start, end, gpu_ids, strategy, dp_rank):
        assert (start, end) == (0, length // page)
        np.testing.assert_array_equal(gpu_ids, expected)
        raise PlanReached

    engine = object.__new__(GlobalCacheEngine)
    engine._cache_tree_lock = RLock()
    engine.tokens_per_block = page
    engine.cache_config = SimpleNamespace(enable_remote=False, tokens_per_block=page)
    engine._put_impl_local = plan
    with pytest.raises(PlanReached):
        engine.put(1, tokens, None, slots, 0, compact_result=True, unbound_gpu_slots=unbound)


@pytest.mark.parametrize("length", [0, 3, 4, 14, 16])
def test_default_put_task_mask_survives_batch_concatenation(length):
    from flexkv.kvtask import KVTaskManager

    tokens = np.arange(length, dtype=np.int64)
    cache = Mock(tokens_per_block=4)
    cache.put.return_value = (Mock(graph_id=4), None, None, {}, -1)
    owner = KVTaskManager.__new__(KVTaskManager)
    owner.tasks = {}
    owner.cache_engine = cache
    owner._register_graph_mapping = Mock()
    owner._log_task_created = Mock()
    owner.create_put_task(7, tokens, np.zeros_like(tokens), 0,
                          is_fake_slot_mapping=True, compact_result=True)
    mask = owner.tasks[7].token_mask
    expected = np.ones_like(tokens)
    expected[length // 4 * 4:] = 0
    np.testing.assert_array_equal(np.concatenate([mask, mask]), np.tile(expected, 2))
    assert mask.dtype == tokens.dtype
    if length and length % 4 == 0:
        assert mask.strides == (0,)
