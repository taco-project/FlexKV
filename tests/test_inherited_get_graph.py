# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for inherited GET GPU block mappings."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine, TransferPlanHandle
from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType
from flexkv.kvtask import KVTaskEngine, TaskStatus, TaskType

pytestmark = pytest.mark.unit


@pytest.fixture
def inherited_get():
    cache_engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache_engine.tokens_per_block = 2
    cache_engine.get = MagicMock(return_value=(
        TransferOpGraph.create_empty_graph(), np.zeros(4, dtype=np.bool_),
        None, {}, -1,
    ))
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_engine = cache_engine
    engine.cache_config = SimpleNamespace(tokens_per_block=2)
    engine.tasks = {}
    engine.prefetch_tasks = {}
    engine.graph_to_task = {}
    engine._inherited_dependants = {}
    engine._log_task_created = lambda task: None
    engine._gen_prefetch_key = lambda tokens, namespace=None: "prefix"

    graph = TransferOpGraph()
    disk2h = TransferOp(
        graph_id=graph.graph_id, transfer_type=TransferType.DISK2H,
        src_block_ids=np.array([20, 21], dtype=np.int64),
        dst_block_ids=np.array([10, 11], dtype=np.int64),
    )
    graph.add_transfer_op(disk2h)
    prefetch = SimpleNamespace(
        task_id=1, task_type=TaskType.PREFETCH, status=TaskStatus.RUNNING,
        task_end_op_finished=False, cancel_requested=False, graph=graph,
        callback=TransferPlanHandle(complete=MagicMock(), abort=MagicMock()),
    )
    engine.tasks[1] = prefetch
    engine.prefetch_tasks["prefix"] = 1
    return engine, prefetch


@pytest.mark.parametrize("tokens_per_block", [1, 2, 16])
@pytest.mark.parametrize("request_blocks", [2, 3])
def test_inherited_get_converts_token_slots(inherited_get, tokens_per_block, request_blocks):
    engine, prefetch = inherited_get
    engine.cache_engine.tokens_per_block = tokens_per_block
    engine.cache_config.tokens_per_block = tokens_per_block
    gpu_blocks = np.array([5, 7, 9], dtype=np.int64)[:request_blocks]
    slots = (gpu_blocks[:, None] * tokens_per_block
             + np.arange(tokens_per_block)).reshape(-1)
    engine.create_get_task(2, np.arange(slots.size, dtype=np.int64), slots, 3)

    task = engine.tasks[2]
    h2d = task.graph._op_map[task.task_end_op_id]
    np.testing.assert_array_equal(h2d.src_block_ids, [10, 11])
    np.testing.assert_array_equal(h2d.dst_block_ids, [5, 7])
    np.testing.assert_array_equal(
        task.return_mask, np.arange(slots.size) < 2 * tokens_per_block)
    assert h2d.dp_client_id == 3
    assert task.status == TaskStatus.READY
    assert engine._inherited_dependants == {prefetch.task_id: [2]}
    engine.cache_engine.get.assert_not_called()


@pytest.mark.parametrize("mask_dtype", [np.bool_, np.int64])
def test_inherited_get_masked_tail_preserves_prefix(inherited_get, mask_dtype):
    engine, _ = inherited_get
    engine.create_get_task(
        2, np.arange(6, dtype=np.int64), np.array([10, 11, 14, 15], dtype=np.int64), 0,
        token_mask=np.array([1, 1, 1, 1, 0, 0], dtype=mask_dtype),
    )
    task = engine.tasks[2]
    h2d = task.graph._op_map[task.task_end_op_id]
    np.testing.assert_array_equal(h2d.dst_block_ids, [5, 7])
    np.testing.assert_array_equal(task.return_mask, [True, True, True, True, False, False])
    engine.cache_engine.get.assert_not_called()


def test_inherited_get_fake_slots_bind_before_launch(inherited_get):
    engine, _ = inherited_get
    engine.create_get_task(
        2, np.arange(4, dtype=np.int64), np.zeros(4, dtype=np.int64), 0,
        is_fake_slot_mapping=True,
    )
    task = engine.tasks[2]
    h2d = task.graph._op_map[task.task_end_op_id]
    assert task.status == TaskStatus.UNREADY
    np.testing.assert_array_equal(h2d.dst_block_ids, [0, 0])
    with pytest.raises(ValueError, match="cannot launch"):
        engine.check_task_ready(2)

    engine._set_slot_mapping_impl(2, np.array([10, 11, 14, 15], dtype=np.int64))
    assert task.status == TaskStatus.READY
    np.testing.assert_array_equal(h2d.dst_block_ids, [5, 7])
    assert engine.check_task_ready(2) is task.graph


@pytest.mark.parametrize("is_fake_slot_mapping", [False, True])
@pytest.mark.parametrize("mask", [
    [False, False, True, True],
    [True, False, True, True],
    [True, True, True, False],
    [False, False, False, False],
])
def test_inherited_get_partial_mask_falls_back(inherited_get, mask, is_fake_slot_mapping):
    engine, prefetch = inherited_get
    token_ids = np.arange(8, dtype=np.int64)
    token_mask = np.array(mask + [True] * 4, dtype=np.bool_)
    slots = np.array([10, 11, 14, 15, 18, 19, 22, 23], dtype=np.int64)[token_mask]
    assert slots.size >= 4
    engine.create_get_task(
        2, token_ids, slots, 3, token_mask=token_mask,
        is_fake_slot_mapping=is_fake_slot_mapping, namespace=["tenant"],
    )

    engine.cache_engine.get.assert_called_once()
    kwargs = engine.cache_engine.get.call_args.kwargs
    assert kwargs["token_ids"] is token_ids
    assert kwargs["token_mask"] is token_mask
    assert kwargs["slot_mapping"] is slots
    assert kwargs["dp_client_id"] == 3
    assert kwargs["namespace"] == ["tenant"]
    assert engine._inherited_dependants == {}
    assert engine.tasks[2].callback is None
    # A fallback must not retain the prefetch's staging buffers.
    prefetch.callback()
    assert prefetch.callback.consumed


@pytest.mark.parametrize("is_fake_slot_mapping", [False, True])
@pytest.mark.parametrize("slot_count", [2, 3])
def test_inherited_get_short_mapping_falls_back(inherited_get, slot_count, is_fake_slot_mapping):
    engine, _ = inherited_get
    engine.create_get_task(
        2, np.arange(4, dtype=np.int64),
        np.arange(slot_count, dtype=np.int64), 0,
        is_fake_slot_mapping=is_fake_slot_mapping,
    )
    engine.cache_engine.get.assert_called_once()
    assert engine._inherited_dependants == {}


def test_inherited_get_graph_rejects_missing_gpu_blocks(inherited_get):
    engine, prefetch = inherited_get
    with pytest.raises(ValueError, match="same number of physical blocks"):
        engine.cache_engine.build_inherited_get_graph(
            prefetch.graph, np.array([5], dtype=np.int64), 0)
