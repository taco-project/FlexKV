# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for inherited GET GPU block mappings."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine, TransferPlanHandle
from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig
from flexkv.common.transfer import DeviceType, TransferOp, TransferOpGraph, TransferType
from flexkv.kvtask import KVTaskEngine, TaskStatus, TaskType

pytestmark = pytest.mark.unit


def _task_engine(cache_engine):
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_engine = cache_engine
    engine.cache_config = cache_engine.cache_config
    engine.tasks = {}
    engine.prefetch_tasks = {}
    engine.graph_to_task = {}
    engine._inherited_dependants = {}
    engine._log_task_created = lambda task: None
    engine._gen_prefetch_key = lambda tokens, namespace=None: "prefix"
    return engine


@pytest.fixture
def inherited_get():
    cache_engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache_engine.tokens_per_block = 2
    cache_engine.cache_config = SimpleNamespace(tokens_per_block=2)
    cache_engine.get = MagicMock(return_value=(
        TransferOpGraph.create_empty_graph(), np.zeros(4, dtype=np.bool_),
        None, {}, -1,
    ))
    engine = _task_engine(cache_engine)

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
        callback=TransferPlanHandle(
            complete=MagicMock(), abort=MagicMock(),
            precommit=partial(lambda **kw: None, deferred_inserts=[
                SimpleNamespace(device_type=DeviceType.CPU, staged_start_block=0),
            ]),
        ),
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


@pytest.mark.parametrize("case", [
    "cpu-prefix", "missing-inserts", "no-callback", "ssd-insert", "peer-prefix",
])
def test_inherited_get_requires_disk_prefix(inherited_get, case):
    engine, prefetch = inherited_get
    insert, = prefetch.callback.keywords["deferred_inserts"]
    if case == "cpu-prefix":
        insert.staged_start_block = 4
    elif case == "missing-inserts":
        prefetch.callback = TransferPlanHandle(complete=MagicMock(), abort=MagicMock())
    elif case == "no-callback":
        prefetch.callback = None
    elif case == "ssd-insert":
        insert.device_type = DeviceType.SSD
    elif case == "peer-prefix":
        # The CPU insert starting at zero belongs to PEERH2H, not DISK2H.
        prefetch.graph.add_transfer_op(TransferOp(
            graph_id=prefetch.graph.graph_id, transfer_type=TransferType.PEERH2H,
            src_block_ids=np.array([30, 31], dtype=np.int64),
            dst_block_ids=np.array([12, 13], dtype=np.int64),
        ))

    engine.create_get_task(2, np.arange(4, dtype=np.int64), np.arange(4, dtype=np.int64), 0)

    engine.cache_engine.get.assert_called_once()
    assert engine._inherited_dependants == {}
    assert engine.tasks[2].callback is None
    if prefetch.callback is not None:
        prefetch.callback()
        assert prefetch.callback.consumed


@pytest.mark.parametrize("cpu_prefix", [4, 0], ids=["cpu-prefix", "ssd-only"])
def test_inherited_get_cpu_ssd_prefix(monkeypatch, tmp_path, cpu_prefix):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", False)
    tpb = 2
    cache = GlobalCacheEngine(
        CacheConfig(tokens_per_block=tpb, enable_cpu=True, enable_ssd=True,
                    num_cpu_blocks=64, num_ssd_blocks=64, ssd_cache_dir=str(tmp_path)),
        ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1),
    )
    engine = _task_engine(cache)
    tokens = np.arange(10 * tpb, dtype=np.int64)
    sequence = SequenceMeta(tokens, tpb)
    cpu_blocks = cache.cpu_cache_engine.take(cpu_prefix)
    if cpu_prefix:
        cache.cpu_cache_engine.insert(sequence, cpu_blocks, num_insert_blocks=cpu_prefix)
    ssd_blocks = cache.ssd_cache_engine.take(10)
    cache.ssd_cache_engine.insert(sequence, ssd_blocks)

    engine.create_prefetch_task(1, tokens, dp_client_id=0)
    prefetch = engine.tasks[1]
    prefetch.status = TaskStatus.RUNNING
    assert engine._inflight_prefetch_task(tokens) is prefetch
    disk, = (op for op in prefetch.graph._op_map.values() if op.transfer_type == TransferType.DISK2H)
    assert not disk.io_skipped
    np.testing.assert_array_equal(disk.src_block_ids, ssd_blocks[cpu_prefix:])
    insert, = prefetch.callback.keywords["deferred_inserts"]
    assert insert.device_type == DeviceType.CPU
    assert insert.staged_start_block == cpu_prefix
    np.testing.assert_array_equal(insert.physical_blocks, disk.dst_block_ids)

    slots = np.arange(tokens.size, dtype=np.int64)
    with patch.object(cache, "get", wraps=cache.get) as get:
        engine.create_get_task(2, tokens, slots, 0, token_mask=np.ones_like(tokens, dtype=np.bool_))
    task = engine.tasks[2]
    ops = task.graph._op_map.values()
    get_disk, = (op for op in ops if op.transfer_type == TransferType.DISK2H)
    h2d = [op for op in ops if op.transfer_type == TransferType.H2D]
    gpu_targets = np.concatenate([op.dst_block_ids for op in h2d])
    cpu_sources = np.concatenate([op.src_block_ids for op in h2d])
    np.testing.assert_array_equal(task.return_mask, np.ones_like(tokens, dtype=np.bool_))
    np.testing.assert_array_equal(gpu_targets, np.arange(10))
    np.testing.assert_array_equal(cpu_sources, np.concatenate([cpu_blocks, get_disk.dst_block_ids]))
    if cpu_prefix:
        get.assert_called_once()
        assert not get_disk.io_skipped
        np.testing.assert_array_equal(get_disk.src_block_ids, ssd_blocks[cpu_prefix:])
        assert engine._inherited_dependants == {}
    else:
        get.assert_not_called()
        assert get_disk.io_skipped
        assert get_disk.span_gate == ((prefetch.graph.graph_id, disk.op_id),)
        np.testing.assert_array_equal(get_disk.dst_block_ids, disk.dst_block_ids)
        assert engine._inherited_dependants == {1: [2]}

    prefetch.callback()
    assert prefetch.callback.consumed == (cpu_prefix > 0)
    task.callback()
    assert prefetch.callback.consumed
