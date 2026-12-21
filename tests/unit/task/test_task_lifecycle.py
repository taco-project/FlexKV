"""KVTask completion, per-block transfer results, prefetch return masks, SWA load pins."""
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from _support.env import requires_c_ext
from flexkv.cache.cache_engine import DeferredPublishResult, GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.common.transfer import CompletedOp, CompletionAwareCallback, DeviceType
from flexkv.common.transfer import TransferType
from flexkv.kvtask import TaskStatus, TaskType
from task_fakes import TPB, install, make_task

REMOTE2H = TransferType.REMOTE2H.value


@pytest.mark.parametrize("second,expected", [
    ((True, False, True), (True, False, False)),  # a block is reusable only if all handles wrote it
    (None, (False,) * 3),                         # missing bitmap fails closed
    ((True, True), (False,) * 3),                 # wrong-length bitmap fails closed
])
def test_multi_handle_block_results_are_combined_with_and(make_engine, second, expected):
    engine = make_engine(num_handles=2)
    first_handle, second_handle = engine.transfer_handles
    first_handle.pending = [CompletedOp(41, 73, num_blocks=3, block_results=(True, True, False))]
    second_handle.pending = [CompletedOp(41, 73, num_blocks=3, block_results=second)]
    assert engine._get_completed_ops(timeout=0) == [
        CompletedOp(41, 73, num_blocks=3, block_results=expected)]
    assert engine.uncompleted_ops == {} and engine.uncompleted_op_results == {}


def test_partial_remote2h_get_does_not_return_early_success(make_engine):
    engine = make_engine()
    seen = []
    task = install(engine, make_task(task_end_op_id=75, graph=NS(graph_id=42, num_ops=2,
                                                                 _op_map={}),
                                     op_callback_dict={74: CompletionAwareCallback(seen.append)}))
    partial_load = CompletedOp(42, 74, transfer_type=REMOTE2H, num_blocks=3,
                               block_results=(True, False, False))
    for ops in ([partial_load], [CompletedOp(42, 75, transfer_type=TransferType.H2D.value)]):
        engine.transfer_handles[0].pending = ops
        engine._update_tasks(timeout=0)
        assert task.transfer_failed and not engine.check_completed(1)
    assert seen == [partial_load] and task.task_end_op_finished
    engine.transfer_handles[0].pending = [CompletedOp.completed_graph(42)]
    engine._update_tasks(timeout=0)
    assert task.status == TaskStatus.FAILED


def published(blocks):
    result = DeferredPublishResult()
    result.record(blocks, reason="ok" if blocks else "insert_conflict")
    pending = NS(device_type=DeviceType.CPU, publish_result=result)
    return partial(lambda **kw: None, deferred_inserts=[pending])


T, F = True, False


@pytest.mark.parametrize("full,swa,offset,publish,expected_blocks,outcome", [
    ((T, T, F), None, 0, None, 2, "full_only"),  # narrowed only at graph completion
    ((T, F, F), None, 2, None, 1, "full_only"),  # reports remote L, not CPU prefix + L
    ((F, T), None, 0, None, 0, "full_only"),      # zero-length prefix fails eagerly
    ((T, T, T), (T,), 0, None, 3, "full_and_swa"),
    ((T, T, T), (F,), 0, None, 0, "full_only_swa_lost"),
    ((T, T, F), (T,), 0, None, 0, "partial_full"),  # SWA cannot mount on a partial Full
    ((F, F, F), (T,), 0, None, 0, "all_failed"),
    ((T, T, T), None, 0, 0, 0, "full_only"),      # commit discarded after transfer success
    ((T, T, F), None, 0, 1, 1, "full_only"),      # shorter published prefix wins
])
def test_prefetch_return_mask_reports_reusable_remote_prefix(
        make_engine, monkeypatch, full, swa, offset, publish, expected_blocks, outcome):
    collector = Mock()
    monkeypatch.setattr("flexkv.kvtask.get_global_collector", lambda: collector)
    engine = make_engine()
    tpb, n = 2, len(full)
    engine.cache_config.tokens_per_block = tpb
    mask = np.zeros((offset + 3) * tpb, dtype=bool)
    mask[offset * tpb:(offset + n) * tpb] = True
    ops = {90: NS(transfer_type=TransferType.REMOTE2H, is_swa=False, block_results=None,
                  mooncake_store_block_hashes=["h"] * n, mooncake_store_swa_block_hashes=None)}
    completions = [CompletedOp(60, 90, transfer_type=REMOTE2H, num_blocks=n, block_results=full)]
    if swa is not None:
        ops[91] = NS(transfer_type=TransferType.REMOTE2H, is_swa=True, block_results=None,
                     mooncake_store_block_hashes=None, mooncake_store_swa_block_hashes=["h"])
        completions.append(CompletedOp(60, 91, transfer_type=REMOTE2H, num_blocks=1,
                                       block_results=swa))
    task = install(engine, make_task(
        task_type=TaskType.PREFETCH, task_end_op_id=90, token_ids=np.arange(mask.size),
        graph=NS(graph_id=60, num_ops=len(ops), _op_map=ops), return_mask=mask.copy(),
        callback=None if publish is None else published(publish)))
    engine.transfer_handles[0].pending = completions
    engine._update_tasks(timeout=0)
    # Partial results wait for the graph terminal; an early task_end is not enough.
    assert task.transfer_failed is (not full[0]) and not engine.check_completed(1)
    np.testing.assert_array_equal(task.return_mask, mask)
    engine.transfer_handles[0].pending = [CompletedOp.completed_graph(60)]
    engine._update_tasks(timeout=0)
    expected = np.zeros_like(mask)
    expected[offset * tpb:(offset + expected_blocks) * tpb] = True
    np.testing.assert_array_equal(task.return_mask, expected)
    assert task.prefetch_full_block_results == full  # from CompletedOp, not graph ops
    assert ops[90].block_results is None
    collector.record_joint_prefetch_outcome.assert_called_once_with(outcome)


@requires_c_ext
def test_swa_get_pins_checkpoint_until_h2d_and_relocks_cleanly():
    model = ModelConfig(num_layers=4, num_kv_heads=1, head_size=128, kv_dim=1,
                        dtype=torch.bfloat16)
    cache = CacheConfig(tokens_per_block=TPB, enable_ssd=False, num_cpu_blocks=4096)
    cache.swa = SWAPoolConfig(enabled=True, num_slots=256, num_swa_layers=1,
                              bytes_per_token_per_layer=64)
    cache.enable_swa_transfer = True
    engine = GlobalCacheEngine(cache, model)
    tokens = np.random.RandomState(21).randint(0, 30000, size=4 * TPB).astype(np.int64)
    args = dict(token_ids=tokens, token_mask=np.ones_like(tokens),
                slot_mapping=np.arange(tokens.size), dp_client_id=0)
    _, _, callback, op_callbacks, _ = engine.put(1, **args)
    for c in [*op_callbacks.values(), callback]:
        c()
    seq = SequenceMeta(token_ids=tokens, tokens_per_block=TPB)
    seq.gen_hashes()
    hashes = torch.from_numpy(seq.block_hashes[:4]).to(torch.int64)
    for request_id in (2, 3):
        _, _, callback, op_callbacks, _ = engine.get(request_id, swa_aware=True, **args)
        match = engine.cpu_cache_engine.match(seq)
        assert match.swa_hit_blocks == 4 and match.last_swa_node.swa_lock_ref >= 1
        for c in [*op_callbacks.values(), callback]:
            c()
        node = engine.cpu_cache_engine.index.match_prefix(hashes, 4, False).last_swa_node
        assert node.swa_lock_ref == 0 and node.has_swa()  # released, still cached
