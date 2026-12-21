"""A failed graph terminates its task as FAILED and rolls the plan back, instead of
leaking every plan resource behind a TIMEOUT (#237, #290)."""
import numpy as np
import pytest

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig
from flexkv.common.request import KVResponseStatus
from flexkv.common.transfer import CompletedOp
from flexkv.kvtask import KVTaskManager, TaskStatus, convert_to_response_status
from _support.env import has_c_ext

TPB = 16


@pytest.fixture(params=[False, pytest.param(True, marks=pytest.mark.skipif(
    not has_c_ext(), reason="needs flexkv.c_ext"))], ids=["python-index", "accel-index"])
def manager(request, tmp_path, monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", request.param)
    manager = KVTaskManager.__new__(KVTaskManager)  # no transfer subprocess
    manager.cache_engine = GlobalCacheEngine(
        CacheConfig(tokens_per_block=TPB, enable_cpu=True, enable_ssd=True, num_cpu_blocks=128,
                    num_ssd_blocks=1024, ssd_cache_dir=str(tmp_path / "ssd")),
        ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1))
    manager.tasks, manager.graph_to_task, manager._inherited_dependants = {}, {}, {}
    return manager


def _running_put(manager, seed):
    tokens = np.random.default_rng(seed).integers(0, 50000, 8 * TPB, dtype=np.int64)
    manager.create_put_task(task_id=1, token_ids=tokens, dp_client_id=0,
                            slot_mapping=np.arange(tokens.size, dtype=np.int64),
                            token_mask=np.ones_like(tokens, dtype=bool))
    task = manager.tasks[1]
    task.status = TaskStatus.RUNNING
    return task, tokens


def test_failed_task_rolls_back_plan_and_prefix_is_reusable(manager):
    engine = manager.cache_engine
    cpu = engine.cpu_cache_engine
    free_before = cpu.mempool.num_free_blocks
    task, tokens = _running_put(manager, seed=21)
    assert cpu.mempool.num_free_blocks < free_before
    late_completion = task.callback

    manager._fail_task(1)
    manager._fail_task(1)  # duplicate failure message: no-op
    late_completion()      # completion racing the failure: no-op

    assert task.status == TaskStatus.FAILED and task.is_completed()
    assert convert_to_response_status(task.status) == KVResponseStatus.FAILED
    assert cpu.mempool.num_free_blocks == free_before
    assert cpu.index.total_cached_blocks() == 0
    mask = np.ones_like(tokens, dtype=bool)
    _g, mask_out, callback, ops, _e = engine.put(
        2, tokens, mask, np.arange(tokens.size, dtype=np.int64), dp_client_id=0)
    assert mask_out.any()
    for op_callback in ops.values():
        op_callback()
    callback()


def test_update_tasks_routes_failed_graph_to_fail_task(manager):
    task, _ = _running_put(manager, seed=23)
    failed = CompletedOp.failed_graph(task.graph.graph_id)
    manager._get_completed_ops = lambda timeout=None: [failed]
    manager._update_tasks()
    assert task.status == TaskStatus.FAILED
