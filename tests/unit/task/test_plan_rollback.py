"""Insert-after plans: staging stays detached until its tier completes, and cancelling
an unlaunched task (vLLM does it on every preemption) returns every staged block and pin."""
import numpy as np
import pytest

from _support.env import has_c_ext
from flexkv.cache.cache_engine import CacheEngine, CacheEngineAccel
from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.kvtask import TaskStatus
from task_fakes import TPB

needs_c_ext = pytest.mark.skipif(not has_c_ext(), reason="needs flexkv.c_ext")


def tokens(num_blocks, seed):
    return np.random.default_rng(seed).integers(0, 50000, num_blocks * TPB, dtype=np.int64)


def matched(engine, toks):
    return engine.match(SequenceMeta(token_ids=toks, tokens_per_block=TPB)).num_matched_blocks


def assert_no_locks(*engines):
    for engine in engines:
        root = getattr(engine.index, "root_node", None)  # the accel index hides its tree
        stack = [] if root is None else [root]
        while stack:
            node = stack.pop()
            assert node.lock_cnt == 0
            stack.extend(node.children.values())


@pytest.mark.parametrize("cls", [CacheEngine, pytest.param(CacheEngineAccel, marks=needs_c_ext)])
def test_detached_staging_is_invisible_recyclable_and_never_shadows_a_put(cls):
    tier = cls(device_type=DeviceType.CPU, num_total_blocks=64, tokens_per_block=TPB,
               evict_ratio=0.05)
    toks, free = tokens(4, seed=1), tier.mempool.num_free_blocks
    abandoned = tier.take(4)  # a plan that will be cancelled
    assert tier.mempool.num_free_blocks == free - 4
    assert tier.index.total_cached_blocks() == 0 and matched(tier, toks) == 0
    second = tier.take(4)
    node = tier.insert(SequenceMeta(token_ids=toks, tokens_per_block=TPB), second)
    match = tier.match(SequenceMeta(token_ids=toks, tokens_per_block=TPB))
    np.testing.assert_array_equal(match.physical_blocks[:4], second)
    tier.recycle(abandoned)
    assert matched(tier, toks) == 4 and tier.mempool.num_free_blocks == free - 4
    # Plan-time pins are what keep a matched prefix alive mid-transfer.
    tier.lock_node(node)
    with pytest.raises(RuntimeError):
        tier.take(tier.num_total_blocks, strict=True)
    tier.unlock(node)
    assert tier.take(tier.num_total_blocks, strict=True).shape == (tier.num_total_blocks,)
    assert tier.index.total_cached_blocks() == 0


@pytest.fixture(params=[False, pytest.param(True, marks=needs_c_ext)],
                ids=["python-index", "accel-index"])
def engine(request, make_engine, tmp_path, monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", request.param)
    return make_engine(enable_ssd=True, num_ssd_blocks=1024, ssd_cache_dir=str(tmp_path))


def put(cache, toks, request_id, complete=True):
    graph, mask, callback, op_callbacks, _ = cache.put(
        request_id, toks, np.ones_like(toks, dtype=bool), np.arange(toks.size), dp_client_id=0)
    if complete:
        for c in [*op_callbacks.values(), callback]:
            c()
    return mask, callback, op_callbacks, graph


def op_id(graph, transfer_type):
    return next(op.op_id for op in graph._op_map.values()
                if op.transfer_type == transfer_type and not getattr(op, "is_swa", False))


def seed_ssd_only_prefixes(cache):
    """Churn the CPU tier so early sequences survive only on SSD; a GET of them stages CPU."""
    seqs = [tokens(TPB // 2, seed=100 + i) for i in range(6)]
    for i, toks in enumerate(seqs + [tokens(TPB // 2, seed=500 + i) for i in range(10)]):
        put(cache, toks, i)
    return seqs


def test_aborted_get_restores_cpu_pool_and_tree(engine):
    cache = engine.cache_engine
    cpu = cache.cpu_cache_engine
    seqs = seed_ssd_only_prefixes(cache)
    free, cached, aborted = cpu.mempool.num_free_blocks, cpu.index.total_cached_blocks(), 0
    for i, toks in enumerate(seqs * 8):
        _, mask, callback, _, _ = cache.get(1000 + i, toks, np.ones_like(toks, dtype=bool),
                                            np.arange(toks.size), dp_client_id=0)
        if mask.any():
            callback.abort()  # what _cancel_task does before launch
            aborted += 1
    assert aborted > 0
    assert cpu.mempool.num_free_blocks == free and cpu.index.total_cached_blocks() == cached
    assert_no_locks(cpu)
    assert put(cache, tokens(TPB // 2, seed=9000), 2000)[0].any()


@pytest.mark.parametrize("ssd_write_fails", [False, True])
def test_cpu_is_published_at_d2h_before_the_graph_drains(engine, ssd_write_fails):
    cache = engine.cache_engine
    cpu, ssd = cache.cpu_cache_engine, cache.ssd_cache_engine
    toks = tokens(4, seed=44)
    _, callback, ops, graph = put(cache, toks, 1, complete=False)
    ops[op_id(graph, TransferType.D2H)]()
    # PUT reports success at D2H, so CPU reuse must not wait for the SSD write.
    assert matched(cpu, toks) == 4 and matched(ssd, toks) == 0
    if ssd_write_fails:
        callback.abort()  # _fail_task aborts the plan; the written CPU copy survives
        assert matched(ssd, toks) == 0 and ssd.mempool.num_used_blocks == 0
    else:
        ops[op_id(graph, TransferType.H2DISK)]()
        assert matched(ssd, toks) == 4
        callback()
    assert matched(cpu, toks) == 4
    assert_no_locks(cpu, ssd)


@pytest.mark.parametrize("running", [False, True])
def test_cancel_task_aborts_only_unlaunched_plans(engine, running):
    cpu = engine.cache_engine.cpu_cache_engine
    free = cpu.mempool.num_free_blocks
    toks = tokens(TPB // 2, seed=11)
    engine.create_put_task(task_id=1, token_ids=toks, slot_mapping=np.arange(toks.size),
                           dp_client_id=0, token_mask=np.ones_like(toks, dtype=bool))
    task = engine.tasks[1]
    held = cpu.mempool.num_free_blocks
    assert held < free
    if running:  # the graph is in flight and its completion will still land
        task.status = TaskStatus.RUNNING
        callback, op_callbacks = task.callback, task.op_callback_dict
    engine._cancel_task(1)
    if running:
        assert cpu.mempool.num_free_blocks == held
        for c in [*op_callbacks.values(), callback]:
            c()
        assert matched(cpu, toks) > 0
    else:
        assert 1 not in engine.tasks and cpu.mempool.num_free_blocks == free
        assert matched(cpu, toks) == 0 and cpu.index.total_cached_blocks() == 0
    assert_no_locks(cpu)
