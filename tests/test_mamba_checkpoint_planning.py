"""Exercise stateful cache graphs and publication through the master planner."""
from importlib.machinery import EXTENSION_SUFFIXES
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.cache.cache_engine import CacheEngineAccel, CacheStrategy
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.config import MambaPoolConfig
from flexkv.common.pool import PoolId
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine
from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext
from flexkv.prefetch.types import PrefetchOptions
from test_cache_put_prefetch_regressions import cache_engine, sequence

pytestmark = pytest.mark.unit


def planner(ssd=False, remote=None):
    cache = cache_engine(swa=False, ssd=ssd, remote=remote, mooncake=remote is not None)
    config = MambaPoolConfig(enabled=True, num_cpu_slots=4, num_ssd_slots=4, snapshot_bytes=32)
    cache.cache_config.mamba = config
    cache.cache_config.enable_mamba_transfer = True
    native = os.getenv("FLEXKV_TEST_NATIVE_RADIX") == "1"
    if native:
        from importlib import import_module
        extension = import_module("flexkv.c_ext")
        assert extension.__file__.endswith(tuple(EXTENSION_SUFFIXES))
        assert hasattr(extension.CRadixTreeIndex, "set_mamba")
        cache.index_accel = True
    for tier, engine in list(cache.cache_engines.items()):
        if isinstance(engine, MooncakeStoreCacheEngine):
            continue
        if native:
            engine = CacheEngineAccel(tier, engine.num_total_blocks, cache.tokens_per_block, 0,
                                      mamba_config=config)
            assert type(engine.index) is extension.CRadixTreeIndex
            cache.cache_engines[tier] = engine
            setattr(cache, tier.name.lower() + "_cache_engine", engine)
        else:
            engine.init_mamba(config)
    return cache


def plan(cache, method, tokens, **kwargs):
    return getattr(cache, method)(
        1, tokens, kwargs.pop("mask", None), kwargs.pop("slots", tokens), 0,
        mamba_aware=True, **kwargs,
    )


def notify(result, direction, *, failed_pool=None, partial=False):
    graph, _, _, callbacks, _ = result
    for op in graph._op_map.values():
        if op.transfer_type == direction:
            bitmap = None
            if op.mooncake_store_block_hashes is not None:
                bitmap = tuple(i != 0 or not partial for i in range(len(op.src_block_ids)))
            callbacks[op.op_id](SimpleNamespace(failed=op.pool_id == failed_pool, block_results=bitmap))


def test_store_and_restore_require_a_checkpoint_at_the_exact_ready_boundary():
    cache = planner(ssd=True)
    seq = sequence(8)
    stored = plan(cache, "put", seq.token_ids)
    cpu, ssd = cache.cpu_cache_engine, cache.ssd_cache_engine
    assert cpu.match(seq).mamba_hit_blocks == ssd.match(seq).mamba_hit_blocks == 0
    with pytest.raises(RuntimeError, match="drain"):
        cache.reset()
    notify(stored, TransferType.D2H)
    assert cpu.match(seq).mamba_hit_blocks == 4
    assert cpu._evict_mamba_slots(1) == 0
    assert ssd.match(seq).mamba_hit_blocks == 0
    notify(stored, TransferType.H2DISK)
    stored[2]()
    assert ssd.match(seq).mamba_hit_blocks == 4
    cpu.reset()

    # The deeper checkpoint cannot satisfy the short (unaligned) request.
    assert not plan(cache, "get", seq.token_ids[:7])[1].any()
    loaded = plan(cache, "get", seq.token_ids)
    assert loaded[1].all()
    notify(loaded, TransferType.DISK2H)
    assert cpu.match(seq).mamba_hit_blocks == 4
    notify(loaded, TransferType.H2D)
    loaded[2]()
    assert cpu.mempool.num_used_blocks == 4
    assert cpu.mamba_pool.num_used == 1
    assert not cpu.match(seq).last_mamba_node.mamba_lock_ref
    with pytest.raises(ValueError, match="block-aligned"):
        plan(cache, "put", seq.token_ids[:7])


def test_aborts_and_duplicate_writers_hold_storage_until_graph_drain():
    cache = planner()
    seq = sequence(6)
    cpu = cache.cpu_cache_engine
    first, second = [plan(cache, "put", seq.token_ids) for _ in range(2)]
    notify(first, TransferType.D2H, failed_pool=PoolId.MAMBA)
    first[2].abort()
    assert not cpu.match(seq).mamba_hit_blocks
    duplicate = plan(cache, "put", seq.token_ids)
    for p in (second, duplicate):
        notify(p, TransferType.D2H)
    assert cpu.mempool.num_used_blocks == 6 and cpu.mamba_pool.num_used == 2
    duplicate[2]()
    second[2]()
    assert cpu.mempool.num_used_blocks == 3 and cpu.mamba_pool.num_used == 1

    # An unready writer cannot anchor a different request's recurrent state.
    longer = sequence(8)
    cpu.insert(longer, cpu.take(1), is_ready=False, match_result=cpu.match(longer))
    assert plan(cache, "put", longer.token_ids)[0].num_ops == 0
    assert plan(cache, "get", longer.token_ids)[1].tolist() == [True] * 6 + [False] * 2


def remote_cache(statuses):
    remote = MooncakeStoreCacheEngine.__new__(MooncakeStoreCacheEngine)
    remote._swa_enabled, remote._mamba_enabled = False, True
    remote.pp_size, remote.pp_rank, remote.node_layer_start, remote.node_layer_end, remote.total_layers = 2, 1, 3, 8, 8
    remote.layout_version = "geometry"
    remote.get_query_client = Mock(return_value=SimpleNamespace(batch_exists_impl=Mock(return_value=statuses)))
    remote._run_bounded_metadata_rpc = lambda client, fn, *args, **kwargs: (True, fn(*args))
    return remote


def test_mooncake_hashes_preserve_both_words_and_checkpoint_miss_clears_prefetch():
    seq = sequence(8)
    remote = remote_cache([1, 1, 1, 1, 0, 1, 0, 1])
    cache = planner(remote=remote)
    match = remote.match(seq)
    assert match.num_ready_matched_blocks == match.mamba_hit_blocks == 4
    keys = remote.get_query_client().batch_exists_impl.call_args.args[0]
    assert len(keys) == 8 and all("_lv_geometry_pp_rank_1_of_2" in k for k in keys)
    assert all(len(k.split("_")[0]) == 32 for k in keys)
    assert len(set(keys)) == len(keys)
    strategy = CacheStrategy(ignore_gpu=True, ignore_gds=True)
    prefetch = plan(cache, "get", seq.token_ids, temp_cache_strategy=strategy)
    ops = [op for op in prefetch[0]._op_map.values() if op.transfer_type is TransferType.REMOTE2H]
    state_op = next(op for op in ops if op.pool_id == PoolId.MAMBA)
    np.testing.assert_array_equal(state_op.mooncake_store_block_hashes, seq.block_hashes[-1:])
    notify(prefetch, TransferType.REMOTE2H, failed_pool=PoolId.MAMBA)
    prefetch[2]()
    assert not prefetch[1].any()
    assert cache.cpu_cache_engine.mempool.num_used_blocks == cache.cpu_cache_engine.mamba_pool.num_used == 0
    prefetch = plan(cache, "get", seq.token_ids, temp_cache_strategy=strategy)
    notify(prefetch, TransferType.REMOTE2H)
    prefetch[2]()
    assert prefetch[1].all() and cache.cpu_cache_engine.match(seq).mamba_hit_blocks == 4


@pytest.mark.parametrize("received", [(True,), (False,), ()])
def test_chunk_prefetch_reuses_only_verified_state_and_releases_pin(received):
    cache = planner()
    owner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    owner.cache = cache
    owner.engine = SimpleNamespace(_prefetch=SimpleNamespace(reserved_bytes=0))
    owner.block_size, owner.block_bytes, owner.max_pinned_bytes = 2, 16, 512
    owner.pinned_bytes, owner.swa_slot_bytes, owner.mamba_slot_bytes = 0, 0, 32
    owner.mamba_op_constructor = SWAOpConstructor(cache, PoolId.MAMBA)
    seq = sequence(8)
    context = PrefetchContext(seq.token_ids, None, 0, sequence=seq, checkpoints=(8,), mamba_aware=True)
    opts = PrefetchOptions(mamba_aware=True)
    chunk = owner.reserve(context, 0, 8, opts, 512)
    assert chunk.nbytes == 96
    owner.engine._prefetch.reserved_bytes = chunk.nbytes
    chunk.completion = SimpleNamespace(failed=False, block_results=(True,) * 4)
    chunk.swa_completion = SimpleNamespace(failed=False, block_results=received)
    end = owner.commit(context, chunk)
    assert end == 8
    assert owner.result_end(context, end) == (8 if received == (True,) else 0)
    assert cache.cpu_cache_engine.mamba_pool.num_used == (1 if received == (True,) else 0)
    context.future = Mock()
    owner.release(context)
    assert owner.pinned_bytes == 0


@pytest.mark.parametrize("bad", ["state_miss", "malformed", "terminal", None])
def test_prefetch_task_terminal_mask_accounts_only_for_published_remote_blocks(bad):
    from flexkv.common.transfer import CompletedOp
    from flexkv.kvtask import KVTaskEngine, TaskStatus
    from test_cache_put_prefetch_regressions import seed, task_engine

    seq = sequence(8)
    cache = planner(remote=remote_cache([1] * 8))
    # First block is already local. Only three additional blocks belong to L3.
    seed(cache.cpu_cache_engine, sequence(2))
    engine = task_engine(cache)
    engine.prefetch_tasks = {}
    engine._gen_prefetch_key = lambda tokens, ns: 1
    engine.create_prefetch_task(77, seq.token_ids, 0, mamba_aware=True)
    task = engine.tasks[77]
    graph = task.graph
    completions = []
    for op in graph._op_map.values():
        if op.transfer_type != TransferType.REMOTE2H:
            continue
        bitmap = tuple(True for _ in op.src_block_ids)
        if op.pool_id == PoolId.MAMBA:
            if bad == "state_miss":
                bitmap = (False,)
            if bad == "malformed":
                bitmap = ()
        completions.append(CompletedOp(graph.graph_id, op.op_id, block_results=bitmap))
    if bad == "terminal":
        completions = [CompletedOp.failed_graph(graph.graph_id)]
    else:
        completions.append(CompletedOp.completed_graph(graph.graph_id))
    engine._get_completed_ops = Mock(return_value=completions)
    KVTaskEngine._update_tasks(engine)
    assert task.status is (TaskStatus.FAILED if bad else TaskStatus.COMPLETED)
    assert task.response_mask().tolist() == [False] * 2 + [not bad] * 6
    assert not cache._inflight_mamba_plans
    assert cache.cpu_cache_engine.mamba_pool.num_used == (0 if bad else 1)


@pytest.mark.parametrize("failed", [False, True])
def test_shared_ssd_staging_finishes_before_pp_stage_copies(failed):
    from flexkv.common.transfer import CompletedOp
    from flexkv.kvtask import KVTaskEngine, TaskStatus
    from test_cache_put_prefetch_regressions import task_engine

    seq = sequence(8)
    cache = planner(ssd=True)
    stored = plan(cache, "put", seq.token_ids)
    notify(stored, TransferType.D2H)
    notify(stored, TransferType.H2DISK)
    stored[2]()
    cache.cpu_cache_engine.reset()
    engine = task_engine(cache)
    engine.model_config = SimpleNamespace(pp_size=2, nnodes=1)
    submitted = []
    engine.transfer_handles[0].submit_batch.side_effect = submitted.extend
    engine.create_get_task(99, seq.token_ids, seq.token_ids, dp_client_id=0,
                           token_mask=np.ones(8, dtype=bool), mamba_aware=True)
    parent = engine.tasks[99]
    ids = [engine.launch_pp_stage_load(99, rank, seq.token_ids + rank * 8, np.array([rank + 1]))
           for rank in range(2)]
    assert len(submitted) == 1
    staged = submitted[0]
    assert len(staged._op_map) == 2
    completions = [CompletedOp(staged.graph_id, op.op_id,
                               block_results=tuple(not (failed and op.pool_id == PoolId.MAMBA)
                                                   for _ in op.src_block_ids))
                   for op in staged._op_map.values()]
    completions.append(CompletedOp.completed_graph(staged.graph_id))
    engine._get_completed_ops = Mock(return_value=completions)
    KVTaskEngine._update_tasks(engine)
    if failed:
        assert len(submitted) == 1
        assert parent.status is TaskStatus.FAILED
        assert all(engine.tasks[i].status is TaskStatus.FAILED for i in ids)
        assert cache.cpu_cache_engine.mamba_pool.num_used == 0
    else:
        assert parent.status is TaskStatus.RUNNING and len(submitted) == 3
        assert cache.cpu_cache_engine._evict_mamba_slots(1) == 0
        engine._get_completed_ops.return_value = [CompletedOp.completed_graph(g.graph_id) for g in submitted[1:]]
        KVTaskEngine._update_tasks(engine)
        assert parent.status is TaskStatus.COMPLETED
        assert not cache.cpu_cache_engine.match(seq).last_mamba_node.mamba_lock_ref
    assert not cache._inflight_mamba_plans


def test_prepared_mooncake_store_writes_only_missing_full_keys_and_releases_credit():
    from flexkv.common.type import PreparedStoreMatch

    seq = sequence(8)
    remote = remote_cache([1, 0, 1, 0, 0, 0, 0, 0])
    cache = planner(remote=remote)
    prepared = PreparedStoreMatch(seq, remote.match(seq))
    cache._mooncake_max_inflight_put_ops = 1
    plan1 = plan(cache, "put", seq.token_ids, prepared_remote_match=prepared)
    assert remote.get_query_client.call_count == 1
    ops = [op for op in plan1[0]._op_map.values() if op.transfer_type == TransferType.H2REMOTE]
    full = next(op for op in ops if op.pool_id == PoolId.FULL_KV)
    state = next(op for op in ops if op.pool_id == PoolId.MAMBA)
    np.testing.assert_array_equal(full.mooncake_store_block_hashes, seq.block_hashes[[1, 3]])
    np.testing.assert_array_equal(state.mooncake_store_block_hashes, seq.block_hashes[-1:])
    assert full.op_id in state.predecessors
    plan2 = plan(cache, "put", seq.token_ids)
    assert remote.get_query_client.call_count == 1 and cache._inflight_mooncake_put_ops == 1
    assert not any(op.transfer_type == TransferType.H2REMOTE for op in plan2[0]._op_map.values())
    plan2[2].abort()
    plan1[2].abort()
    assert cache._inflight_mooncake_put_ops == cache._inflight_mooncake_put_cpu_blocks == 0
    assert cache.cpu_cache_engine.mempool.num_used_blocks == cache.cpu_cache_engine.mamba_pool.num_used == 0


def test_state_only_store_splits_exact_interior_boundary_without_reallocating_full_blocks():
    cache = planner()
    cpu = cache.cpu_cache_engine
    long, short = sequence(8), sequence(4)
    outer = plan(cache, "put", long.token_ids)
    notify(outer, TransferType.D2H)
    outer[2]()
    assert cpu.match(short).mamba_hit_blocks == 0
    inner = plan(cache, "put", short.token_ids)
    assert not inner[1].any()
    assert [op.pool_id for op in inner[0]._op_map.values()] == [PoolId.MAMBA]
    notify(inner, TransferType.D2H)
    inner[2]()
    small, large = cpu.match(short), cpu.match(long)
    assert (small.mamba_hit_blocks, large.mamba_hit_blocks) == (2, 4)
    assert small.last_mamba_node.mamba_host_slot != large.last_mamba_node.mamba_host_slot
    assert cpu.match(sequence(6)).mamba_hit_blocks == 2
    assert cpu.mempool.num_used_blocks == 4 and cpu.mamba_pool.num_used == 2


def test_ring_draft_only_lookup_pins_exact_checkpoint_without_target_rows():
    cache = planner()
    cache.cache_config.mamba.draft_tail_pages = 2
    cache.cache_config.mamba.draft_ring = True
    tokens = sequence(8).token_ids
    stored = plan(cache, "put", tokens)
    notify(stored, TransferType.D2H)
    stored[2]()
    miss = plan(cache, "get", tokens[:6], mask=np.zeros(6, dtype=bool), mamba_draft_only=True)
    assert miss[0] is None
    loaded = plan(cache, "get", tokens, mask=np.zeros(8, dtype=bool), mamba_draft_only=True)
    graph, mask, finish, _, _ = loaded
    assert not np.any(mask)
    assert cache.cpu_cache_engine._evict_mamba_slots(1) == 0
    graph.set_gpu_blocks(np.empty(0, dtype=np.int64), mamba_draft_gpu_blocks=np.array([15, 2]))
    op, = graph._op_map.values()
    assert op.pool_id == PoolId.MAMBA and op.src_block_ids.size == op.dst_block_ids.size == 0
    assert op.mamba_draft_pages.tolist() == [[op.mamba_draft_only_slot, 0, 15], [op.mamba_draft_only_slot, 1, 2]]
    finish()
    assert cache.cpu_cache_engine._evict_mamba_slots(1) == 1
