"""Exercise production PUT/launch and chunk planning with a Python radix tree."""

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock, RLock
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.cache.cache_engine import CacheEngine, DeferredCacheInsert, GlobalCacheEngine, PutTransferPlan
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, SWAPoolConfig
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.common.type import MatchResultAccel
from flexkv.kvmanager import KVManager
from flexkv.kvtask import KVTaskEngine, TaskStatus
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext
from flexkv.prefetch.types import PrefetchOptions
from test_sglang_store_sync_prepare import leader

PAGE = 2


def sequence(n):
    return SequenceMeta(np.arange(n, dtype=np.int64), PAGE)


def cache_engine(*, swa=True, ssd=False, remote=None, mooncake=False):
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache._cache_tree_lock = RLock()
    cache._metrics_collector = None
    cache.index_accel = False
    cache.enable_kv_sharing = False
    cache.use_mooncake_store_backend = mooncake
    cache.tokens_per_block = PAGE
    cache._empty_put_return = lambda _: PutTransferPlan.empty()
    config = SWAPoolConfig(
        enabled=swa, num_slots=8, num_ssd_slots=8, num_remote_slots=8, pin_memory=False,
    )
    cache.cache_config = CacheConfig(
        tokens_per_block=PAGE, enable_ssd=ssd,
        enable_3rd_remote=remote is not None and not mooncake,
        use_mooncake_store_backend=mooncake, mooncake_store_config_path="unused-in-unit-test",
        swa=config, enable_swa_transfer=swa,
    )
    cache.cpu_cache_engine = CacheEngine(DeviceType.CPU, 32, PAGE, 0, swa_config=config)
    cache.ssd_cache_engine = CacheEngine(DeviceType.SSD, 32, PAGE, 0, swa_config=config) if ssd else None
    cache.remote_cache_engine = remote
    cache.cache_engines = {DeviceType.CPU: cache.cpu_cache_engine}
    if ssd:
        cache.cache_engines[DeviceType.SSD] = cache.ssd_cache_engine
    if remote is not None:
        cache.cache_engines[DeviceType.REMOTE] = remote
    cache.swa_op_constructor = SWAOpConstructor(cache)
    return cache


def seed(engine, seq, *, swa=False):
    matched = engine.match(seq)
    node = engine.insert(
        seq, engine.take(seq.num_blocks - matched.num_matched_blocks),
        is_ready=True, match_result=matched,
    )
    if swa:
        engine.index.set_swa(node, engine._alloc_swa_slot(node))
    return node


def put(cache, seq, mask=None):
    slot_mapping = np.arange(seq.length)
    if mask is not None:
        slot_mapping = slot_mapping[mask]
    return cache.put(1, seq.token_ids, mask, slot_mapping, dp_client_id=0)


def finish_ops(graph, callbacks):
    # Graphs are planned in dependency order here; emulate successful workers.
    for op in graph._op_map.values():
        if op.op_id in callbacks:
            callbacks[op.op_id]()


@pytest.mark.unit
def test_radix_mixed_locks_survive_split_eviction_merge_and_reset():
    tree = cache_engine(swa=False).cpu_cache_engine.index
    suffix = tree.insert(sequence(8), np.arange(4))
    tree.lock(suffix)
    boundary = tree.inc_lock_ref(suffix)
    prefix = tree.split_node(suffix, 2)
    assert (prefix.lock_cnt, prefix._path_lock_cnt) == (1, 1)
    assert (suffix.lock_cnt, suffix._path_lock_cnt) == (2, 1)

    branch = SequenceMeta(np.array([0, 1, 2, 3, 50, 51]), PAGE)
    tree.insert(branch, np.array([10]))
    assert tree.evict(1)[0].tolist() == [10]
    assert prefix.num_children() == 1
    with pytest.raises(AssertionError):
        tree.unlock(prefix)
    with pytest.raises(AssertionError):
        tree.merge_child(prefix)

    tree.dec_lock_ref(suffix, boundary)
    assert (prefix.lock_cnt, prefix._path_lock_cnt) == (0, 0)
    assert (suffix.lock_cnt, suffix._path_lock_cnt) == (1, 0)
    with pytest.raises(AssertionError):
        tree.merge_child(prefix)
    tree.unlock(suffix)
    tree.merge_child(prefix)
    assert suffix.parent is None
    assert tree.leaf_nodes == {prefix.head_hash(): prefix}
    assert prefix.physical_blocks.tolist() == [0, 1, 2, 3]
    assert (prefix.lock_cnt, prefix._path_lock_cnt) == (0, 0)

    assert tree.evict(1)[0].tolist() == [3]  # Shrink the merged leaf.
    unready = tree.insert(sequence(8), np.array([20]), is_ready=False)
    tree.inc_lock_ref(unready)
    assert tree.remove_unready_leaf(unready).size == 0
    tree.dec_lock_ref(unready)
    assert tree.drain_pruned_blocks().tolist() == [20]
    assert (prefix.lock_cnt, prefix._path_lock_cnt) == (0, 0)
    assert tree.leaf_nodes == {prefix.head_hash(): prefix}
    tree.reset()
    assert tree.is_empty()
    assert (tree.root_node.lock_cnt, tree.root_node._path_lock_cnt) == (0, 0)


def task_engine(cache):
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.cache_engine = cache
    engine.cache_config = cache.cache_config
    engine.task_id_counter = 0
    engine.task_id_lock = Lock()
    engine.tasks = {}
    engine.graph_to_task = {}
    engine._terminal_tasks = OrderedDict()
    engine._update_tasks = Mock()
    engine.tracer = Mock()
    engine.transfer_handles = [NS(submit_batch=Mock(), shutdown=Mock())]
    return engine


def connector_with_cache(cache, engine):
    conn = leader()
    conn.page_size = PAGE
    conn.cache_config = cache.cache_config
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.kv_task_engine = engine
    conn.kv_manager = manager
    return conn


def test_local_swa_only_put_splits_locked_node_and_mounts_at_masked_end():
    cache = cache_engine()
    cpu = cache.cpu_cache_engine
    prompt = sequence(8)
    suffix = seed(cpu, prompt, swa=True)
    old_swa = suffix.swa_host_slot
    cpu.lock_node(suffix)  # Single-node lock.
    assert cpu.index.inc_lock_ref(suffix) is suffix  # Ancestor-walking lock.
    mask = np.array([True] * 4 + [False] * 4)
    graph, unmatched, complete, callbacks, _ = put(cache, prompt, mask)
    assert not unmatched.any()
    swa, = graph._op_map.values()
    assert (swa.transfer_type, swa.is_swa) == (TransferType.D2H, True)

    prefix = suffix.parent
    assert prefix.size() == suffix.size() == 2
    assert cpu.index.leaf_nodes == {suffix.head_hash(): suffix}
    assert (prefix.lock_cnt, suffix.lock_cnt, suffix.swa_lock_ref) == (2, 2, 1)
    assert not prefix.has_swa() and suffix.swa_host_slot == old_swa
    callbacks[swa.op_id]()
    assert prefix.swa_host_slot == swa.dst_block_ids[0]
    assert cpu.match(sequence(4)).swa_hit_blocks == 2
    assert cpu.match(prompt).swa_hit_blocks == 4
    complete()
    cpu.index.dec_lock_ref(suffix, suffix)
    cpu.unlock(suffix)
    assert (prefix.lock_cnt, suffix.lock_cnt, suffix.swa_lock_ref) == (0, 0, 0)
    assert put(cache, prompt, mask)[0].num_ops == 0


def test_deferred_insert_mounts_inside_already_resident_longer_node():
    cache = cache_engine()
    cpu = cache.cpu_cache_engine
    prompt = sequence(8)
    suffix = seed(cpu, prompt, swa=True)
    original = suffix.swa_host_slot
    swa_lock = cpu.index.inc_lock_ref(suffix)
    slot = cpu._alloc_swa_slot()
    detached = cpu.take(2)
    pending = DeferredCacheInsert(DeviceType.CPU, prompt, detached, 0, 0, 2, swa_slot=slot)
    free_before = cpu.mempool.num_free_blocks
    prefix = cache._commit_deferred_insert(pending)
    assert prefix is suffix.parent and prefix.swa_host_slot == slot
    assert cpu.mempool.num_free_blocks == free_before + 2
    assert suffix.swa_host_slot == original and suffix.swa_lock_ref == 1
    assert prefix.lock_cnt == 1
    cpu.index.dec_lock_ref(suffix, swa_lock)
    assert (prefix.lock_cnt, suffix.lock_cnt) == (0, 0)


@pytest.mark.parametrize("remote_swa_end", [0, 4, 5])
def test_mooncake_cpu_hit_repairs_local_and_exact_remote_swa(remote_swa_end):
    prompt = sequence(8)
    remote = NS(swa_enabled=True, swa_tail_key_exists=Mock(return_value=False))
    remote.match = Mock(return_value=MatchResultAccel(
        num_matched_blocks=remote_swa_end, swa_hit_blocks=remote_swa_end, kv_matched_blocks=4,
        physical_blocks=np.arange(remote_swa_end),
    ))
    cache = cache_engine(remote=remote, mooncake=True)
    cpu = cache.cpu_cache_engine
    boundary = seed(cpu, prompt)
    graph, unmatched, complete, callbacks, _ = put(cache, prompt)
    assert not unmatched.any() and boundary.lock_cnt == 1
    ops = list(graph._op_map.values())
    assert all(op.is_swa for op in ops)
    assert [op.transfer_type for op in ops] == (
        [TransferType.D2H] if remote_swa_end == 4 else [TransferType.D2H, TransferType.H2REMOTE]
    )
    from flexkv.external.mooncake_store_keys import format_hash_key

    expected_tail = format_hash_key(prompt.block_hashes[-1])
    if len(ops) == 2:
        assert ops[1].predecessors == {ops[0].op_id}
        assert ops[1].mooncake_store_swa_block_hashes == [expected_tail]
    if remote_swa_end == 5:
        remote.swa_tail_key_exists.assert_called_once_with(expected_tail)
    slot = ops[0].dst_block_ids[0]
    assert not boundary.has_swa()
    callbacks[ops[0].op_id]()
    assert boundary.swa_host_slot == slot
    if len(ops) == 2:
        assert boundary.swa_lock_ref == 1
        complete.abort()  # A failing remote tail cannot free the repaired CPU slot.
    else:
        complete()
    assert boundary.swa_host_slot == slot and boundary.lock_cnt == boundary.swa_lock_ref == 0
    assert cpu.swa_pool.num_used == 1


@pytest.mark.parametrize("storage", [DeviceType.SSD, DeviceType.REMOTE])
def test_connector_launches_storage_only_graph_and_reaps_true_noop(storage):
    prompt = sequence(8)
    remote = CacheEngine(DeviceType.REMOTE, 32, PAGE, 0) if storage is DeviceType.REMOTE else None
    cache = cache_engine(swa=False, ssd=storage is DeviceType.SSD, remote=remote)
    boundary = seed(cache.cpu_cache_engine, prompt)
    engine = task_engine(cache)
    conn = connector_with_cache(cache, engine)
    # This mapping is unused for storage-only PUTs.
    conn._swa_kv_pool = object()
    conn._kvcache = NS(translate_loc_from_full_to_swa=lambda slots: slots + 100)
    task_id = conn.store_kv("storage", prompt.token_ids, torch.arange(8))
    assert task_id >= 0
    task = engine.tasks[task_id]
    assert task.status is TaskStatus.RUNNING and not task.return_mask.any()
    assert task.slot_mapping.size == 0
    op, = task.graph._op_map.values()
    assert op.transfer_type is (TransferType.H2DISK if storage is DeviceType.SSD else TransferType.H2REMOTE)
    assert boundary.lock_cnt == 1
    engine.transfer_handles[0].submit_batch.assert_called_once_with([task.graph])
    finish_ops(task.graph, task.op_callback_dict)
    engine._mark_completed(task_id)
    engine._release_task(task_id)
    assert boundary.lock_cnt == 0

    assert conn.store_kv("noop", prompt.token_ids, torch.arange(8)) == -1
    assert not engine.tasks and not engine.graph_to_task and not engine._terminal_tasks
    assert boundary.lock_cnt == 0
    engine.transfer_handles[0].submit_batch.assert_called_once()


def test_connector_launches_swa_only_graph_with_real_tail_block():
    cache = cache_engine()
    prompt = sequence(8)
    boundary = seed(cache.cpu_cache_engine, prompt)
    engine = task_engine(cache)
    conn = connector_with_cache(cache, engine)
    task_id = conn.store_kv("repair", prompt.token_ids, torch.arange(8),
                            swa_indices=torch.tensor([20, 21, 40, 41, 60, 61, 80, 81]))
    task = engine.tasks[task_id]
    op, = task.graph._op_map.values()
    assert task.slot_mapping.size == 0 and op.src_block_ids.tolist() == [40]
    finish_ops(task.graph, task.op_callback_dict)
    engine._mark_completed(task_id)
    assert boundary.has_swa() and boundary.lock_cnt == 0


def test_partial_put_abort_preserves_published_slot_and_frees_unpublished_ssd_slot():
    cache = cache_engine(ssd=True)
    cpu, ssd = cache.cpu_cache_engine, cache.ssd_cache_engine
    prompt = sequence(8)
    graph, _, callback, callbacks, _ = put(cache, prompt)
    full, = [op for op in graph._op_map.values() if not op.is_swa and op.transfer_type is TransferType.D2H]
    swa, = [op for op in graph._op_map.values() if op.is_swa and op.transfer_type is TransferType.D2H]
    callbacks[full.op_id]()
    callbacks[swa.op_id]()
    boundary = cpu.match(prompt).last_node
    slot = boundary.swa_host_slot
    assert slot == swa.dst_block_ids[0] and boundary.swa_lock_ref == 1
    callback.abort()
    assert boundary.has_swa() and boundary.lock_cnt == boundary.swa_lock_ref == 0
    assert cpu.swa_pool.num_used == 1
    assert cpu._alloc_swa_slot() != slot
    assert ssd.swa_pool.num_used == 0
    assert cpu._evict_swa_slots(1) == 1
    assert not boundary.has_swa() and cpu.swa_pool.num_used == 1


@pytest.mark.parametrize(("eviction", "expected"), [("full", 0), ("swa", 0), ("suffix", 2)])
def test_prefetch_first_read_recovers_evicted_unpinned_prefix(eviction, expected):
    swa_aware = eviction == "swa"
    cache = cache_engine(swa=swa_aware)
    cpu = cache.cpu_cache_engine
    prompt = sequence(8)
    if eviction == "suffix":
        keep = seed(cpu, sequence(2))
        cpu.lock_node(keep)
    node = seed(cpu, sequence(4), swa=swa_aware)

    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.cache = cache
    planner.block_size, planner.block_bytes = PAGE, 16
    planner.pinned_bytes, planner.max_pinned_bytes, planner.swa_slot_bytes = 0, 1024, 8
    planner.submit_batch = Mock()
    coordinator = PrefetchCoordinator(planner, max_reserved_bytes=1024)
    planner.engine = NS(_prefetch=coordinator)
    metadata = Future()
    context = PrefetchContext(
        prompt.token_ids, None, 0, future=metadata, sequence=prompt,
        swa_aware=swa_aware, min_load_tokens=PAGE,
        checkpoints=(8,) if swa_aware else (),
        confirmed_blocks=2, query_published=True,
    )
    options = PrefetchOptions(chunk_max_blocks=4, swa_aware=swa_aware, min_load_tokens=PAGE)
    handle = coordinator.start(prompt.token_ids, options, query_context=context)
    assert coordinator.tick() == 0
    session = coordinator.sessions[handle]
    assert session.start == session.cursor == session.committed == 4
    assert not context.prefix_pinned

    if swa_aware:
        cpu.lock_node(node)
        assert cpu._evict_swa_slots(1) == 1
        cpu.unlock(node)
        assert cpu.match(sequence(4)).num_ready_matched_blocks == 2
    else:
        blocks, _ = cpu.index.evict(2 if eviction == "full" else 1)
        cpu.recycle(blocks)
        if eviction == "suffix":
            cpu.unlock(keep)
    match = cpu.match

    def match_under_lock(seq):
        assert cache._cache_tree_lock._is_owned()
        return match(seq)

    cpu.match = match_under_lock
    metadata.set_result((prompt, 4))
    assert coordinator.tick() == 1
    chunk, = planner.submit_batch.call_args.args[0]
    assert session.start == session.committed == chunk.begin == expected
    assert chunk.end == session.cursor == 8
    assert context.prefix_pinned and context.reusable_end == expected
    op = chunk.graph._op_map[chunk.op_id]
    assert op.src_block_ids.tolist() == list(range(expected // PAGE, 4))
    np.testing.assert_array_equal(op.mooncake_store_block_hashes, prompt.block_hashes[expected // PAGE:])


def test_rpc_put_match_reports_empty_without_discarding_nonempty_zero_mask_tasks():
    from flexkv.server.client import KVDPClient
    from flexkv.server.request import DP_TASK_SEQUENCE_BITS
    from flexkv.server.server import KVServer

    prompt = sequence(8)
    cache = cache_engine()
    boundary = seed(cache.cpu_cache_engine, prompt)
    engine = task_engine(cache)
    socket = Mock()
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server.client_manager = NS(get_zmq=lambda client_id: socket)
    client = KVDPClient.__new__(KVDPClient)
    client.dp_client_id = 0
    task_id_base = 1 << DP_TASK_SEQUENCE_BITS
    client._get_task_id = Mock(side_effect=[task_id_base + 17, task_id_base + 18])
    def call_rpc(req, op_name):
        assert op_name == "put_match"
        req.client_generation = 1
        server._handle_put_match_request(req)
        return socket.send_pyobj.call_args.args[0]

    client._call_rpc = call_rpc
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = True
    manager.dp_client = client

    task_id, mask = manager.put_match(prompt.token_ids, skip_empty=True)
    assert task_id == task_id_base + 17 and not mask.any()
    graph = engine.tasks[task_id].graph
    finish_ops(graph, engine.tasks[task_id].op_callback_dict)
    engine._mark_completed(task_id)
    engine._release_task(task_id)
    assert boundary.has_swa()

    assert manager.put_match(prompt.token_ids, skip_empty=True)[0] == -1
    assert not engine.tasks and not engine.graph_to_task


def test_rejected_launch_binding_releases_swa_staging_and_cpu_lock():
    cache = cache_engine()
    prompt = sequence(8)
    cpu = cache.cpu_cache_engine
    boundary = seed(cpu, prompt)
    engine = task_engine(cache)
    task_id, mask = engine.put_match(prompt.token_ids, skip_empty=True)
    assert not mask.any() and boundary.lock_cnt == cpu.swa_pool.num_used == 1
    with pytest.raises(ValueError, match="SWA GPU block count mismatch"):
        engine.launch_tasks([task_id], [np.empty(0, dtype=np.int64)], [np.arange(4)])
    assert boundary.lock_cnt == cpu.swa_pool.num_used == 0
    assert not boundary.has_swa() and not engine.tasks and not engine.graph_to_task
    engine.transfer_handles[0].submit_batch.assert_not_called()
