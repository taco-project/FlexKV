"""Concurrency tests for completion-time Mooncake PUT publication."""

import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import (
    CacheEngine,
    CacheStrategy,
    GlobalCacheEngine,
)
from flexkv.cache.radixtree import MatchResult
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta
from flexkv.common.config import SWAPoolConfig
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.common.type import MatchResultAccel


pytestmark = pytest.mark.unit


class _MooncakeRemoteStub:
    """Key-addressed remote tier: block ids and radix mutation are no-ops."""

    def __init__(self, kv_hit: int = 0):
        self.kv_hit = kv_hit

    def match(self, sequence_meta):
        hit = min(self.kv_hit, sequence_meta.num_blocks)
        return MatchResultAccel(
            num_ready_matched_blocks=hit,
            num_matched_blocks=hit,
            kv_matched_blocks=hit,
            physical_blocks=np.arange(hit, dtype=np.int64),
            matched_pos="global",
        )

    def take(self, num_required_blocks, protected_node=None, strict=True):
        del protected_node, strict
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, physical_blocks):
        del physical_blocks


def _sequence(tokens):
    return SequenceMeta(
        token_ids=np.asarray(tokens, dtype=np.int64),
        tokens_per_block=1,
    )


def _manager(remote_hit: int = 0, enable_ssd: bool = False, swa_slots: int = 0):
    manager = object.__new__(GlobalCacheEngine)
    manager._cache_tree_lock = threading.RLock()
    manager._metrics_collector = None
    manager.tokens_per_block = 1
    manager.index_accel = False
    manager.use_mooncake_store_backend = True
    manager.enable_kv_sharing = False
    manager.cache_config = SimpleNamespace(
        tokens_per_block=1,
        enable_cpu=True,
        enable_ssd=enable_ssd,
        enable_remote=True,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
        enable_swa_transfer=bool(swa_slots),
    )
    manager.cpu_cache_engine = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=32,
        tokens_per_block=1,
        evict_ratio=0.1,
        swa_config=SWAPoolConfig(enabled=True, num_slots=swa_slots) if swa_slots else None,
    )
    manager.ssd_cache_engine = (
        CacheEngine(
            device_type=DeviceType.SSD,
            num_total_blocks=32,
            tokens_per_block=1,
            evict_ratio=0.1,
        )
        if enable_ssd else None
    )
    manager.remote_cache_engine = _MooncakeRemoteStub(remote_hit)
    manager.cache_engines = {
        DeviceType.CPU: manager.cpu_cache_engine,
        DeviceType.REMOTE: manager.remote_cache_engine,
    }
    if manager.ssd_cache_engine is not None:
        manager.cache_engines[DeviceType.SSD] = manager.ssd_cache_engine
    manager.swa_op_constructor = SWAOpConstructor(manager)
    manager.match_all = lambda sequence_meta, temp_cache_strategy: (
        manager.cpu_cache_engine.match(sequence_meta),
        (manager.ssd_cache_engine.match(sequence_meta)
         if manager.ssd_cache_engine is not None else MatchResult()),
        manager.remote_cache_engine.match(sequence_meta),
    )
    manager._empty_put_return = lambda request_id: pytest.fail(
        f"unexpected empty PUT plan for request {request_id}")
    return manager


def _plan(manager, request_id, sequence, gpu_blocks=None):
    if gpu_blocks is None:
        gpu_blocks = np.arange(sequence.num_blocks, dtype=np.int64) + 100
    return manager._put_impl_global(
        request_id=request_id,
        sequence_meta=sequence,
        block_mask_start=0,
        block_mask_end=sequence.num_blocks,
        gpu_block_ids=np.asarray(gpu_blocks, dtype=np.int64),
        temp_cache_strategy=CacheStrategy(ignore_ssd=True),
        dp_client_id=0,
    )


def _find_op(plan_or_graph, transfer_type, *, is_swa=False):
    graph = getattr(plan_or_graph, "transfer_graph", plan_or_graph)
    return next(
        op for op in graph._op_map.values()
        if op.transfer_type == transfer_type and op.is_swa == is_swa
    )


def _seed_ready(engine, sequence):
    blocks = engine.take(sequence.num_blocks)
    node = engine.insert(sequence, blocks, is_ready=True)
    assert node is not None
    return blocks, node


def _start_put(manager, request_id, sequence, gpu_block_start):
    token_mask = np.ones(sequence.num_blocks, dtype=np.int64)
    slot_mapping = np.arange(
        gpu_block_start,
        gpu_block_start + sequence.num_blocks,
        dtype=np.int64,
    )
    graph, _, callback, _, _ = manager.put(
        request_id=request_id,
        token_ids=sequence.token_ids.copy(),
        token_mask=token_mask,
        slot_mapping=slot_mapping,
        dp_client_id=0,
    )
    return graph, callback


def test_cpu_ssd_duplicate_put_fresh_rematch_recycles_loser_after_split():
    manager = _manager(enable_ssd=True)
    target = _sequence([1, 2, 3, 4])
    existing_branch = _sequence([1, 2, 9])
    cpu_seed, cpu_anchor = _seed_ready(
        manager.cpu_cache_engine, existing_branch)
    ssd_seed, ssd_anchor = _seed_ready(
        manager.ssd_cache_engine, existing_branch)
    initial_cpu_locks = cpu_anchor.lock_cnt
    initial_ssd_locks = ssd_anchor.lock_cnt

    first_graph, first_callback = _start_put(manager, 1, target, 100)
    first_cpu = _find_op(first_graph, TransferType.D2H).dst_block_ids.copy()
    first_ssd = _find_op(
        first_graph, TransferType.H2DISK).dst_block_ids.copy()
    second_graph, second_callback = _start_put(manager, 2, target, 200)
    second_cpu = _find_op(second_graph, TransferType.D2H).dst_block_ids.copy()
    second_ssd = _find_op(
        second_graph, TransferType.H2DISK).dst_block_ids.copy()

    for callback in (first_callback, second_callback):
        locked = callback.keywords["node_to_unlock"]
        assert locked[DeviceType.CPU][0] is cpu_anchor
        assert locked[DeviceType.CPU][1] == 0
        assert locked[DeviceType.SSD][0] is ssd_anchor
        assert locked[DeviceType.SSD][1] == 0
        pending_tiers = {
            pending.device_type
            for pending in callback.keywords["deferred_inserts"]
        }
        assert pending_tiers == {DeviceType.CPU, DeviceType.SSD}
    assert cpu_anchor.lock_cnt == initial_cpu_locks + 2
    assert ssd_anchor.lock_cnt == initial_ssd_locks + 2

    # The second completion owns both tails and splits the pre-existing branch.
    second_callback()
    assert cpu_anchor.size() == 1
    assert ssd_anchor.size() == 1
    assert cpu_anchor.lock_cnt == initial_cpu_locks + 1
    assert ssd_anchor.lock_cnt == initial_ssd_locks + 1

    # The first completion must rematch both trees and recycle both duplicate
    # staging allocations without disturbing the winning path.
    first_callback()
    assert cpu_anchor.lock_cnt == initial_cpu_locks
    assert ssd_anchor.lock_cnt == initial_ssd_locks

    expected_by_tier = (
        (manager.cpu_cache_engine, cpu_seed, first_cpu, second_cpu),
        (manager.ssd_cache_engine, ssd_seed, first_ssd, second_ssd),
    )
    for engine, seed, loser, winner in expected_by_tier:
        target_match = engine.match(target)
        branch_match = engine.match(existing_branch)
        np.testing.assert_array_equal(
            target_match.physical_blocks,
            np.concatenate((seed[:2], winner)),
        )
        np.testing.assert_array_equal(branch_match.physical_blocks, seed)
        assert target_match.num_ready_matched_blocks == target.num_blocks
        assert branch_match.num_ready_matched_blocks == existing_branch.num_blocks
        assert engine.mempool._free_mask[loser].all()
        assert not engine.mempool._free_mask[winner].any()
        assert engine.mempool.num_used_blocks == engine.index.total_cached_blocks()
        assert engine.index.total_unready_blocks() == 0


@pytest.mark.parametrize("finish_second_first", [False, True])
def test_duplicate_puts_publish_one_owner_and_recycle_the_loser(
    finish_second_first,
):
    manager = _manager()
    sequence = _sequence([1, 2, 3])
    first = _plan(manager, 1, sequence)
    second = _plan(manager, 2, sequence)
    first_blocks = first.deferred_inserts[0].physical_blocks.copy()
    second_blocks = second.deferred_inserts[0].physical_blocks.copy()

    assert manager.cpu_cache_engine.index.total_cached_blocks() == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 6

    winner, loser = ((second, first) if finish_second_first
                     else (first, second))
    manager._commit_deferred_insert(winner.deferred_inserts[0])
    manager._commit_deferred_insert(loser.deferred_inserts[0])

    expected = second_blocks if finish_second_first else first_blocks
    duplicate = first_blocks if finish_second_first else second_blocks
    match = manager.cpu_cache_engine.match(sequence)
    np.testing.assert_array_equal(match.physical_blocks, expected)
    assert match.num_ready_matched_blocks == 3
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3
    assert manager.cpu_cache_engine.mempool._free_mask[duplicate].all()
    assert not manager.cpu_cache_engine.mempool._free_mask[expected].any()


@pytest.mark.parametrize("finish_second_first", [False, True])
def test_overlapping_puts_fresh_rematch_and_split_without_leaking(
    finish_second_first,
):
    manager = _manager()
    first_sequence = _sequence([1, 2])
    second_sequence = _sequence([1, 3])
    first = _plan(manager, 1, first_sequence)
    second = _plan(manager, 2, second_sequence)
    first_blocks = first.deferred_inserts[0].physical_blocks.copy()
    second_blocks = second.deferred_inserts[0].physical_blocks.copy()

    ordered = (second, first) if finish_second_first else (first, second)
    for plan in ordered:
        manager._commit_deferred_insert(plan.deferred_inserts[0])

    first_match = manager.cpu_cache_engine.match(first_sequence)
    second_match = manager.cpu_cache_engine.match(second_sequence)
    expected_shared = second_blocks[0] if finish_second_first else first_blocks[0]
    assert first_match.physical_blocks.tolist() == [
        expected_shared, first_blocks[1]]
    assert second_match.physical_blocks.tolist() == [
        expected_shared, second_blocks[1]]
    assert manager.cpu_cache_engine.index.total_cached_blocks() == 3
    assert manager.cpu_cache_engine.index.total_unready_blocks() == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 3


def test_put_never_uses_an_unready_local_prefix_as_mooncake_source():
    manager = _manager()
    sequence = _sequence([1, 2, 3])
    unready = manager.cpu_cache_engine.take(1)
    manager.cpu_cache_engine.insert(
        sequence, unready, num_insert_blocks=1, is_ready=False)

    plan = _plan(manager, 1, sequence)
    d2h = _find_op(plan, TransferType.D2H)
    h2remote = _find_op(plan, TransferType.H2REMOTE)

    # All three blocks come from this request's GPU data. The pre-existing
    # unready block must not appear in the upload source.
    assert len(d2h.dst_block_ids) == 3
    np.testing.assert_array_equal(h2remote.src_block_ids, d2h.dst_block_ids)
    assert int(unready[0]) not in set(h2remote.src_block_ids.tolist())
    assert manager.cpu_cache_engine.index.total_cached_blocks() == 1


def test_ready_cpu_hit_retries_a_missing_mooncake_upload_without_d2h():
    manager = _manager(remote_hit=0)
    sequence = _sequence([1, 2, 3])
    initial = _plan(manager, 1, sequence)
    manager._commit_deferred_insert(initial.deferred_inserts[0])
    cached = manager.cpu_cache_engine.match(sequence).physical_blocks.copy()

    retry = _plan(manager, 2, sequence)
    op_types = {
        op.transfer_type for op in retry.transfer_graph._op_map.values()
    }
    assert TransferType.D2H not in op_types
    assert TransferType.H2REMOTE in op_types
    np.testing.assert_array_equal(
        _find_op(retry, TransferType.H2REMOTE).src_block_ids,
        cached,
    )
    assert retry.deferred_inserts == []
    assert retry.node_to_unlock[DeviceType.CPU][1] == 0


def test_duplicate_put_recycles_its_swa_slot_without_replacing_the_winner():
    manager = _manager()
    sequence = _sequence([1, 2])
    engine = manager.cpu_cache_engine
    freed_slots = []
    engine.swa_pool = SimpleNamespace(
        free=lambda slot: freed_slots.append(int(slot)))

    first = _plan(manager, 1, sequence).deferred_inserts[0]
    second = _plan(manager, 2, sequence).deferred_inserts[0]
    first = replace(first, swa_slot=7)
    second = replace(second, swa_slot=8)

    winner = manager._commit_deferred_insert(first)
    manager._commit_deferred_insert(second)

    assert winner.has_swa()
    assert winner.swa_host_slot == 7
    assert freed_slots == [8]


def test_p2p_publication_happens_once_for_the_inserted_ready_node():
    manager = _manager()
    sequence = _sequence([1, 2])
    engine = manager.cpu_cache_engine
    engine.local_index = SimpleNamespace(insert_and_publish=Mock())

    first = _plan(manager, 1, sequence).deferred_inserts[0]
    second = _plan(manager, 2, sequence).deferred_inserts[0]
    first = replace(first, publish_to_peer=True)
    second = replace(second, publish_to_peer=True)

    inserted = manager._commit_deferred_insert(first)
    manager._commit_deferred_insert(second)

    engine.local_index.insert_and_publish.assert_called_once_with(inserted)
    assert engine.match(sequence).num_ready_matched_blocks == 2


def test_full_cpu_hit_swa_source_fence_excludes_full_storage_tail():
    from flexkv.common.transfer import TransferOp

    manager = _manager()
    sequence = _sequence([1, 2, 3])
    initial = _plan(manager, 1, sequence)
    manager._commit_deferred_insert(initial.deferred_inserts[0])
    manager.cpu_cache_engine._alloc_swa_slot = Mock(return_value=7)

    def swa_chain(graph, **kwargs):
        del kwargs
        d2h = TransferOp(
            graph_id=graph.graph_id, transfer_type=TransferType.D2H,
            src_block_ids=np.array([0], dtype=np.int64),
            dst_block_ids=np.array([7], dtype=np.int64), is_swa=True,
        )
        remote = TransferOp(
            graph_id=graph.graph_id, transfer_type=TransferType.H2REMOTE,
            src_block_ids=np.array([7], dtype=np.int64),
            dst_block_ids=np.array([0], dtype=np.int64), is_swa=True,
        )
        graph.add_transfer_op(d2h)
        graph.add_transfer_op(remote)
        graph.add_dependency(remote.op_id, d2h.op_id)
        return SimpleNamespace(d2h_id=d2h.op_id, h2disk_id=None, h2remote_id=remote.op_id)

    manager.swa_op_constructor = SimpleNamespace(enabled=True, build_put_chain=swa_chain)
    retry = _plan(manager, 2, sequence)
    readers = [op for op in retry.transfer_graph._op_map.values()
               if op.transfer_type == TransferType.D2H]
    assert len(readers) == 1 and readers[0].is_swa
    assert retry.finished_ops_ids == [readers[0].op_id]
    assert _find_op(retry, TransferType.H2REMOTE).op_id not in retry.finished_ops_ids


def test_mooncake_put_repairs_missing_remote_swa_when_full_kv_already_exists():
    from flexkv.common.transfer import TransferOp

    manager = _manager(remote_hit=3)
    manager.remote_cache_engine.swa_enabled = True
    sequence = _sequence([1, 2, 3])
    manager.cpu_cache_engine._alloc_swa_slot = Mock(return_value=5)
    recorded_tail_hashes = []

    def swa_chain(graph, **kwargs):
        recorded_tail_hashes.append(kwargs.get("mooncake_tail_hashes"))
        d2h = TransferOp(
            graph_id=graph.graph_id,
            transfer_type=TransferType.D2H,
            src_block_ids=np.array([0], dtype=np.int64),
            dst_block_ids=np.array([5], dtype=np.int64),
            is_swa=True,
        )
        remote = None
        if kwargs.get("mooncake_tail_hashes"):
            remote = TransferOp(
                graph_id=graph.graph_id,
                transfer_type=TransferType.H2REMOTE,
                src_block_ids=np.array([5], dtype=np.int64),
                dst_block_ids=np.array([0], dtype=np.int64),
                is_swa=True,
            )
            graph.add_transfer_op(d2h)
            graph.add_transfer_op(remote)
            graph.add_dependency(remote.op_id, d2h.op_id)
        else:
            graph.add_transfer_op(d2h)
        return SimpleNamespace(
            d2h_id=d2h.op_id,
            h2disk_id=None,
            h2remote_id=remote.op_id if remote is not None else None,
        )

    manager.swa_op_constructor = SimpleNamespace(enabled=True, build_put_chain=swa_chain)

    from flexkv.external.mooncake_store_keys import format_hash_key

    # Case 1: Remote has FULL KV (kv_matched_blocks=3) but lacks SWA (swa_hit_blocks=0).
    plan = _plan(manager, 1, sequence)
    assert recorded_tail_hashes[-1] == [format_hash_key(sequence.block_hashes[2])]
    swa_h2remote = [
        op
        for op in plan.transfer_graph._op_map.values()
        if op.transfer_type == TransferType.H2REMOTE and op.is_swa
    ]
    assert len(swa_h2remote) == 1

    # Case 2: Remote already has both FULL KV and SWA at requested_end=3 -> no duplicate SWA write.
    manager2 = _manager(remote_hit=3)
    manager2.remote_cache_engine.swa_enabled = True
    orig_match = manager2.remote_cache_engine.match
    manager2.remote_cache_engine.match = lambda meta: replace(
        orig_match(meta), swa_hit_blocks=3
    )
    manager2.cpu_cache_engine._alloc_swa_slot = Mock(return_value=6)
    manager2.swa_op_constructor = SimpleNamespace(enabled=True, build_put_chain=swa_chain)
    _plan(manager2, 2, sequence)
    assert recorded_tail_hashes[-1] is None


@pytest.mark.parametrize("abort_tail", [False, True])
def test_d2h_publishes_full_and_keeps_each_storage_source_until_drain(abort_tail):
    manager = _manager()
    engine = manager.cpu_cache_engine
    prefix = _sequence([1, 2])
    branch = _sequence([1, 3])

    def start(task, seq):
        graph, _, handle, callbacks, _ = manager.put(
            task, seq.token_ids.copy(), None, np.array([11, 12]), 0)
        d2h = _find_op(graph, TransferType.D2H)
        remote = _find_op(graph, TransferType.H2REMOTE)
        assert np.array_equal(d2h.dst_block_ids, remote.src_block_ids)
        return handle, callbacks[d2h.op_id], d2h.dst_block_ids.copy()

    one, publish_one, first = start(1, prefix)
    two, publish_two, second = start(2, branch)
    assert engine.match(branch).num_ready_matched_blocks == 0
    publish_one()
    publish_two()
    publish_two()  # Duplicate completion cannot republish or move a pin.
    match = engine.match(branch)
    assert match.num_ready_matched_blocks == 2
    np.testing.assert_array_equal(match.physical_blocks, [first[0], second[1]])
    assert match.last_ready_node.lock_cnt > 0
    # H2REMOTE for the second PUT reads its original first page even though
    # the tree exposes the winner's first page. Both remain allocated.
    assert not engine.mempool._free_mask[np.concatenate((first, second))].any()
    one()
    (two.abort if abort_tail else two)()
    publish_two()
    assert engine.mempool._free_mask[second[0]]
    assert engine.mempool.num_used_blocks == 3
    assert engine.match(branch).last_ready_node.lock_cnt == 0
    assert engine.match(branch).num_ready_matched_blocks == 2
    assert manager._inflight_mooncake_put_ops == 0


def test_d2h_after_unlaunched_abort_does_not_publish_recycled_blocks():
    manager = _manager()
    seq = _sequence([1, 2])
    graph, _, handle, callbacks, _ = manager.put(
        1, seq.token_ids, None, np.array([11, 12]), 0)
    d2h = _find_op(graph, TransferType.D2H)
    handle.abort()
    callbacks[d2h.op_id]()
    assert manager.cpu_cache_engine.match(seq).num_matched_blocks == 0
    assert manager.cpu_cache_engine.mempool.num_used_blocks == 0


def test_full_ready_before_swa_tail_and_no_duplicate_peer_publication():
    manager = _manager()
    engine = manager.cpu_cache_engine
    engine.local_index = SimpleNamespace(insert_and_publish=Mock())
    seq = _sequence([1, 2])
    pending = replace(_plan(manager, 1, seq).deferred_inserts[0],
                      swa_slot=7, publish_to_peer=True)
    freed = []
    engine.swa_pool = SimpleNamespace(free=freed.append)
    inserts, locks, detached = [pending], {}, {}
    manager._publish_local_put(pending, inserts, locks, detached, 0)
    node = engine.match(seq).last_ready_node
    assert node.lock_cnt > 0 and not node.has_swa()
    assert freed == []
    assert inserts[0].physical_blocks.size == 0
    manager._transfer_callback(locks, detached, inserts, is_put=True)
    assert node.has_swa() and node.swa_host_slot == 7
    assert node.lock_cnt == 0 and freed == []
    engine.local_index.insert_and_publish.assert_called_once_with(node)


@pytest.mark.parametrize("swa_first", [False, True])
@pytest.mark.parametrize("abort_tail", [False, True])
def test_local_put_is_joint_readable_before_storage_tail_drains(swa_first, abort_tail):
    manager = _manager(swa_slots=1)
    engine = manager.cpu_cache_engine
    sequence = _sequence([1, 2, 3])
    graph, _, handle, callbacks, _ = manager.put(
        1, sequence.token_ids, None, np.array([11, 12, 13]), 0,
    )
    full = callbacks[_find_op(graph, TransferType.D2H).op_id]
    swa = callbacks[_find_op(graph, TransferType.D2H, is_swa=True).op_id]
    storage = _find_op(graph, TransferType.H2REMOTE, is_swa=True)
    first, second = (swa, full) if swa_first else (full, swa)

    first()
    match = engine.match(sequence)
    assert match.swa_hit_blocks == 0
    assert match.num_ready_matched_blocks == (0 if swa_first else 3)

    second()
    match = engine.match(sequence)
    assert match.num_ready_matched_blocks == match.swa_hit_blocks == 3
    node = match.last_ready_node
    assert node.swa_host_slot == storage.src_block_ids[0]
    assert node.lock_cnt > 0 and node.swa_lock_ref == 1
    assert engine._evict_swa_slots(1) == 0
    assert engine.swa_pool.num_free == 0

    (handle.abort if abort_tail else handle)()
    match = engine.match(sequence)
    assert match.num_ready_matched_blocks == match.swa_hit_blocks == 3
    assert node.lock_cnt == node.swa_lock_ref == 0
    assert engine._evict_swa_slots(1) == 1
    assert engine.swa_pool.num_free == 1


def test_duplicate_local_swa_put_keeps_losing_storage_source_until_abort():
    manager = _manager(swa_slots=2)
    engine = manager.cpu_cache_engine
    sequence = _sequence([1, 2, 3])
    first = manager.put(1, sequence.token_ids, None, np.array([11, 12, 13]), 0)
    second = manager.put(2, sequence.token_ids, None, np.array([21, 22, 23]), 0)

    for graph, _, _, callbacks, _ in (first, second):
        callbacks[_find_op(graph, TransferType.D2H).op_id]()
        callbacks[_find_op(graph, TransferType.D2H, is_swa=True).op_id]()

    slot = _find_op(first[0], TransferType.H2REMOTE, is_swa=True).src_block_ids[0]
    node = engine.match(sequence).last_ready_node
    assert node.swa_host_slot == slot
    assert node.swa_lock_ref == 1
    assert engine.swa_pool.num_free == 0

    second[2].abort()
    assert engine.swa_pool.num_free == 1
    assert engine.match(sequence).swa_hit_blocks == 3
    first[2]()
    assert node.swa_lock_ref == 0


@pytest.mark.parametrize("fault_target", ["lock_node", "set_ready"])
def test_early_local_put_failure_protects_h2remote_source_and_reclaims_capacity(
    monkeypatch,
    fault_target,
):
    manager = _manager()
    manager._mooncake_max_inflight_put_cpu_ratio = 1.0
    manager.cpu_cache_engine = CacheEngine(
        device_type=DeviceType.CPU,
        num_total_blocks=2,
        tokens_per_block=1,
        evict_ratio=1.0,
    )
    manager.cache_engines[DeviceType.CPU] = manager.cpu_cache_engine
    engine = manager.cpu_cache_engine

    seq = _sequence([1, 2])
    graph, _, handle, callbacks, _ = manager.put(
        1, seq.token_ids.copy(), None, np.array([11, 12]), 0
    )
    d2h = _find_op(graph, TransferType.D2H)
    remote = _find_op(graph, TransferType.H2REMOTE)
    source_pages = remote.src_block_ids.copy()
    np.testing.assert_array_equal(d2h.dst_block_ids, source_pages)

    def fail_op(*_args, **_kwargs):
        raise RuntimeError(f"injected {fault_target} failure")

    monkeypatch.setattr(engine, fault_target, fail_op)
    callbacks[d2h.op_id]()

    # While H2REMOTE is still active, source pages [0, 1] must stay allocated
    # and cannot be handed out by an ordinary cache allocation, while the failed
    # unready leaf has already been rolled back off the tree.
    assert engine.index.total_unready_blocks() == 0
    assert engine.match(seq).num_matched_blocks == 0
    reallocated = engine.take(2, strict=False)
    assert set(reallocated.tolist()).isdisjoint(set(source_pages.tolist()))
    assert not engine.mempool._free_mask[source_pages].any()

    # Once the transfer graph drains, the deferred source pages return to L2.
    handle()
    assert engine.index.total_unready_blocks() == 0
    assert engine.mempool._free_mask[source_pages].all()
    assert len(engine.take(2)) == 2


@pytest.mark.parametrize(
    ("fault_target", "early_publish"),
    [
        ("lock_node", True),
        ("set_ready", True),
        ("set_ready", False),
    ],
)
def test_repeated_publish_failures_reclaim_full_l2_pool_capacity(
    monkeypatch,
    fault_target,
    early_publish,
):
    manager = _manager()
    engine = manager.cpu_cache_engine
    assert engine.mempool.num_total_blocks == 32

    def fail_op(*_args, **_kwargs):
        raise RuntimeError(f"injected {fault_target} failure")

    monkeypatch.setattr(engine, fault_target, fail_op)

    for idx in range(8):
        seq = _sequence([100 + idx * 2, 101 + idx * 2])
        graph, _, handle, callbacks, _ = manager.put(
            idx + 1,
            seq.token_ids.copy(),
            None,
            np.array([10 + idx * 2, 11 + idx * 2]),
            0,
        )
        d2h = _find_op(graph, TransferType.D2H)
        if early_publish:
            callbacks[d2h.op_id]()
        else:
            # Skip early D2H publish to exercise graph-end _commit_deferred_insert.
            pass
        handle()

    assert engine.index.total_unready_blocks() == 0
    assert engine.index.total_cached_blocks() == 0
    assert engine.mempool.num_free_blocks == 32
    allocated = engine.take(32)
    assert len(allocated) == 32
