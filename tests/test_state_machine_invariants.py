"""Property-based state-machine invariant tests (Tier 1, pure CPU).

Inspired by Lauren Tan (@poteto) / pstack verification hierarchy: push subtle
concurrency, eviction, memory conservation, and fault-injection invariants down
into fast deterministic CPU state-machine checks that execute on every MR.

Machines covered:
  1. RadixTreeSWAStateMachine: exercises flexkv.cache.radixtree.RadixTreeIndex
     under arbitrary sequences of insert (with prefix splits), set_swa,
     match_prefix (probe vs reuse), lock/unlock, full eviction, SWA eviction,
     and reset — asserting invariants I0-I4, zero Full/SWA leaks, zero
     double-frees, and SWA-LRU doubly-linked list integrity at every step.
  2. MempoolNumaStateMachine: exercises flexkv.cache.mempool.Mempool (single &
     multi-NUMA partitioned) under arbitrary allocate / recycle / reset
     sequences — asserting exact block conservation, zero duplicate live IDs,
     per-region free-count accuracy, and rejection of double-free.
  3. MooncakeBoundedGetAndFaultMachine: exercises MooncakeStoreClient bounded
     batch_get splitting and mooncake_fault_inject determinism & bounds under
     arbitrary key counts, sizes, byte limits, and fault modes.
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Dict, List, Set, Tuple

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixNode, RadixTreeIndex
from flexkv.common.block import SequenceMeta
from flexkv.external.mooncake_fault_inject import (
    inject_mooncake_fault,
    reset_mooncake_fault_rng,
)
from flexkv.external.mooncake_store_utils import MooncakeStoreClient

pytestmark = [pytest.mark.unit, pytest.mark.state_machine]

_CI_STATEFUL_SETTINGS = settings(
    database=None,
    derandomize=True,
    max_examples=35,
    stateful_step_count=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)

_CI_PROP_SETTINGS = settings(
    database=None,
    derandomize=True,
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

TPB = 2


def _seq_from_blocks(blocks: List[int]) -> SequenceMeta:
    tokens: List[int] = []
    for b in blocks:
        tokens.extend([b * 10 + 1, b * 10 + 2])
    return SequenceMeta(np.array(tokens, dtype=np.int64), tokens_per_block=TPB)


class RadixTreeSWAStateMachine(RuleBasedStateMachine):
    """Stateful model-checker for RadixTreeIndex + node-mounted SWA (I0-I4)."""

    @initialize()
    def init_tree(self) -> None:
        self.tree = RadixTreeIndex(tokens_per_block=TPB, max_num_blocks=64)
        self.next_full_block = 0
        self.next_swa_slot = 0
        self.live_full_blocks: Set[int] = set()
        self.live_swa_slots: Set[int] = set()
        # Active paired locks held by model: list of (leaf_node, swa_boundary)
        self.held_locks: List[Tuple[RadixNode, RadixNode | None]] = []
        self.seen_sequences: List[List[int]] = []

    def _walk_nodes(self) -> List[RadixNode]:
        nodes: List[RadixNode] = []
        stack = list(self.tree.root_node.children.values())
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children.values())
        return nodes

    def _drain_freed_swa(self) -> None:
        freed = self.tree.drain_freed_swa_slots()
        for slot in freed:
            assert slot in self.live_swa_slots, f"Double-free or unknown SWA slot {slot}"
            self.live_swa_slots.remove(slot)

    def _drain_pruned_full(self) -> None:
        for arr in self.tree.drain_pruned_blocks():
            for blk in arr.tolist():
                assert blk in self.live_full_blocks, f"Double-free or unknown pruned block {blk}"
                self.live_full_blocks.remove(blk)

    @rule(
        prefix_idx=st.integers(min_value=0, max_value=3),
        tail=st.lists(st.integers(min_value=1, max_value=5), min_size=1, max_size=4),
        mount_swa=st.booleans(),
    )
    def insert_sequence(self, prefix_idx: int, tail: List[int], mount_swa: bool) -> None:
        if self.seen_sequences and prefix_idx < len(self.seen_sequences):
            base = self.seen_sequences[prefix_idx]
            cut = max(1, len(base) // 2)
            seq_blocks = base[:cut] + tail
        else:
            seq_blocks = tail

        meta = _seq_from_blocks(seq_blocks)
        mr = self.tree.match_prefix(meta, update_cache_info=False)
        need = len(seq_blocks) - mr.num_matched_blocks
        if need <= 0:
            return
        phys = np.arange(self.next_full_block, self.next_full_block + need, dtype=np.int64)
        self.next_full_block += need
        node = self.tree.insert(meta, phys, is_ready=True, match_result=mr)
        self._drain_freed_swa()
        self._drain_pruned_full()
        if node is None:
            return
        for blk in phys.tolist():
            assert blk not in self.live_full_blocks
            self.live_full_blocks.add(blk)
        if mount_swa and not node.has_swa():
            slot = self.next_swa_slot
            self.next_swa_slot += 1
            self.tree.set_swa(node, slot=slot)
            self.live_swa_slots.add(slot)
        if len(self.seen_sequences) < 8:
            self.seen_sequences.append(seq_blocks)

    @rule(seq_idx=st.integers(min_value=0, max_value=7), update_cache_info=st.booleans())
    def match_seen(self, seq_idx: int, update_cache_info: bool) -> None:
        if not self.seen_sequences:
            return
        seq_blocks = self.seen_sequences[seq_idx % len(self.seen_sequences)]
        mr = self.tree.match_prefix(_seq_from_blocks(seq_blocks), update_cache_info=update_cache_info)
        # I4: swa_hit_blocks can never exceed ready full matched blocks.
        assert 0 <= mr.swa_hit_blocks <= mr.num_ready_matched_blocks <= mr.num_matched_blocks
        if mr.last_swa_node is not None:
            assert mr.last_swa_node.has_swa()
            assert mr.swa_hit_blocks > 0
        else:
            assert mr.swa_hit_blocks == 0

    @rule(node_idx=st.integers(min_value=0, max_value=15))
    def lock_node(self, node_idx: int) -> None:
        nodes = self._walk_nodes()
        if not nodes:
            return
        target = nodes[node_idx % len(nodes)]
        boundary = self.tree.inc_lock_ref(target)
        self.held_locks.append((target, boundary))

    @precondition(lambda self: bool(self.held_locks))
    @rule(lock_idx=st.integers(min_value=0, max_value=15))
    def unlock_node(self, lock_idx: int) -> None:
        target, boundary = self.held_locks.pop(lock_idx % len(self.held_locks))
        self.tree.dec_lock_ref(target, swa_boundary=boundary)

    @rule(num_blocks=st.integers(min_value=1, max_value=6))
    def evict_full(self, num_blocks: int) -> None:
        evicted, _ = self.tree.evict(num_blocks)
        for blk in evicted.tolist():
            assert blk in self.live_full_blocks, f"Evicted unknown/already-freed full block {blk}"
            self.live_full_blocks.remove(blk)
        self._drain_freed_swa()
        self._drain_pruned_full()

    @rule(num_slots=st.integers(min_value=1, max_value=3))
    def evict_swa(self, num_slots: int) -> None:
        evicted_full, _nfreed = self.tree.evict_swa(num_slots)
        for blk in evicted_full.tolist():
            assert blk in self.live_full_blocks, f"SWA-cascade evicted unknown full block {blk}"
            self.live_full_blocks.remove(blk)
        self._drain_freed_swa()
        self._drain_pruned_full()

    @invariant()
    def check_tree_and_swa_invariants(self) -> None:
        nodes = self._walk_nodes()
        tree_full_blocks: Set[int] = set()
        tree_swa_slots: Set[int] = set()

        for node in nodes:
            # Structural parent/child consistency
            assert node.parent is not None
            assert node.parent.children.get(node.head_hash()) is node
            # I3: full_lock_ref >= swa_lock_ref >= 0
            assert node.lock_cnt >= node.swa_lock_ref >= 0, (
                f"I3 violated: lock_cnt={node.lock_cnt}, swa_lock_ref={node.swa_lock_ref}"
            )
            # I4: tombstone <-> slot consistency
            if node.swa_tombstone:
                assert node.swa_host_slot == -1
                assert not node.on_swa_lru
            else:
                assert node.swa_host_slot >= 0
                assert node.on_swa_lru
                assert node.swa_host_slot not in tree_swa_slots, "Duplicate SWA slot mounted on two nodes"
                tree_swa_slots.add(node.swa_host_slot)

            for blk in node.physical_blocks.tolist():
                assert blk not in tree_full_blocks, f"Duplicate physical block {blk} in two nodes"
                tree_full_blocks.add(blk)

        # Zero leak / zero double-free on both Full and SWA pools
        assert tree_full_blocks == self.live_full_blocks, (
            f"Full block leak/mismatch: tree={len(tree_full_blocks)}, model={len(self.live_full_blocks)}"
        )
        assert tree_swa_slots == self.live_swa_slots, (
            f"SWA slot leak/mismatch: tree={tree_swa_slots}, model={self.live_swa_slots}"
        )

        # SWA-LRU intrusive doubly-linked list structural integrity
        lru_nodes: List[RadixNode] = []
        cur = self.tree._swa_lru_head.swa_lru_next
        seen_ids: Set[int] = set()
        while cur is not self.tree._swa_lru_tail:
            assert cur is not None
            assert id(cur) not in seen_ids, "Cycle detected in SWA-LRU list"
            seen_ids.add(id(cur))
            assert cur.swa_lru_prev is not None and cur.swa_lru_prev.swa_lru_next is cur
            assert cur.swa_lru_next is not None and cur.swa_lru_next.swa_lru_prev is cur
            assert cur.has_swa() and cur.on_swa_lru
            lru_nodes.append(cur)
            cur = cur.swa_lru_next
        assert len(lru_nodes) == len(tree_swa_slots)


RadixTreeSWAStateMachine.TestCase.settings = _CI_STATEFUL_SETTINGS
TestRadixTreeSWAStateMachine = RadixTreeSWAStateMachine.TestCase


class MempoolNumaStateMachine(RuleBasedStateMachine):
    """Stateful conservation checker for single-region & NUMA-partitioned Mempool."""

    @initialize(use_numa=st.booleans())
    def init_pool(self, use_numa: bool) -> None:
        self.total = 48
        if use_numa:
            self.ranges = [(0, 16, 0), (16, 32, 1), (32, 48, 0)]
            self.pool = Mempool(self.total, numa_block_ranges=self.ranges)
        else:
            self.ranges = None
            self.pool = Mempool(self.total)
        self.allocated: Set[int] = set()

    @rule(
        count=st.integers(min_value=0, max_value=12),
        preferred_node=st.sampled_from([None, 0, 1, 2]),
    )
    def allocate(self, count: int, preferred_node: int | None) -> None:
        if count > self.pool.num_free_blocks:
            with pytest.raises(ValueError):
                self.pool.allocate_blocks(count, preferred_node=preferred_node)
            return
        ids = self.pool.allocate_blocks(count, preferred_node=preferred_node)
        assert ids.dtype == np.int64 and ids.ndim == 1
        assert len(ids) == count
        id_set = set(ids.tolist())
        assert len(id_set) == count, "Duplicate block ID returned within single allocation"
        assert id_set.isdisjoint(self.allocated), "Allocator returned an already-live block"
        self.allocated |= id_set

    @precondition(lambda self: bool(self.allocated))
    @rule(frac=st.floats(min_value=0.1, max_value=1.0), seed=st.integers(min_value=0, max_value=100))
    def recycle(self, frac: float, seed: int) -> None:
        live = sorted(self.allocated)
        k = max(1, int(len(live) * frac))
        rng = np.random.default_rng(seed)
        chosen = rng.choice(live, size=k, replace=False).astype(np.int64)
        self.pool.recycle_blocks(chosen)
        for blk in chosen.tolist():
            self.allocated.remove(blk)
        # Double-free must be rejected immediately without corrupting counts
        with pytest.raises(ValueError, match="already free"):
            self.pool.recycle_blocks(chosen[:1])

    @rule()
    def reset_pool(self) -> None:
        self.pool.reset()
        self.allocated.clear()

    @invariant()
    def check_conservation(self) -> None:
        assert self.pool.num_used_blocks == len(self.allocated)
        assert self.pool.num_free_blocks == self.total - len(self.allocated)
        assert self.pool.num_free_blocks + self.pool.num_used_blocks == self.total
        free_from_mask = int(self.pool._free_mask.sum())
        assert free_from_mask == self.pool.num_free_blocks
        for region in self.pool._regions:
            expected = int(self.pool._free_mask[region.start:region.end].sum())
            assert region.num_free == expected


MempoolNumaStateMachine.TestCase.settings = _CI_STATEFUL_SETTINGS
TestMempoolNumaStateMachine = MempoolNumaStateMachine.TestCase


@_CI_PROP_SETTINGS
@given(
    sizes=st.lists(st.integers(min_value=1, max_value=8192), min_size=1, max_size=24),
    extra_budget=st.integers(min_value=0, max_value=65536),
    statuses=st.lists(st.sampled_from(["ok", "short", "zero", "neg"]), min_size=24, max_size=24),
)
def test_mooncake_bounded_get_preserves_order_and_batch_budget(
    sizes: List[int],
    extra_budget: int,
    statuses: List[str],
) -> None:
    """Property check: bounded batch_get splits cleanly, never exceeds budget, and maps results 1:1."""
    page_align = 4096
    per_key_padded = [((s + page_align - 1) // page_align) * page_align + 8192 for s in sizes]
    limit = max(per_key_padded) + extra_budget

    client = MooncakeStoreClient.__new__(MooncakeStoreClient)
    client._is_setup = True
    client._init_pid = os.getpid()
    client._config = SimpleNamespace(max_get_batch_bytes=limit)
    client._get_lock = threading.Lock()
    client._get_closed = False
    client._get_concurrency = 1
    client._get_max_inflight_bytes = 512 * 1024 * 1024
    client._get_executor = None
    client._bw_limit_bps = 0.0

    keys = [f"k{i}" for i in range(len(sizes))]
    ptrs = [1000 + i * 64 for i in range(len(sizes))]
    expected: Dict[str, bool] = {}
    sdk_ret_by_key: Dict[str, int] = {}
    for k, sz, status in zip(keys, sizes, statuses, strict=False):
        if status == "ok":
            sdk_ret_by_key[k] = sz
            expected[k] = True
        elif status == "short":
            sdk_ret_by_key[k] = sz - 1
            expected[k] = False
        elif status == "zero":
            sdk_ret_by_key[k] = 0
            expected[k] = False
        else:
            sdk_ret_by_key[k] = -704
            expected[k] = False

    seen_keys: List[str] = []

    def fake_get(batch_keys, batch_ptrs, batch_sizes):
        batch_padded = sum(((s + page_align - 1) // page_align) * page_align + 8192 for s in batch_sizes)
        assert batch_padded <= limit, f"Batch exceeded limit: {batch_padded} > {limit}"
        seen_keys.extend(batch_keys)
        return [sdk_ret_by_key[k] for k in batch_keys]

    client.zero_copy_get_impl = fake_get
    got = client.batch_get(keys, ptrs, sizes)
    assert seen_keys == keys, "Key order was altered across split batches"
    assert got == [expected[k] for k in keys]


@_CI_PROP_SETTINGS
@given(
    n=st.integers(min_value=1, max_value=32),
    mode=st.sampled_from(["none", "full_fail", "first_ok", "tail_fail", "random"]),
    tail_n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10000),
    op_filter=st.sampled_from(["both", "get", "put"]),
    call_op=st.sampled_from(["get", "put"]),
)
def test_mooncake_fault_injection_determinism_and_contracts(
    n: int,
    mode: str,
    tail_n: int,
    seed: int,
    op_filter: str,
    call_op: str,
) -> None:
    """Property check: fault injection obeys op filter, cardinality, and seed determinism."""
    saved = {k: os.environ.get(k) for k in (
        "FLEXKV_MOONCAKE_FAULT_MODE",
        "FLEXKV_MOONCAKE_FAULT_TAIL_N",
        "FLEXKV_MOONCAKE_FAULT_SEED",
        "FLEXKV_MOONCAKE_FAULT_OP",
        "FLEXKV_MOONCAKE_FAULT_PROB",
        "FLEXKV_MOONCAKE_FAULT_RANDOM_RATIO",
    )}
    try:
        os.environ["FLEXKV_MOONCAKE_FAULT_MODE"] = mode
        os.environ["FLEXKV_MOONCAKE_FAULT_TAIL_N"] = str(tail_n)
        os.environ["FLEXKV_MOONCAKE_FAULT_SEED"] = str(seed)
        os.environ["FLEXKV_MOONCAKE_FAULT_OP"] = op_filter
        os.environ["FLEXKV_MOONCAKE_FAULT_PROB"] = "1.0"
        os.environ["FLEXKV_MOONCAKE_FAULT_RANDOM_RATIO"] = "0.4"

        orig = [True] * n
        reset_mooncake_fault_rng()
        out1 = inject_mooncake_fault(list(orig), call_op)
        reset_mooncake_fault_rng()
        out2 = inject_mooncake_fault(list(orig), call_op)

        assert len(out1) == n
        assert out1 == out2, "Same seed must produce deterministic fault bitmap"

        if mode == "none" or (op_filter != "both" and op_filter != call_op):
            assert out1 == orig
        elif mode == "full_fail":
            assert out1 == [False] * n
        elif mode == "first_ok":
            assert out1 == [True] + [False] * (n - 1)
        elif mode == "tail_fail":
            k = max(1, min(n, tail_n))
            assert out1 == [True] * (n - k) + [False] * k
    finally:
        reset_mooncake_fault_rng()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_metadata_rpc_lane_gc_reentrancy_never_deadlocks(monkeypatch) -> None:
    """Regression: GC calling close_client_bounded_metadata_rpc during lane allocation must not self-deadlock."""
    import flexkv.external.mooncake_store_utils as mc

    other_owner = SimpleNamespace()
    real_lane_cls = mc._ClientMetadataRPCLane
    reentered = False

    def allocating_lane():
        nonlocal reentered
        if not reentered:
            reentered = True
            # Simulate Python cyclic GC running __del__ -> shutdown() on the same thread during allocation.
            mc.close_client_bounded_metadata_rpc(other_owner)
        return real_lane_cls()

    monkeypatch.setattr(mc, "_ClientMetadataRPCLane", allocating_lane)
    owner = SimpleNamespace()
    lane = mc._metadata_rpc_lane(owner)
    assert lane is owner._bounded_rpc_lane
    assert getattr(other_owner, "_bounded_rpc_lane", None) is not None
    assert other_owner._bounded_rpc_lane.closing is True
    mc.close_client_bounded_metadata_rpc(owner)
