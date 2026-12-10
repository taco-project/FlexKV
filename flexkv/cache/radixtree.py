# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Python RadixTreeIndex with node-mounted SWA (mirror of csrc/radix_tree.cpp).

SWA (sliding-window-attention) KV snapshots are mounted directly on the Full-KV
radix nodes (hicache / sglang swa_radix_cache.py style) rather than living in a
separate hash-keyed index. This unifies SWA and Full eviction so the two pools
never drift apart (which would erode the reusable prefix computed as
``usable = min(full_hit, swa_hit)``).

Core invariants (enforced here):
* I0: each node holds at most one SWA, at its LAST page (its trailing window).
      Splitting a node keeps the SWA on the half that still owns the original
      last page (the suffix half).
* I1: SWA subset of Full. Freeing a node's Full KV always frees its SWA slot.
* I2: every leaf must have SWA unless its Full is locked (a leaf that lost its
      SWA and is not full-locked is meaningless and gets deleted).
* I3: full_lock_ref (== node.lock_cnt here) >= swa_lock_ref always.
* I4: a non-tombstone node is homogeneous (whole node SWA-mapped, or tombstone).

This module is the non-accel mirror; DSv4 uses the C++ CRadixTreeIndex. Kept
method-for-method equivalent so the pure-Python path can be unit-tested without
torch/GPU (see tests/test_swa_node_mount.py).
"""
import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.hash_utils import HashType, Hasher, hash_row_to_int
from flexkv.common.transfer import DeviceType


@dataclass
class MatchResult:
    num_ready_matched_blocks: int = 0
    num_matched_blocks: int = 0
    matched_pos: str = "local"
    last_ready_node: Optional['RadixNode'] = None
    last_node: Optional['RadixNode'] = None
    last_node_matched_length: int = 0
    physical_blocks: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    # ===== SWA (node-mounted) =====
    # Deepest fully-matched, ready node that carries a live SWA slot, and the
    # ready-prefix block count ending at that node. This is the SWA hit: the
    # longest reusable trailing-SWA prefix (one forward pass, no backtracking).
    last_swa_node: Optional['RadixNode'] = None
    swa_hit_blocks: int = 0
    last_mamba_node: Optional['RadixNode'] = None
    mamba_hit_blocks: int = 0

    def __post_init__(self) -> None:
        assert self.physical_blocks.ndim == 1
        assert self.physical_blocks.dtype == np.int64

    def is_empty(self) -> bool:
        return self.num_matched_blocks == 0

@dataclass
class RadixNode:
    block_hashes: np.ndarray
    physical_blocks: np.ndarray

    is_ready: bool
    lock_cnt: int          # Full-KV lock ref (== sglang full_lock_ref)
    grace_time: float
    hit_count: int = 0
    creation_time: float = 0.0
    last_access_time: float = 0.0

    parent: Optional['RadixNode'] = None
    children: Dict[Optional[HashType], 'RadixNode'] = field(default_factory=dict)

    # ===== SWA (node-mounted) state — mirrors CRadixNode =====
    swa_host_slot: int = -1            # CPU SWA host-pool slot id (-1 = no SWA)
    swa_tombstone: bool = True         # True = no live SWA on this node
    swa_lock_ref: int = 0              # SWA lock ref (invariant: <= lock_cnt)
    swa_last_access_time: float = 0.0  # SWA-LRU timestamp
    # intrusive SWA-LRU doubly-linked list pointers (independent of full LRU)
    swa_lru_prev: Optional['RadixNode'] = None
    swa_lru_next: Optional['RadixNode'] = None
    on_swa_lru: bool = False
    mamba_host_slot: int = -1
    mamba_tombstone: bool = True
    mamba_lock_ref: int = 0
    mamba_last_access_time: float = 0.0
    mamba_lru_prev: Optional['RadixNode'] = None
    mamba_lru_next: Optional['RadixNode'] = None
    on_mamba_lru: bool = False
    _path_lock_cnt: int = field(default=0, init=False)
    _split_prefix: bool = field(default=False, init=False)
    _aborted: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.block_hashes.ndim == 1 and self.block_hashes.size == 0:
            self.block_hashes = np.empty((0, 2), dtype=np.uint64)
        assert self.block_hashes.ndim in (1, 2)
        assert self.physical_blocks.ndim == 1
        assert len(self.block_hashes) == self.physical_blocks.size

    def __lt__(self, other: 'RadixNode') -> bool:
        return self.grace_time < other.grace_time

    def size(self) -> int:
        return len(self.block_hashes)

    def head_hash(self) -> HashType:
        return HashType(hash_row_to_int(self.block_hashes[0])) if self.size() > 0 else HashType(0)

    def num_children(self) -> int:
        return len(self.children)

    def is_leaf(self) -> bool:
        return self.num_children() == 0

    def is_root(self) -> bool:
        return self.parent is None

    def evictable(self) -> bool:
        return not self.is_root() and self.is_leaf() and not self.in_use()

    def in_use(self) -> bool:
        # A node is in use (not full-evictable) if its Full KV is locked, its SWA
        # is locked (I3: swa_lock_ref>0 implies it must stay), or it is an active
        # (non-aborted) unready node.
        assert 0 <= self._path_lock_cnt <= self.lock_cnt
        return (
            self.lock_cnt > 0
            or self.swa_lock_ref > 0
            or self.mamba_lock_ref > 0
            or (not self.is_ready and not self._aborted)
        )

    def has_swa(self) -> bool:
        """True iff this node carries a live (non-tombstone) SWA slot."""
        return (not self.swa_tombstone) and self.swa_host_slot >= 0

    def inc_swa_lock_ref(self) -> None:
        """Pin the SWA against eviction (mirror of CRadixNode.inc_swa_lock_ref)."""
        self.swa_lock_ref += 1

    def dec_swa_lock_ref(self) -> None:
        """Release one SWA eviction pin (mirror of CRadixNode.dec_swa_lock_ref).

        Keeps the SWA slot cached (unlike dec_swa_lock_only, which frees a leaf's
        SWA); used to drop a load-time pin once the SWA H2D has read the slot."""
        assert self.swa_lock_ref > 0
        self.swa_lock_ref -= 1

    def lock(self) -> None:
        assert 0 <= self._path_lock_cnt <= self.lock_cnt
        self.lock_cnt += 1

    def unlock(self) -> None:
        assert 0 <= self._path_lock_cnt < self.lock_cnt
        self.lock_cnt -= 1

    def split(self, prefix_length: int) -> 'RadixNode':
        assert prefix_length < self.size()
        assert prefix_length > 0
        assert self.parent is not None
        assert 0 <= self._path_lock_cnt <= self.lock_cnt
        # new_node is the PREFIX half and becomes parent of self; self becomes
        # the SUFFIX half. SWA (I0) lives on the node's LAST page, which after the
        # split still belongs to self (the suffix). So SWA stays on self and
        # new_node has no SWA (default tombstone / slot=-1). This is the crux of
        # the node-mount design: split must PRESERVE the SWA, not free it.
        new_node = RadixNode(
            block_hashes=self.block_hashes[:prefix_length],
            physical_blocks=self.physical_blocks[:prefix_length],
            is_ready=self.is_ready,
            lock_cnt=self._path_lock_cnt,
            grace_time=self.grace_time,
            hit_count=self.hit_count,
            creation_time=self.creation_time,
            last_access_time=self.last_access_time,
        )
        # Only locks released by an ancestor walk also cover the new parent.
        new_node._path_lock_cnt = self._path_lock_cnt
        if not self.is_ready:
            new_node._split_prefix = True
            new_node._aborted = self._aborted
        # new_node (prefix) inherits NO SWA — its trailing page is an interior
        # page of the original node, which never carried a window.
        assert new_node.swa_host_slot == -1 and new_node.swa_tombstone
        self.block_hashes = self.block_hashes[prefix_length:]
        self.physical_blocks = self.physical_blocks[prefix_length:]

        self.parent.children[new_node.head_hash()] = new_node
        new_node.parent = self.parent
        self.parent = new_node
        new_node.children[self.head_hash()] = self
        # self keeps its SWA and its SWA-LRU membership unchanged (its last page
        # is unchanged), so no SWA-LRU surgery is needed here.
        return new_node

    def shrink(self, length: int) -> Tuple[np.ndarray, np.ndarray]:
        assert length < self.size()
        assert length > 0
        assert self.is_leaf()
        assert self.is_ready and not self.in_use()
        remaining_length = self.size() - length
        physical_blocks = self.physical_blocks[remaining_length:]
        evicted_block_hashes = self.block_hashes[remaining_length:]
        self.block_hashes = self.block_hashes[:remaining_length]
        self.physical_blocks = self.physical_blocks[:remaining_length]
        return physical_blocks, evicted_block_hashes

    def has_mamba(self) -> bool:
        return not self.mamba_tombstone and self.mamba_host_slot >= 0

    def inc_mamba_lock_ref(self) -> None:
        self.mamba_lock_ref += 1

    def dec_mamba_lock_ref(self) -> None:
        assert self.mamba_lock_ref > 0
        self.mamba_lock_ref -= 1

    def merge_child(self) -> None:
        assert self.num_children() == 1
        child = list(self.children.values())[0]
        assert self.is_ready and not self.in_use()
        assert child.is_leaf() and child.is_ready and not child.in_use()
        self.block_hashes = np.concatenate([self.block_hashes, child.block_hashes])
        self.physical_blocks = np.concatenate([self.physical_blocks, child.physical_blocks])
        self.grace_time = max(self.grace_time, child.grace_time)
        self.last_access_time = max(self.last_access_time, child.last_access_time)
        self.creation_time = min(self.creation_time, child.creation_time)
        self.hit_count = max(self.hit_count, child.hit_count)
        self.children.clear()
        # NOTE: SWA handoff (I0) is done by RadixTreeIndex.merge_child, which owns
        # freed_swa_slots + the SWA-LRU (this node has no back-ref to the tree).

class RadixTreeIndex:
    def __init__(self, tokens_per_block: int, max_num_blocks: int = 1000000,
                 hit_reward_seconds: int = 0, eviction_policy: str = "lru",
                 protected_threshold: int = 2):
        self.root_node: RadixNode = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                              physical_blocks=np.array([], dtype=np.int64),
                                              is_ready=True,
                                              lock_cnt=0,
                                              grace_time=time.time())

        self.tokens_per_block = tokens_per_block

        self.leaf_nodes: Dict[HashType, RadixNode] = {}

        self.max_num_blocks = max_num_blocks

        self.hit_reward_seconds = hit_reward_seconds
        self.eviction_policy = eviction_policy
        self.protected_threshold = protected_threshold

        # ===== SWA-only LRU (intrusive doubly-linked list w/ sentinels) =====
        # head side = MRU, tail side = LRU. Nodes carrying a live SWA slot are on
        # this list; SWA-only eviction walks from the tail. Independent of the
        # Full-KV leaf_nodes / eviction so SWA can be reclaimed without touching
        # Full KV (multi-turn dialogue: evict interior-prefix SWA first).
        self._swa_lru_head = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                       physical_blocks=np.array([], dtype=np.int64),
                                       is_ready=True, lock_cnt=0, grace_time=0.0)
        self._swa_lru_tail = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                       physical_blocks=np.array([], dtype=np.int64),
                                       is_ready=True, lock_cnt=0, grace_time=0.0)
        self._swa_lru_head.swa_lru_next = self._swa_lru_tail
        self._swa_lru_tail.swa_lru_prev = self._swa_lru_head
        self._mamba_lru_head = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                       physical_blocks=np.array([], dtype=np.int64),
                                       is_ready=True, lock_cnt=0, grace_time=0.0)
        self._mamba_lru_tail = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                       physical_blocks=np.array([], dtype=np.int64),
                                       is_ready=True, lock_cnt=0, grace_time=0.0)
        self._mamba_lru_head.mamba_lru_next = self._mamba_lru_tail
        self._mamba_lru_tail.mamba_lru_prev = self._mamba_lru_head
        # SWA slots freed by structural changes (split / merge / evict / evict_swa),
        # drained by the cache engine to return them to the SWA host pool.
        self._freed_swa_slots: List[int] = []
        self._freed_mamba_slots: List[int] = []
        # True once any SWA slot has been mounted (set from set_swa). Gates the I2
        # tombstone-leaf cascade in the always-running full-KV evict(): a node's
        # swa_tombstone DEFAULTS to True, so in a non-SWA deployment EVERY leaf is
        # a tombstone and an unconditional cascade would over-evict valid
        # ancestors. evict_swa() needs no gate (it only runs when SWA is enabled).
        self._swa_enabled: bool = False
        self._mamba_enabled: bool = False
        self._aborted_node_count: int = 0
        self._pruned_blocks: List[np.ndarray] = []

    def reset(self) -> None:
        self.root_node = RadixNode(block_hashes=np.array([], dtype=np.int64),
                                   physical_blocks=np.array([], dtype=np.int64),
                                   is_ready=True,
                                   lock_cnt=0,
                                   grace_time=time.time())
        self.leaf_nodes.clear()
        self._swa_lru_head.swa_lru_next = self._swa_lru_tail
        self._swa_lru_tail.swa_lru_prev = self._swa_lru_head
        self._freed_swa_slots.clear()
        self._mamba_lru_head.mamba_lru_next = self._mamba_lru_tail
        self._mamba_lru_tail.mamba_lru_prev = self._mamba_lru_head
        self._freed_mamba_slots.clear()
        self._pruned_blocks.clear()
        self._aborted_node_count = 0
        # keep _swa_enabled sticky across reset (mirrors C++: the pool geometry /
        # SWA usage is a deployment property, not per-tree-generation state)

    def is_empty(self) -> bool:
        return len(self.leaf_nodes) == 0

    # ===== SWA-LRU intrusive list helpers =================================

    def _swa_lru_add_mru(self, node: RadixNode) -> None:
        """Insert (or move) ``node`` at the MRU side (right after head)."""
        if node.on_swa_lru:
            self._swa_lru_remove(node)
        nxt = self._swa_lru_head.swa_lru_next
        node.swa_lru_prev = self._swa_lru_head
        node.swa_lru_next = nxt
        self._swa_lru_head.swa_lru_next = node
        nxt.swa_lru_prev = node
        node.on_swa_lru = True

    def _swa_lru_remove(self, node: RadixNode) -> None:
        if not node.on_swa_lru:
            return
        node.swa_lru_prev.swa_lru_next = node.swa_lru_next
        node.swa_lru_next.swa_lru_prev = node.swa_lru_prev
        node.swa_lru_prev = None
        node.swa_lru_next = None
        node.on_swa_lru = False

    def _swa_lru_get_lru_unlocked(self) -> Optional[RadixNode]:
        """Least-recently-used SWA node with swa_lock_ref == 0 (not just leaves)."""
        x = self._swa_lru_tail.swa_lru_prev
        while x is not self._swa_lru_head and x.swa_lock_ref > 0:
            x = x.swa_lru_prev
        return x if x is not self._swa_lru_head else None

    def record_freed_swa_slot(self, node: RadixNode) -> None:
        """Release a node's SWA slot (if any) and clear its SWA state.

        Called from every path that deletes or invalidates a node's trailing
        page (split / merge / evict / evict_swa) so the slot is never leaked and
        the SWA-subset-of-Full invariant (I1) holds. The slot is buffered in
        ``_freed_swa_slots`` for the cache engine to drain back to the host pool.
        """
        if node.swa_host_slot >= 0:
            self._freed_swa_slots.append(node.swa_host_slot)
        node.swa_host_slot = -1
        node.swa_tombstone = True
        self._swa_lru_remove(node)

    def drain_freed_swa_slots(self) -> List[int]:
        """Return and clear SWA slots freed since the last call (engine → pool)."""
        out = self._freed_swa_slots
        self._freed_swa_slots = []
        return out

    def set_swa(self, node: RadixNode, slot: int) -> None:
        """Mount an SWA slot on ``node``'s trailing page (store side).

        The caller guarantees ``node`` is the node whose LAST page is the target
        window (split first if not — see insert / I0). A different existing slot
        must be explicitly unmounted first; remounting the same slot refreshes
        SWA-LRU recency.
        """
        assert node is not self.root_node
        assert node.swa_host_slot < 0 or node.swa_host_slot == slot
        node.swa_host_slot = slot
        node.swa_tombstone = False
        node.swa_last_access_time = time.time()
        self._swa_lru_add_mru(node)
        self._swa_enabled = True  # arm the I2 cascade in full-KV evict()

    def promote_swa(self, node: RadixNode) -> None:
        """Refresh a node's SWA recency on read-hit: splice it to the SWA-LRU MRU.

        SWA recency lives in the LRU *list position* (evict_swa walks the linked
        list via _swa_lru_get_lru_unlocked and never reads swa_last_access_time),
        so a hit that only bumped the timestamp would NOT survive eviction — we
        must actually move the node to MRU. Mirror of set_swa's LRU touch, minus
        the mount. No-op for root or a node with no live SWA (a tombstone is not
        on the SWA-LRU; re-adding it would corrupt the list)."""
        if node is self.root_node or not node.has_swa():
            return
        node.swa_last_access_time = time.time()
        self._swa_lru_add_mru(node)  # remove+reinsert = move to MRU (idempotent)

    def _mamba_lru_add_mru(self, node: RadixNode) -> None:
        """Insert (or move) ``node`` at the MRU side (right after head)."""
        if node.on_mamba_lru:
            self._mamba_lru_remove(node)
        nxt = self._mamba_lru_head.mamba_lru_next
        node.mamba_lru_prev = self._mamba_lru_head
        node.mamba_lru_next = nxt
        self._mamba_lru_head.mamba_lru_next = node
        nxt.mamba_lru_prev = node
        node.on_mamba_lru = True

    def _mamba_lru_remove(self, node: RadixNode) -> None:
        if not node.on_mamba_lru:
            return
        node.mamba_lru_prev.mamba_lru_next = node.mamba_lru_next
        node.mamba_lru_next.mamba_lru_prev = node.mamba_lru_prev
        node.mamba_lru_prev = None
        node.mamba_lru_next = None
        node.on_mamba_lru = False

    def _mamba_lru_get_lru_unlocked(self) -> Optional[RadixNode]:
        """Least-recently-used Mamba node with mamba_lock_ref == 0 (not just leaves)."""
        x = self._mamba_lru_tail.mamba_lru_prev
        while x is not self._mamba_lru_head and x.mamba_lock_ref > 0:
            x = x.mamba_lru_prev
        return x if x is not self._mamba_lru_head else None

    def record_freed_mamba_slot(self, node: RadixNode) -> None:
        """Release a node's Mamba slot (if any) and clear its Mamba state.

        Called from every path that deletes or invalidates a node's trailing
        page (split / merge / evict / evict_mamba) so the slot is never leaked and
        the Mamba-subset-of-Full invariant (I1) holds. The slot is buffered in
        ``_freed_mamba_slots`` for the cache engine to drain back to the host pool.
        """
        if node.mamba_host_slot >= 0:
            self._freed_mamba_slots.append(node.mamba_host_slot)
        node.mamba_host_slot = -1
        node.mamba_tombstone = True
        self._mamba_lru_remove(node)

    def drain_freed_mamba_slots(self) -> List[int]:
        """Return and clear Mamba slots freed since the last call (engine → pool)."""
        out = self._freed_mamba_slots
        self._freed_mamba_slots = []
        return out

    def set_mamba(self, node: RadixNode, slot: int) -> None:
        """Mount an Mamba slot on ``node``'s trailing page (store side).

        The caller guarantees ``node`` is the node whose LAST page is the target
        window (split first if not — see insert / I0). A different existing slot
        must be explicitly unmounted first; remounting the same slot refreshes
        Mamba-LRU recency.
        """
        assert node is not self.root_node
        assert node.mamba_host_slot < 0 or node.mamba_host_slot == slot
        node.mamba_host_slot = slot
        node.mamba_tombstone = False
        node.mamba_last_access_time = time.time()
        self._mamba_lru_add_mru(node)
        self._mamba_enabled = True  # arm the I2 cascade in full-KV evict()

    def promote_mamba(self, node: RadixNode) -> None:
        """Refresh a node's Mamba recency on read-hit: splice it to the Mamba-LRU MRU.

        Mamba recency lives in the LRU *list position* (evict_mamba walks the linked
        list via _mamba_lru_get_lru_unlocked and never reads mamba_last_access_time),
        so a hit that only bumped the timestamp would NOT survive eviction — we
        must actually move the node to MRU. Mirror of set_mamba's LRU touch, minus
        the mount. No-op for root or a node with no live Mamba (a tombstone is not
        on the Mamba-LRU; re-adding it would corrupt the list)."""
        if node is self.root_node or not node.has_mamba():
            return
        node.mamba_last_access_time = time.time()
        self._mamba_lru_add_mru(node)  # remove+reinsert = move to MRU (idempotent)

    def total_mamba_slots(self) -> int:
        """Number of live Mamba slots mounted across the tree (for accounting/tests)."""
        total = 0
        queue = [self.root_node]
        while queue:
            node = queue.pop(0)
            if node.has_mamba():
                total += 1
            queue.extend(node.children.values())
        return total

    def merge_child(self, node: RadixNode) -> None:
        """Merge ``node``'s only child into it, moving SWA to follow the child.

        Mirror of CRadixTreeIndex/CRadixNode::merge_child: after merging, the
        combined node's LAST page is the child's last page, so the SWA follows
        the child (I0). Free the parent's stale SWA, then remount the child's on
        the parent; the tree (not the node) owns freed_swa_slots + the SWA-LRU.
        """
        assert node.num_children() == 1
        child = list(node.children.values())[0]
        child_slot = child.swa_host_slot
        node.merge_child()  # block-level merge + children.clear()
        self.leaf_nodes.pop(child.head_hash())
        child.parent = None
        if node is not self.root_node:
            self.leaf_nodes[node.head_hash()] = node
        # SWA handoff (I0): release parent's own (now-stale) SWA, then move the
        # child's SWA onto the merged node.
        self.record_freed_swa_slot(node)          # frees parent's old slot (if any)
        if child_slot >= 0:
            self._swa_lru_remove(child)           # detach the doomed child
            child.swa_host_slot = -1
            child.swa_tombstone = True
            if node is not self.root_node:
                self.set_swa(node, child_slot)    # remount on the merged node
            else:
                # root can't carry SWA; free it rather than leak.
                self._freed_swa_slots.append(child_slot)

        child_slot = child.mamba_host_slot
        # Mamba handoff (I0): release parent's own (now-stale) Mamba, then move the
        # child's Mamba onto the merged node.
        self.record_freed_mamba_slot(node)          # frees parent's old slot (if any)
        if child_slot >= 0:
            self._mamba_lru_remove(child)           # detach the doomed child
            child.mamba_host_slot = -1
            child.mamba_tombstone = True
            if node is not self.root_node:
                self.set_mamba(node, child_slot)    # remount on the merged node
            else:
                # root can't carry Mamba; free it rather than leak.
                self._freed_mamba_slots.append(child_slot)

    def match_prefix(self,
                    sequence: SequenceMeta,
                    update_cache_info: bool = True) -> MatchResult:
        sequence.gen_hashes()
        current_node = self.root_node
        last_ready_node = self.root_node
        prefix_blocks_num = 0
        ready_prefix_blocks_num = 0
        # ``num_ready_matched_blocks`` is a prefix length, not a count of ready
        # blocks anywhere on the matched path.  A later child may become ready
        # before an in-flight parent (for example after a concurrent branch
        # split); once that happens, no descendant can extend the readable
        # prefix until the parent is ready too.
        ready_prefix_open = True
        last_node_matched_length = 0
        physical_blocks = np.array([], dtype=np.int64)
        # SWA: deepest fully-matched ready node carrying a live SWA slot.
        last_swa_node: Optional[RadixNode] = None
        swa_hit_blocks = 0
        last_mamba_node: Optional[RadixNode] = None
        mamba_hit_blocks = 0
        while prefix_blocks_num < sequence.num_blocks:
            if update_cache_info:
                now = time.time()
                current_node.last_access_time = now
                if current_node.grace_time < now:
                    current_node.grace_time = now + self.hit_reward_seconds
                else:
                    current_node.grace_time += self.hit_reward_seconds
                # Python int is unbounded, so no overflow concern here.
                # For SLRU the value only matters via comparison against
                # protected_threshold; for LFU it preserves monotonic ordering.
                current_node.hit_count += 1
            child_hash = sequence.get_hash(prefix_blocks_num + current_node.size())
            if child_hash in current_node.children:
                if ready_prefix_open and current_node.is_ready:
                    last_ready_node = current_node
                    ready_prefix_blocks_num += current_node.size()
                    # current_node is FULLY matched (whole size consumed): if it
                    # carries a live SWA at its trailing page, it is the new
                    # deepest SWA hit (single forward pass, no backtracking).
                    if current_node.has_swa():
                        last_swa_node = current_node
                        swa_hit_blocks = ready_prefix_blocks_num
                    if current_node.has_mamba():
                        last_mamba_node = current_node
                        mamba_hit_blocks = ready_prefix_blocks_num
                elif current_node.size() > 0:
                    ready_prefix_open = False
                prefix_blocks_num += current_node.size()
                physical_blocks = np.concatenate([physical_blocks, current_node.physical_blocks])
                current_node = current_node.children[child_hash]
            else:
                if not current_node.is_root():
                    cmp_length = min(current_node.size(), sequence.num_blocks - prefix_blocks_num)
                    left = 0
                    right = cmp_length
                    while left < right:
                        mid = (left + right) // 2
                        if hash_row_to_int(current_node.block_hashes[mid]) == sequence.get_hash(prefix_blocks_num+mid):
                            left = mid + 1
                        else:
                            right = mid
                    matched_length = left
                    physical_blocks = np.concatenate([physical_blocks, current_node.physical_blocks[:matched_length]])
                else:
                    matched_length = 0
                if ready_prefix_open and current_node.is_ready:
                    last_ready_node = current_node
                    ready_prefix_blocks_num += matched_length
                    # Only a FULL node match (matched_length == size) exposes the
                    # trailing page, so only then can this node's SWA be reused.
                    if matched_length == current_node.size() and current_node.has_swa():
                        last_swa_node = current_node
                        swa_hit_blocks = ready_prefix_blocks_num
                    if matched_length == current_node.size() and current_node.has_mamba():
                        last_mamba_node = current_node
                        mamba_hit_blocks = ready_prefix_blocks_num
                elif matched_length > 0:
                    ready_prefix_open = False
                last_node_matched_length = matched_length
                prefix_blocks_num += matched_length
                break
        # Read-hit heat update: on a real match (update_cache_info=True), promote
        # the matched SWA node to its SWA-LRU MRU — the SWA peer of the per-node
        # Full-KV heat bump above, so a reused SWA copy survives eviction over a
        # never-reused one. last_swa_node is the deepest fully-matched ready node
        # with a live SWA slot (or None); promote_swa no-ops on root / no-SWA.
        # A probe (update_cache_info=False) must NOT touch the SWA-LRU.
        if update_cache_info and last_swa_node is not None:
            self.promote_swa(last_swa_node)
        if update_cache_info and last_mamba_node is not None:
            self.promote_mamba(last_mamba_node)
        return MatchResult(num_matched_blocks=prefix_blocks_num,
                           num_ready_matched_blocks=ready_prefix_blocks_num,
                           last_ready_node=last_ready_node,
                           last_node=current_node,
                           last_node_matched_length=last_node_matched_length,
                           physical_blocks=physical_blocks,
                           last_swa_node=last_swa_node,
                           swa_hit_blocks=swa_hit_blocks,
                           last_mamba_node=last_mamba_node, mamba_hit_blocks=mamba_hit_blocks)

    def num_matched_blocks(self,
                    sequence: SequenceMeta) -> int:
        match_result = self.match_prefix(sequence)
        return match_result.num_matched_blocks

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: np.ndarray,
               num_insert_blocks: int = -1,
               is_ready: bool = True,
               match_result: Optional[MatchResult] = None) -> Optional[RadixNode]:
        if num_insert_blocks == -1:
            num_insert_blocks = sequence_meta.num_blocks
        assert 0 <= num_insert_blocks <= sequence_meta.num_blocks

        assert physical_block_ids.ndim == 1
        assert physical_block_ids.dtype == np.int64

        sequence_meta.gen_hashes()
        pruned = self._aborted_node_count > 0 and self.prune_aborted_prefix(sequence_meta)
        if match_result is None or pruned:
            match_result = self.match_prefix(sequence_meta)
        num_matched_blocks = match_result.num_matched_blocks
        last_node = match_result.last_node
        assert last_node is not None
        last_node_matched_length = match_result.last_node_matched_length

        if pruned and len(physical_block_ids) != num_insert_blocks - num_matched_blocks:
            raise RuntimeError("radix insert conflict: aborted prefix was pruned; rematch before retrying")
        assert len(physical_block_ids) == num_insert_blocks - num_matched_blocks, \
            f"num_insert_blocks = {num_insert_blocks}, " \
            f"num_matched_blocks = {num_matched_blocks}, " \
            f"len(physical_block_ids) = {len(physical_block_ids)}"

        if num_matched_blocks >= num_insert_blocks:
            # not insert any new blocks
            return None

        self._validate_insert_target(
            sequence_meta,
            last_node,
            num_matched_blocks,
            last_node_matched_length,
        )

        now = time.time()
        new_node = RadixNode(
            block_hashes=sequence_meta.block_hashes[num_matched_blocks:num_insert_blocks],
            physical_blocks=physical_block_ids,
            is_ready=is_ready,
            lock_cnt=0,
            grace_time=now,
            creation_time=now,
            last_access_time=now,
        )

        if last_node_matched_length < last_node.size():
            last_node = self.split_node(last_node, last_node_matched_length)
        elif last_node.is_leaf() and not last_node.is_root():
            self.leaf_nodes.pop(last_node.head_hash(), None)

        new_node.parent = last_node
        last_node.children[new_node.head_hash()] = new_node
        self.leaf_nodes[new_node.head_hash()] = new_node

        return new_node

    def split_node(self, node: RadixNode, prefix_length: int) -> RadixNode:
        is_leaf = node.is_leaf()
        if is_leaf:
            self.leaf_nodes.pop(node.head_hash(), None)
        prefix = node.split(prefix_length)
        if prefix._aborted:
            self._aborted_node_count += 1
        if is_leaf:
            self.leaf_nodes[node.head_hash()] = node
        return prefix

    def _validate_insert_target(
        self,
        sequence_meta: SequenceMeta,
        last_node: RadixNode,
        num_matched_blocks: int,
        last_node_matched_length: int,
    ) -> None:
        """Reject a stale insertion anchor before mutating the tree.

        ``match_prefix`` results may outlive another insertion when this low-level
        API is used directly.  In that case assigning ``children[head_hash]``
        would silently orphan the existing subtree and its physical blocks.
        Raising leaves both the radix tree and ``physical_block_ids`` untouched;
        the caller still owns those blocks and may recycle them or rematch/retry.
        """
        conflict = "radix insert conflict: stale match result; rematch before retrying"
        node_size = last_node.size()
        anchor_root = last_node
        while anchor_root.parent is not None:
            anchor_root = anchor_root.parent
        if anchor_root is not self.root_node:
            raise RuntimeError(conflict)

        if last_node.is_root():
            if last_node_matched_length != 0 or num_matched_blocks != 0:
                raise RuntimeError(conflict)
        else:
            parent = last_node.parent
            if (parent is None
                    or parent.children.get(last_node.head_hash()) is not last_node
                    or last_node_matched_length <= 0
                    or last_node_matched_length > node_size):
                raise RuntimeError(conflict)

            matched_start = num_matched_blocks - last_node_matched_length
            if (matched_start < 0
                    or not np.array_equal(
                        last_node.block_hashes[:last_node_matched_length],
                        sequence_meta.block_hashes[
                            matched_start:num_matched_blocks])):
                raise RuntimeError(conflict)

        target_hash = sequence_meta.get_hash(num_matched_blocks)
        assert target_hash is not None
        if last_node_matched_length < node_size:
            # A valid partial match diverges at the split point.  Equality means
            # that the supplied match result no longer describes this node.
            if hash_row_to_int(last_node.block_hashes[last_node_matched_length]) == target_hash:
                raise RuntimeError(conflict)
        elif target_hash in last_node.children:
            raise RuntimeError(
                "radix insert conflict: target child already exists; "
                "rematch before retrying")

    def _mark_node_aborted(self, node: RadixNode) -> None:
        if not node.is_ready and not node._aborted:
            node._aborted = True
            self._aborted_node_count += 1

    def _clear_node_aborted(self, node: RadixNode) -> None:
        if node._aborted:
            node._aborted = False
            if self._aborted_node_count > 0:
                self._aborted_node_count -= 1

    def _has_aborted_ancestor(self, node: RadixNode) -> bool:
        cur: Optional[RadixNode] = node
        while cur is not None and not cur.is_root():
            if cur._aborted:
                return True
            cur = cur.parent
        return False

    def _delete_leaf_node(
        self, node: RadixNode
    ) -> Tuple[np.ndarray, np.ndarray, Optional[RadixNode]]:
        assert node._path_lock_cnt == node.lock_cnt == 0
        parent = node.parent
        assert parent is not None
        parent.children.pop(node.head_hash(), None)
        self.leaf_nodes.pop(node.head_hash(), None)
        self.record_freed_swa_slot(node)
        self.record_freed_mamba_slot(node)
        self._clear_node_aborted(node)
        freed_blocks = node.physical_blocks
        freed_hashes = node.block_hashes
        node.parent = None
        if parent.is_leaf() and not parent.is_root():
            self.leaf_nodes[parent.head_hash()] = parent
        return freed_blocks, freed_hashes, parent

    def _cascade_delete_leaves(
        self, node: Optional[RadixNode], *, swa_enabled: bool
    ) -> Tuple[np.ndarray, np.ndarray, Optional[RadixNode]]:
        """Reclaim consecutive aborted leaves and, with SWA, ready tombstones."""
        freed = np.array([], dtype=np.int64)
        freed_hashes = np.empty((0, 2), dtype=np.uint64)
        while (node is not None and not node.is_root() and node.is_leaf()
               and not node.in_use()
               and (node._aborted or ((swa_enabled or self._mamba_enabled) and node.is_ready
                                      and not node.has_swa() and not node.has_mamba()))):
            blocks, hashes, node = self._delete_leaf_node(node)
            freed = np.concatenate([freed, blocks])
            freed_hashes = np.concatenate([freed_hashes, hashes])
        return freed, freed_hashes, node

    @staticmethod
    def _subtree_is_dead_and_unlocked(root: RadixNode) -> bool:
        """True iff every node in ``root``'s subtree is unlocked and has no
        active (non-aborted) unready writer."""
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur.lock_cnt > 0 or cur.swa_lock_ref > 0 or cur.mamba_lock_ref > 0:
                return False
            if not cur.is_ready and not cur._aborted:
                return False
            for child in cur.children.values():
                stack.append(child)
        return True

    def _delete_subtree(self, root: RadixNode) -> np.ndarray:
        """Iteratively delete ``root`` and all descendants in post-order."""
        stack = [(root, False)]
        chunks: List[np.ndarray] = []
        while stack:
            cur, visited = stack.pop()
            if visited:
                blocks, _, _ = self._delete_leaf_node(cur)
                if blocks.size:
                    chunks.append(blocks)
            else:
                stack.append((cur, True))
                for child in list(cur.children.values()):
                    stack.append((child, False))
        if not chunks:
            return np.array([], dtype=np.int64)
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks)

    def evict(self, num_evicted: int) -> Tuple[np.ndarray, np.ndarray]:
        use_aborted_priority = self._aborted_node_count > 0
        candidates = []
        for node in self.leaf_nodes.values():
            if node.evictable():
                priority = self._get_eviction_priority(node)
                if use_aborted_priority:
                    dead_rank = 0 if self._has_aborted_ancestor(node) else 1
                    candidates.append((dead_rank, priority, node))
                else:
                    candidates.append((priority, node))
        heapq.heapify(candidates)
        evicted_blocks = np.array([], dtype=np.int64)
        evicted_block_hashes = np.empty((0, 2), dtype=np.uint64)
        while len(evicted_blocks) < num_evicted and candidates:
            if use_aborted_priority:
                dead_rank, priority, node = heapq.heappop(candidates)
            else:
                dead_rank = 1
                priority, node = heapq.heappop(candidates)
            # A shortened SWA leaf would lose its snapshot and violate I2.
            # Never shrink an aborted unready node or a dead subtree leaf.
            if (not self._swa_enabled and not self._mamba_enabled and node.is_ready and dead_rank == 1
                    and node.size() > num_evicted - len(evicted_blocks)):
                physical_blocks, _block_hashes = node.shrink(num_evicted - len(evicted_blocks))
                self.record_freed_swa_slot(node)
                self.record_freed_mamba_slot(node)
            else:
                physical_blocks, _block_hashes, parent = self._delete_leaf_node(node)
                cascade_blocks, cascade_hashes, parent = self._cascade_delete_leaves(
                    parent, swa_enabled=self._swa_enabled,
                )
                if cascade_blocks.size:
                    physical_blocks = np.concatenate([physical_blocks, cascade_blocks])
                    _block_hashes = np.concatenate([_block_hashes, cascade_hashes])
                if parent is not None and parent.evictable():
                    priority = self._get_eviction_priority(parent)
                    if use_aborted_priority:
                        parent_dead_rank = 0 if self._has_aborted_ancestor(parent) else 1
                        heapq.heappush(candidates, (parent_dead_rank, priority, parent))
                    else:
                        heapq.heappush(candidates, (priority, parent))

            evicted_blocks = np.concatenate([evicted_blocks, physical_blocks])
            evicted_block_hashes = np.concatenate([evicted_block_hashes, _block_hashes])

        return evicted_blocks, evicted_block_hashes

    def evict_swa(self, num_swa_evicted: int) -> Tuple[np.ndarray, int]:
        """SWA-only eviction, watermark-driven, WITHOUT touching Full-KV where
        possible. Mirrors sglang swa_radix_cache.evict_swa.

        Walks the SWA-LRU from the least-recently-used end (any node, not just
        leaves) and frees SWA slots until ``num_swa_evicted`` are reclaimed:

        * internal node: free the SWA slot + tombstone it; Full KV is KEPT (this
          is the multi-turn optimization — interior-prefix SWA is dropped first).
        * leaf with Full locked: free the SWA slot + tombstone it; the leaf stays
          alive because its Full KV is still referenced.
        * leaf without Full lock: a leaf that would lose its SWA is meaningless
          (I2), so delete the whole node (Full + SWA) and iteratively delete any
          resulting tombstone leaves.

        Freed SWA slots are buffered in ``_freed_swa_slots`` (drain to the pool).
        Returns ``(evicted_full_blocks, num_swa_freed)`` — the full physical
        blocks freed by leaf/tombstone deletions (to recycle into the mempool).
        """
        evicted_full_blocks = np.array([], dtype=np.int64)
        num_swa_freed = 0
        while num_swa_freed < num_swa_evicted:
            x = self._swa_lru_get_lru_unlocked()
            if x is None:
                break
            assert x.has_swa(), "node on SWA-LRU must carry a live SWA slot"
            slots_before = len(self._freed_swa_slots)
            if not x.is_leaf() or x.in_use():
                self.record_freed_swa_slot(x)
            else:
                blocks, _, parent = self._delete_leaf_node(x)
                cascade, _, _ = self._cascade_delete_leaves(parent, swa_enabled=True)
                evicted_full_blocks = np.concatenate([evicted_full_blocks, blocks, cascade])
            num_swa_freed += len(self._freed_swa_slots) - slots_before
        return evicted_full_blocks, num_swa_freed

    def evict_mamba(self, num_mamba_evicted: int) -> Tuple[np.ndarray, int]:
        """Mamba-only eviction, watermark-driven, WITHOUT touching Full-KV where
        possible. Mirrors sglang mamba_radix_cache.evict_mamba.

        Walks the Mamba-LRU from the least-recently-used end (any node, not just
        leaves) and frees Mamba slots until ``num_mamba_evicted`` are reclaimed:

        * internal node: free the Mamba slot + tombstone it; Full KV is KEPT (this
          is the multi-turn optimization — interior-prefix Mamba is dropped first).
        * leaf with Full locked: free the Mamba slot + tombstone it; the leaf stays
          alive because its Full KV is still referenced.
        * leaf without Full lock: a leaf that would lose its Mamba is meaningless
          (I2), so delete the whole node (Full + Mamba) and iteratively delete any
          resulting tombstone leaves.

        Freed Mamba slots are buffered in ``_freed_mamba_slots`` (drain to the pool).
        Returns ``(evicted_full_blocks, num_mamba_freed)`` — the full physical
        blocks freed by leaf/tombstone deletions (to recycle into the mempool).
        """
        evicted_full_blocks = np.array([], dtype=np.int64)
        num_mamba_freed = 0
        while num_mamba_freed < num_mamba_evicted:
            x = self._mamba_lru_get_lru_unlocked()
            if x is None:
                break
            assert x.has_mamba(), "node on Mamba-LRU must carry a live Mamba slot"
            slots_before = len(self._freed_mamba_slots)
            if not x.is_leaf() or x.in_use():
                self.record_freed_mamba_slot(x)
            else:
                blocks, _, parent = self._delete_leaf_node(x)
                cascade, _, _ = self._cascade_delete_leaves(parent, swa_enabled=True)
                evicted_full_blocks = np.concatenate([evicted_full_blocks, blocks, cascade])
            num_mamba_freed += len(self._freed_mamba_slots) - slots_before
        return evicted_full_blocks, num_mamba_freed

    def _prune_aborted_ancestors(self, node: RadixNode) -> Optional[np.ndarray]:
        root = None
        cur = node
        while cur is not None and not cur.is_root():
            if cur._aborted:
                if not self._subtree_is_dead_and_unlocked(cur):
                    break
                root = cur
            cur = cur.parent
        if root is None:
            return None
        parent = root.parent
        freed = self._delete_subtree(root)
        cascade, _, _ = self._cascade_delete_leaves(parent, swa_enabled=self._swa_enabled)
        return np.concatenate([freed, cascade]) if cascade.size else freed

    def _prune_after_unlock(self, node: RadixNode) -> bool:
        if self._aborted_node_count and not node.in_use():
            freed = self._prune_aborted_ancestors(node)
            if freed is not None:
                self._pruned_blocks.append(freed)
                return True
        return False

    def prune_aborted_prefix(self, sequence: SequenceMeta) -> bool:
        if not self._aborted_node_count:
            return False
        match = self.match_prefix(sequence, update_cache_info=False)
        return self._prune_after_unlock(match.last_node)

    def drain_pruned_blocks(self) -> np.ndarray:
        freed = np.concatenate(self._pruned_blocks) if self._pruned_blocks else np.empty(0, dtype=np.int64)
        self._pruned_blocks.clear()
        return freed

    def remove_unready_leaf(self, node: Optional[RadixNode]) -> np.ndarray:
        """Abort an insertion and reclaim its subtree once its last reference drains."""
        if node is None or node.is_root() or node.is_ready:
            return np.empty(0, dtype=np.int64)
        self._mark_node_aborted(node)
        cur = node.parent
        while (cur is not None and not cur.is_root()
               and not cur.is_ready and cur._split_prefix):
            self._mark_node_aborted(cur)
            cur = cur.parent
        freed = self._prune_aborted_ancestors(node)
        return freed if freed is not None else np.empty(0, dtype=np.int64)

    # ===== SWA dual lock (mirror of sglang inc/dec_lock_ref) ==============
    # FlexKV's SWA window == one page == one node's trailing page, so sglang's
    # "accumulate to sliding_window_size" logic degenerates: locking a node's SWA
    # locks exactly its own single trailing window. We still keep full and SWA
    # lock refs separate to express "Full locked but SWA already released" (I3).

    def inc_lock_ref(self, node: RadixNode) -> Optional[RadixNode]:
        """Pin [node, root): full_lock on every node; swa_lock on the single
        deepest node carrying a live SWA. Returns that SWA boundary node (the
        ``swa_uuid`` analogue) to pass back to dec_lock_ref, or None.

        FlexKV's SWA window == one page == one node's trailing page, so exactly
        ONE node on the path (the deepest with SWA) is SWA-locked; dec must
        release exactly that node — see dec_lock_ref / dec_swa_lock_only.
        """
        swa_boundary: Optional[RadixNode] = None
        cur = node
        while cur is not None and not cur.is_root():
            cur.lock()
            cur._path_lock_cnt += 1
            if swa_boundary is None and cur.has_swa():
                cur.swa_lock_ref += 1
                assert cur.lock_cnt >= cur.swa_lock_ref  # I3
                swa_boundary = cur
            cur = cur.parent
        return swa_boundary

    def dec_lock_ref(self, node: RadixNode,
                     swa_boundary: Optional[RadixNode] = None,
                     skip_swa: bool = False) -> None:
        """Mirror of inc_lock_ref. Unlock full on [node, root); unlock SWA on the
        exact ``swa_boundary`` node inc_lock_ref locked, unless ``skip_swa`` (the
        SWA was already released early via dec_swa_lock_only)."""
        cur = node
        while cur is not None and not cur.is_root():
            assert 0 < cur._path_lock_cnt <= cur.lock_cnt
            cur._path_lock_cnt -= 1
            cur.unlock()
            # Release the SWA lock only on the exact boundary node (symmetric
            # with inc_lock_ref, which locked only that one node).
            if not skip_swa and cur is swa_boundary and cur.swa_lock_ref > 0:
                cur.swa_lock_ref -= 1
            assert cur.lock_cnt >= cur.swa_lock_ref  # I3
            cur = cur.parent
        self._prune_after_unlock(node)

    def dec_swa_lock_only(self, swa_boundary: Optional[RadixNode]) -> None:
        """Early-release ONLY the SWA lock on the boundary node (Full lock
        untouched). Leaf → free SWA + tombstone (Full kept alive by its full
        lock); internal → leave on SWA-LRU as evictable. Caller must later
        dec_lock_ref with skip_swa=True. Symmetric with inc_lock_ref: touches
        exactly the one boundary node.

        When ``swa_boundary`` is None (no SWA was locked), this is a no-op.
        """
        if swa_boundary is None:
            return
        cur = swa_boundary
        assert cur.swa_lock_ref > 0, "dec_swa_lock_only on an unlocked SWA node"
        cur.swa_lock_ref -= 1
        if cur.swa_lock_ref == 0 and cur.has_swa() and cur.is_leaf():
            # Leaf: free SWA now (Full stays until the full lock drops).
            # An internal node keeps its SWA, staying evictable on the SWA-LRU.
            self.record_freed_swa_slot(cur)
        self._prune_after_unlock(cur)

    def _get_eviction_priority(self, node: RadixNode):
        """Get the eviction priority for a node based on the configured policy.

        Lower priority values are evicted first (min-heap).
        """
        if self.eviction_policy == "lru":
            return node.grace_time
        elif self.eviction_policy == "lfu":
            return (node.hit_count, node.last_access_time)
        elif self.eviction_policy == "fifo":
            return node.creation_time
        elif self.eviction_policy == "mru":
            return -node.last_access_time
        elif self.eviction_policy == "slru":
            is_protected = 1 if node.hit_count >= self.protected_threshold else 0
            return (is_protected, node.last_access_time)
        elif self.eviction_policy == "filo":
            return -node.creation_time
        else:
            raise ValueError(
                f"Unknown eviction policy: {self.eviction_policy}. "
                f"Supported policies: 'lru', 'lfu', 'slru', 'fifo', 'mru', 'filo'."
            )

    def lock(self, node: RadixNode) -> None:
        node.lock()

    def unlock(self, node: RadixNode) -> bool:
        node.unlock()
        return self._prune_after_unlock(node)

    def set_ready(self, node: RadixNode, is_ready: bool = True, ready_length: int = -1) -> None:
        node.is_ready = is_ready
        if is_ready:
            node._split_prefix = False
            self._clear_node_aborted(node)
        if ready_length > 0:
            ready_length -= node.size()
            num_node = 1
            while ready_length > 0:
                assert node.parent is not None
                node = node.parent
                ready_length -= node.size()
                node.is_ready = True
                node._split_prefix = False
                self._clear_node_aborted(node)
                num_node += 1
            assert ready_length == 0

    def total_cached_blocks(self) -> int:
        total_cached_blocks = 0
        queue = [self.root_node]
        while queue:
            node = queue.pop(0)
            total_cached_blocks += node.size()
            queue.extend(node.children.values())
        return total_cached_blocks

    def total_node_num(self) -> int:  # include root node
        total_node_num = -1  # exclude root node
        queue = [self.root_node]
        while queue:
            node = queue.pop(0)
            total_node_num += 1
            queue.extend(node.children.values())
        return total_node_num

    def total_swa_slots(self) -> int:
        """Number of live SWA slots mounted across the tree (for accounting/tests)."""
        total = 0
        queue = [self.root_node]
        while queue:
            node = queue.pop(0)
            if node.has_swa():
                total += 1
            queue.extend(node.children.values())
        return total

    def total_ready_blocks(self) -> int:
        total_ready_blocks = 0
        queue = [self.root_node]
        while queue:
            node = queue.pop(0)
            if node.is_ready:
                total_ready_blocks += node.size()
            queue.extend(node.children.values())
        return total_ready_blocks

    def total_unready_blocks(self) -> int:
        return self.total_cached_blocks() - self.total_ready_blocks()

if __name__ == "__main__":
    tokens_per_block = 2
    index = RadixTreeIndex(tokens_per_block=tokens_per_block)
    print(f"init index, tokens_per_block = {tokens_per_block}")

    token_ids1 = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    token_ids2 = np.array([1, 2, 3, 4, 15, 16, 17, 18], dtype=np.int64)

    seq1 = SequenceMeta(token_ids=token_ids1, tokens_per_block=tokens_per_block)
    seq2 = SequenceMeta(token_ids=token_ids2, tokens_per_block=tokens_per_block)

    index.insert(seq1, np.array([0, 1, 2, 3], dtype=np.int64), is_ready=True)
    print(f"insert seq1 = {seq1.token_ids}, "
          f"total cached blocks = {index.total_cached_blocks()}")
    seq2_matched_blocks = index.num_matched_blocks(seq2)
    assert seq2_matched_blocks == 2
    index.insert(seq2, np.array([8, 9], dtype=np.int64), is_ready=True)
    print(f"insert seq2 = {seq2.token_ids}, "
          f"total cached blocks = {index.total_cached_blocks()}")

    seq3 = SequenceMeta(token_ids=np.array([1,2,3,4,0,0], dtype=np.int64),
                        tokens_per_block=tokens_per_block)
    match_result = index.num_matched_blocks(seq3)
    print(f"match {seq3.token_ids}, num cached blocks: {match_result}")

    evicted_blocks = index.evict(3)
    print(f"evict {len(evicted_blocks)} blocks, "
          f"total cached blocks = {index.total_cached_blocks()}")

    match_result = index.num_matched_blocks(seq1)
    print(f"match {seq1.token_ids}, num cached blocks: {match_result}")
    match_result = index.num_matched_blocks(seq2)
    print(f"match {seq2.token_ids}, num cached blocks: {match_result}")

    evicted_blocks = index.evict(10)
    print(f"evict {len(evicted_blocks)} blocks, "
          f"total cached blocks = {index.total_cached_blocks()}")

    match_result = index.num_matched_blocks(seq1)
    print(f"match {seq1.token_ids}, num cached blocks: {match_result}")
    match_result = index.num_matched_blocks(seq2)
    print(f"match {seq2.token_ids}, num cached blocks: {match_result}")
