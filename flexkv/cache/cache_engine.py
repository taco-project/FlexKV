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

import logging
import threading
import time
from functools import partial, wraps
from queue import Queue
from typing import Any, List, Tuple, Optional, Dict, Callable
from dataclasses import dataclass, field, replace

import numpy as np
from flexkv.common import nvtx_compat as nvtx
import torch
from flexkv.c_ext import CRadixNode, CRadixTreeIndex, CMatchResult
from flexkv.cache.hie_cache_engine import HierarchyLRCacheEngine
from flexkv.cache.redis_meta import RedisMeta, dist_available

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex, RadixNode, MatchResult
from flexkv.cache.swa_cache_engine import SWAOpConstructor, SWAPutChainOpIds
from flexkv.common.block import SequenceMeta, format_block_hash
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV, SWAPoolConfig, is_multi_group
from flexkv.common.transfer import (
    CompletedOp,
    CompletionAwareCallback,
    DeviceType,
    TransferOpGraph,
    TransferOp,
    TransferType,
    add_virtual_op_for_multiple_finished_ops,
    split_layer_spans,
)
from flexkv.common.debug import (
    eviction_log_aggregator,
    flexkv_logger,
    summarize_id_tensor,
)
from flexkv.common.type import MatchResultAccel
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.metrics import FlexKVMetricsCollector, init_global_collector, get_global_collector

DEVICE_TYPE: List[str] = ['CPU', 'GPU', 'SSD', 'REMOTE']
_VALID_EVICTION_POLICIES = {'lru', 'lfu', 'slru', 'fifo', 'mru', 'filo'}


def _synchronized_cache_tree(method: Callable) -> Callable:
    """Serialize radix-tree planning and completion-time mutations."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._cache_tree_lock:
            return method(self, *args, **kwargs)
    return wrapped


@dataclass
class MooncakeLoadResult:
    """Per-request Mooncake outcome populated by the REMOTE2H callback."""

    block_results: Optional[Tuple[bool, ...]] = None

    def record(self, completed_op: Optional[CompletedOp]) -> None:
        self.block_results = (
            None if completed_op is None else completed_op.block_results)

    def successful_prefix(self, expected_blocks: int) -> int:
        if (self.block_results is None
                or len(self.block_results) != expected_blocks):
            return 0
        prefix = 0
        for succeeded in self.block_results:
            if not succeeded:
                break
            prefix += 1
        return prefix


@dataclass
class DeferredPublishResult:
    """CPU radix publication outcome for a deferred Mooncake load.

    Transfer ``block_results`` alone are not enough for prefetch
    ``return_mask``: rematch/insert may discard staging even when REMOTE2H
    succeeded. Task finalize takes
    ``min(transfer_prefix, published_remote_blocks)``.
    """

    published_remote_blocks: Optional[int] = None
    failed: bool = False
    reason: str = ""

    def record(
            self,
            published_remote_blocks: int,
            reason: str = "ok",
            failed: bool = False) -> None:
        self.published_remote_blocks = int(published_remote_blocks)
        self.reason = reason
        self.failed = bool(failed)

    def record_failure(self, reason: str = "error") -> None:
        self.record(0, reason=reason, failed=True)


@dataclass(frozen=True)
class DeferredCacheInsert:
    """Detached tier blocks published by the graph-completion callback.

    ``load_result`` is present for Mooncake reads, where only the longest
    successful remote prefix is valid.  PUT staging has already completed all
    of its graph consumers when this record is committed, so ``None`` means the
    complete staged range is valid.

    ``swa_anchor_block`` / ``swa_load_result`` support joint Full+SWA prefetch:
    the SWA snapshot is a single-block window keyed at position
    ``swa_anchor_block`` (i.e. J-1 for a joint match of length J). At commit
    time the joint guard mounts the SWA slot ONLY when the Full commit reaches
    ``swa_anchor_block+1`` AND the SWA REMOTE2H reported success; otherwise the
    slot is freed and only the Full prefix is published to the tree.

    ``publish_result`` (CPU Mooncake loads) is filled by
    ``_commit_deferred_insert`` / ``_transfer_callback`` so prefetch finalize
    can report the mounted prefix rather than transfer-only success.
    """

    device_type: DeviceType
    sequence_meta: SequenceMeta
    physical_blocks: np.ndarray
    staged_start_block: int
    remote_start_block: int
    requested_end_block: int
    load_result: Optional[MooncakeLoadResult] = None
    swa_slot: int = -1
    publish_to_peer: bool = False
    swa_anchor_block: int = -1
    swa_load_result: Optional[MooncakeLoadResult] = None
    publish_result: Optional[DeferredPublishResult] = None


@dataclass
class DeferredRelease:
    """Block recycles and SWA-slot decisions postponed to graph completion.

    A tier that commits early (see :class:`DeferredTierCommit`) may decide to
    throw staging away -- the rematch went stale, the tree already covers the
    prefix, a concurrent writer moved the boundary. Those blocks are still
    addressed by the graph's remaining ops (H2DISK / H2REMOTE read the CPU
    staging, the SWA write-through chain reads the CPU SWA slot), so returning
    them to the mempool at commit time would hand live source buffers to the
    next allocation. They are parked here and released once the graph drains.
    """

    blocks: List[Tuple[object, np.ndarray]] = field(default_factory=list)
    swa_slots: List[Tuple[object, int]] = field(default_factory=list)
    swa_mounts: List[Tuple[object, "DeferredCacheInsert", object]] = field(
        default_factory=list)
    # Run once when the graph drains or is aborted (e.g. drop the plan's
    # in-flight SSD write registration).
    finalizers: List[Callable[[], None]] = field(default_factory=list)

    def recycle(self, engine: object, block_ids: np.ndarray) -> None:
        self.blocks.append((engine, np.asarray(block_ids, dtype=np.int64)))

    def free_swa_slot(self, engine: object, slot: int) -> None:
        self.swa_slots.append((engine, int(slot)))

    def publish_swa_slot(self, engine: object,
                         pending: "DeferredCacheInsert", node: object) -> None:
        self.swa_mounts.append((engine, pending, node))

    def flush(self, publish_swa: Callable) -> None:
        """Mount the parked SWA slots, then return every parked resource."""
        for engine, pending, node in self.swa_mounts:
            publish_swa(engine, pending, node)
        self.swa_mounts.clear()
        for engine, slot in self.swa_slots:
            engine._free_swa_slot(slot)
        self.swa_slots.clear()
        for engine, block_ids in self.blocks:
            if len(block_ids) > 0:
                engine.recycle(block_ids)
        self.blocks.clear()
        while self.finalizers:
            self.finalizers.pop()()


@dataclass
class DeferredTierCommit:
    """One tier's staging, published by *that tier's own* transfer completion.

    PUT reports success at its task-end op (the D2H), so publishing every tier
    only at graph completion would make a CPU hit depend on SSD/REMOTE latency,
    and a later H2DISK failure would abort the plan and throw away a CPU copy
    that was written correctly. Each tier therefore commits as soon as the ops
    that write it have all completed.

    ``remaining`` counts those writer ops (full-KV plus the tier's SWA op, when
    one was planned); the commit runs on the last one. The published node stays
    pinned in ``pinned_node`` until the graph drains, because in-graph consumers
    still address those blocks -- H2DISK and H2REMOTE read the CPU staging. The
    graph-completion / abort callback releases the pin.

    The SWA slot is *not* mounted at tier-commit time: the SWA write-through
    chain still reads it, and a mounted slot is evictable even under a Full
    lock (``evict_swa`` drops SWA from locked leaves). It is parked in the
    plan's :class:`DeferredRelease` and mounted onto ``pinned_node`` when the
    graph drains -- i.e. exactly where this PR already mounted it.
    """

    pending: DeferredCacheInsert
    remaining: int
    committed: bool = False
    # A writer op reported per-block failures: the staging is incomplete and is
    # never published. Kept distinct from ``committed`` so the graph-completion
    # / abort path still discards it.
    failed: bool = False
    pinned_node: Optional[object] = None


@dataclass
class GetTransferPlan:
    transfer_graph: TransferOpGraph
    finished_ops_ids: List[int]
    node_to_unlock: Dict[DeviceType, object]
    op_callback_dict: Dict[int, Callable]
    buffer_to_free: Dict[DeviceType, np.ndarray]
    num_gpu_blocks_to_transfer: int
    deferred_inserts: List[DeferredCacheInsert] = field(default_factory=list)
    # SWA read reservation held by this plan; released by an op callback on the
    # normal path, or by the abort path when the plan is cancelled unlaunched.
    swa_reservation: Optional["SWAReadReservation"] = None

    @classmethod
    def empty(cls) -> "GetTransferPlan":
        return cls(
            transfer_graph=TransferOpGraph.create_empty_graph(),
            finished_ops_ids=[],
            node_to_unlock={},
            op_callback_dict={},
            buffer_to_free={},
            num_gpu_blocks_to_transfer=0,
        )


@dataclass
class PutTransferPlan:
    transfer_graph: TransferOpGraph
    finished_ops_ids: List[int]
    node_to_unlock: Dict[DeviceType, object]
    op_callback_dict: Dict[int, Callable]
    buffer_to_free: Dict[DeviceType, np.ndarray]
    num_gpu_blocks_to_transfer: int
    skipped_gpu_blocks: int
    deferred_inserts: List[DeferredCacheInsert] = field(default_factory=list)
    # Tiers that publish on their own writers' completion instead of waiting
    # for the whole graph. Entries here are NOT repeated in deferred_inserts.
    tier_commits: List[DeferredTierCommit] = field(default_factory=list)
    # Resources an early tier commit gave up but the graph still reads.
    deferred_release: Optional[DeferredRelease] = None

    @classmethod
    def empty(cls) -> "PutTransferPlan":
        return cls(
            transfer_graph=TransferOpGraph.create_empty_graph(),
            finished_ops_ids=[],
            node_to_unlock={},
            op_callback_dict={},
            buffer_to_free={},
            num_gpu_blocks_to_transfer=0,
            skipped_gpu_blocks=0,
        )


@dataclass
class SWAReadSource:
    hit_blocks: int = 0
    host_slot: int = -1
    node: Optional[object] = None
    device_type: Optional[DeviceType] = None
    engine: Optional[object] = None
    # Key-addressed REMOTE tier (mooncake-store): the tail hash of the hit
    # block is the sole remote handle — no radix node / host slot exists on
    # that tier, so pin / unlock / evict do not apply to the source.
    mooncake_tail_hash: Optional[str] = None

    @property
    def is_mooncake(self) -> bool:
        return self.mooncake_tail_hash is not None

    @property
    def found(self) -> bool:
        if self.hit_blocks <= 0 or self.device_type is None:
            return False
        if self.is_mooncake:
            return self.device_type == DeviceType.REMOTE
        return self.host_slot >= 0 and self.node is not None


@dataclass(frozen=True)
class SWAReadReservation:
    """Pinned SWA source plus any transient CPU staging slot and graph op."""
    source: SWAReadSource
    staging_slot: int
    h2d_id: int


@dataclass(frozen=True)
class RequestWindow:
    """A GET/PUT request reduced to whole blocks: the masked block range
    ``[block_start_idx, block_end_idx)``, the GPU blocks it maps to, and the
    SequenceMeta of the block-aligned token prefix."""

    block_start_idx: int
    block_end_idx: int
    gpu_block_ids: np.ndarray
    sequence_meta: SequenceMeta


class TransferPlanHandle:
    """Completion callback for a planned get/put, with an abort path.

    Calling the handle (the pre-existing contract for ``task.callback``)
    publishes the plan's results exactly as the plain completion partial did.
    ``abort()`` instead rolls back a plan whose graph was never launched:
    unlock pinned nodes, discard staging, release SWA state. At most
    one of the two may run, and only once; the handle enforces that so a
    cancel racing a completion cannot double-unlock.

    An optional ``precommit`` runs at owner completion while reference counts
    still hold the plan open. Prefetch publication uses it to mount completed
    CPU blocks immediately without releasing any pin required by an inherited
    GET's still-running DMA.
    """

    __slots__ = (
        "_complete", "_abort", "_precommit", "_consumed", "_refs",
        "_owner_done", "_outcome",
    )

    def __init__(self, complete: Callable[[], None], abort: Callable[[], None],
                 precommit: Optional[Callable[[], None]] = None):
        self._complete = complete
        self._abort = abort
        self._precommit = precommit
        self._consumed = False
        self._refs = 1
        self._owner_done = False
        self._outcome: Optional[str] = None

    def acquire(self) -> None:
        if self._consumed:
            return
        self._refs += 1

    def release(self) -> None:
        if self._consumed:
            return
        self._refs -= 1
        if self._refs <= 0:
            self._finalize()

    def _finalize(self) -> None:
        if self._consumed:
            return
        self._consumed = True
        if self._outcome == "abort":
            self._abort()
        else:
            self._complete()

    def __call__(self) -> None:
        if self._consumed or self._owner_done:
            return
        self._owner_done = True
        if self._outcome is None:
            self._outcome = "complete"
        # Publication can run as soon as the graph itself completes, while the
        # final release of pins/buffers waits for every inherited GET. This is
        # required so the prefetch's return_mask sees the deferred-commit
        # clamped result even while an inheritor still holds a reference.
        if self._precommit is not None:
            self._precommit()
        self.release()

    def abort(self) -> None:
        if self._consumed or self._owner_done:
            return
        self._owner_done = True
        self._outcome = "abort"
        self.release()

    @property
    def consumed(self) -> bool:
        return self._consumed

    @property
    def keywords(self) -> Dict:
        """Expose completion/precommit metadata for existing callback users."""
        keywords = dict(getattr(self._complete, "keywords", {}) or {})
        precommit = getattr(self._precommit, "keywords", None) or {}
        for key, value in precommit.items():
            keywords.setdefault(key, value)
        return keywords


class CacheEngineAccel:
    def __init__(self,
                 device_type: DeviceType,
                 num_total_blocks: int,
                 tokens_per_block: int,
                 evict_ratio: float,
                 hit_reward_seconds: int = 0,
                 evict_start_threshold: float = 1.0,
                 eviction_policy: str = "lru",
                 event_collector: Optional[KVEventCollector] = None,
                 metrics_collector = None,
                 protected_threshold = 2,
                 swa_config: Optional["SWAPoolConfig"] = None):
        if not isinstance(device_type, DeviceType):
            raise ValueError(f"Unknown device type: {device_type}")
        if num_total_blocks <= 0:
            raise ValueError(f"Invalid num_total_blocks: {num_total_blocks}")
        if tokens_per_block <= 0 or (tokens_per_block & (tokens_per_block - 1)) != 0:
            raise ValueError(f"Invalid tokens_per_block: {tokens_per_block}, "
                              f"tokens_per_block must be a power of 2")
        if eviction_policy not in _VALID_EVICTION_POLICIES:
            raise ValueError(f"Invalid eviction_policy: '{eviction_policy}'. "
                              f"Supported policies: {sorted(_VALID_EVICTION_POLICIES)}")
        if not isinstance(protected_threshold, int) or protected_threshold < 1:
            raise ValueError(f"Invalid protected_threshold: {protected_threshold}. "
                              f"protected_threshold must be an integer >= 1")

        self.device_type = device_type

        self.index = CRadixTreeIndex(tokens_per_block, num_total_blocks, hit_reward_seconds, eviction_policy,
                                     protected_threshold)

        self.mempool = Mempool(num_total_blocks=num_total_blocks)

        self.tokens_per_block = tokens_per_block
        self.num_total_blocks = num_total_blocks
        self.evict_ratio = evict_ratio
        self.evict_start_threshold = evict_start_threshold

        self.event_collector = event_collector
        self._metrics_collector = metrics_collector

        # SWA (Sliding Window Attention) — NODE-MOUNTED on the Full-KV radix
        # tree (hicache / sglang style), NOT a standalone index. The radix nodes
        # carry the SWA slot / tombstone / lock (see csrc/radix_tree.h and
        # flexkv/cache/radixtree.py); this engine only owns the SWA host-pool
        # (slot bytes + free-list) and the slot alloc/free/drain plumbing. SWA
        # and Full eviction are UNIFIED through the one tree so the two pools
        # never drift. Thisengine owns SWA initialization for its tier; init_swa()
        #  remains public for tests and explicit embedding.
        self.swa_pool = None
        tier_swa_config = (swa_config.for_cache_tier(device_type)
                           if swa_config is not None else None)
        if tier_swa_config is not None:
            self.init_swa(tier_swa_config)

    def init_swa(self, swa_config: "SWAPoolConfig") -> None:
        """Initialize the SWA host pool for node-mounted SWA on this engine."""
        from flexkv.swa.swa_host_pool import SWAHostPool
        self.swa_pool = SWAHostPool(swa_config)

    @property
    def swa_enabled(self) -> bool:
        return self.swa_pool is not None

    def _alloc_swa_slot(self, protected_node=None) -> int:
        """Allocate one SWA slot; evict SWA-LRU once when the pool is full."""
        if self.swa_pool is None:
            return -1
        slot = self.swa_pool.allocate()
        if slot is not None:
            return slot
        # can not allocate SWA slot, evict SWA-LRU once
        if protected_node is not None:
            self.lock_node(protected_node)
        try:
            self._evict_swa_slots(1)
        finally:
            if protected_node is not None:
                self.unlock(protected_node)
        slot = self.swa_pool.allocate()
        return slot if slot is not None else -1

    def _free_swa_slot(self, slot: int) -> None:
        """Return one detached SWA slot to this tier's pool."""
        self.swa_pool.free(int(slot))

    def _drain_unmounted_swa_slots(self) -> None:
        """Return slots detached by radix-tree structural changes to the pool."""
        if self.swa_pool is None:
            return
        for slot in self.index.drain_freed_swa_slots():
            self._free_swa_slot(slot)

    def _pin_swa_node(self, node) -> None:
        self.index.lock(node)
        try:
            node.inc_swa_lock_ref()
        except Exception:
            self.index.unlock(node)
            raise

    def _evict_swa_slots(self, num_swa_evicted: int) -> int:
        """Evict node-mounted SWA slots through the C++ radix tree."""
        if self.swa_pool is None:
            return 0
        free_before = self.swa_pool.num_free
        start_ns = time.perf_counter_ns()
        evicted_full = torch.zeros(0, dtype=torch.int64)
        num_freed = self.index.evict_swa(evicted_full, num_swa_evicted)
        if evicted_full.numel() > 0:
            self.mempool.recycle_blocks(evicted_full.numpy())
        self._drain_unmounted_swa_slots()
        free_after = self.swa_pool.num_free
        eviction_log_aggregator.record(
            tier=DEVICE_TYPE[self.device_type].lower(),
            scope="swa",
            reason="capacity",
            requested_blocks=num_swa_evicted,
            required_blocks=num_swa_evicted,
            evicted_blocks=num_freed,
            free_blocks_before=free_before,
            free_blocks_after=free_after,
            total_blocks=self.swa_pool.num_slots,
            duration_ms=(time.perf_counter_ns() - start_ns) / 1e6,
            target_met=num_freed >= num_swa_evicted,
        )
        return num_freed

    def reset(self) -> None:
        self.index.reset()
        self.mempool.reset()
        # The tree reset bulk-deletes all nodes (their SWA slots are not
        # buffered), so re-arm the SWA pool as fully free to avoid a leak.
        if self.swa_pool is not None:
            self.swa_pool.reset()

    def match(self, sequence_meta: SequenceMeta) -> MatchResultAccel:
        sequence_meta.gen_hashes()
        match_result = self.index.match_prefix(torch.from_numpy(sequence_meta.block_hashes).to(torch.int64),
                                              sequence_meta.num_blocks, True)
        # physical blocks (torch.Tensor -> numpy, zero-copy on CPU)
        phys = match_result.physical_blocks.cpu().numpy()
        # optional block_node_ids
        try:
            bnis = getattr(match_result, "block_node_ids", None)
            if isinstance(bnis, torch.Tensor) and bnis.numel() > 0:
                bnids_np = bnis.cpu().numpy()
            else:
                bnids_np = None
        except Exception:
            bnids_np = None
        return MatchResultAccel(
            num_matched_blocks=match_result.num_matched_blocks,
            last_node=match_result.last_node,
            last_node_matched_length=match_result.last_node_matched_length,
            physical_blocks=phys,
            block_node_ids=bnids_np,
            matched_pos="remote" if self.device_type == DeviceType.REMOTE else "local",
            # SWA node-mount: carry the SWA hit found on the SAME forward pass so
            # the SWA-aware get can reuse it (no second match_prefix walk).
            last_swa_node=getattr(match_result, "last_swa_node", None),
            swa_hit_blocks=int(getattr(match_result, "swa_hit_blocks", 0) or 0),
        )

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: torch.Tensor,
               num_insert_blocks: int = -1,
               match_result: Optional[MatchResultAccel] = None) -> Optional[CRadixNode]:
        sequence_meta.gen_hashes()
        if match_result is None:
            node = self.index.insert(torch.from_numpy(physical_block_ids).to(torch.int64),
                                     torch.from_numpy(sequence_meta.block_hashes).to(torch.int64),
                                     sequence_meta.num_blocks,
                                     num_insert_blocks)
        else:
            node = self.index.insert(torch.from_numpy(physical_block_ids).to(torch.int64),
                                     torch.from_numpy(sequence_meta.block_hashes).to(torch.int64),
                                     sequence_meta.num_blocks,
                                     num_insert_blocks,
                                     match_result.last_node,
                                     match_result.num_matched_blocks,
                                     match_result.last_node_matched_length)

        if self.event_collector is not None:
            self.event_collector.publish_stored(
                block_hashes=sequence_meta.block_hashes[:None if num_insert_blocks == -1 else num_insert_blocks],
                block_size=self.tokens_per_block,
                medium=DEVICE_TYPE[self.device_type]
            )

        return node

    def lock_node(self, node: CRadixNode) -> None:
        self.index.lock(node)

    def unlock(self, node: CRadixNode) -> None:
        self.index.unlock(node)

    def take(self,
             num_required_blocks: int,
             protected_node: Optional[CRadixNode] = None,
             strict: bool = True) -> np.ndarray:
        # Calculate current utilization
        utilization = ((self.mempool.num_total_blocks - self.mempool.num_free_blocks)
                       / self.mempool.num_total_blocks) if self.mempool.num_total_blocks > 0 else 0

        # Proactive eviction: trigger when utilization exceeds threshold OR when blocks are needed
        should_evict = (utilization >= self.evict_start_threshold) or \
            (num_required_blocks > self.mempool.num_free_blocks)

        if should_evict:
            if protected_node is not None:
                self.index.lock(protected_node)

            # Calculate how many blocks to evict
            # Goal: maintain free blocks above (1 - evict_start_threshold) ratio
            target_free_blocks = int(self.mempool.num_total_blocks * (1.0 - self.evict_start_threshold))
            evict_to_reach_target = max(0, target_free_blocks - self.mempool.num_free_blocks)

            evict_block_num = max(
                num_required_blocks - self.mempool.num_free_blocks,  # At least meet current demand
                evict_to_reach_target,                               # Or reach target free ratio
                # Or minimum evict_ratio
                int(self.mempool.num_total_blocks * self.evict_ratio) if self.evict_ratio > 0 else 0
            )

            if evict_block_num > 0:
                free_before = self.mempool.num_free_blocks
                start_ns = time.perf_counter_ns()
                target_blocks = torch.zeros(evict_block_num, dtype=torch.int64)
                evicted_block_hashes = torch.zeros(evict_block_num, dtype=torch.int64)
                # evict() resizes both tensors in-place to the actual freed count
                # (which may EXCEED evict_block_num when the I2 tombstone cascade
                # frees ancestors) and returns that count. Trust it, don't assume
                # evict_block_num.
                num_evicted = self.index.evict(target_blocks, evicted_block_hashes, evict_block_num)
                if target_blocks.numel() != num_evicted:
                    target_blocks.resize_(num_evicted)
                    evicted_block_hashes.resize_(num_evicted)
                target_blocks = target_blocks.numpy()
                self.mempool.recycle_blocks(target_blocks)

                # SWA node-mount: full eviction may have connected-freed SWA
                # slots (record_freed_swa_slot in split/evict). Return them to the
                # SWA host pool so the two pools stay in lock-step (I1). No-op when
                # SWA is disabled.
                self._drain_unmounted_swa_slots()

                # Record eviction metrics
                if self._metrics_collector is not None and num_evicted > 0:
                    self._metrics_collector.record_eviction(DEVICE_TYPE[self.device_type].lower(), num_evicted)

                if self.event_collector is not None:
                    self.event_collector.publish_removed(
                        block_hashes=evicted_block_hashes.numpy(),
                        medium=DEVICE_TYPE[self.device_type]
                    )
                free_after = self.mempool.num_free_blocks
                target_met = free_after >= max(
                    num_required_blocks, target_free_blocks
                )
                sample_block_hashes = None
                batch_level = logging.DEBUG if target_met else logging.WARNING
                if flexkv_logger.is_enabled_for(batch_level):
                    sample_block_hashes = [
                        format_block_hash(value)
                        for value in evicted_block_hashes[:3].tolist()
                    ]
                eviction_log_aggregator.record(
                    tier=DEVICE_TYPE[self.device_type].lower(),
                    scope="full",
                    reason=(
                        "capacity"
                        if num_required_blocks > free_before
                        else "threshold"
                    ),
                    requested_blocks=num_required_blocks,
                    required_blocks=evict_block_num,
                    evicted_blocks=num_evicted,
                    free_blocks_before=free_before,
                    free_blocks_after=free_after,
                    total_blocks=self.mempool.num_total_blocks,
                    duration_ms=(time.perf_counter_ns() - start_ns) / 1e6,
                    sample_block_hashes=sample_block_hashes,
                    target_met=target_met,
                )
            if protected_node is not None:
                self.index.unlock(protected_node)

        if strict and num_required_blocks > self.mempool.num_free_blocks:
            raise RuntimeError(f"Not enough free blocks to take, "
                               f"required: {num_required_blocks}, "
                               f"available: {self.mempool.num_free_blocks}")
        num_allocated_blocks = min(num_required_blocks, self.mempool.num_free_blocks)
        allocated_blocks = self.mempool.allocate_blocks(num_allocated_blocks)

        # Record allocation metrics
        if self._metrics_collector is not None and num_allocated_blocks > 0:
            self._metrics_collector.record_allocation(DEVICE_TYPE[self.device_type].lower(), num_allocated_blocks)

        return allocated_blocks

    def recycle(self, physical_blocks: np.ndarray) -> None:
        self.mempool.recycle_blocks(physical_blocks)
        self._drain_unmounted_swa_slots()

class CacheEngine:
    def __init__(self,
                 device_type: DeviceType,
                 num_total_blocks: int,
                 tokens_per_block: int,
                 evict_ratio: float,
                 hit_reward_seconds: int = 0,
                 evict_start_threshold: float = 1.0,
                 eviction_policy: str = "lru",
                 event_collector: Optional[KVEventCollector] = None,
                 metrics_collector = None,
                 protected_threshold = 2,
                 swa_config: Optional["SWAPoolConfig"] = None):
        if not isinstance(device_type, DeviceType):
            raise ValueError(f"Unknown device type: {device_type}")
        if num_total_blocks <= 0:
            raise ValueError(f"Invalid num_total_blocks: {num_total_blocks}")
        if tokens_per_block <= 0 or (tokens_per_block & (tokens_per_block - 1)) != 0:
            raise ValueError(f"Invalid tokens_per_block: {tokens_per_block}, "
                              f"tokens_per_block must be a power of 2")
        if eviction_policy not in _VALID_EVICTION_POLICIES:
            raise ValueError(f"Invalid eviction_policy: '{eviction_policy}'. "
                              f"Supported policies: {sorted(_VALID_EVICTION_POLICIES)}")
        if not isinstance(protected_threshold, int) or protected_threshold < 1:
            raise ValueError(f"Invalid protected_threshold: {protected_threshold}. "
                              f"protected_threshold must be an integer >= 1")

        self.device_type = device_type

        self.index = RadixTreeIndex(tokens_per_block=tokens_per_block,
                                    hit_reward_seconds=hit_reward_seconds,
                                    eviction_policy=eviction_policy,
                                    protected_threshold=protected_threshold)

        self.mempool = Mempool(num_total_blocks=num_total_blocks)

        self.tokens_per_block = tokens_per_block
        self.num_total_blocks = num_total_blocks
        self.evict_ratio = evict_ratio
        self.evict_start_threshold = evict_start_threshold

        self.event_collector = event_collector
        self._metrics_collector = metrics_collector

        # Legacy Python mirror. Keep the SWA helpers local to this class; the
        # C++ CacheEngineAccel path is the maintained path.
        self.swa_pool = None
        self.tier_swa_config = (swa_config.for_cache_tier(device_type)
                           if swa_config is not None else None)
        if self.tier_swa_config is not None:
            self.init_swa(self.tier_swa_config)

    def init_swa(self, swa_config: "SWAPoolConfig") -> None:
        """Initialize the SWA host pool for node-mounted SWA on this engine."""
        from flexkv.swa.swa_host_pool import SWAHostPool
        self.swa_pool = SWAHostPool(swa_config)

    @property
    def swa_enabled(self) -> bool:
        return self.tier_swa_config is not None and self.tier_swa_config.enabled \
               and self.swa_pool is not None

    def _alloc_swa_slot(self, protected_node=None) -> int:
        """Allocate one SWA slot; evict SWA-LRU once when the pool is full."""
        if self.swa_pool is None:
            return -1
        slot = self.swa_pool.allocate()
        if slot is not None:
            return slot
        if protected_node is not None:
            self.lock_node(protected_node)
        try:
            self._evict_swa_slots(1)
        finally:
            if protected_node is not None:
                self.unlock(protected_node)
        slot = self.swa_pool.allocate()
        return slot if slot is not None else -1

    def _free_swa_slot(self, slot: int) -> None:
        """Return one detached SWA slot to this tier's pool."""
        self.swa_pool.free(int(slot))

    def _drain_unmounted_swa_slots(self) -> None:
        """Return slots detached by radix-tree structural changes to the pool."""
        if self.swa_pool is None:
            return
        for slot in self.index.drain_freed_swa_slots():
            self._free_swa_slot(slot)

    def _pin_swa_node(self, node) -> None:
        self.index.lock(node)
        try:
            node.inc_swa_lock_ref()
        except Exception:
            self.index.unlock(node)
            raise

    def _evict_swa_slots(self, num_swa_evicted: int) -> int:
        """Evict node-mounted SWA slots through the Python radix tree."""
        if self.swa_pool is None:
            return 0
        free_before = self.swa_pool.num_free
        start_ns = time.perf_counter_ns()
        evicted_full, num_freed = self.index.evict_swa(num_swa_evicted)
        if evicted_full.size > 0:
            self.mempool.recycle_blocks(evicted_full)
        self._drain_unmounted_swa_slots()
        free_after = self.swa_pool.num_free
        eviction_log_aggregator.record(
            tier=DEVICE_TYPE[self.device_type].lower(),
            scope="swa",
            reason="capacity",
            requested_blocks=num_swa_evicted,
            required_blocks=num_swa_evicted,
            evicted_blocks=num_freed,
            free_blocks_before=free_before,
            free_blocks_after=free_after,
            total_blocks=self.swa_pool.num_slots,
            duration_ms=(time.perf_counter_ns() - start_ns) / 1e6,
            target_met=num_freed >= num_swa_evicted,
        )
        return num_freed

    def reset(self) -> None:
        self.index.reset()
        self.mempool.reset()
        if self.swa_pool is not None:
            self.swa_pool.reset()

    def match(self, sequence_meta: SequenceMeta) -> MatchResult:
        match_result = self.index.match_prefix(sequence_meta,
                                              update_cache_info=True)
        return match_result

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: np.ndarray,
               num_insert_blocks: int = -1,
               match_result: Optional[MatchResult] = None) -> Optional[RadixNode]:
        node = self.index.insert(sequence_meta,
                                 physical_block_ids,
                                 num_insert_blocks=num_insert_blocks,
                                 match_result=match_result)
        if self.event_collector is not None:
            self.event_collector.publish_stored(
                block_hashes=sequence_meta.block_hashes[:None if num_insert_blocks == -1 else num_insert_blocks],
                                                block_size=self.tokens_per_block,
                                                medium=DEVICE_TYPE[self.device_type])
        return node

    def lock_node(self, node: RadixNode) -> None:
        self.index.lock(node)

    def unlock(self, node: RadixNode) -> None:
        self.index.unlock(node)

    def take(self,
             num_required_blocks: int,
             protected_node: Optional[RadixNode] = None,
             strict: bool = True) -> np.ndarray:
        # Calculate current utilization
        utilization = ((self.mempool.num_total_blocks - self.mempool.num_free_blocks)
                       / self.mempool.num_total_blocks) if self.mempool.num_total_blocks > 0 else 0

        # Proactive eviction: trigger when utilization exceeds threshold OR when blocks are needed
        should_evict = (utilization >= self.evict_start_threshold) or \
            (num_required_blocks > self.mempool.num_free_blocks)

        if should_evict:
            if protected_node is not None:
                self.index.lock(protected_node)

            # Calculate how many blocks to evict
            # Goal: maintain free blocks above (1 - evict_start_threshold) ratio
            target_free_blocks = int(self.mempool.num_total_blocks * (1.0 - self.evict_start_threshold))
            evict_to_reach_target = max(0, target_free_blocks - self.mempool.num_free_blocks)

            evict_block_num = max(
                num_required_blocks - self.mempool.num_free_blocks,  # At least meet current demand
                evict_to_reach_target,                               # Or reach target free ratio
                # Or minimum evict_ratio
                int(self.mempool.num_total_blocks * self.evict_ratio) if self.evict_ratio > 0 else 0
            )
            if evict_block_num > 0:
                free_before = self.mempool.num_free_blocks
                start_ns = time.perf_counter_ns()
                evicted_blocks, evicted_block_hashes = self.index.evict(evict_block_num)
                self.mempool.recycle_blocks(evicted_blocks)

                # SWA node-mount: return connected-freed SWA slots to the pool (I1).
                self._drain_unmounted_swa_slots()

                # Record eviction metrics
                if self._metrics_collector is not None and len(evicted_blocks) > 0:
                    self._metrics_collector.record_eviction(DEVICE_TYPE[self.device_type].lower(), len(evicted_blocks))

                if self.event_collector is not None:
                    self.event_collector.publish_removed(block_hashes=evicted_block_hashes,
                                                         medium=DEVICE_TYPE[self.device_type])
                free_after = self.mempool.num_free_blocks
                target_met = free_after >= max(
                    num_required_blocks, target_free_blocks
                )
                sample_block_hashes = None
                batch_level = logging.DEBUG if target_met else logging.WARNING
                if flexkv_logger.is_enabled_for(batch_level):
                    sample_block_hashes = [
                        format_block_hash(value)
                        for value in evicted_block_hashes[:3].tolist()
                    ]
                eviction_log_aggregator.record(
                    tier=DEVICE_TYPE[self.device_type].lower(),
                    scope="full",
                    reason=(
                        "capacity"
                        if num_required_blocks > free_before
                        else "threshold"
                    ),
                    requested_blocks=num_required_blocks,
                    required_blocks=evict_block_num,
                    evicted_blocks=len(evicted_blocks),
                    free_blocks_before=free_before,
                    free_blocks_after=free_after,
                    total_blocks=self.mempool.num_total_blocks,
                    duration_ms=(time.perf_counter_ns() - start_ns) / 1e6,
                    sample_block_hashes=sample_block_hashes,
                    target_met=target_met,
                )
            if protected_node is not None:
                self.index.unlock(protected_node)

        if strict and num_required_blocks > self.mempool.num_free_blocks:
            raise RuntimeError("Not enough free blocks to take, ",
                               f"required: {num_required_blocks}, "
                               f"available: {self.mempool.num_free_blocks}")
        num_allocated_blocks = min(num_required_blocks, self.mempool.num_free_blocks)
        allocated_blocks = self.mempool.allocate_blocks(num_allocated_blocks)

        # Record allocation metrics
        if self._metrics_collector is not None and num_allocated_blocks > 0:
            self._metrics_collector.record_allocation(DEVICE_TYPE[self.device_type].lower(), num_allocated_blocks)

        return allocated_blocks

    def recycle(self, physical_blocks: np.ndarray) -> None:
        self.mempool.recycle_blocks(physical_blocks)
        self._drain_unmounted_swa_slots()

@dataclass
class CacheStrategy:
    # if True, will not put or get blocks from GPU
    ignore_gpu: bool = False
    # if True, will not put or get blocks from SSD
    ignore_ssd: bool = False
    # if True, will not get blocks from REMOTE
    ignore_remote: bool = False
    # if True, will not use GDS
    ignore_gds: bool = False
    # if True, a PUT stores Full KV only (no SWA/state snapshot): an
    # intermediate store whose window would never be resumed from
    ignore_swa: bool = False

DEFAULT_CACHE_STRATEGY = CacheStrategy()
FULL_ONLY_PUT_STRATEGY = CacheStrategy(ignore_swa=True)

CPUONLY_CACHE_STRATEGY = CacheStrategy(ignore_gpu=False, ignore_ssd=True, ignore_remote=True, ignore_gds=True)


def resolve_get_cache_strategy(
        use_mooncake_store_backend: bool,
        temp_cache_strategy: CacheStrategy) -> CacheStrategy:
    """Apply mooncake prefetch/compute split to a GET CacheStrategy.

    Prefetch tasks set ``ignore_gpu=True`` and may pull REMOTE2H.
    Compute retrieve (GPU-bound GET) must stay on local CPU/SSD when mooncake
    is enabled — remote misses become CPU misses / recompute, never an
    in-graph REMOTE2H.
    """
    if (use_mooncake_store_backend
            and not temp_cache_strategy.ignore_gpu
            and not temp_cache_strategy.ignore_remote):
        return replace(temp_cache_strategy, ignore_remote=True)
    return temp_cache_strategy


class GlobalCacheEngine:
    """Plan request transfers across the configured cache tiers.

    The CPU/SSD path may include peer CPU/SSD sources when P2P is enabled.
    The REMOTE tier is a separate planning choice, not a synonym for peer
    access within the CPU or SSD tier.
    """

    def __init__(self, cache_config: CacheConfig, model_config: ModelConfig, redis_meta: RedisMeta = None,
                 event_collector: Optional[KVEventCollector] = None):
        # pybind releases the GIL around radix match/insert/evict. Protect the
        # tree across planning and callback-time rematch+insert transactions.
        self._cache_tree_lock = threading.RLock()
        self.cache_config = cache_config
        self.model_config = model_config
        self.tokens_per_block = cache_config.tokens_per_block

        self.cpu_cache_engine = None
        self.ssd_cache_engine = None
        self.remote_cache_engine = None
        self.use_mooncake_store_backend = cache_config.use_mooncake_store_backend
        if self.use_mooncake_store_backend:
            # Product rule (M0): mooncake REMOTE2H runs in prefetch only;
            # compute retrieve matches local tiers and does H2D.
            flexkv_logger.info(
                "Mooncake store enabled: REMOTE2H is prefetch-only; "
                "compute GET forces ignore_remote=True"
            )

        self.index_accel = GLOBAL_CONFIG_FROM_ENV.index_accel
        if cache_config.enable_kv_sharing:
            assert redis_meta is not None
            self.redis_meta = redis_meta
            self.node_id = self.redis_meta.get_node_id()
            self.enable_kv_sharing = True
        else:
            self.enable_kv_sharing = False
        self.cache_engines = {}

        self.evict_ratio = GLOBAL_CONFIG_FROM_ENV.evict_ratio
        self.evict_start_threshold = GLOBAL_CONFIG_FROM_ENV.evict_start_threshold
        self.hit_reward_seconds = GLOBAL_CONFIG_FROM_ENV.hit_reward_seconds
        self.eviction_policy = GLOBAL_CONFIG_FROM_ENV.eviction_policy
        self.protected_threshold = GLOBAL_CONFIG_FROM_ENV.slru_protected_threshold

        # SSD blocks whose H2DISK is still running, keyed by block hash. They are
        # mounted only after the write completes, so a later PUT of the same
        # prefix would otherwise see an SSD miss and write the prefix again.
        self._ssd_inflight: Dict[int, int] = {}
        self._ssd_inflight_blocks = 0
        self._ssd_inflight_dedup = GLOBAL_CONFIG_FROM_ENV.ssd_inflight_dedup
        self._ssd_max_inflight_blocks = GLOBAL_CONFIG_FROM_ENV.ssd_max_inflight_blocks

        # Initialize metrics collector for cache engine monitoring (before creating CacheEngines)
        self._metrics_collector = get_global_collector()
        if self._metrics_collector is None:
            self._metrics_collector = init_global_collector()

        need_dist = (
            (cache_config.enable_cpu and cache_config.enable_p2p_cpu)
            or (cache_config.enable_ssd and cache_config.enable_p2p_ssd)
            or (cache_config.enable_remote and cache_config.enable_kv_sharing)
        )
        if need_dist and not dist_available():
            raise RuntimeError(
                "Config enables distributed KV cache (P2P/Redis), but FlexKV was built without it. "
                "Rebuild with FLEXKV_ENABLE_P2P=1 and install Redis dependencies "
                "(e.g. libhiredis-dev, redis-tools). See README for full list."
            )

        if cache_config.enable_cpu:
            self.cpu_cache_engine = self._build_cpu_cache_engine(cache_config, event_collector)
            self.cache_engines[DeviceType.CPU] = self.cpu_cache_engine
        if cache_config.enable_ssd:
            self.ssd_cache_engine = self._build_ssd_cache_engine(cache_config, event_collector)
            self.cache_engines[DeviceType.SSD] = self.ssd_cache_engine
        if cache_config.enable_remote:
            if self.use_mooncake_store_backend:
                from flexkv.external.mooncake_store_utils import MooncakeStoreCacheEngine
                self.remote_cache_engine = MooncakeStoreCacheEngine(
                    cache_config=cache_config,
                )
            elif cache_config.enable_kv_sharing:
                # Build PCFSCacheEngine from CacheConfig directly (replacing RemotePCFSCacheEngine) TODO
                self.remote_cache_engine = HierarchyLRCacheEngine.from_cache_config(
                    cache_config, self.node_id, DeviceType.REMOTE, meta=self.redis_meta)
            elif self.index_accel:
                self.remote_cache_engine = CacheEngineAccel(
                    device_type=DeviceType.REMOTE,
                    num_total_blocks=cache_config.num_remote_blocks,
                    tokens_per_block=cache_config.tokens_per_block,
                    evict_ratio=self.evict_ratio,
                    hit_reward_seconds=self.hit_reward_seconds,
                    evict_start_threshold=self.evict_start_threshold,
                    eviction_policy=self.eviction_policy,
                    event_collector=None,
                    metrics_collector=self._metrics_collector,
                    protected_threshold=self.protected_threshold,
                    swa_config=cache_config.swa,
                )
            else:
                self.remote_cache_engine = CacheEngine(
                    device_type=DeviceType.REMOTE,
                    num_total_blocks=cache_config.num_remote_blocks,
                    tokens_per_block=cache_config.tokens_per_block,
                    evict_ratio=self.evict_ratio,
                    hit_reward_seconds=self.hit_reward_seconds,
                    evict_start_threshold=self.evict_start_threshold,
                    eviction_policy=self.eviction_policy,
                    event_collector=None,
                    metrics_collector=self._metrics_collector,
                    protected_threshold=self.protected_threshold,
                    swa_config=cache_config.swa,
                )
            self.cache_engines[DeviceType.REMOTE] = self.remote_cache_engine

        # SWA peer-op builder. Per-tier match/slot resolution is fused into the
        # Full-KV get/put implementations; this helper only appends SWA ops.
        self.swa_op_constructor = SWAOpConstructor(self)

        #TODO move this to kvmanager.start()
        self.start()

        self._empty_get_return: Callable[[int], GetTransferPlan] = \
            lambda request_id: GetTransferPlan.empty()
        self._empty_put_return: Callable[[int], PutTransferPlan] = \
            lambda request_id: PutTransferPlan.empty()

        # Update initial mempool stats
        self._update_mempool_metrics()

    def _build_ssd_cache_engine(self,
                                cache_config: CacheConfig,
                                event_collector: Optional[KVEventCollector]):
        """Pick the index engine of the SSD tier (a subclass may override it,
        like ``_build_cpu_cache_engine``)."""
        if cache_config.enable_p2p_ssd:
            return HierarchyLRCacheEngine.from_cache_config(
                cache_config, self.node_id, DeviceType.SSD, meta=self.redis_meta)
        elif self.index_accel:
            return CacheEngineAccel(
                device_type=DeviceType.SSD,
                num_total_blocks=cache_config.num_ssd_blocks,
                tokens_per_block=cache_config.tokens_per_block,
                evict_ratio=self.evict_ratio,
                hit_reward_seconds=self.hit_reward_seconds,
                evict_start_threshold=self.evict_start_threshold,
                eviction_policy=self.eviction_policy,
                event_collector=event_collector,
                metrics_collector=self._metrics_collector,
                protected_threshold=self.protected_threshold,
                swa_config=cache_config.swa,
            )
        else:
            return CacheEngine(
                device_type=DeviceType.SSD,
                num_total_blocks=cache_config.num_ssd_blocks,
                tokens_per_block=cache_config.tokens_per_block,
                evict_ratio=self.evict_ratio,
                hit_reward_seconds=self.hit_reward_seconds,
                evict_start_threshold=self.evict_start_threshold,
                eviction_policy=self.eviction_policy,
                event_collector=event_collector,
                metrics_collector=self._metrics_collector,
                protected_threshold=self.protected_threshold,
                swa_config=cache_config.swa,
            )

    def _build_cpu_cache_engine(self,
                                cache_config: CacheConfig,
                                event_collector: Optional[KVEventCollector]):
        """Pick the index engine of the CPU tier.

        A subclass can back the tier with a different engine by overriding this
        (see ``flexkv.cache.radix_shmem_planner``).
        """
        if cache_config.enable_p2p_cpu:
            return HierarchyLRCacheEngine.from_cache_config(
                cache_config, self.node_id, DeviceType.CPU, meta=self.redis_meta)
        if self.index_accel:
            return CacheEngineAccel(
                device_type=DeviceType.CPU,
                num_total_blocks=cache_config.num_cpu_blocks,
                tokens_per_block=cache_config.tokens_per_block,
                evict_ratio=self.evict_ratio,
                hit_reward_seconds=self.hit_reward_seconds,
                evict_start_threshold=self.evict_start_threshold,
                eviction_policy=self.eviction_policy,
                event_collector=event_collector,
                metrics_collector=self._metrics_collector,
                protected_threshold=self.protected_threshold,
                swa_config=cache_config.swa,
            )
        return CacheEngine(
            device_type=DeviceType.CPU,
            num_total_blocks=cache_config.num_cpu_blocks,
            tokens_per_block=cache_config.tokens_per_block,
            evict_ratio=self.evict_ratio,
            hit_reward_seconds=self.hit_reward_seconds,
            evict_start_threshold=self.evict_start_threshold,
            eviction_policy=self.eviction_policy,
            event_collector=event_collector,
            metrics_collector=self._metrics_collector,
            protected_threshold=self.protected_threshold,
            swa_config=cache_config.swa,
        )

    def start(self) -> None:
        if self.cpu_cache_engine and self.cache_config.enable_p2p_cpu:
            self.cpu_cache_engine.start()
        if self.ssd_cache_engine and self.cache_config.enable_p2p_ssd:
            self.ssd_cache_engine.start()
        if self.remote_cache_engine and self.cache_config.enable_3rd_remote:
            self.remote_cache_engine.start()

    @_synchronized_cache_tree
    def reset(self) -> None:
        if self.cpu_cache_engine:
            self.cpu_cache_engine.reset()
        if self.ssd_cache_engine:
            self.ssd_cache_engine.reset()
        if self.remote_cache_engine:
            self.remote_cache_engine.reset()

    def _update_mempool_metrics(self) -> None:
        """Update memory pool metrics for all cache engines."""
        if self._metrics_collector is None:
            return
        for device_type, engine in self.cache_engines.items():
            if hasattr(engine, 'mempool'):
                device_label = DEVICE_TYPE[device_type].lower()
                self._metrics_collector.update_mempool_stats(
                    device_label,
                    engine.mempool.num_total_blocks,
                    engine.mempool.num_free_blocks
                )

    @_synchronized_cache_tree
    def get(self,
            request_id: int,
            token_ids: np.ndarray,
            token_mask: np.ndarray,
            slot_mapping: np.ndarray,
            dp_client_id: int,
            temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
            namespace: Optional[List[str]] = None,
            swa_aware: bool = False,
            block_hashes: Optional[np.ndarray] = None) \
                 -> Tuple[TransferOpGraph, np.ndarray, Callable, Dict, int]:
        req = self._prepare_request(token_ids, token_mask, slot_mapping, namespace,
                                   block_hashes=block_hashes)
        if req.block_end_idx == 0:
            transfer_graph = TransferOpGraph.create_empty_graph()
            return_mask = np.zeros_like(token_mask, dtype=np.bool_)
            callback = partial(self._transfer_callback, node_to_unlock={}, buffer_to_free={})
            return transfer_graph, return_mask, callback, {}, -1
        block_start_idx, block_end_idx = req.block_start_idx, req.block_end_idx
        gpu_block_ids, sequence_meta = req.gpu_block_ids, req.sequence_meta

        temp_cache_strategy = resolve_get_cache_strategy(
            self.use_mooncake_store_backend, temp_cache_strategy)

        if not self.cache_config.enable_remote or temp_cache_strategy.ignore_remote:
            # CPU/SSD planning can still include peer CPU/SSD sources.
            plan = self._get_impl_cpu_ssd(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
                swa_aware=swa_aware,
            )
        else:
            #TODO pcfs will be supported later
            plan = self._get_impl_with_remote(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
                swa_aware=swa_aware,
            )

        transfer_graph, task_end_op_id = add_virtual_op_for_multiple_finished_ops(
            plan.transfer_graph,
            plan.finished_ops_ids,
            dp_client_id,
            )

        return_mask = np.zeros_like(token_mask, dtype=np.bool_)
        if temp_cache_strategy.ignore_gpu and temp_cache_strategy.ignore_gds:
            # Prefetch return_mask covers Full REMOTE2H tokens only (A: planned
            # remote pull). SWA REMOTE2H ops live in a separate slot space and
            # must not be summed into prefetch_blocks. Place the True span at
            # the remote fragment start (f12), not block_start_idx — otherwise
            # a non-zero CPU/SSD prefix shifts the mask onto local blocks.
            prefetch_blocks = 0
            for op in transfer_graph._op_map.values():
                if op.transfer_type == TransferType.REMOTE2H and not op.is_swa:
                    prefetch_blocks += len(op.src_block_ids)
            if prefetch_blocks > 0:
                remote_start_block = block_start_idx
                for pending in plan.deferred_inserts:
                    if pending.device_type == DeviceType.CPU:
                        remote_start_block = pending.remote_start_block
                        break
                return_mask[remote_start_block * self.tokens_per_block:
                            (remote_start_block + prefetch_blocks) * self.tokens_per_block] = True
        else:
            return_mask[block_start_idx* self.tokens_per_block:
                    (block_start_idx + plan.num_gpu_blocks_to_transfer) * self.tokens_per_block] = True

        # if layer_num // layer_granularity != 1:
        #     transfer_graph, finished_ops_ids = convert_read_graph_to_layer_wise_graph(transfer_graph=transfer_graph,
        #                                                                         finished_ops_ids=finished_ops_ids,
        #                                                                         layer_num=layer_num,
        #                                                                         layer_granularity=layer_granularity)

        for device_type in plan.node_to_unlock:
            self.cache_engines[device_type].lock_node(plan.node_to_unlock[device_type])

        precommit = None
        if temp_cache_strategy.ignore_gpu and temp_cache_strategy.ignore_gds:
            # Prefetch: publish at graph completion, but keep every pin and
            # staged block alive until all inherited GETs release the handle.
            state = {
                "deferred_release": DeferredRelease(),
                "locked_nodes": [],
            }
            precommit = partial(
                self._prefetch_commit_plan,
                deferred_inserts=plan.deferred_inserts,
                state=state,
            )
            complete = partial(
                self._release_prefetch_plan,
                state=state,
                node_to_unlock=plan.node_to_unlock,
                buffer_to_free=plan.buffer_to_free,
            )
        else:
            complete = partial(
                self._transfer_callback,
                node_to_unlock=plan.node_to_unlock,
                buffer_to_free=plan.buffer_to_free,
                deferred_inserts=plan.deferred_inserts,
            )
        callback = TransferPlanHandle(
            complete=complete,
            abort=partial(self._abort_transfer_plan,
                          node_to_unlock=plan.node_to_unlock,
                          buffer_to_free=plan.buffer_to_free,
                          deferred_inserts=plan.deferred_inserts,
                          swa_reservation=plan.swa_reservation),
            precommit=precommit,
        )

        op_callback_dict = plan.op_callback_dict

        # Update mempool metrics after GET operation
        if self._metrics_collector is not None:
            self._update_mempool_metrics()

        return transfer_graph, return_mask, callback, op_callback_dict, task_end_op_id

    def _fail_put_before_insert(
            self,
            request_id: int,
            reason: str,
            cpu_blocks: np.ndarray,
            cpu_swa_slot: int = -1,
            ssd_blocks: Optional[np.ndarray] = None,
            ssd_swa_slot: int = -1,
            remote_blocks: Optional[np.ndarray] = None,
            remote_swa_slot: int = -1) -> PutTransferPlan:
        flexkv_logger.warning(
            "[FlexKV-SWA] PUT request failed before radix insert; "
            f"request_id={request_id}, reason={reason}, "
            f"cpu_blocks={len(cpu_blocks)}, ssd_blocks={0 if ssd_blocks is None else len(ssd_blocks)}, "
            f"remote_blocks={0 if remote_blocks is None else len(remote_blocks)}, "
            f"cpu_swa_slot={cpu_swa_slot}, ssd_swa_slot={ssd_swa_slot}, "
            f"remote_swa_slot={remote_swa_slot}"
        )
        if cpu_swa_slot >= 0:
            self.cpu_cache_engine._free_swa_slot(cpu_swa_slot)
        if ssd_swa_slot >= 0:
            self.ssd_cache_engine._free_swa_slot(ssd_swa_slot)
        if remote_swa_slot >= 0:
            self.remote_cache_engine._free_swa_slot(remote_swa_slot)
        self.cpu_cache_engine.recycle(cpu_blocks)
        if ssd_blocks is not None:
            self.ssd_cache_engine.recycle(ssd_blocks)
        if remote_blocks is not None:
            self.remote_cache_engine.recycle(remote_blocks)
        return self._empty_put_return(request_id)

    def _disk2h_layer_spans(self) -> List[Tuple[int, int]]:
        # layerwise is the master switch (SSD + H2D eventfd + engine wait).
        # N only sizes DISK2H spans; without layerwise, ignore N.
        if not getattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", False):
            return [(0, -1)]
        # Heterogeneous groups pack CPU/SSD as an opaque blob; slicing by
        # original layer would duplicate whole-block I/O. Recsys one-region
        # (no groups, or a single identity group) still splits by N.
        if is_multi_group(
                self.model_config.layer_groups, self.model_config.num_layers):
            return [(0, -1)]
        num_layers = int(self.model_config.num_layers)
        gran = int(getattr(self.cache_config, "layer_granularity", -1) or -1)
        if gran <= 0:
            env_gran = getattr(GLOBAL_CONFIG_FROM_ENV, "layer_granularity", -1)
            try:
                gran = int(env_gran)
            except (TypeError, ValueError):
                gran = -1
        return split_layer_spans(num_layers, gran)

    def _make_sliced_host_ops(
            self,
            transfer_graph: TransferOpGraph,
            *,
            transfer_type: TransferType,
            src_block_ids: np.ndarray,
            dst_block_ids: np.ndarray,
            dp_client_id: int,
            **kwargs) -> List[TransferOp]:
        ops: List[TransferOp] = []
        for start, gran in self._disk2h_layer_spans():
            op = TransferOp(
                graph_id=transfer_graph.graph_id,
                transfer_type=transfer_type,
                src_block_ids=src_block_ids,
                dst_block_ids=dst_block_ids,
                dp_client_id=dp_client_id,
                layer_id=start,
                layer_granularity=gran,
                **kwargs,
            )
            transfer_graph.add_transfer_op(op)
            ops.append(op)
        return ops

    def build_inherited_get_graph(
            self,
            prefetch_graph: TransferOpGraph,
            gpu_block_ids: np.ndarray,
            dp_client_id: int,
    ) -> Tuple[TransferOpGraph, int, np.ndarray]:
        """Build a GET that H2Ds an in-flight prefetch's CPU dst blocks.

        Each prefetch DISK2H span is cloned as ``io_skipped`` with a
        ``span_gate`` on the original op. The transfer engine completes those
        clones when the prefetch span has written CPU; LAYERWISE/H2D then
        consume the same physical blocks instead of issuing a second SSD read.
        """
        transfer_graph = TransferOpGraph()
        skip_ops: List[TransferOp] = []
        cpu_blocks: Optional[np.ndarray] = None
        for op in prefetch_graph._op_map.values():
            if op.transfer_type != TransferType.DISK2H:
                continue
            if cpu_blocks is None:
                cpu_blocks = np.asarray(op.dst_block_ids, dtype=np.int64)
            skip = TransferOp(
                graph_id=transfer_graph.graph_id,
                transfer_type=TransferType.DISK2H,
                src_block_ids=np.asarray(op.src_block_ids, dtype=np.int64),
                dst_block_ids=np.asarray(op.dst_block_ids, dtype=np.int64),
                dp_client_id=dp_client_id,
                layer_id=int(getattr(op, "layer_id", 0) or 0),
                layer_granularity=int(getattr(op, "layer_granularity", -1) or -1),
                io_skipped=True,
                span_gate=((int(op.graph_id), int(op.op_id)),),
            )
            transfer_graph.add_transfer_op(skip)
            skip_ops.append(skip)
        if not skip_ops or cpu_blocks is None:
            raise ValueError("prefetch graph has no DISK2H to inherit")
        gpu_ids = np.asarray(gpu_block_ids, dtype=np.int64)
        if gpu_ids.size != cpu_blocks.size:
            gpu_ids = np.zeros_like(cpu_blocks)
        h2d_ops = self._build_get_h2d_ops(
            transfer_graph=transfer_graph,
            cpu_blocks=cpu_blocks,
            gpu_blocks=gpu_ids,
            resident_num_blocks=0,
            split=False,
            dp_client_id=dp_client_id,
            staged_predecessors=skip_ops,
        )
        return transfer_graph, h2d_ops[len(h2d_ops) - 1].op_id, cpu_blocks

    @staticmethod
    def _build_get_h2d_ops(transfer_graph: TransferOpGraph,
                           cpu_blocks: np.ndarray,
                           gpu_blocks: np.ndarray,
                           resident_num_blocks: int,
                           split: bool,
                           dp_client_id: int,
                           staged_predecessors: List[TransferOp]) -> List[TransferOp]:
        """Build a GET's CPU->GPU op(s) and wire their staging dependencies.

        ``cpu_blocks`` / ``gpu_blocks`` are laid out resident-first: the leading
        ``resident_num_blocks`` entries are CPU cache hits whose data is already
        in host memory, the rest are slots a DISK2H / REMOTE2H predecessor is
        still filling.

        When ``split`` is False this is the historical single H2D depending on
        every predecessor.  When True it emits two ops: a resident lane with no
        predecessors (so it launches as soon as the graph is submitted, in
        parallel with the SSD/remote reads) and a staged lane carrying the
        dependencies.  The staged lane binds its GPU ids at
        ``gpu_bind_offset=resident_num_blocks`` because set_gpu_blocks()
        otherwise assumes every H2D starts at the beginning of the slot_mapping.

        Returns the ops that must be treated as the GET's completion terminals.
        """
        if not split:
            op_h2d = TransferOp(
                graph_id=transfer_graph.graph_id,
                transfer_type=TransferType.H2D,
                src_block_ids=cpu_blocks,
                dst_block_ids=gpu_blocks,
                dp_client_id=dp_client_id,
                src_is_staged=bool(staged_predecessors),
            )
            transfer_graph.add_transfer_op(op_h2d)
            for pred in staged_predecessors:
                transfer_graph.add_dependency(op_h2d.op_id, pred.op_id)
            return [op_h2d]

        assert 0 < resident_num_blocks < len(cpu_blocks)
        op_resident = TransferOp(
            graph_id=transfer_graph.graph_id,
            transfer_type=TransferType.H2D,
            src_block_ids=cpu_blocks[:resident_num_blocks],
            dst_block_ids=gpu_blocks[:resident_num_blocks],
            dp_client_id=dp_client_id,
            gpu_bind_offset=0,
            src_is_staged=False,
        )
        transfer_graph.add_transfer_op(op_resident)

        op_staged = TransferOp(
            graph_id=transfer_graph.graph_id,
            transfer_type=TransferType.H2D,
            src_block_ids=cpu_blocks[resident_num_blocks:],
            dst_block_ids=gpu_blocks[resident_num_blocks:],
            dp_client_id=dp_client_id,
            gpu_bind_offset=resident_num_blocks,
            src_is_staged=True,
        )
        transfer_graph.add_transfer_op(op_staged)
        for pred in staged_predecessors:
            transfer_graph.add_dependency(op_staged.op_id, pred.op_id)
        # Both lanes are terminals: the GET is done only when the GPU holds all
        # of fragment1..3, so reporting on either one alone would be a lie.
        return [op_resident, op_staged]

    def _get_impl_with_remote(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int,
            swa_aware: bool = False) \
                 -> GetTransferPlan:
        """Plan a GET with the REMOTE tier eligible alongside CPU/SSD.

        Transfer pattern:

        GPU: (gpu cached) | fragment1 | fragment2      | fragment3      | (need compute)
                               ↑          ↑               ↑
        CPU:     ...      | fragment1 | fragment2(new) | fragment3(new) ← (from REMOTE)
                                          ↑               ↓
        SSD:     ...      | fragment1 | fragment2      | fragment3(new)

        """
        enable_gpu = not temp_cache_strategy.ignore_gpu
        enable_cpu = self.cache_config.enable_cpu
        enable_ssd = self.cache_config.enable_ssd
        enable_remote = self.cache_config.enable_remote and not temp_cache_strategy.ignore_remote
        assert enable_cpu and enable_remote
        assert self.cpu_cache_engine is not None
        assert self.remote_cache_engine is not None
        if self.index_accel:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_cpu_ssd_remote_accel(
                sequence_meta)
        else:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_cpu_ssd_remote(sequence_meta)
        transfer_graph = TransferOpGraph()
        swa_reservation: Optional[SWAReadReservation] = None
        swa_read_source: SWAReadSource = SWAReadSource()
        if swa_aware:
            block_mask_end, swa_read_source = self._select_swa_read_source(
                block_mask_start,
                block_mask_end,
                {DeviceType.CPU: cpu_matched_result,
                 DeviceType.SSD: ssd_matched_result,
                 DeviceType.REMOTE: remote_matched_result},
                sequence_meta=sequence_meta,
            )
            protected_cpu_node = (
                cpu_matched_result.last_node
                if cpu_matched_result.num_matched_blocks > block_mask_start
                else None
            )
            if enable_gpu:
                swa_reservation = self._reserve_swa_read_source(
                    transfer_graph, swa_read_source, protected_cpu_node, dp_client_id)
            # Compute path: SWA reservation failure -> no Full-only restore.
            # Prefetch path (not enable_gpu): reservation is intentionally
            # skipped; the SWA REMOTE2H is planned later in the joint block,
            # and the commit-time guard enforces the tree invariant.
            if enable_gpu and swa_read_source.found and swa_reservation is None:
                block_mask_end = block_mask_start
            if (enable_gpu and swa_read_source.found and swa_reservation is None
                    and self._metrics_collector is not None):
                self._metrics_collector.record_allocation_failure("global")
        cpu_matched_blocks = cpu_matched_result.physical_blocks[
            :cpu_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        remote_matched_blocks = remote_matched_result.physical_blocks[
            :remote_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        shared_pcfs_read = (self.cache_config.enable_kv_sharing and self.index_accel
                            and not self.use_mooncake_store_backend)
        remote_file_nodeids = None
        if shared_pcfs_read:
            remote_file_nodeids = remote_matched_result.block_node_ids
        fragment123_num_blocks = max(len(cpu_matched_blocks), len(ssd_matched_blocks), len(remote_matched_blocks))
        #early return if no blocks to transfer
        if fragment123_num_blocks == 0:
            self._release_swa_read_reservation(swa_reservation)
            # All cache levels missed - record miss for all requested blocks
            if self._metrics_collector is not None:
                total_query_blocks = block_mask_end - block_mask_start
                if total_query_blocks > 0:
                    self._metrics_collector.record_cache_miss(total_query_blocks)
            return self._empty_get_return(request_id)
        assert fragment123_num_blocks <= len(gpu_block_ids)

        finished_ops_ids = []

        fragment1_num_blocks = len(cpu_matched_blocks)
        fragment2_num_blocks = max(len(ssd_matched_blocks) - len(cpu_matched_blocks), 0)
        fragment12_num_blocks = max(len(cpu_matched_blocks), len(ssd_matched_blocks))
        fragment3_num_blocks = max(len(remote_matched_blocks) - fragment12_num_blocks, 0)
        fragment23_num_blocks = fragment2_num_blocks + fragment3_num_blocks
        # Mooncake reads can partially fail, so their staging needs a per-block
        # success bitmap at commit time; every tier publishes insert-after.
        mooncake_remote_load = (
            self.use_mooncake_store_backend and fragment3_num_blocks > 0)

        fragment123_gpu_blocks = gpu_block_ids[:fragment123_num_blocks]
        fragment123_cpu_blocks = cpu_matched_blocks
        fragment2_ssd_blocks = ssd_matched_blocks[len(ssd_matched_blocks) - fragment2_num_blocks:]
        fragment3_remote_blocks = remote_matched_blocks[len(remote_matched_blocks) - fragment3_num_blocks:]
        fragment3_remote_file_nodeids = None
        if shared_pcfs_read:
            fragment3_remote_file_nodeids = remote_file_nodeids[len(remote_file_nodeids) - fragment3_num_blocks:]
        # Matched nodes are the sources of this graph's reads; pin them for the
        # lifetime of the plan so eviction cannot recycle blocks under it.
        cpu_node_to_unlock = cpu_matched_result.last_node
        ssd_node_to_unlock = ssd_matched_result.last_node
        remote_node_to_unlock = remote_matched_result.last_node
        cpu_blocks_to_free = np.array([], dtype=np.int64)
        # Staging that will be published to the radix tree after the graph
        # completes (insert-after); see _commit_deferred_insert.
        deferred_inserts: List[DeferredCacheInsert] = []
        stage_cpu_blocks = False
        stage_ssd_blocks = False

        if fragment23_num_blocks > 0:
            num_extra_required_blocks = fragment23_num_blocks
            try:
                fragment23_cpu_blocks = self.cpu_cache_engine.take(
                    num_required_blocks=num_extra_required_blocks,
                    protected_node=cpu_matched_result.last_node,
                    strict=True
                )
            except RuntimeError:
                self._release_swa_read_reservation(swa_reservation)
                if self._metrics_collector is not None:
                    self._metrics_collector.record_allocation_failure("global")
                return self._empty_get_return(request_id)
            if len(fragment23_cpu_blocks) < num_extra_required_blocks:
                self.cpu_cache_engine.recycle(fragment23_cpu_blocks)
                self._release_swa_read_reservation(swa_reservation)
                # Record allocation failure (resource unavailable, not cache miss)
                if self._metrics_collector is not None:
                    self._metrics_collector.record_allocation_failure("global")
                return self._empty_get_return(request_id)
            fragment123_cpu_blocks = np.concatenate([fragment123_cpu_blocks, fragment23_cpu_blocks])
            # Insert-after: the staging blocks stay detached from the radix tree
            # until the graph completes, so no reader can ever observe a block
            # whose KV has not been written yet. The completion callback
            # fresh-rematches and publishes the valid prefix.
            if cpu_matched_result.num_matched_blocks >= block_mask_start:
                stage_cpu_blocks = True
            else:
                cpu_blocks_to_free = fragment23_cpu_blocks

        # Record cache hit/miss metrics after confirming successful allocation
        if self._metrics_collector is not None:
            total_query_blocks = block_mask_end - block_mask_start
            # CPU hit blocks (directly from CPU cache)
            self._metrics_collector.record_cache_hit("cpu", fragment1_num_blocks)
            # SSD hit blocks (blocks loaded from SSD)
            self._metrics_collector.record_cache_hit("ssd", fragment2_num_blocks)
            # Remote hit blocks (blocks loaded from remote)
            self._metrics_collector.record_cache_hit("remote", fragment3_num_blocks)
            # Miss blocks (not in any cache)
            miss_blocks = total_query_blocks - fragment123_num_blocks
            if miss_blocks > 0:
                self._metrics_collector.record_cache_miss(miss_blocks)

        op_disk2h_ops: List[TransferOp] = []
        if fragment2_num_blocks > 0:
            op_disk2h_ops = self._make_sliced_host_ops(
                transfer_graph,
                transfer_type=TransferType.DISK2H,
                src_block_ids=fragment2_ssd_blocks,
                dst_block_ids=fragment123_cpu_blocks[fragment1_num_blocks:fragment12_num_blocks],
                dp_client_id=dp_client_id,
            )

        op_remote2h = None
        if fragment3_num_blocks > 0:
            mooncake_block_hashes = None
            if self.use_mooncake_store_backend:
                mooncake_block_hashes = sequence_meta.block_hashes[
                    block_mask_start + fragment12_num_blocks:
                    block_mask_start + fragment12_num_blocks + fragment3_num_blocks
                ]
            op_remote2h = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.REMOTE2H,
                src_block_ids = fragment3_remote_blocks,
                dst_block_ids = fragment123_cpu_blocks[len(fragment123_cpu_blocks) - fragment3_num_blocks:],
                src_block_node_ids = fragment3_remote_file_nodeids,
                dp_client_id = dp_client_id,
                mooncake_store_block_hashes = mooncake_block_hashes,
            )
            transfer_graph.add_transfer_op(op_remote2h)

        # prepare ssd blocks to transfer
        write_ssd_blocks_from_remote = False
        if (enable_ssd and
            op_remote2h is not None and
            ssd_matched_result.num_matched_blocks >= block_mask_start and
            ssd_matched_result.num_matched_blocks == block_mask_start + fragment12_num_blocks):
            # only when the above all are satisfied, we load data back from cpu to ssd
            write_ssd_blocks_from_remote = True
            fragment3_ssd_blocks = self.ssd_cache_engine.take(
                num_required_blocks=fragment3_num_blocks,
                protected_node=ssd_matched_result.last_node,
                strict=False
            )
            if len(fragment3_ssd_blocks) < fragment3_num_blocks:
                self.ssd_cache_engine.recycle(fragment3_ssd_blocks)
                write_ssd_blocks_from_remote = False
            if write_ssd_blocks_from_remote:
                op_h2disk = TransferOp(
                    graph_id = transfer_graph.graph_id,
                    transfer_type = TransferType.H2DISK,
                    src_block_ids = fragment123_cpu_blocks[len(fragment123_cpu_blocks) - fragment3_num_blocks:],
                    dst_block_ids = fragment3_ssd_blocks,
                    dp_client_id = dp_client_id,
                )
                transfer_graph.add_transfer_op(op_h2disk)
                transfer_graph.add_dependency(op_h2disk.op_id, op_remote2h.op_id)
                stage_ssd_blocks = True

        # A prefetch has no H2D op, so its terminal op must be the host-stage
        # transfer itself.  A virtual join preserves parallel SSD and remote IO.
        # After SSD span split, every DISK2H must be a terminal: joining only
        # the last span would finish the prefetch while earlier/later spans
        # are still writing the same CPU blocks.
        op_callback_dict = {}
        host_finished_ops_ids = [
            op.op_id for op in op_disk2h_ops
        ]
        if op_remote2h is not None:
            host_finished_ops_ids.append(op_remote2h.op_id)
        host_ready_op_id = -1
        if host_finished_ops_ids:
            transfer_graph, host_ready_op_id = add_virtual_op_for_multiple_finished_ops(
                transfer_graph, host_finished_ops_ids, dp_client_id
            )
            if not enable_gpu:
                finished_ops_ids.append(host_ready_op_id)
        if enable_gpu:
            # fragment1 is already CPU-resident (it came from the CPU index);
            # only fragment2/3 are being filled by op_disk2h_ops / op_remote2h. A
            # single H2D over all three would gate the resident blocks on those
            # reads, so split the lanes when both sides are non-empty and let
            # the resident H2D start immediately.
            staged_predecessors = list(op_disk2h_ops)
            if op_remote2h is not None:
                staged_predecessors.append(op_remote2h)
            split_h2d = bool(GLOBAL_CONFIG_FROM_ENV.split_resident_h2d
                             and staged_predecessors
                             and 0 < fragment1_num_blocks < len(fragment123_cpu_blocks))
            for op_h2d in self._build_get_h2d_ops(
                    transfer_graph=transfer_graph,
                    cpu_blocks=fragment123_cpu_blocks,
                    gpu_blocks=fragment123_gpu_blocks,
                    resident_num_blocks=fragment1_num_blocks,
                    split=split_h2d,
                    dp_client_id=dp_client_id,
                    staged_predecessors=staged_predecessors):
                finished_ops_ids.append(op_h2d.op_id)

        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = cpu_node_to_unlock
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = ssd_node_to_unlock
        if remote_node_to_unlock is not None:
            node_to_unlock[DeviceType.REMOTE] = remote_node_to_unlock

        buffer_to_free = {DeviceType.CPU: cpu_blocks_to_free}
        num_gpu_blocks_to_transfer = len(fragment123_gpu_blocks) if enable_gpu else 0

        # construct the SWA op for joint prefetch
        joint_prefetch_swa_slot = -1
        joint_prefetch_swa_anchor = -1
        joint_prefetch_swa_load_result: Optional[MooncakeLoadResult] = None
        if (mooncake_remote_load
                and swa_aware
                and not enable_gpu
                and swa_reservation is None
                and swa_read_source.found
                and swa_read_source.is_mooncake
                and self.swa_op_constructor.enabled):
            joint_prefetch_swa_slot = self.cpu_cache_engine._alloc_swa_slot(
                protected_node=cpu_matched_result.last_node)
            if joint_prefetch_swa_slot >= 0:
                joint_prefetch_swa_anchor = swa_read_source.hit_blocks - 1
                swa_op_id = self.swa_op_constructor.build_swa_op(
                    transfer_graph,
                    TransferType.REMOTE2H,
                    src_slot_ids=np.array([0], dtype=np.int64),
                    dst_slot_ids=np.array(
                        [joint_prefetch_swa_slot], dtype=np.int64),
                    dp_client_id=dp_client_id,
                    mooncake_tail_hashes=[swa_read_source.mooncake_tail_hash],
                )
                if swa_op_id is None:
                    # SWA transfer gated off after all; return the slot.
                    self.cpu_cache_engine._free_swa_slot(joint_prefetch_swa_slot)
                    joint_prefetch_swa_slot = -1
                    joint_prefetch_swa_anchor = -1
                else:
                    joint_prefetch_swa_load_result = MooncakeLoadResult()
                    op_callback_dict[swa_op_id] = CompletionAwareCallback(
                        joint_prefetch_swa_load_result.record)
                    # Report the SWA REMOTE2H as a finished op so the graph
                    # cannot complete before its mask lands on the pending.
                    finished_ops_ids.append(swa_op_id)
            else:
                flexkv_logger.warning(
                    "[FlexKV-SWA] Joint prefetch SWA slot allocation failed; "
                    f"falling back to Full-only prefetch, request_id={request_id}"
                )
                if self._metrics_collector is not None:
                    self._metrics_collector.record_joint_prefetch_swa_slot_alloc_failure()

        load_result: Optional[MooncakeLoadResult] = None
        if mooncake_remote_load:
            assert op_remote2h is not None
            load_result = MooncakeLoadResult()
            op_callback_dict[op_remote2h.op_id] = CompletionAwareCallback(
                load_result.record)
        remote_start_block = block_mask_start + fragment12_num_blocks
        requested_end_block = block_mask_start + fragment123_num_blocks
        if stage_cpu_blocks:
            # CPU publication drives prefetch return_mask; SSD commit is
            # independent and must not overwrite this tracker.
            publish_result = (
                DeferredPublishResult() if mooncake_remote_load else None)
            deferred_inserts.append(DeferredCacheInsert(
                device_type=DeviceType.CPU,
                sequence_meta=sequence_meta,
                physical_blocks=fragment23_cpu_blocks,
                staged_start_block=block_mask_start + fragment1_num_blocks,
                remote_start_block=remote_start_block,
                requested_end_block=requested_end_block,
                load_result=load_result,
                swa_slot=joint_prefetch_swa_slot,
                swa_anchor_block=joint_prefetch_swa_anchor,
                swa_load_result=joint_prefetch_swa_load_result,
                publish_result=publish_result,
                publish_to_peer=self.cache_config.enable_p2p_cpu,
            ))
        elif joint_prefetch_swa_slot >= 0:
            # SWA op was planned but no CPU pending will consume the slot, so
            # free it rather than leak it into an untracked graph.
            self.cpu_cache_engine._free_swa_slot(joint_prefetch_swa_slot)
            joint_prefetch_swa_slot = -1
        if stage_ssd_blocks:
            deferred_inserts.append(DeferredCacheInsert(
                device_type=DeviceType.SSD,
                sequence_meta=sequence_meta,
                physical_blocks=fragment3_ssd_blocks,
                staged_start_block=remote_start_block,
                remote_start_block=remote_start_block,
                requested_end_block=requested_end_block,
                load_result=load_result,
                publish_to_peer=self.cache_config.enable_p2p_ssd,
            ))
        if swa_reservation is not None:
            assert num_gpu_blocks_to_transfer > 0
            finished_ops_ids.append(swa_reservation.h2d_id)
            op_callback_dict[swa_reservation.h2d_id] = partial(
                self._swa_release_load_lock,
                node=swa_reservation.source.node,
                staging_slot=swa_reservation.staging_slot,
                engine=swa_reservation.source.engine,
            )

        return GetTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free=buffer_to_free,
            num_gpu_blocks_to_transfer=num_gpu_blocks_to_transfer,
            deferred_inserts=deferred_inserts,
            swa_reservation=swa_reservation,
        )

    def _get_impl_cpu_ssd(self,
                        request_id: int,
                        sequence_meta: SequenceMeta,
                        block_mask_start: int,
                        block_mask_end: int,
                        gpu_block_ids: np.ndarray,
                        temp_cache_strategy: CacheStrategy,
                        dp_client_id: int,
                        swa_aware: bool = False) \
                            -> GetTransferPlan:
        """Plan a GET from CPU/SSD, including configured peer sources.

        Transfer pattern:

        GPU          : (gpu cached) | fragment1 | fragment2      | (need compute)
                               ↑          ↑
        CPU(+peerCPU):     ...      | fragment1 | fragment2(new) | (uncached)
                                          ↑
        SSD(+peerSSD):     ...      | fragment1 | fragment2      | (uncached)

        """
        nvtx_range = nvtx.start_range(message=f"CacheEngine.get_impl_local[{request_id}]", color="cyan")
        enable_gpu = not temp_cache_strategy.ignore_gpu
        enable_cpu = self.cache_config.enable_cpu
        enable_ssd = self.cache_config.enable_ssd and not temp_cache_strategy.ignore_ssd
        enable_gds = self.cache_config.enable_gds and not temp_cache_strategy.ignore_gds
        assert enable_cpu
        assert self.cpu_cache_engine is not None

        if self.index_accel:
            cpu_matched_result, ssd_matched_result = self.match_cpu_ssd_accel(
                sequence_meta, temp_cache_strategy, is_put=False, gpu_matched_blocks=block_mask_start)
        else:
            cpu_matched_result, ssd_matched_result = self.match_cpu_ssd(sequence_meta, temp_cache_strategy)

        transfer_graph = TransferOpGraph()
        swa_reservation: Optional[SWAReadReservation] = None
        swa_read_source: SWAReadSource = SWAReadSource()
        if swa_aware:
            block_mask_end, swa_read_source = self._select_swa_read_source(
                block_mask_start,
                block_mask_end,
                {DeviceType.CPU: cpu_matched_result,
                 DeviceType.SSD: ssd_matched_result},
                sequence_meta=sequence_meta,
            )
            protected_cpu_node = (
                cpu_matched_result.last_node
                if cpu_matched_result.num_matched_blocks > block_mask_start
                else None
            )
            if enable_gpu:
                swa_reservation = self._reserve_swa_read_source(
                    transfer_graph, swa_read_source, protected_cpu_node, dp_client_id)
            # Align with _get_impl_with_remote: only refuse Full-only restore when
            # compute needs GPU SWA but reservation failed. Prefetch
            # (not enable_gpu) leaves Full intact; SWA is staged separately.
            # (When no SWA source exists, _select_swa_read_source already
            # returned block_mask_end == block_mask_start.)
            if enable_gpu and swa_read_source.found and swa_reservation is None:
                block_mask_end = block_mask_start
            if (enable_gpu and swa_read_source.found and swa_reservation is None
                    and self._metrics_collector is not None):
                self._metrics_collector.record_allocation_failure("local")

        # DEBUG: Log GET operation with hash info
        #if len(sequence_meta.block_hashes) > 0:
        #    print(f"[GET {request_id}] hash[0]={sequence_meta.block_hashes[0]}, "
        #          f"CPU={cpu_matched_result.num_matched_blocks}, "
        #          f"SSD={ssd_matched_result.num_matched_blocks}, "
        #          f"pos_CPU={cpu_matched_result.matched_pos}, pos_SSD={ssd_matched_result.matched_pos}")

        # tailor the blocks to the range the mask actually needs; everything in
        # the tree is readable (insert-after), so no readiness clamp is needed
        cpu_matched_blocks = cpu_matched_result.physical_blocks[:cpu_matched_result.num_matched_blocks]
        cpu_matched_blocks = cpu_matched_blocks[block_mask_start:block_mask_end]
        # if ssd disabled, len(ssd_physical_blocks) is 0
        ssd_matched_blocks = ssd_matched_result.physical_blocks[:ssd_matched_result.num_matched_blocks]
        ssd_matched_blocks = ssd_matched_blocks[block_mask_start:block_mask_end]

        # TODO: is this possible?
        if len(cpu_matched_blocks) > len(ssd_matched_blocks):
            ssd_matched_blocks = np.array([], dtype=np.int64)

        fragment12_num_blocks = max(len(cpu_matched_blocks), len(ssd_matched_blocks))
        fragment1_num_blocks = len(cpu_matched_blocks)
        fragment2_num_blocks = max(len(ssd_matched_blocks) - len(cpu_matched_blocks), 0)
        #early return if no blocks to transfer
        if fragment12_num_blocks == 0:
            self._release_swa_read_reservation(swa_reservation)
            # All cache levels missed - record miss for all requested blocks
            if self._metrics_collector is not None:
                total_query_blocks = block_mask_end - block_mask_start
                if total_query_blocks > 0:
                    self._metrics_collector.record_cache_miss(total_query_blocks)
            nvtx.end_range(nvtx_range)
            return self._empty_get_return(request_id)
        assert fragment12_num_blocks <= len(gpu_block_ids)

        finished_ops_ids = []
        # Staging published to the radix tree only after the graph completes.
        deferred_inserts: List[DeferredCacheInsert] = []

        fragment12_gpu_blocks = gpu_block_ids[:fragment12_num_blocks]
        fragment2_ssd_blocks = ssd_matched_blocks[len(ssd_matched_blocks) - fragment2_num_blocks:]
        fragment1_cpu_blocks = cpu_matched_blocks[:fragment1_num_blocks]

        # Matched nodes are this graph's read sources; pin them for its lifetime.
        cpu_node_to_unlock = cpu_matched_result.last_node
        ssd_node_to_unlock = ssd_matched_result.last_node

        # prepare cpu blocks to transfer
        cpu_blocks_to_free = np.array([], dtype=np.int64)
        op_disk2h_ops: List[TransferOp] = []
        op_gds_transfer = None
        fragment2_cpu_blocks = None

        # Allocate CPU blocks only for paths that actually stage data through
        # host memory. GDS moves fragment2 directly from SSD to GPU.
        allocated_cpu_block_num = 0 if enable_gds else fragment2_num_blocks
        # Remote CPU hits still need local CPU blocks for PEERH2H staging,
        # regardless of whether those blocks are inserted into the local index.
        if cpu_matched_result.matched_pos == "remote" and fragment1_num_blocks > 0:
            allocated_cpu_block_num += fragment1_num_blocks
        if allocated_cpu_block_num > 0:
            nvtx.push_range(f"take {allocated_cpu_block_num} cpu blocks", color="green")
            allocated_cpu_blocks = self.cpu_cache_engine.take(
                num_required_blocks=allocated_cpu_block_num,
                protected_node=cpu_matched_result.last_node,
                strict=False
            )
            nvtx.pop_range()
        else:
            # take(0) may still trigger proactive eviction at high utilization.
            allocated_cpu_blocks = np.empty(0, dtype=np.int64)
        # NOTE: not enough space to allocate, skip the request
        # there might be a better way to handle this
        if len(allocated_cpu_blocks) < allocated_cpu_block_num:
            self.cpu_cache_engine.recycle(allocated_cpu_blocks)
            self._release_swa_read_reservation(swa_reservation)
            # Record allocation failure (resource unavailable, not cache miss)
            if self._metrics_collector is not None:
                self._metrics_collector.record_allocation_failure("local")
            nvtx.end_range(nvtx_range)
            return self._empty_get_return(request_id)

        # Record cache hit/miss metrics after confirming successful allocation
        if self._metrics_collector is not None:
            total_query_blocks = block_mask_end - block_mask_start
            # CPU hit blocks (directly from CPU cache)
            self._metrics_collector.record_cache_hit("cpu", fragment1_num_blocks)
            # SSD hit blocks (loaded directly to GPU with GDS, otherwise via CPU)
            self._metrics_collector.record_cache_hit("ssd", fragment2_num_blocks)
            # Miss blocks (not in any cache)
            miss_blocks = total_query_blocks - fragment12_num_blocks
            if miss_blocks > 0:
                self._metrics_collector.record_cache_miss(miss_blocks)

        if cpu_matched_result.matched_pos == "remote" and fragment1_num_blocks > 0:
            fragment1_cpu_blocks_local = allocated_cpu_blocks[len(allocated_cpu_blocks) - fragment1_num_blocks:]
            op_peerh2h = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.PEERH2H,
                src_block_ids = fragment1_cpu_blocks,
                dst_block_ids = fragment1_cpu_blocks_local,
                remote_node_ids = cpu_matched_result.matched_node_ids,
                src_block_node_ids = cpu_matched_result.matched_node_ids,  # Add this for worker
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_peerh2h)
            # TODO here we dont combine peer cpu or local cpu match results,
            # so we can safely add remote results to local cpu
            if (cpu_matched_result.insert_to_local_cpu_index and
                    cpu_matched_result.num_matched_blocks >= block_mask_start):
                # Insert-after: publish the peer-pulled prefix once PEERH2H has
                # actually written it into the local host buffers.
                deferred_inserts.append(DeferredCacheInsert(
                    device_type=DeviceType.CPU,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment1_cpu_blocks_local,
                    staged_start_block=block_mask_start,
                    remote_start_block=block_mask_start,
                    requested_end_block=block_mask_start + fragment1_num_blocks,
                    publish_to_peer=self.cache_config.enable_p2p_cpu,
                ))
            else:
                cpu_blocks_to_free = np.concatenate([cpu_blocks_to_free, fragment1_cpu_blocks_local])

        if fragment2_num_blocks > 0:
            if enable_gds:
                # For GDS, transfer directly from SSD to GPU using GDS transfer path (DISK2D)
                op_gds_transfer = TransferOp(
                    graph_id = transfer_graph.graph_id,
                    transfer_type = TransferType.DISK2D,
                    src_block_ids = fragment2_ssd_blocks,
                    dst_block_ids = fragment12_gpu_blocks[len(fragment12_gpu_blocks) - fragment2_num_blocks:],
                    dp_client_id = dp_client_id,
                )
                transfer_graph.add_transfer_op(op_gds_transfer)
                finished_ops_ids.append(op_gds_transfer.op_id)
            else:
                fragment2_cpu_blocks = allocated_cpu_blocks[:fragment2_num_blocks]

                extra_kwargs = {}
                if ssd_matched_result.matched_pos == "remote":
                    extra_kwargs["remote_node_ids"] = ssd_matched_result.matched_node_ids
                    extra_kwargs["src_block_node_ids"] = ssd_matched_result.matched_node_ids
                op_disk2h_ops = self._make_sliced_host_ops(
                    transfer_graph,
                    transfer_type=(TransferType.PEERSSD2H
                                   if ssd_matched_result.matched_pos == "remote"
                                   else TransferType.DISK2H),
                    src_block_ids=fragment2_ssd_blocks,
                    dst_block_ids=fragment2_cpu_blocks,
                    dp_client_id=dp_client_id,
                    **extra_kwargs,
                )
                # we only insert the buffer blocks to cpu cache engine only
                # when the cpu cache engine satisfies prefix cache after
                # insertion.
                # TODO: for simplicity, if we use peer cpu results,
                # we dont insert the buffer ssd blocks to local cpu any more
                if (cpu_matched_result.matched_pos == "local" and
                        cpu_matched_result.num_matched_blocks >= block_mask_start):
                    # Insert-after: mount the SSD-sourced blocks on the CPU tree
                    # only once DISK2H/PEERSSD2H has filled them.
                    deferred_inserts.append(DeferredCacheInsert(
                        device_type=DeviceType.CPU,
                        sequence_meta=sequence_meta,
                        physical_blocks=fragment2_cpu_blocks,
                        staged_start_block=block_mask_start + fragment1_num_blocks,
                        remote_start_block=block_mask_start + fragment1_num_blocks,
                        requested_end_block=block_mask_start + fragment12_num_blocks,
                        publish_to_peer=self.cache_config.enable_p2p_cpu,
                    ))
                else:
                    cpu_blocks_to_free = np.concatenate([cpu_blocks_to_free, fragment2_cpu_blocks])
        if self.cache_config.enable_p2p_cpu and cpu_matched_result.matched_pos == "remote" and fragment1_num_blocks > 0:
            fragment1_cpu_blocks = fragment1_cpu_blocks_local

        if fragment2_cpu_blocks is not None:
            fragment12_cpu_blocks = np.concatenate([fragment1_cpu_blocks, fragment2_cpu_blocks])
        else:
            fragment12_cpu_blocks = fragment1_cpu_blocks

        if enable_gpu:
            h2d_cpu_blocks = fragment12_cpu_blocks if not enable_gds else fragment1_cpu_blocks
            h2d_gpu_blocks = fragment12_gpu_blocks if not enable_gds \
                else fragment12_gpu_blocks[:fragment1_num_blocks]
            staged_predecessors = []
            staged_predecessors.extend(op_disk2h_ops)
            # A "remote" CPU match means fragment1 itself is staged in by
            # op_peerh2h, so it is NOT resident and the split does not apply.
            fragment1_is_staged = (cpu_matched_result.matched_pos == "remote"
                                   and fragment1_num_blocks > 0)
            if fragment1_is_staged:
                staged_predecessors.append(op_peerh2h)
            # GDS moves fragment2 straight to the GPU, so this H2D is fragment1
            # only and has nothing to split off.
            split_h2d = bool(GLOBAL_CONFIG_FROM_ENV.split_resident_h2d
                             and not enable_gds
                             and not fragment1_is_staged
                             and op_disk2h_ops
                             and 0 < fragment1_num_blocks < len(h2d_cpu_blocks))
            for op_h2d in self._build_get_h2d_ops(
                    transfer_graph=transfer_graph,
                    cpu_blocks=h2d_cpu_blocks,
                    gpu_blocks=h2d_gpu_blocks,
                    resident_num_blocks=fragment1_num_blocks,
                    split=split_h2d,
                    dp_client_id=dp_client_id,
                    staged_predecessors=staged_predecessors):
                finished_ops_ids.append(op_h2d.op_id)
        elif op_disk2h_ops:
            # Prefetch / CPU-only: no H2D sink. Wait for every SSD span.
            finished_ops_ids.extend(op.op_id for op in op_disk2h_ops)

        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = cpu_node_to_unlock
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = ssd_node_to_unlock
        buffer_to_free = {DeviceType.CPU: cpu_blocks_to_free}
        num_gpu_blocks_to_transfer = len(fragment12_gpu_blocks) if enable_gpu else 0
        op_callback_dict: Dict[int, Callable] = {}

        if swa_reservation is not None:
            assert num_gpu_blocks_to_transfer > 0
            finished_ops_ids.append(swa_reservation.h2d_id)
            op_callback_dict[swa_reservation.h2d_id] = partial(
                self._swa_release_load_lock,
                node=swa_reservation.source.node,
                staging_slot=swa_reservation.staging_slot,
                engine=swa_reservation.source.engine,
            )
        nvtx.end_range(nvtx_range)
        return GetTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free=buffer_to_free,
            num_gpu_blocks_to_transfer=num_gpu_blocks_to_transfer,
            deferred_inserts=deferred_inserts,
            swa_reservation=swa_reservation,
        )

    @_synchronized_cache_tree
    def put(self,
            request_id: int,
            token_ids: np.ndarray,
            token_mask: np.ndarray,
            slot_mapping: np.ndarray,
            dp_client_id: int,
            temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
            namespace: Optional[List[str]] = None,
            block_hashes: Optional[np.ndarray] = None) \
                -> Tuple[TransferOpGraph, np.ndarray, Callable, Dict, int]:
        req = self._prepare_request(token_ids, token_mask, slot_mapping, namespace,
                                   block_hashes=block_hashes)
        block_start_idx, block_end_idx = req.block_start_idx, req.block_end_idx
        # the mask should has a prefix of True
        assert block_start_idx == 0
        gpu_block_ids, sequence_meta = req.gpu_block_ids, req.sequence_meta

        assert not temp_cache_strategy.ignore_gpu
        if not self.cache_config.enable_remote or temp_cache_strategy.ignore_remote:
            plan = self._put_impl_cpu_ssd(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
            )
        else:
            plan = self._put_impl_with_remote(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
            )

        transfer_graph, task_end_op_id = add_virtual_op_for_multiple_finished_ops(
            plan.transfer_graph,
            plan.finished_ops_ids,
            dp_client_id,
        )
        return_mask = np.zeros_like(token_mask, dtype=np.bool_)
        mask_lo = (block_start_idx + plan.skipped_gpu_blocks) * self.tokens_per_block
        mask_hi = (block_start_idx + plan.skipped_gpu_blocks
                   + plan.num_gpu_blocks_to_transfer) * self.tokens_per_block
        return_mask[mask_lo:mask_hi] = True

        for device_type in plan.node_to_unlock:
            self.cache_engines[device_type].lock_node(plan.node_to_unlock[device_type])

        callback = TransferPlanHandle(
            complete=partial(self._transfer_callback,
                             node_to_unlock=plan.node_to_unlock,
                             buffer_to_free=plan.buffer_to_free,
                             deferred_inserts=plan.deferred_inserts,
                             tier_commits=plan.tier_commits,
                             deferred_release=plan.deferred_release),
            abort=partial(self._abort_transfer_plan,
                          node_to_unlock=plan.node_to_unlock,
                          buffer_to_free=plan.buffer_to_free,
                          deferred_inserts=plan.deferred_inserts,
                          tier_commits=plan.tier_commits,
                          deferred_release=plan.deferred_release),
        )

        op_callback_dict = plan.op_callback_dict

        # Update mempool metrics after PUT operation
        if self._metrics_collector is not None:
            self._update_mempool_metrics()

        return transfer_graph, return_mask, callback, op_callback_dict, task_end_op_id

    @staticmethod
    def _match_put_tier(engine, sequence_meta: SequenceMeta):
        # A PUT needs a local insert anchor, even when GET can use a peer.
        if isinstance(engine, HierarchyLRCacheEngine):
            return engine.match_local(sequence_meta)
        return engine.match(sequence_meta)

    @staticmethod
    def _put_fits(request_id: int, engine, required: int, protected_node,
                  *, optional: bool = False) -> bool:
        # PUT holds the cache tree lock through planning. Check the actual
        # shortfall, independent of the allocator's best-effort eviction target.
        pool = engine.mempool
        missing = required - pool.num_free_blocks
        if missing <= 0:
            return True
        index = engine.local_index if isinstance(engine, HierarchyLRCacheEngine) else engine.index
        if required <= pool.num_total_blocks and index.can_evict(missing, protected_node):
            return True
        if not optional:
            flexkv_logger.warning(
                f"PUT request {request_id} FAILED: insufficient {engine.device_type.name} capacity "
                f"(required={required}, free={pool.num_free_blocks}, total={pool.num_total_blocks})")
        return False

    def _put_impl_with_remote(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int) \
                -> PutTransferPlan:
        """Plan a PUT with the REMOTE tier eligible alongside CPU/SSD.

        Transfer pattern:

        GPU:   (skipped)  | fragment1      | fragment2      | (uncompleted block)
                               ↓                ↓
        CPU: (cpu cached) | fragment1(new) | fragment2(new) |
                                                ↓
        SSD:          (ssd cached)         | fragment2(new) |

        CPU:            ...           |     fragment3      |
                                               ↓ (from cpu)
        REMOTE:     (remote cached)   |   fragment3(new)   |

        """
        enable_gpu = not temp_cache_strategy.ignore_gpu
        enable_cpu = self.cache_config.enable_cpu
        enable_ssd = self.cache_config.enable_ssd and not temp_cache_strategy.ignore_ssd
        enable_remote = self.cache_config.enable_remote and not temp_cache_strategy.ignore_remote
        assert enable_gpu
        assert enable_cpu
        assert enable_remote
        assert self.cpu_cache_engine is not None
        assert self.remote_cache_engine is not None

        cpu_matched_result = self._match_put_tier(self.cpu_cache_engine, sequence_meta)
        cpu_matched_blocks = cpu_matched_result.physical_blocks[
            :cpu_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        num_skipped_blocks = len(cpu_matched_blocks)
        fragment12_num_blocks = len(gpu_block_ids) - num_skipped_blocks
        # Mooncake can still need an upload from an already cached CPU prefix.
        if fragment12_num_blocks == 0 and not self.use_mooncake_store_backend:
            return self._empty_put_return(request_id)
        if not self._put_fits(request_id, self.cpu_cache_engine, fragment12_num_blocks,
                              cpu_matched_result.last_node):
            return self._empty_put_return(request_id)

        ssd_matched_result = MatchResult()
        if enable_ssd:
            ssd_matched_result = self._match_put_tier(self.ssd_cache_engine, sequence_meta)
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        fragment2_num_blocks = len(gpu_block_ids) - len(ssd_matched_blocks)
        # SSD staging starts after the mounted prefix and after any blocks an
        # earlier PUT is still writing; those are mounted by that PUT first.
        ssd_start = block_mask_start + len(ssd_matched_blocks)
        if enable_ssd:
            num_inflight = self._ssd_inflight_run(
                sequence_meta, ssd_start, fragment2_num_blocks)
            ssd_start += num_inflight
            fragment2_num_blocks -= num_inflight
        if not enable_ssd or not self._admit_ssd_put(fragment2_num_blocks):
            fragment2_num_blocks = 0

        remote_matched_result = self._match_put_tier(self.remote_cache_engine, sequence_meta)
        remote_matched_blocks = remote_matched_result.physical_blocks[
            :remote_matched_result.num_matched_blocks][block_mask_start:block_mask_end]

        # NOTE: to avoid full kv repeating write in mooncake store.
        if self.use_mooncake_store_backend:
            kv_hit = int(getattr(remote_matched_result, "kv_matched_blocks", 0)
                         or remote_matched_result.num_matched_blocks)
            remote_put_hit_blocks = max(0, min(len(gpu_block_ids), kv_hit - block_mask_start))
            fragment3_num_blocks = len(gpu_block_ids) - remote_put_hit_blocks
        else:
            remote_put_hit_blocks = len(remote_matched_blocks)
            fragment3_num_blocks = len(gpu_block_ids) - len(remote_matched_blocks)

        # These writes are best effort. Skip only the tier that cannot fit,
        # before take() can evict any of its existing blocks.
        if fragment2_num_blocks > 0 and not self._put_fits(
                request_id, self.ssd_cache_engine, fragment2_num_blocks,
                ssd_matched_result.last_node, optional=True):
            fragment2_num_blocks = 0
        if (fragment3_num_blocks > 0 and not self.use_mooncake_store_backend
                and not self._put_fits(request_id, self.remote_cache_engine, fragment3_num_blocks,
                                       remote_matched_result.last_node, optional=True)):
            fragment3_num_blocks = 0

        if (fragment12_num_blocks == 0
                and fragment2_num_blocks == 0
                and fragment3_num_blocks == 0):
            return self._empty_put_return(request_id)

        fragment12_gpu_blocks = gpu_block_ids[num_skipped_blocks:]

        fragment12_cpu_blocks = self.cpu_cache_engine.take(
            num_required_blocks=fragment12_num_blocks,
            protected_node=cpu_matched_result.last_node,
            strict=False
        )
        if len(fragment12_cpu_blocks) < fragment12_num_blocks:
            self.cpu_cache_engine.recycle(fragment12_cpu_blocks)
            return self._empty_put_return(request_id)
        put_to_ssd = False
        if enable_ssd and fragment2_num_blocks > 0:
            fragment2_ssd_blocks = self.ssd_cache_engine.take(
                num_required_blocks=fragment2_num_blocks,
                protected_node=ssd_matched_result.last_node,
                strict=False
            )
            if len(fragment2_ssd_blocks) == fragment2_num_blocks:
                put_to_ssd = True
            else:
                self.ssd_cache_engine.recycle(fragment2_ssd_blocks)
        else:
            fragment2_ssd_blocks = np.array([], dtype=np.int64)
        put_to_remote = False
        if fragment3_num_blocks > 0:
            fragment3_remote_blocks = self.remote_cache_engine.take(
                num_required_blocks=fragment3_num_blocks,
                protected_node = remote_matched_result.last_node,
                strict=False
            )
            if len(fragment3_remote_blocks) == fragment3_num_blocks:
                put_to_remote = True
            else:
                self.remote_cache_engine.recycle(fragment3_remote_blocks)
        else:
            fragment3_remote_blocks = np.array([], dtype=np.int64)

        cpu_swa_slot = -1
        ssd_swa_slot = -1
        remote_swa_slot = -1
        mooncake_swa_tail_hash: Optional[str] = None

        if self.swa_op_constructor.enabled and not temp_cache_strategy.ignore_swa:
            cpu_swa_slot = self.cpu_cache_engine._alloc_swa_slot(
                cpu_matched_result.last_node)
            if cpu_swa_slot >= 0 and put_to_ssd:
                ssd_swa_slot = self.ssd_cache_engine._alloc_swa_slot(
                    ssd_matched_result.last_node)
            if (cpu_swa_slot >= 0 and
                    (not put_to_ssd or ssd_swa_slot >= 0) and
                    put_to_remote):
                if self.use_mooncake_store_backend:
                    # Key-addressed store: no remote slot to reserve / mount.
                    # SWA snapshot keyed by the tail hash of the written prefix.
                    tail_idx = block_mask_start + len(gpu_block_ids) - 1
                    mooncake_swa_tail_hash = str(
                        sequence_meta.block_hashes[tail_idx])
                else:
                    remote_swa_slot = self.remote_cache_engine._alloc_swa_slot(
                        remote_matched_result.last_node)
            if (cpu_swa_slot < 0 or
                    (put_to_ssd and ssd_swa_slot < 0) or
                    (put_to_remote and remote_swa_slot < 0
                     and mooncake_swa_tail_hash is None)):
                return self._fail_put_before_insert(
                    request_id=request_id,
                    reason="swa_slot_alloc_failed",
                    cpu_blocks=fragment12_cpu_blocks,
                    cpu_swa_slot=cpu_swa_slot,
                    ssd_blocks=fragment2_ssd_blocks if put_to_ssd else None,
                    ssd_swa_slot=ssd_swa_slot,
                    remote_blocks=fragment3_remote_blocks if put_to_remote else None,
                    remote_swa_slot=remote_swa_slot,
                )

        transfer_graph = TransferOpGraph()
        finished_ops_ids = []
        op_d2h = None
        if fragment12_num_blocks > 0:
            op_d2h = TransferOp(
                graph_id=transfer_graph.graph_id,
                transfer_type=TransferType.D2H,
                src_block_ids=fragment12_gpu_blocks,
                dst_block_ids=fragment12_cpu_blocks,
                dp_client_id=dp_client_id,
            )
            flexkv_logger.info(
                "[FlexKV-SEGV-DEBUG] cache_engine create D2H op (global_put) "
                f"request_id={request_id}, op_id={op_d2h.op_id}, "
                f"graph_id={transfer_graph.graph_id}, dp_client_id={dp_client_id}, "
                f"fragment12_num_blocks={fragment12_num_blocks}, "
                f"fragment2_num_blocks={fragment2_num_blocks}, "
                f"fragment3_num_blocks={fragment3_num_blocks}, "
                f"{summarize_id_tensor('gpu_src', fragment12_gpu_blocks)}, "
                f"{summarize_id_tensor('cpu_dst', fragment12_cpu_blocks)}"
            )
            transfer_graph.add_transfer_op(op_d2h)
            finished_ops_ids.append(op_d2h.op_id)

        op_h2disk = None
        if put_to_ssd:
            if len(fragment12_cpu_blocks) < fragment2_num_blocks:
                num_needed_from_cpu_matched = fragment2_num_blocks - len(fragment12_cpu_blocks)
                fragment2_cpu_blocks = np.concatenate([cpu_matched_blocks[len(cpu_matched_blocks) - num_needed_from_cpu_matched:], \
                    fragment12_cpu_blocks])
            else:
                fragment2_cpu_blocks = fragment12_cpu_blocks[len(fragment12_cpu_blocks) - fragment2_num_blocks:]
            op_h2disk = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.H2DISK,
                src_block_ids = fragment2_cpu_blocks,
                dst_block_ids = fragment2_ssd_blocks,
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_h2disk)

            if op_d2h is not None:
                transfer_graph.add_dependency(op_h2disk.op_id, op_d2h.op_id)

        op_h2remote = None
        if put_to_remote:
            if fragment3_num_blocks > fragment12_num_blocks:
                extra_num_cpu_blocks = fragment3_num_blocks - fragment12_num_blocks
                fragment3_cpu_blocks = np.concatenate([
                    cpu_matched_blocks[len(cpu_matched_blocks) - extra_num_cpu_blocks:],
                    fragment12_cpu_blocks])
            else:
                fragment3_cpu_blocks = fragment12_cpu_blocks[len(fragment12_cpu_blocks) - fragment3_num_blocks:]
            mooncake_block_hashes = None
            if self.use_mooncake_store_backend:
                mooncake_block_hashes = sequence_meta.block_hashes[
                    block_mask_start + remote_put_hit_blocks:
                    block_mask_start + remote_put_hit_blocks + fragment3_num_blocks
                ]
            op_h2remote = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.H2REMOTE,
                src_block_ids = fragment3_cpu_blocks,
                dst_block_ids = fragment3_remote_blocks,
                dp_client_id = dp_client_id,
                mooncake_store_block_hashes = mooncake_block_hashes,
            )
            transfer_graph.add_transfer_op(op_h2remote)
            if op_d2h is not None:
                transfer_graph.add_dependency(op_h2remote.op_id, op_d2h.op_id)

        if op_d2h is None:
            assert self.use_mooncake_store_backend
            if op_h2disk is not None:
                finished_ops_ids.append(op_h2disk.op_id)
            if op_h2remote is not None:
                finished_ops_ids.append(op_h2remote.op_id)

        swa_ops = SWAPutChainOpIds()
        if cpu_swa_slot >= 0:
            empty = np.array([], dtype=np.int64)
            put_remote_via_mooncake = (
                mooncake_swa_tail_hash is not None and cpu_swa_slot >= 0)
            if remote_swa_slot >= 0:
                remote_slot_ids = np.array([remote_swa_slot], dtype=np.int64)
            elif put_remote_via_mooncake:
                remote_slot_ids = np.array([0], dtype=np.int64) # slot 0 will not be used in mooncake store backend.
            else:
                remote_slot_ids = empty
            swa_ops = self.swa_op_constructor.build_put_chain(
                transfer_graph,
                gpu_slot_ids=self._SWA_GPU_PLACEHOLDER.copy(),
                cpu_slot_ids=np.array([cpu_swa_slot], dtype=np.int64),
                ssd_slot_ids=(np.array([ssd_swa_slot], dtype=np.int64)
                              if ssd_swa_slot >= 0 else empty),
                remote_slot_ids=remote_slot_ids,
                dp_client_id=dp_client_id,
                return_op_ids=True,
                mooncake_tail_hashes=(
                    [mooncake_swa_tail_hash] if put_remote_via_mooncake else None),
            )
            assert swa_ops.d2h_id is not None
            if put_to_ssd:
                assert swa_ops.h2disk_id is not None
            if put_to_remote and (remote_swa_slot >= 0 or put_remote_via_mooncake):
                assert swa_ops.h2remote_id is not None
            finished_ops_ids.append(swa_ops.d2h_id)

        # Insert-after: nothing is mounted on any radix tree at plan time. Each
        # tier's staging (and its SWA slot) stays detached until the ops that
        # write *that tier* have completed, then _commit_deferred_insert
        # fresh-rematches it and publishes only the prefix actually written.
        # PUT reports success at its D2H (see KVTaskManager.check_completed),
        # so making the CPU tier wait for H2DISK/H2REMOTE would put CPU reuse
        # behind SSD/REMOTE latency, and an H2DISK failure would abort the plan
        # and discard a CPU copy that was written correctly.
        deferred_inserts: List[DeferredCacheInsert] = []
        tier_commits: List[DeferredTierCommit] = []
        deferred_release = DeferredRelease()
        op_callback_dict: Dict[int, Callable] = {}
        node_to_unlock = {}
        requested_end = block_mask_start + len(gpu_block_ids)
        if fragment12_num_blocks > 0 or cpu_swa_slot >= 0:
            self._schedule_tier_commit(
                DeferredCacheInsert(
                    device_type=DeviceType.CPU,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment12_cpu_blocks,
                    staged_start_block=block_mask_start + num_skipped_blocks,
                    remote_start_block=block_mask_start + num_skipped_blocks,
                    requested_end_block=requested_end,
                    swa_slot=cpu_swa_slot,
                    publish_to_peer=self.cache_config.enable_p2p_cpu,
                ),
                [op_d2h.op_id if op_d2h is not None else None,
                 swa_ops.d2h_id if cpu_swa_slot >= 0 else None],
                tier_commits, deferred_inserts, deferred_release,
                op_callback_dict, self._commit_tier_on_write)
        if put_to_ssd:
            self._schedule_tier_commit(
                DeferredCacheInsert(
                    device_type=DeviceType.SSD,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment2_ssd_blocks,
                    staged_start_block=ssd_start,
                    remote_start_block=ssd_start,
                    requested_end_block=requested_end,
                    swa_slot=ssd_swa_slot,
                    publish_to_peer=self.cache_config.enable_p2p_ssd,
                ),
                [op_h2disk.op_id if op_h2disk is not None else None,
                 swa_ops.h2disk_id if ssd_swa_slot >= 0 else None],
                tier_commits, deferred_inserts, deferred_release,
                op_callback_dict, self._commit_tier_on_write)
            self._track_ssd_inflight(
                sequence_meta, ssd_start, requested_end, deferred_release)
        if put_to_remote and not self.use_mooncake_store_backend:
            # Mooncake-store is key-addressed: the worker writes the keys and
            # there is no local remote index to mount.
            self._schedule_tier_commit(
                DeferredCacheInsert(
                    device_type=DeviceType.REMOTE,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment3_remote_blocks,
                    staged_start_block=block_mask_start + remote_put_hit_blocks,
                    remote_start_block=block_mask_start + remote_put_hit_blocks,
                    requested_end_block=requested_end,
                    swa_slot=remote_swa_slot,
                    publish_to_peer=self.enable_kv_sharing,
                ),
                [op_h2remote.op_id if op_h2remote is not None else None,
                 swa_ops.h2remote_id if remote_swa_slot >= 0 else None],
                tier_commits, deferred_inserts, deferred_release,
                op_callback_dict, self._commit_tier_on_write)
        elif remote_swa_slot >= 0:
            self.remote_cache_engine._free_swa_slot(remote_swa_slot)
            remote_swa_slot = -1

        # Existing cached blocks may feed H2DISK/H2REMOTE while the graph is
        # running. Pin their deepest node until every consumer finishes.
        cpu_anchor = cpu_matched_result.last_node
        if len(cpu_matched_blocks) > 0 and cpu_anchor is not None:
            node_to_unlock[DeviceType.CPU] = cpu_anchor
        ssd_anchor = ssd_matched_result.last_node
        if (put_to_ssd and len(ssd_matched_blocks) > 0
                and ssd_anchor is not None):
            node_to_unlock[DeviceType.SSD] = ssd_anchor
        # The remote staging is published *after* it starts, at
        # ``staged_start_block == block_mask_start + remote_put_hit_blocks``.
        # ``take(protected_node=...)`` only guards that prefix while this plan
        # allocates; once planning returns, a concurrent allocation can evict
        # the matched remote prefix and _commit_deferred_insert would then see
        # ``current_blocks < staged_start_block`` and throw away a suffix this
        # graph successfully wrote. Pin the anchor for the plan's lifetime,
        # exactly like CPU and SSD. (Mooncake-store is key-addressed: no local
        # index node exists and lock_node/unlock are no-ops there.)
        remote_anchor = remote_matched_result.last_node
        if (put_to_remote and not self.use_mooncake_store_backend
                and len(remote_matched_blocks) > 0
                and remote_anchor is not None):
            node_to_unlock[DeviceType.REMOTE] = remote_anchor
        skipped_gpu_blocks = len(cpu_matched_blocks)
        return PutTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free={},
            num_gpu_blocks_to_transfer=len(fragment12_gpu_blocks),
            skipped_gpu_blocks=skipped_gpu_blocks,
            deferred_inserts=deferred_inserts,
            tier_commits=tier_commits,
            deferred_release=deferred_release,
        )

    def _put_impl_cpu_ssd(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int) \
                -> PutTransferPlan:
        """Plan a PUT through CPU/SSD without the REMOTE tier.

        Transfer pattern:

        GPU:   (skipped)  | fragment1      | fragment2      | (uncompleted block)
                                ↓                ↓
        CPU: (cpu cached) | fragment1(new) | fragment2(new) |
                                                 ↓
        SSD:          (ssd cached)         | fragment2(new) |

        """
        enable_gpu = not temp_cache_strategy.ignore_gpu
        enable_cpu = self.cache_config.enable_cpu
        enable_ssd = self.cache_config.enable_ssd and not temp_cache_strategy.ignore_ssd
        enable_gds = self.cache_config.enable_gds and not temp_cache_strategy.ignore_gds
        assert enable_gpu
        assert enable_cpu
        assert self.cpu_cache_engine is not None

        cpu_matched_result = self._match_put_tier(self.cpu_cache_engine, sequence_meta)
        cpu_matched_blocks = cpu_matched_result.physical_blocks[
            :cpu_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        num_skipped_blocks = len(cpu_matched_blocks)
        fragment12_num_blocks = len(gpu_block_ids) - num_skipped_blocks
        if fragment12_num_blocks == 0:
            return self._empty_put_return(request_id)
        if not self._put_fits(request_id, self.cpu_cache_engine, fragment12_num_blocks,
                              cpu_matched_result.last_node):
            return self._empty_put_return(request_id)

        ssd_matched_result = MatchResult()
        if enable_ssd:
            ssd_matched_result = self._match_put_tier(self.ssd_cache_engine, sequence_meta)
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        fragment2_num_blocks = len(gpu_block_ids) - len(ssd_matched_blocks)
        # SSD staging starts after the mounted prefix and after any blocks an
        # earlier PUT is still writing; those are mounted by that PUT first.
        ssd_start = block_mask_start + len(ssd_matched_blocks)
        if enable_ssd:
            num_inflight = self._ssd_inflight_run(
                sequence_meta, ssd_start, fragment2_num_blocks)
            ssd_start += num_inflight
            fragment2_num_blocks -= num_inflight
        if not enable_ssd or not self._admit_ssd_put(fragment2_num_blocks):
            fragment2_num_blocks = 0

        if enable_ssd and not self._put_fits(
                request_id, self.ssd_cache_engine, fragment2_num_blocks, ssd_matched_result.last_node):
            return self._empty_put_return(request_id)

        fragment12_gpu_blocks = gpu_block_ids[num_skipped_blocks:]
        fragment12_cpu_blocks = self.cpu_cache_engine.take(
            num_required_blocks=fragment12_num_blocks,
            protected_node=cpu_matched_result.last_node,
            strict=False
        )
        # Distributed leases can still prevent an otherwise feasible allocation.
        if len(fragment12_cpu_blocks) < fragment12_num_blocks:
            flexkv_logger.warning(
                f"PUT request {request_id} FAILED: "
                f"CPU={len(fragment12_cpu_blocks)}/{fragment12_num_blocks}")
            self.cpu_cache_engine.recycle(fragment12_cpu_blocks)
            return self._empty_put_return(request_id)

        fragment2_ssd_blocks = np.array([], dtype=np.int64)
        if fragment2_num_blocks > 0:
            fragment2_ssd_blocks = self.ssd_cache_engine.take(
                num_required_blocks=fragment2_num_blocks,
                protected_node=ssd_matched_result.last_node,
                strict=False
            )
            if len(fragment2_ssd_blocks) < fragment2_num_blocks:
                flexkv_logger.warning(
                    f"PUT request {request_id} FAILED: "
                    f"SSD={len(fragment2_ssd_blocks)}/{fragment2_num_blocks}")
                self.cpu_cache_engine.recycle(fragment12_cpu_blocks)
                self.ssd_cache_engine.recycle(fragment2_ssd_blocks)
                return self._empty_put_return(request_id)

        cpu_swa_slot = -1
        ssd_swa_slot = -1

        if self.swa_op_constructor.enabled and not temp_cache_strategy.ignore_swa:
            cpu_swa_slot = self.cpu_cache_engine._alloc_swa_slot(
                cpu_matched_result.last_node)
            if cpu_swa_slot >= 0 and fragment2_num_blocks > 0:
                ssd_swa_slot = self.ssd_cache_engine._alloc_swa_slot(
                    ssd_matched_result.last_node)
            if (cpu_swa_slot < 0 or
                    (fragment2_num_blocks > 0 and ssd_swa_slot < 0)):
                return self._fail_put_before_insert(
                    request_id=request_id,
                    reason="swa_slot_alloc_failed",
                    cpu_blocks=fragment12_cpu_blocks,
                    cpu_swa_slot=cpu_swa_slot,
                    ssd_blocks=fragment2_ssd_blocks if enable_ssd else None,
                    ssd_swa_slot=ssd_swa_slot,
                )

        transfer_graph = TransferOpGraph()
        finished_ops_ids = []

        op_d2h = TransferOp(
            graph_id = transfer_graph.graph_id,
            transfer_type = TransferType.D2H,
            src_block_ids = fragment12_gpu_blocks,
            dst_block_ids = fragment12_cpu_blocks,
            dp_client_id = dp_client_id,
        )
        flexkv_logger.info(
            "[FlexKV-SEGV-DEBUG] cache_engine create D2H op (local_put) "
            f"request_id={request_id}, op_id={op_d2h.op_id}, "
            f"graph_id={transfer_graph.graph_id}, dp_client_id={dp_client_id}, "
            f"fragment12_num_blocks={fragment12_num_blocks}, "
            f"fragment2_num_blocks={fragment2_num_blocks}, "
            f"{summarize_id_tensor('gpu_src', fragment12_gpu_blocks)}, "
            f"{summarize_id_tensor('cpu_dst', fragment12_cpu_blocks)}"
        )
        transfer_graph.add_transfer_op(op_d2h)
        finished_ops_ids.append(op_d2h.op_id)

        op_h2disk = None
        if fragment2_num_blocks > 0:
            if len(fragment12_cpu_blocks) < fragment2_num_blocks:
                flexkv_logger.warning(f"fragment12_cpu_blocks: {len(fragment12_cpu_blocks)}, "
                                      f"fragment2_num_blocks: {fragment2_num_blocks}, "
                                      f"cpu match blocks are bigger than SSD match blocks number. "
                                      f"This should not often happen if CPU cache size is smaller than SSD cache size.")
                num_needed_from_cpu_matched = fragment2_num_blocks - len(fragment12_cpu_blocks)
                fragment2_cpu_blocks = np.concatenate([cpu_matched_blocks[len(cpu_matched_blocks) - num_needed_from_cpu_matched:], \
                    fragment12_cpu_blocks])
            else:
                fragment2_cpu_blocks = fragment12_cpu_blocks[len(fragment12_cpu_blocks) - fragment2_num_blocks:]
            op_h2disk = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.H2DISK,
                src_block_ids = fragment2_cpu_blocks,
                dst_block_ids = fragment2_ssd_blocks,
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_h2disk)

            transfer_graph.add_dependency(op_h2disk.op_id, op_d2h.op_id)

        swa_ops = SWAPutChainOpIds()
        if cpu_swa_slot >= 0:
            empty = np.array([], dtype=np.int64)
            swa_ops = self.swa_op_constructor.build_put_chain(
                transfer_graph,
                gpu_slot_ids=self._SWA_GPU_PLACEHOLDER.copy(),
                cpu_slot_ids=np.array([cpu_swa_slot], dtype=np.int64),
                ssd_slot_ids=(np.array([ssd_swa_slot], dtype=np.int64)
                              if ssd_swa_slot >= 0 else empty),
                remote_slot_ids=empty,
                dp_client_id=dp_client_id,
                return_op_ids=True,
            )
            assert swa_ops.d2h_id is not None
            if fragment2_num_blocks > 0:
                assert swa_ops.h2disk_id is not None
            finished_ops_ids.append(swa_ops.d2h_id)

        """stage for insert-after publication"""
        # Nothing is mounted on the radix tree yet: each tier's staged blocks
        # (and its SWA slot) are published by _commit_deferred_insert once the
        # ops writing *that tier* have completed. CPU therefore becomes readable
        # at the D2H -- the op PUT already reports success on -- instead of
        # waiting on H2DISK, and survives an H2DISK failure.
        deferred_inserts: List[DeferredCacheInsert] = []
        tier_commits: List[DeferredTierCommit] = []
        deferred_release = DeferredRelease()
        op_callback_dict: Dict[int, Callable] = {}
        requested_end = block_mask_start + len(gpu_block_ids)
        self._schedule_tier_commit(
            DeferredCacheInsert(
                device_type=DeviceType.CPU,
                sequence_meta=sequence_meta,
                physical_blocks=fragment12_cpu_blocks,
                staged_start_block=block_mask_start + num_skipped_blocks,
                remote_start_block=block_mask_start + num_skipped_blocks,
                requested_end_block=requested_end,
                swa_slot=cpu_swa_slot,
                publish_to_peer=self.cache_config.enable_p2p_cpu,
            ),
            [op_d2h.op_id,
             swa_ops.d2h_id if cpu_swa_slot >= 0 else None],
            tier_commits, deferred_inserts, deferred_release,
            op_callback_dict, self._commit_tier_on_write)
        if len(fragment2_ssd_blocks) > 0:
            self._schedule_tier_commit(
                DeferredCacheInsert(
                    device_type=DeviceType.SSD,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment2_ssd_blocks,
                    staged_start_block=ssd_start,
                    remote_start_block=ssd_start,
                    requested_end_block=requested_end,
                    swa_slot=ssd_swa_slot,
                    publish_to_peer=self.cache_config.enable_p2p_ssd,
                ),
                [op_h2disk.op_id if op_h2disk is not None else None,
                 swa_ops.h2disk_id if ssd_swa_slot >= 0 else None],
                tier_commits, deferred_inserts, deferred_release,
                op_callback_dict, self._commit_tier_on_write)
            self._track_ssd_inflight(
                sequence_meta, ssd_start, requested_end, deferred_release)
        elif ssd_swa_slot >= 0:
            self.ssd_cache_engine._free_swa_slot(ssd_swa_slot)
            ssd_swa_slot = -1

        # Pin the matched prefixes: they source this graph's H2DISK reads.
        node_to_unlock = {}
        if len(cpu_matched_blocks) > 0 and cpu_matched_result.last_node is not None:
            node_to_unlock[DeviceType.CPU] = cpu_matched_result.last_node
        if (len(fragment2_ssd_blocks) > 0 and len(ssd_matched_blocks) > 0
                and ssd_matched_result.last_node is not None):
            node_to_unlock[DeviceType.SSD] = ssd_matched_result.last_node

        skipped_gpu_blocks = len(cpu_matched_blocks)
        return PutTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free={},
            num_gpu_blocks_to_transfer=len(fragment12_gpu_blocks),
            skipped_gpu_blocks=skipped_gpu_blocks,
            deferred_inserts=deferred_inserts,
            tier_commits=tier_commits,
            deferred_release=deferred_release,
        )

    def _ssd_inflight_run(self, sequence_meta: SequenceMeta,
                          first_block: int, num_blocks: int) -> int:
        """Number of blocks from ``first_block`` that an earlier PUT is still
        writing to SSD (at most ``num_blocks``).

        SSD blocks are mounted only after their H2DISK completes, so without
        this a follow-up PUT of the same prefix would write it a second time.
        The single H2DISK worker completes writes in submission order, so the
        earlier PUT mounts the prefix before this PUT mounts its suffix; if it
        fails or is evicted first, the suffix is discarded at commit.
        """
        if not self._ssd_inflight_dedup or not self._ssd_inflight:
            return 0
        hashes = sequence_meta.block_hashes
        n = 0
        while n < num_blocks and int(hashes[first_block + n]) in self._ssd_inflight:
            n += 1
        return n

    def _admit_ssd_put(self, num_blocks: int) -> bool:
        """Whether a PUT may add ``num_blocks`` SSD writes to the queue
        (``FLEXKV_SSD_MAX_INFLIGHT_BLOCKS``, 0 = no limit)."""
        return not (num_blocks > 0 and self._ssd_max_inflight_blocks > 0
                    and self._ssd_inflight_blocks > 0
                    and self._ssd_inflight_blocks + num_blocks
                    > self._ssd_max_inflight_blocks)

    def _track_ssd_inflight(self, sequence_meta: SequenceMeta, start: int,
                            end: int, release: DeferredRelease) -> None:
        """Register blocks [start, end) as in flight until the graph drains."""
        hashes = [int(h) for h in sequence_meta.block_hashes[start:end]]
        if not hashes:
            return
        inflight = self._ssd_inflight
        for h in hashes:
            inflight[h] = inflight.get(h, 0) + 1
        self._ssd_inflight_blocks += len(hashes)

        def _untrack() -> None:
            for h in hashes:
                n = inflight.pop(h) - 1
                if n > 0:
                    inflight[h] = n
            self._ssd_inflight_blocks -= len(hashes)

        release.finalizers.append(_untrack)

    @staticmethod
    def _matched_boundary_node(current_match, matched_blocks: int):
        """Return the matched node only when ``matched_blocks`` ends on it."""
        if int(current_match.num_matched_blocks) != matched_blocks:
            return None
        node = current_match.last_node
        if node is None:
            return None
        if int(current_match.last_node_matched_length) != int(node.size()):
            return None
        return node

    @staticmethod
    def _release_pending_swa_slot(
            engine, pending: DeferredCacheInsert,
            release: Optional["DeferredRelease"] = None) -> None:
        if pending.swa_slot < 0:
            return
        if release is not None:
            # The SWA write-through chain may still be reading this slot.
            release.free_swa_slot(engine, pending.swa_slot)
            return
        engine._free_swa_slot(pending.swa_slot)

    def _discard_deferred_insert(
            self, engine, pending: DeferredCacheInsert,
            physical_blocks: np.ndarray,
            release: Optional["DeferredRelease"] = None) -> None:
        """Release staging that is still wholly owned by this request.

        ``release`` defers the recycle to graph completion: on an early tier
        commit the blocks are still the source of this graph's remaining ops.
        """
        if release is not None:
            release.recycle(engine, physical_blocks)
        else:
            engine.recycle(physical_blocks)
        self._release_pending_swa_slot(engine, pending, release)

    @staticmethod
    def _publish_pending_swa_slot(
            engine, pending: DeferredCacheInsert, node) -> None:
        if pending.swa_slot < 0:
            return
        if node is None or node.has_swa():
            engine._free_swa_slot(pending.swa_slot)
            return
        engine.index.set_swa(node, int(pending.swa_slot))
        engine._drain_unmounted_swa_slots()

    @staticmethod
    def _record_deferred_publish(
            pending: DeferredCacheInsert,
            published_end_block: int,
            reason: str,
            failed: bool = False) -> None:
        """Report how many remote blocks became matchable after commit."""
        publish_result = pending.publish_result
        if publish_result is None:
            return
        published_remote = max(
            0, int(published_end_block) - int(pending.remote_start_block))
        publish_result.record(
            published_remote, reason=reason, failed=failed)

    def _commit_deferred_insert(
            self, pending: DeferredCacheInsert,
            release: Optional["DeferredRelease"] = None):
        """Fresh-rematch and atomically publish one valid staging prefix.

        When ``pending.publish_result`` is set (CPU Mooncake loads), every
        normal return path records the published remote-block count so
        prefetch finalize can clamp ``return_mask`` to what the radix tree
        actually mounts — not only what REMOTE2H transferred.

        ``release`` is set when this commit runs *before* the graph drains (a
        per-tier PUT commit, so the tier is readable at its own completion).
        Every block this call gives up, and every SWA slot it frees or mounts,
        is parked there instead of being applied immediately: the graph's
        remaining ops still read those buffers.
        """
        engine = self.cache_engines[pending.device_type]
        physical_blocks = np.asarray(pending.physical_blocks, dtype=np.int64)
        staged_blocks = pending.requested_end_block - pending.staged_start_block
        remote_blocks = pending.requested_end_block - pending.remote_start_block
        if (staged_blocks != len(physical_blocks)
                or pending.staged_start_block > pending.remote_start_block
                or remote_blocks < 0):
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            flexkv_logger.error(
                "Invalid deferred cache insert range: "
                f"staged=[{pending.staged_start_block}, "
                f"{pending.requested_end_block}), "
                f"remote_start={pending.remote_start_block}, "
                f"physical_blocks={len(physical_blocks)}")
            self._record_deferred_publish(
                pending, pending.remote_start_block, "invalid_range", failed=True)
            return None

        if pending.load_result is None:
            publish_end = pending.requested_end_block
        else:
            successful_remote = pending.load_result.successful_prefix(remote_blocks)
            publish_end = pending.remote_start_block + successful_remote

        # Joint Full+SWA prefetch guard: SWA is mounted ONLY when Full commit
        # reaches the SWA anchor AND the SWA op reported success. On any partial
        # (Full short of the anchor, SWA REMOTE2H failed, or SWA result missing)
        # we free the SWA slot and fall through to publish only the Full prefix.
        # This preserves the tree invariant "node has SWA => Full is cached up
        # to this node" (SWA-I1) at prefetch-commit time.
        if pending.swa_slot >= 0 and pending.swa_anchor_block >= 0:
            swa_covered = publish_end >= (pending.swa_anchor_block + 1)
            swa_ok = (
                pending.swa_load_result is not None
                and pending.swa_load_result.block_results is not None
                and len(pending.swa_load_result.block_results) > 0
                and all(pending.swa_load_result.block_results)
            )
            if not (swa_covered and swa_ok):
                self._release_pending_swa_slot(engine, pending, release)
                pending = replace(pending, swa_slot=-1)

        # Hierarchical engines must rematch their local tree. match() may choose
        # a distributed peer node, which is not a valid insertion anchor here.
        match_local = getattr(engine, "match_local", None)
        try:
            current_match = (
                match_local(pending.sequence_meta)
                if callable(match_local)
                else engine.match(pending.sequence_meta)
            )
        except Exception:
            # No radix mutation has started, so all staging is still ours.
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "rematch_error", failed=True)
            raise
        current_blocks = int(current_match.num_matched_blocks)

        # A concurrent writer may have published a shorter prefix than the one
        # this staging starts at, leaving a hole we cannot bridge. The staged
        # allocation is still ours and is safe to recycle.
        if current_blocks < pending.staged_start_block:
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "rematch_stale")
            return None

        if current_blocks >= publish_end:
            if release is not None:
                release.recycle(engine, physical_blocks)
            else:
                engine.recycle(physical_blocks)
            boundary_node = self._matched_boundary_node(
                current_match, pending.requested_end_block)
            if pending.swa_slot >= 0:
                if boundary_node is None or publish_end != pending.requested_end_block:
                    self._release_pending_swa_slot(engine, pending, release)
                elif release is not None:
                    release.publish_swa_slot(engine, pending, boundary_node)
                else:
                    self._publish_pending_swa_slot(
                        engine, pending, boundary_node)
            # Tree already covers the transferred prefix — still usable.
            self._record_deferred_publish(
                pending, publish_end, "already_covered")
            return boundary_node

        successful_staged_blocks = publish_end - pending.staged_start_block
        if successful_staged_blocks <= 0:
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "zero_prefix")
            return None

        skipped_blocks = current_blocks - pending.staged_start_block
        blocks_to_insert = physical_blocks[
            skipped_blocks:successful_staged_blocks]

        try:
            node = engine.insert(
                pending.sequence_meta,
                blocks_to_insert,
                num_insert_blocks=publish_end,
                match_result=current_match,
            )
        except RuntimeError as error:
            # The radix guard raises before any mutation and deliberately leaves
            # block ownership with the caller. Other insert failures may happen
            # after mutation, so keep those fail-closed.
            if not str(error).startswith("radix insert conflict:"):
                self._release_pending_swa_slot(engine, pending, release)
                self._record_deferred_publish(
                    pending, pending.remote_start_block, "insert_error", failed=True)
                raise
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_conflict")
            return None
        except Exception:
            self._release_pending_swa_slot(engine, pending, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_error", failed=True)
            raise
        if node is None:
            self._discard_deferred_insert(
                engine, pending, physical_blocks, release)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_none")
            return None

        unused_blocks = np.concatenate((
            physical_blocks[:skipped_blocks],
            physical_blocks[successful_staged_blocks:],
        ))
        if len(unused_blocks) > 0:
            if release is not None:
                release.recycle(engine, unused_blocks)
            else:
                engine.recycle(unused_blocks)

        if pending.swa_slot >= 0:
            if publish_end != pending.requested_end_block:
                self._release_pending_swa_slot(engine, pending, release)
            elif release is not None:
                release.publish_swa_slot(engine, pending, node)
            else:
                self._publish_pending_swa_slot(engine, pending, node)

        if pending.publish_to_peer:
            engine.local_index.insert_and_publish(node)
        self._record_deferred_publish(pending, publish_end, "ok")
        return node

    @_synchronized_cache_tree
    def _commit_tier_on_write(
            self,
            tier: DeferredTierCommit,
            release: "DeferredRelease",
            completed_op: Optional[CompletedOp] = None) -> None:
        """Publish one tier as soon as its own writers have all completed.

        Registered on every op that writes this tier. The last one runs the
        commit, so the tier is matchable from that moment on -- a PUT that
        reports success at its D2H makes the CPU copy readable there, instead
        of making it wait on H2DISK/H2REMOTE (and instead of losing it entirely
        when a lower tier later fails and aborts the plan).

        A failed writer leaves the staging unpublished: ``block_results`` that
        are not all-True mean part of this tier was never written, and
        insert-after must not mount a block whose KV is missing. The plan's
        graph-completion / abort path then discards it as before.
        """
        if tier.committed or tier.failed:
            return
        if (completed_op is not None
                and (completed_op.failed
                     or (completed_op.block_results is not None
                         and not all(completed_op.block_results)))):
            # Fail closed: leave ``committed`` False so the graph-completion /
            # abort path still discards the staging.
            tier.remaining = 0
            tier.failed = True
            return
        tier.remaining -= 1
        if tier.remaining > 0:
            return
        tier.committed = True
        pending = tier.pending
        engine = self.cache_engines[pending.device_type]
        try:
            node = self._commit_deferred_insert(pending, release=release)
        except Exception:
            publish_result = getattr(pending, "publish_result", None)
            if (publish_result is not None
                    and publish_result.published_remote_blocks is None):
                publish_result.record_failure("callback_error")
            flexkv_logger.error(
                "Deferred tier publication failed: "
                f"device={pending.device_type.name}",
                exc_info=True,
            )
            return
        if node is None:
            return
        # Hold the freshly published prefix until the graph drains: the
        # remaining ops still read these blocks, and nothing else pins them.
        engine.lock_node(node)
        tier.pinned_node = node

    @staticmethod
    def _schedule_tier_commit(
            pending: DeferredCacheInsert,
            writer_op_ids: List[Optional[int]],
            tier_commits: List[DeferredTierCommit],
            deferred_inserts: List[DeferredCacheInsert],
            release: DeferredRelease,
            op_callback_dict: Dict[int, Callable],
            commit: Callable) -> None:
        """Route one tier to per-writer publication, or leave it whole-graph.

        ``writer_op_ids`` are the ops that write this tier (full-KV plus its SWA
        op when one was planned); ``None`` entries mean the op was not planned.
        With at least one writer the tier commits on the last of them, so it is
        matchable from that moment instead of waiting on lower tiers. With none
        -- which happens only on paths that plan no writer for the tier at all
        -- it stays on the whole-graph ``deferred_inserts`` path.
        """
        writers = [op_id for op_id in writer_op_ids if op_id is not None]
        if not writers:
            deferred_inserts.append(pending)
            return
        tier = DeferredTierCommit(pending=pending, remaining=len(writers))
        tier_commits.append(tier)
        for op_id in writers:
            # One writer op writes exactly one tier, so a collision would be a
            # planning bug -- but silently dropping someone else's callback is
            # not an acceptable way to find out.
            assert op_id not in op_callback_dict, (
                f"op {op_id} already carries a callback")
            op_callback_dict[op_id] = CompletionAwareCallback(
                partial(commit, tier, release))

    def _release_tier_pins(
            self,
            tier_commits: Optional[List[DeferredTierCommit]]) -> None:
        """Drop the pins early tier commits took on their published nodes."""
        for tier in tier_commits or []:
            if tier.pinned_node is None:
                continue
            self.cache_engines[tier.pending.device_type].unlock(
                tier.pinned_node)
            tier.pinned_node = None

    @_synchronized_cache_tree
    def _prefetch_commit_plan(self,
                              deferred_inserts: Optional[List[DeferredCacheInsert]],
                              state: Dict[str, Any]) -> None:
        """Publish a completed prefetch while inherited GETs still pin it.

        The prefetch graph is done, so its staging may be mounted into the
        radix tree now; ``state`` keeps the newly inserted nodes locked until
        the last inherited GET releases the parent plan handle.  Blocks/events
        that the commit would normally recycle are parked in the handle's
        deferred release, so a still-running H2D never reads memory that has
        already been returned to the allocator.
        """
        locked_nodes: List[Tuple[Any, Any]] = []
        deferred_release = state["deferred_release"]
        for pending in deferred_inserts or []:
            try:
                node = self._commit_deferred_insert(
                    pending, release=deferred_release)
            except Exception:
                publish_result = getattr(pending, "publish_result", None)
                if (publish_result is not None
                        and publish_result.published_remote_blocks is None):
                    publish_result.record_failure("callback_error")
                flexkv_logger.error(
                    "Deferred cache publication failed: "
                    f"device={pending.device_type.name}",
                    exc_info=True,
                )
                continue
            if node is not None:
                engine = self.cache_engines[pending.device_type]
                engine.lock_node(node)
                locked_nodes.append((engine, node))
        state["locked_nodes"] = locked_nodes

    @_synchronized_cache_tree
    def _release_prefetch_plan(self,
                               state: Dict[str, Any],
                               node_to_unlock: Dict[DeviceType, RadixNode],
                               buffer_to_free: Optional[Dict[DeviceType, np.ndarray]] = None) -> None:
        """Release pins/buffers after the last inherited GET is done."""
        try:
            deferred_release = state.get("deferred_release")
            if deferred_release is not None:
                deferred_release.flush(self._publish_pending_swa_slot)
        finally:
            for engine, node in state.get("locked_nodes", ()):
                engine.unlock(node)
            for device_type, node in node_to_unlock.items():
                self.cache_engines[device_type].unlock(node)
            if buffer_to_free is not None:
                if DeviceType.CPU in buffer_to_free:
                    self.cpu_cache_engine.recycle(buffer_to_free[DeviceType.CPU])
                if DeviceType.SSD in buffer_to_free:
                    self.ssd_cache_engine.recycle(buffer_to_free[DeviceType.SSD])
                if DeviceType.REMOTE in buffer_to_free:
                    self.remote_cache_engine.recycle(buffer_to_free[DeviceType.REMOTE])

    @_synchronized_cache_tree
    def _transfer_callback(self,
                           node_to_unlock: Dict[DeviceType, RadixNode],
                           buffer_to_free: Optional[Dict[DeviceType, np.ndarray]] = None,
                           deferred_inserts: Optional[List[DeferredCacheInsert]] = None,
                           tier_commits: Optional[List[DeferredTierCommit]] = None,
                           deferred_release: Optional["DeferredRelease"] = None) -> None:
        """Publish this plan's staging, then release everything it pinned.

        Insert-after: no radix node exists for the transferred data until this
        callback mounts it, so the tree never exposes a block whose KV has not
        been written. ``node_to_unlock`` only holds pre-existing nodes this plan
        read from and pinned.

        ``tier_commits`` are tiers that already published on their own writers'
        completion; here they only give up the pin they took. A tier that never
        reached its commit (a writer failed) is discarded, exactly like the
        whole-graph path always did.
        """
        try:
            for tier in tier_commits or []:
                if tier.committed:
                    # Either it mounted a node (pinned below until the release
                    # flush has run) or it gave everything up into
                    # deferred_release. Nothing to do here.
                    continue
                # A writer of this tier failed, or the graph died before its
                # commit ran: nothing was published, so the staging is still
                # wholly ours.
                pending = tier.pending
                engine = self.cache_engines[pending.device_type]
                self._discard_deferred_insert(
                    engine, pending,
                    np.asarray(pending.physical_blocks, dtype=np.int64))
            for pending in deferred_inserts or []:
                try:
                    self._commit_deferred_insert(pending)
                except Exception:
                    # Never strand the request's pre-existing radix-node locks.
                    # The commit helper recycles blocks on every known pre-insert
                    # rejection; an unexpected post-insert exception has uncertain
                    # ownership and must not return those blocks to the mempool.
                    # Commit paths that raise after recording leave publish_result
                    # set; unrecorded failures still need a zero publish report.
                    publish_result = getattr(pending, "publish_result", None)
                    if (publish_result is not None
                            and publish_result.published_remote_blocks is None):
                        publish_result.record_failure("callback_error")
                    flexkv_logger.error(
                        "Deferred cache publication failed: "
                        f"device={pending.device_type.name}",
                        exc_info=True,
                    )
        finally:
            if deferred_release is not None:
                # Blocks and SWA slots an early tier commit gave up, held back
                # while the graph still read them. Runs before the tier pins are
                # dropped: a parked SWA mount targets a node this plan pinned.
                deferred_release.flush(self._publish_pending_swa_slot)
            self._release_tier_pins(tier_commits)
            for device_type, node in node_to_unlock.items():
                engine = self.cache_engines[device_type]
                assert engine is not None
                engine.unlock(node)
            if buffer_to_free is not None:
                if DeviceType.CPU in buffer_to_free:
                    assert self.cpu_cache_engine is not None
                    self.cpu_cache_engine.recycle(buffer_to_free[DeviceType.CPU])
                if DeviceType.SSD in buffer_to_free:
                    assert self.ssd_cache_engine is not None
                    self.ssd_cache_engine.recycle(buffer_to_free[DeviceType.SSD])
                if DeviceType.REMOTE in buffer_to_free:
                    assert self.remote_cache_engine is not None
                    self.remote_cache_engine.recycle(buffer_to_free[DeviceType.REMOTE])

    @_synchronized_cache_tree
    def _abort_transfer_plan(self,
                             node_to_unlock: Dict[DeviceType, RadixNode],
                             buffer_to_free: Optional[Dict[DeviceType, np.ndarray]] = None,
                             deferred_inserts: Optional[List[DeferredCacheInsert]] = None,
                             swa_reservation: Optional[SWAReadReservation] = None,
                             tier_commits: Optional[List[DeferredTierCommit]] = None,
                             deferred_release: Optional["DeferredRelease"] = None) -> None:
        """Roll back a planned get/put whose graph was never launched, or whose
        graph failed.

        The completion path (:meth:`_transfer_callback`) publishes staging and
        unlocks. Here, staging that was never written must not be published:
        every pinned node is unlocked and all staging is discarded (blocks
        recycled, SWA slots returned). Since insert-after never mounts anything
        at plan time, there is no partially-published node to unwind.

        A tier that already published on its own writers' completion is the one
        exception -- its data *was* written, and the reviewer's point is exactly
        that a later H2DISK failure must not take a valid CPU copy with it. Such
        a tier keeps its node; only the pin is released.
        """
        for device_type, node in node_to_unlock.items():
            self.cache_engines[device_type].unlock(node)
        if buffer_to_free is not None:
            for device_type, blocks in buffer_to_free.items():
                if blocks is not None and len(blocks) > 0:
                    self.cache_engines[device_type].recycle(blocks)
        for tier in tier_commits or []:
            if tier.committed:
                continue
            pending = tier.pending
            self._discard_deferred_insert(
                self.cache_engines[pending.device_type], pending,
                np.asarray(pending.physical_blocks, dtype=np.int64))
        if deferred_release is not None:
            deferred_release.flush(self._publish_pending_swa_slot)
        self._release_tier_pins(tier_commits)
        for pending in deferred_inserts or []:
            engine = self.cache_engines[pending.device_type]
            physical_blocks = np.asarray(
                pending.physical_blocks, dtype=np.int64)
            self._discard_deferred_insert(engine, pending, physical_blocks)
        if swa_reservation is not None:
            self._release_swa_read_reservation(swa_reservation)

    @nvtx.annotate("Match Prefix Accel", color="yellow")
    def match_cpu_ssd_accel(self,
                        sequence_meta: SequenceMeta,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        is_put: bool = False,
                        gpu_matched_blocks: int = 0) \
                            -> Tuple[MatchResultAccel, MatchResultAccel]:
        """Match the CPU/SSD tier set using accelerated indexes.

        P2P-enabled tiers may choose peer matches for GET. PUT consults their
        local indexes so insertion anchors refer to this node's buffers.
        The REMOTE tier is not part of this match.
        """
        #from flexkv.common.debug import flexkv_logger, summarize_id_tensor
        cpu_matched_result = MatchResultAccel()
        ssd_matched_result = MatchResultAccel()
        if self.cpu_cache_engine:
            if not self.cache_config.enable_p2p_cpu:
                cpu_matched_result = self.cpu_cache_engine.match(sequence_meta)
            else:
                #flexkv_logger.info(f"[MATCH DEBUG] CPU P2P enabled, calling match_all() instead of match_local()")
                if is_put:
                    cpu_matched_result = self.cpu_cache_engine.match_local(sequence_meta)
                else:
                    cpu_matched_result = self.cpu_cache_engine.match_all(sequence_meta, gpu_matched_blocks)
        if temp_cache_strategy.ignore_ssd:
            return cpu_matched_result, ssd_matched_result
        #TODO: we assume that ssd and gds are not enabled at the same time
        if self.ssd_cache_engine:
            if not self.cache_config.enable_p2p_ssd:
                ssd_matched_result = self.ssd_cache_engine.match(sequence_meta)
            else:
                #flexkv_logger.info(f"[MATCH DEBUG] SSD P2P enabled, calling match_all() instead of match_local()")
                if is_put:
                    ssd_matched_result = self.ssd_cache_engine.match_local(sequence_meta)
                else:
                    ssd_matched_result = self.ssd_cache_engine.match_all(sequence_meta, gpu_matched_blocks)

        return cpu_matched_result, ssd_matched_result

    def _is_mooncake_swa_tier(self, device_type: DeviceType) -> bool:
        """True for the key-addressed mooncake-store REMOTE tier: SWA hits are
        keyed by the hit block's tail hash instead of a node-mounted slot."""
        return (self.use_mooncake_store_backend
                and device_type == DeviceType.REMOTE)

    def _select_swa_read_source(
        self,
        block_mask_start: int,
        block_mask_end: int,
        tier_match_results: Dict[DeviceType, object],
        sequence_meta: Optional[SequenceMeta] = None,
    ) -> Tuple[int, SWAReadSource]:
        """Return the largest usable SWA-aware Full-KV end and its exact SWA source."""
        if not self.swa_op_constructor.enabled or not tier_match_results:
            return block_mask_start, SWAReadSource()

        candidates: List[Tuple[int, DeviceType, object]] = []
        for device_type, match_result in tier_match_results.items():
            if match_result is None:
                continue

            swa_hit = int(match_result.swa_hit_blocks)
            if swa_hit <= block_mask_start:
                continue

            if swa_hit > block_mask_end:
                # The radix match covers the complete token sequence, while the
                # request mask may stop earlier. A snapshot for a deeper trailing
                # window cannot serve this request window; try another tier.
                continue

            if not self._is_mooncake_swa_tier(device_type):
                assert match_result.last_swa_node is not None
            candidates.append((swa_hit, device_type, match_result))

        for usable_end, device_type, match_result in sorted(
            candidates,
            key=lambda item: item[0],
            reverse=True,
        ):
            engine = self.cache_engines.get(device_type)
            if engine is None or not getattr(engine, "swa_enabled", False):
                continue

            if self._is_mooncake_swa_tier(device_type):
                assert sequence_meta is not None, (
                    "mooncake SWA source selection requires sequence_meta "
                    "for the tail hash")
                tail_hash = str(sequence_meta.block_hashes[usable_end - 1])
                return usable_end, SWAReadSource(
                    hit_blocks=usable_end,
                    device_type=device_type,
                    mooncake_tail_hash=tail_hash,
                )

            source_node = match_result.last_swa_node
            source_slot = int(source_node.swa_host_slot)
            assert source_slot >= 0

            return usable_end, SWAReadSource(
                hit_blocks=usable_end,
                host_slot=source_slot,
                node=source_node,
                device_type=device_type,
                engine=engine,
            )

        return block_mask_start, SWAReadSource()

    def _reserve_swa_read_source(
        self,
        graph: TransferOpGraph,
        source: SWAReadSource,
        protected_cpu_node,
        dp_client_id: int,
    ) -> Optional[SWAReadReservation]:
        """Pin a source and build its SWA load chain before committing a Full hit.

        Non-CPU sources need a transient CPU SWA staging slot. Allocation may
        evict through the CPU radix, so protect the CPU Full-KV node referenced by
        this GET. Returning ``None`` means the caller must report no cache hit;
        Full-only restore is invalid for an SWA-aware GET.

        Mooncake-store REMOTE sources are key-addressed: no pin / host slot;
        a placeholder remote slot id and ``mooncake_tail_hashes`` key the
        SWA ``REMOTE2H`` op.
        """
        assert self.cpu_cache_engine is not None
        if not source.found:
            return None

        is_mooncake_source = source.is_mooncake
        # Mooncake-store will skip pin_swa_node for remote source.
        if not is_mooncake_source:
            source.engine._pin_swa_node(source.node)

        staging_slot = -1
        cpu_swa_slots = np.array([source.host_slot], dtype=np.int64)
        ssd_swa_slots = np.array([], dtype=np.int64)
        remote_swa_slots = np.array([], dtype=np.int64)

        if source.device_type != DeviceType.CPU:
            staging_slot = self.cpu_cache_engine._alloc_swa_slot(
                protected_node=protected_cpu_node)
            if staging_slot < 0:
                if not is_mooncake_source:
                    self._swa_release_load_lock(
                        node=source.node, engine=source.engine)
                flexkv_logger.warning(
                    "[FlexKV-SWA] GET staging allocation failed; "
                    f"source={source.device_type}, hit_blocks={source.hit_blocks}"
                )
                return None
            cpu_swa_slots = np.array([staging_slot], dtype=np.int64)
            if is_mooncake_source:
                remote_swa_slots = np.array([0], dtype=np.int64)
            else:
                source_slots = np.array([source.host_slot], dtype=np.int64)
                if source.device_type == DeviceType.SSD:
                    ssd_swa_slots = source_slots
                else:
                    remote_swa_slots = source_slots

        h2d_id = self.swa_op_constructor.build_get_chain(
            graph,
            gpu_slot_ids=self._SWA_GPU_PLACEHOLDER.copy(),
            cpu_slot_ids=cpu_swa_slots,
            ssd_slot_ids=ssd_swa_slots,
            remote_slot_ids=remote_swa_slots,
            dp_client_id=dp_client_id,
            mooncake_tail_hashes=(
                [source.mooncake_tail_hash] if is_mooncake_source else None),
        )
        if h2d_id is None:
            if is_mooncake_source:
                self._swa_release_load_lock(node=None, staging_slot=staging_slot)
            else:
                self._swa_release_load_lock(
                    node=source.node,
                    staging_slot=staging_slot,
                    engine=source.engine,
                )
            return None

        return SWAReadReservation(
            source=source,
            staging_slot=staging_slot,
            h2d_id=h2d_id,
        )

    def _release_swa_read_reservation(
        self, reservation: Optional[SWAReadReservation]) -> None:
        if reservation is None:
            return
        self._swa_release_load_lock(
            node=reservation.source.node,
            staging_slot=reservation.staging_slot,
            engine=reservation.source.engine,
        )

    # The GPU-side SWA slot is a size-1 placeholder here (window == one page ==
    # one slot on DSv4). It is rebound late from the request's swa_slot_mapping
    # via TransferOpGraph.set_swa_gpu_blocks() in launch, mirroring the Full-KV
    # GPU late-bind.

    _SWA_GPU_PLACEHOLDER = np.array([0], dtype=np.int64)

    @_synchronized_cache_tree
    def _swa_release_load_lock(self, node, staging_slot: int = -1, engine=None) -> None:
        """SWA H2D completion callback: release the source pin and free any
        transient CPU staging slot.

        For a CPU-sourced load, ``node`` is the matched CPU SWA node and its pin
        is dropped with the plain dec (dec_swa_lock_ref, NOT dec_swa_lock_only):
        the loaded window stays cached for future reuse. For a staged
        (SSD/REMOTE) source, ``node`` is the source-tier node (same pin release)
        and ``staging_slot`` is the transient CPU SWA slot used as the DISK2H/
        REMOTE2H destination — it is unmounted (not a cached entry), so free it
        back to the CPU SWA pool. No-op on parts that are absent."""
        try:
            if node is not None and getattr(node, "swa_lock_ref", 0) > 0:
                node.dec_swa_lock_ref()
                if engine is not None:
                    engine.index.unlock(node)
                elif hasattr(node, "unlock"):
                    node.unlock()
                else:
                    node.lock_cnt -= 1
        except Exception:  # noqa: BLE001 — never let a callback crash the loop
            pass
        try:
            if staging_slot is not None and staging_slot >= 0:
                cpu_engine = self.cpu_cache_engine
                if cpu_engine is not None:
                    cpu_engine._free_swa_slot(int(staging_slot))
        except Exception:  # noqa: BLE001
            pass

    @nvtx.annotate("Match Prefix", color="yellow")
    def match_cpu_ssd(self,
                    sequence_meta: SequenceMeta,
                    temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                    is_put: bool = False) \
                        -> Tuple[MatchResult, MatchResult]:
        """Match the configured CPU/SSD tier set.

        Tier engines determine local or distributed index coverage. This tier
        set does not include the REMOTE tier.
        """
        cpu_matched_result = MatchResult()
        ssd_matched_result = MatchResult()
        if self.cpu_cache_engine:
            cpu_matched_result = self.cpu_cache_engine.match(sequence_meta)
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = self.ssd_cache_engine.match(sequence_meta)

        return cpu_matched_result, ssd_matched_result

    @nvtx.annotate("Match All Prefix accel", color="yellow")
    def match_cpu_ssd_remote_accel(self,
                        sequence_meta: SequenceMeta,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        is_get: bool = True) \
                            -> Tuple[MatchResultAccel, MatchResultAccel, MatchResultAccel]:
        """Match CPU/SSD and the REMOTE tier using accelerated indexes.

        The cache strategy can skip SSD or REMOTE. For a KV-sharing REMOTE
        tier, GET may use its distributed snapshot; PUT uses its local index.
        """
        cpu_matched_result = MatchResultAccel()
        ssd_matched_result = MatchResultAccel()
        remote_matched_result = MatchResultAccel()
        if self.cpu_cache_engine:
            cpu_matched_result = self.cpu_cache_engine.match(sequence_meta)
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = self.ssd_cache_engine.match(sequence_meta)
        if self.remote_cache_engine and not temp_cache_strategy.ignore_remote:
            if self.enable_kv_sharing:
                if is_get:
                    remote_matched_result = self.remote_cache_engine.match_all(sequence_meta)
                else:
                    remote_matched_result = self.remote_cache_engine.match_local(sequence_meta)
            else:
                remote_matched_result = self.remote_cache_engine.match(sequence_meta)

        return cpu_matched_result, ssd_matched_result, remote_matched_result

    @nvtx.annotate("Match All Prefix", color="yellow")
    def match_cpu_ssd_remote(self,
                  sequence_meta: SequenceMeta,
                  temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY) \
                      -> Tuple[MatchResult, MatchResult, MatchResult]:
        """Match the configured CPU/SSD/REMOTE tier set.

        Tier engines determine local or distributed index coverage. SSD and
        REMOTE participate only when enabled by the cache strategy.
        """
        cpu_matched_result = MatchResult()
        ssd_matched_result = MatchResult()
        remote_matched_result = MatchResult()
        if self.cpu_cache_engine:
            cpu_matched_result = self.cpu_cache_engine.match(sequence_meta)
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = self.ssd_cache_engine.match(sequence_meta)
        if self.remote_cache_engine and not temp_cache_strategy.ignore_remote:
            remote_matched_result = self.remote_cache_engine.match(sequence_meta)

        return cpu_matched_result, ssd_matched_result, remote_matched_result

    # Compatibility aliases for callers using the previous tier-set names.
    match_local_accel = match_cpu_ssd_accel
    match_local = match_cpu_ssd
    match_all_accel = match_cpu_ssd_remote_accel
    match_all = match_cpu_ssd_remote

    def _prepare_request(self,
                         token_ids: np.ndarray,
                         token_mask: np.ndarray,
                         slot_mapping: np.ndarray,
                         namespace: Optional[List[str]],
                         block_hashes: Optional[np.ndarray] = None) -> RequestWindow:
        """Shared GET/PUT prologue.

        Validates the arrays, drops the trailing partial block (``token_mask``
        is cleared past the aligned length in place) and resolves the masked
        block window. ``block_end_idx == 0`` means nothing is left to plan.
        """
        self._check_input(token_ids, token_mask, slot_mapping)
        aligned_length = (token_ids.shape[0] // self.tokens_per_block) * self.tokens_per_block
        aligned_token_ids = token_ids[:aligned_length]
        token_mask[aligned_length:] = False
        block_start_idx, block_end_idx = self._get_block_range(token_mask)
        # block_end_idx is the block just past the LAST True in token_mask. On the
        # plain path the caller marks every non-resident token up to the aligned
        # end, so this equals aligned_length // tokens_per_block. On the SWA-aware
        # path (swa_aware=True) _get_impl_* clamps the window to usable = min(full,
        # swa) after matching, which can end before the aligned length. So the
        # invariant is <= (can never exceed the aligned length), not ==. Nothing
        # downstream uses aligned_length; all sizing keys off block_end_idx.
        assert block_end_idx <= aligned_length // self.tokens_per_block
        gpu_block_ids = self.slot_mapping_to_block_ids(
            slot_mapping, self.tokens_per_block)[:block_end_idx - block_start_idx]
        sequence_meta = SequenceMeta(token_ids=aligned_token_ids,
                                     tokens_per_block=self.cache_config.tokens_per_block,
                                     namespace=namespace,
                                     block_hashes=block_hashes)
        return RequestWindow(block_start_idx, block_end_idx, gpu_block_ids, sequence_meta)

    def _check_input(self,
                      token_ids: np.ndarray,
                      token_mask: np.ndarray,
                      slot_mapping: np.ndarray) -> None:
        assert token_ids.dtype == np.int64
        # assert token_mask.dtype == np.bool_, f"token_mask.dtype={token_mask.dtype}"
        assert slot_mapping.dtype == np.int64
        assert token_ids.ndim == 1
        assert token_mask.ndim == 1
        assert slot_mapping.ndim == 1
        assert token_ids.size == token_mask.size, f"token_ids.size={token_ids.size}, token_mask.size={token_mask.size}"
        selected_tokens = (
            np.count_nonzero(token_mask) if token_mask.dtype == np.bool_ else token_mask.sum()
        )
        assert slot_mapping.size == selected_tokens, (
            f"slot_mapping.size={slot_mapping.size}, token_mask.sum()={selected_tokens}"
        )

    @staticmethod
    def slot_mapping_to_block_ids(slot_mapping: np.ndarray, tokens_per_block: int) -> np.ndarray:
        block_ids: np.ndarray = slot_mapping[::tokens_per_block] // tokens_per_block
        return block_ids

    def swa_slot_mapping_to_slot_ids(self, swa_slot_mapping: np.ndarray) -> np.ndarray:
        """Convert an SWA slot_mapping into page-granular SWA pool slot ids."""
        window = self.tokens_per_block
        sm = np.asarray(swa_slot_mapping, dtype=np.int64)
        return sm[::window] // window

    def _get_block_range(self,
                         token_mask: np.ndarray) -> Tuple[int, int]:
        if token_mask.dtype == np.bool_ and token_mask.size and token_mask[token_mask.size - 1]:
            # A selected tail fixes the upper bound without collecting every index.
            start_idx = int(token_mask.argmax()) // self.tokens_per_block
            end_idx = (token_mask.size - 1) // self.tokens_per_block
            return start_idx, end_idx + 1
        mask_idx = np.where(token_mask)[0]
        if len(mask_idx) == 0:
            return 0, 0
        start_idx = mask_idx[0].item() // self.tokens_per_block
        end_idx = mask_idx[len(mask_idx) - 1].item() // self.tokens_per_block
        return start_idx, end_idx + 1
