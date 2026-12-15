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
import math
import os
import threading
import time
from copy import copy
from functools import partial, wraps
from queue import Queue
from typing import List, Tuple, Optional, Dict, Callable, Sequence, Union, cast
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from flexkv.cache.mamba_cache_engine import MambaCacheEngineMixin, MambaPlannerMixin, MambaRequestWindow
from flexkv.common.tracing import nvtx
from flexkv.c_ext import CRadixNode, CRadixTreeIndex, CMatchResult
try:
    from flexkv.c_ext import match_prefix_keep_gil as _match_prefix_keep_gil
except ImportError:
    try:
        from flexkv._control_wait import match_prefix_keep_gil as _match_prefix_keep_gil
    except ImportError:
        _match_prefix_keep_gil = None

_ZERO_BLOCK_ID = np.zeros(1, dtype=np.int64)
from flexkv.cache.hie_cache_engine import HierarchyLRCacheEngine
from flexkv.cache.redis_meta import RedisMeta, dist_available

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex, RadixNode, MatchResult
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta, format_block_hash
from flexkv.external.mooncake_store_keys import format_hash_key
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV, SWAPoolConfig
from flexkv.common import numa
from flexkv.common.storage import KVCacheLayoutType
from flexkv.storage.allocator import _numa_block_bytes
from flexkv.storage.storage_engine import cpu_kv_layout
from flexkv.common.transfer import (
    CompletedOp,
    CompletionAwareCallback,
    DeviceType,
    TransferOpGraph,
    TransferOp,
    TransferType,
    add_virtual_op_for_multiple_finished_ops,
)
from flexkv.common.debug import (
    eviction_log_aggregator,
    flexkv_logger,
    summarize_id_tensor,
)
from flexkv.common.type import MatchResultAccel, PutTokenRange, PreparedStoreMatch, StoreMatch
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.metrics import (
    FlexKVMetricsCollector,
    get_global_collector,
    get_l3_fault_observer,
    init_global_collector,
)

DEVICE_TYPE: List[str] = ['CPU', 'GPU', 'SSD', 'REMOTE']
_RETRY_AT_GRAPH_END = object()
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
    successful remote prefix is valid. For PUT, ``None`` means the complete
    staged range is valid after its producer finishes. Storage-reader leases
    may outlive CPU radix publication.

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
class GetTransferPlan:
    transfer_graph: TransferOpGraph
    finished_ops_ids: List[int]
    node_to_unlock: Dict[DeviceType, Tuple[object, int]]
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
    node_to_unlock: Dict[DeviceType, Tuple[object, int]]
    op_callback_dict: Dict[int, Callable]
    buffer_to_free: Dict[DeviceType, np.ndarray]
    num_gpu_blocks_to_transfer: int
    skipped_gpu_blocks: int
    deferred_inserts: List[DeferredCacheInsert] = field(default_factory=list)
    # SWA slots reserved for this put but not yet mounted (publication happens
    # in an op callback); the abort path must return them to the host pool.
    swa_slots_to_free: List[Tuple[DeviceType, int]] = field(default_factory=list)
    swa_nodes_to_unpin: List[Union[RadixNode, CRadixNode]] = field(default_factory=list)
    remote_put_cpu_blocks_held: int = 0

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


@dataclass
class SWAReadReservation:
    """Pinned SWA source plus any transient CPU staging slot and graph op."""
    source: SWAReadSource
    staging_slot: int
    h2d_id: int
    released: bool = False


class TransferPlanHandle:
    """Completion callback for a planned get/put, with an abort path.

    Calling the handle (the pre-existing contract for ``task.callback``)
    publishes the plan's results exactly as the plain completion partial did.
    ``abort()`` instead rolls back a plan whose graph was never launched:
    unlock, drop unready inserts, recycle staging, release SWA state. At most
    one of the two may run, and only once; the handle enforces that so a
    cancel racing a completion cannot double-unlock.
    """

    __slots__ = ("_complete", "_abort", "_consumed", "allow_partial_commit")

    def __init__(
        self,
        complete: Callable[[], None],
        abort: Callable[[], None],
        *,
        allow_partial_commit: bool = False,
    ):
        self._complete = complete
        self._abort = abort
        self._consumed = False
        self.allow_partial_commit = bool(allow_partial_commit)

    def __call__(self) -> None:
        if self._consumed:
            return
        self._consumed = True
        self._complete()

    def abort(self) -> None:
        if self._consumed:
            return
        self._consumed = True
        self._abort()

    @property
    def keywords(self) -> Dict:
        """Expose completion-partial metadata for existing callback users."""
        return getattr(self._complete, "keywords", {})


class CacheEngineAccel(MambaCacheEngineMixin):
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
                 swa_config: Optional["SWAPoolConfig"] = None,
                 numa_block_ranges: Optional[Sequence[Tuple[int, int, int]]] = None,
                 mamba_config=None):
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

        self.mempool = Mempool(num_total_blocks, numa_block_ranges=numa_block_ranges)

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
        self.mamba_pool = None
        if mamba_config is not None:
            self.init_mamba(mamba_config)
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
        self._drain_unmounted_mamba_slots()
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
        if self.mamba_enabled:
            self.mamba_pool.reset()
        # The tree reset bulk-deletes all nodes (their SWA slots are not
        # buffered), so re-arm the SWA pool as fully free to avoid a leak.
        if self.swa_pool is not None:
            self.swa_pool.reset()

    def _match_index(self, sequence_meta: SequenceMeta):
        hashes = sequence_meta.block_hashes_i64()
        if (
            _match_prefix_keep_gil is not None
            and type(self.index) is CRadixTreeIndex
            and sequence_meta.num_blocks <= 32768
        ):
            return _match_prefix_keep_gil(self.index, hashes, sequence_meta.num_blocks, True)
        return self.index.match_prefix(hashes, sequence_meta.num_blocks, True)

    def match(self, sequence_meta: SequenceMeta) -> MatchResultAccel:
        return self._materialize_match(self._match_index(sequence_meta))

    def match_for_insert(self, sequence_meta: SequenceMeta) -> MatchResultAccel:
        hashes = sequence_meta.block_hashes_i64()
        if self.index.prune_aborted_prefix(hashes, sequence_meta.num_blocks):
            self.recycle(np.asarray(self.index.drain_pruned_blocks(), dtype=np.int64))
        return self.match(sequence_meta)

    def _materialize_match(self, match_result) -> MatchResultAccel:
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
            num_ready_matched_blocks=match_result.num_ready_matched_blocks,
            num_matched_blocks=match_result.num_matched_blocks,
            last_ready_node=match_result.last_ready_node,
            last_node=match_result.last_node,
            last_node_matched_length=match_result.last_node_matched_length,
            physical_blocks=phys,
            block_node_ids=bnids_np,
            matched_pos="remote" if self.device_type == DeviceType.REMOTE else "local",
            # SWA node-mount: carry the SWA hit found on the SAME forward pass so
            # the SWA-aware get can reuse it (no second match_prefix walk).
            last_mamba_node=getattr(match_result, "last_mamba_node", None),
            mamba_hit_blocks=int(getattr(match_result, "mamba_hit_blocks", 0) or 0),
            last_swa_node=getattr(match_result, "last_swa_node", None),
            swa_hit_blocks=int(getattr(match_result, "swa_hit_blocks", 0) or 0),
        )

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: torch.Tensor,
               num_insert_blocks: int = -1,
               is_ready: bool = True,
               match_result: Optional[MatchResultAccel] = None) -> Optional[CRadixNode]:
        sequence_meta.gen_hashes()
        hashes_i64 = sequence_meta.block_hashes_i64()
        if self.index.prune_aborted_prefix(hashes_i64, sequence_meta.num_blocks):
            self.recycle(np.asarray(self.index.drain_pruned_blocks(), dtype=np.int64))
            match_result = self.match(sequence_meta)
            insert_end = sequence_meta.num_blocks if num_insert_blocks == -1 else num_insert_blocks
            if len(physical_block_ids) != insert_end - match_result.num_matched_blocks:
                raise RuntimeError("radix insert conflict: aborted prefix was pruned; rematch before retrying")
        if match_result is None:
            node = self.index.insert(torch.from_numpy(physical_block_ids).to(torch.int64),
                                     hashes_i64,
                                     sequence_meta.num_blocks,
                                     num_insert_blocks,
                                     is_ready)
        else:
            node = self.index.insert(torch.from_numpy(physical_block_ids).to(torch.int64),
                                     hashes_i64,
                                     sequence_meta.num_blocks,
                                     num_insert_blocks,
                                     is_ready,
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
        if self.index.unlock_and_prune(node):
            self.recycle(np.asarray(self.index.drain_pruned_blocks(), dtype=np.int64))

    def set_ready(self, node: CRadixNode, ready: bool, ready_length: int) -> None:
        self.index.set_ready(node, ready, ready_length)

    def take(self,
             num_required_blocks: int,
             protected_node: Optional[CRadixNode] = None,
             strict: bool = True,
             preferred_node: Optional[int] = None) -> np.ndarray:
        # Calculate current utilization
        utilization = ((self.mempool.num_total_blocks - self.mempool.num_free_blocks)
                       / self.mempool.num_total_blocks) if self.mempool.num_total_blocks > 0 else 0

        # Proactive eviction: trigger when utilization exceeds threshold OR when blocks are needed
        should_evict = (utilization >= self.evict_start_threshold) or \
            (num_required_blocks > self.mempool.num_free_blocks)

        if should_evict:
            if protected_node is not None:
                self.index.lock(protected_node)
            try:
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
                    evicted_block_hashes = torch.zeros((evict_block_num, 2), dtype=torch.int64)
                    # evict() resizes both tensors in-place to the actual freed count
                    # (which may EXCEED evict_block_num when the I2 tombstone cascade
                    # frees ancestors) and returns that count. Trust it, don't assume
                    # evict_block_num.
                    num_evicted = self.index.evict(target_blocks, evicted_block_hashes, evict_block_num)
                    if target_blocks.numel() != num_evicted:
                        target_blocks.resize_(num_evicted)
                        evicted_block_hashes.resize_((num_evicted, 2))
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
                            for value in evicted_block_hashes[:3]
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
            finally:
                if protected_node is not None:
                    self.index.unlock(protected_node)

        if strict and num_required_blocks > self.mempool.num_free_blocks:
            raise RuntimeError(f"Not enough free blocks to take, "
                               f"required: {num_required_blocks}, "
                               f"available: {self.mempool.num_free_blocks}")
        num_allocated_blocks = min(num_required_blocks, self.mempool.num_free_blocks)
        allocated_blocks = self.mempool.allocate_blocks(num_allocated_blocks, preferred_node=preferred_node)

        # Record allocation metrics
        if self._metrics_collector is not None and num_allocated_blocks > 0:
            self._metrics_collector.record_allocation(DEVICE_TYPE[self.device_type].lower(), num_allocated_blocks)

        return allocated_blocks

    def recycle(self, physical_blocks: np.ndarray) -> None:
        self.mempool.recycle_blocks(physical_blocks)
        self._drain_unmounted_swa_slots()

    def detach_unready_insert(self, node: Optional[CRadixNode]) -> np.ndarray:
        """Detach an ``is_ready=False`` unlocked leaf and return its freed blocks
        without recycling them yet so callers can defer recycle until active
        readers drain."""
        if node is None:
            return np.array([], dtype=np.int64)
        freed = torch.empty(0, dtype=torch.int64)
        num_freed = self.index.remove_unready_leaf(node, freed)
        if freed.numel() != num_freed:
            freed.resize_(num_freed)
        self._drain_unmounted_swa_slots()
        if num_freed > 0:
            return freed.numpy().copy()
        return np.array([], dtype=np.int64)

    def rollback_unready_insert(self, node: Optional[CRadixNode]) -> int:
        """Undo an ``is_ready=False`` insert whose completion callback will
        never run (plan aborted before launch). No-op for ready nodes, so it is
        safe to call on every entry of a plan's node_to_unlock: only nodes this
        plan inserted are unready. Recycles the freed blocks."""
        freed = self.detach_unready_insert(node)
        if freed.size > 0:
            self.recycle(freed)
        return int(freed.size)

class CacheEngine(MambaCacheEngineMixin):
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
                 swa_config: Optional["SWAPoolConfig"] = None,
                 numa_block_ranges: Optional[Sequence[Tuple[int, int, int]]] = None,
                 mamba_config=None):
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

        self.mempool = Mempool(num_total_blocks, numa_block_ranges=numa_block_ranges)

        self.tokens_per_block = tokens_per_block
        self.num_total_blocks = num_total_blocks
        self.evict_ratio = evict_ratio
        self.evict_start_threshold = evict_start_threshold

        self.event_collector = event_collector
        self._metrics_collector = metrics_collector

        # Legacy Python mirror. Keep the SWA helpers local to this class; the
        # C++ CacheEngineAccel path is the maintained path.
        self.mamba_pool = None
        if mamba_config is not None:
            self.init_mamba(mamba_config)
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
        self._drain_unmounted_mamba_slots()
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
        if self.mamba_enabled:
            self.mamba_pool.reset()
        if self.swa_pool is not None:
            self.swa_pool.reset()

    def match(self, sequence_meta: SequenceMeta) -> MatchResult:
        match_result = self.index.match_prefix(sequence_meta,
                                              update_cache_info=True)
        return match_result

    def match_for_insert(self, sequence_meta: SequenceMeta) -> MatchResult:
        if self.index.prune_aborted_prefix(sequence_meta):
            self.recycle(self.index.drain_pruned_blocks())
        return self.match(sequence_meta)

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: np.ndarray,
               num_insert_blocks: int = -1,
               is_ready: bool = True,
               match_result: Optional[MatchResult] = None) -> Optional[RadixNode]:
        if self.index.prune_aborted_prefix(sequence_meta):
            self.recycle(self.index.drain_pruned_blocks())
            match_result = self.match(sequence_meta)
            insert_end = sequence_meta.num_blocks if num_insert_blocks == -1 else num_insert_blocks
            if len(physical_block_ids) != insert_end - match_result.num_matched_blocks:
                raise RuntimeError("radix insert conflict: aborted prefix was pruned; rematch before retrying")
        node = self.index.insert(sequence_meta,
                                 physical_block_ids,
                                 num_insert_blocks=num_insert_blocks,
                                 is_ready=is_ready,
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
        if self.index.unlock(node):
            self.recycle(self.index.drain_pruned_blocks())

    def set_ready(self, node: RadixNode, ready: bool, ready_length: int) -> None:
        self.index.set_ready(node, ready, ready_length)

    def take(self,
             num_required_blocks: int,
             protected_node: Optional[RadixNode] = None,
             strict: bool = True,
             preferred_node: Optional[int] = None) -> np.ndarray:
        # Calculate current utilization
        utilization = ((self.mempool.num_total_blocks - self.mempool.num_free_blocks)
                       / self.mempool.num_total_blocks) if self.mempool.num_total_blocks > 0 else 0

        # Proactive eviction: trigger when utilization exceeds threshold OR when blocks are needed
        should_evict = (utilization >= self.evict_start_threshold) or \
            (num_required_blocks > self.mempool.num_free_blocks)

        if should_evict:
            if protected_node is not None:
                self.index.lock(protected_node)
            try:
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
                        self._metrics_collector.record_eviction(
                            DEVICE_TYPE[self.device_type].lower(), len(evicted_blocks),
                        )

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
                            for value in evicted_block_hashes[:3]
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
            finally:
                if protected_node is not None:
                    self.index.unlock(protected_node)

        if strict and num_required_blocks > self.mempool.num_free_blocks:
            raise RuntimeError("Not enough free blocks to take, ",
                               f"required: {num_required_blocks}, "
                               f"available: {self.mempool.num_free_blocks}")
        num_allocated_blocks = min(num_required_blocks, self.mempool.num_free_blocks)
        allocated_blocks = self.mempool.allocate_blocks(num_allocated_blocks, preferred_node=preferred_node)

        # Record allocation metrics
        if self._metrics_collector is not None and num_allocated_blocks > 0:
            self._metrics_collector.record_allocation(DEVICE_TYPE[self.device_type].lower(), num_allocated_blocks)

        return allocated_blocks

    def recycle(self, physical_blocks: np.ndarray) -> None:
        self.mempool.recycle_blocks(physical_blocks)
        self._drain_unmounted_swa_slots()

    def detach_unready_insert(self, node: Optional[RadixNode]) -> np.ndarray:
        """Detach an ``is_ready=False`` unlocked leaf and return its freed blocks
        without recycling them yet so callers can defer recycle until active
        readers drain."""
        if node is None:
            return np.array([], dtype=np.int64)
        freed = self.index.remove_unready_leaf(node)
        self._drain_unmounted_swa_slots()
        return freed

    def rollback_unready_insert(self, node: Optional[RadixNode]) -> int:
        """Undo an ``is_ready=False`` insert whose completion callback will
        never run (plan aborted before launch). No-op for ready nodes, so it is
        safe to call on every entry of a plan's node_to_unlock: only nodes this
        plan inserted are unready. Recycles the freed blocks."""
        freed = self.detach_unready_insert(node)
        if freed.size > 0:
            self.recycle(freed)
        return int(freed.size)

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

DEFAULT_CACHE_STRATEGY = CacheStrategy()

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


class GlobalCacheEngine(MambaPlannerMixin):
    def __init__(self, cache_config: CacheConfig, model_config: ModelConfig, redis_meta: RedisMeta = None,
                 event_collector: Optional[KVEventCollector] = None):
        # pybind releases the GIL around radix match/insert/evict. Protect the
        # tree across planning and callback-time rematch+insert transactions.
        self._cache_tree_lock = threading.RLock()
        self.cache_config = cache_config
        self._validate_mamba_config()
        self.model_config = model_config
        self.tokens_per_block = cache_config.tokens_per_block

        self._cpu_numa_block_ranges: Tuple[Tuple[int, int, int], ...] = ()
        self._client_numa_nodes: Dict[int, Optional[int]] = {}
        self.cpu_cache_engine = None
        self.ssd_cache_engine = None
        self.remote_cache_engine = None
        self.use_mooncake_store_backend = cache_config.use_mooncake_store_backend
        if self.use_mooncake_store_backend:
            # Product rule (M0): mooncake REMOTE2H runs in prefetch only;
            # compute retrieve matches local ready tiers and does H2D.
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
            self._cpu_numa_block_ranges = self._plan_cpu_numa_block_ranges()
            if cache_config.enable_p2p_cpu:
                self.cpu_cache_engine = HierarchyLRCacheEngine.from_cache_config(
                    cache_config, self.node_id, DeviceType.CPU, meta=self.redis_meta,
                    numa_block_ranges=self._cpu_numa_block_ranges)
            elif self.index_accel:
                self.cpu_cache_engine = CacheEngineAccel(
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.CPU)
                                  if cache_config.mamba is not None else None),
                    numa_block_ranges=self._cpu_numa_block_ranges,
                )
            else:
                self.cpu_cache_engine = CacheEngine(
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.CPU)
                                  if cache_config.mamba is not None else None),
                    numa_block_ranges=self._cpu_numa_block_ranges,
                )
            self.cache_engines[DeviceType.CPU] = self.cpu_cache_engine
        if cache_config.enable_ssd:
            if cache_config.enable_p2p_ssd:
                self.ssd_cache_engine = HierarchyLRCacheEngine.from_cache_config(
                    cache_config, self.node_id, DeviceType.SSD, meta=self.redis_meta)
            elif self.index_accel:
                self.ssd_cache_engine = CacheEngineAccel(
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.SSD)
                                  if cache_config.mamba is not None else None),
                )
            else:
                self.ssd_cache_engine = CacheEngine(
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.SSD)
                                  if cache_config.mamba is not None else None),
                )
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.REMOTE)
                                  if cache_config.mamba is not None else None),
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
                    mamba_config=(cache_config.mamba.for_cache_tier(DeviceType.REMOTE)
                                  if cache_config.mamba is not None else None),
                )
            self.cache_engines[DeviceType.REMOTE] = self.remote_cache_engine

        # SWA peer-op builder. Per-tier match/slot resolution is fused into the
        # Full-KV get/put implementations; this helper only appends SWA ops.
        self.swa_op_constructor = SWAOpConstructor(self)
        self._cache_reset_epoch = 0
        self._mooncake_put_epoch = 0
        self._inflight_put_plans = 0
        self._inflight_mooncake_put_ops = 0
        self._inflight_mooncake_put_cpu_blocks = 0
        self.shed_mooncake_put_ops = 0
        self._mooncake_max_inflight_put_ops = int(
            os.getenv("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_OPS", "16")
        )
        self._mooncake_max_inflight_put_cpu_ratio = float(
            os.getenv("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_CPU_RATIO", "0.2")
        )
        if self._mooncake_max_inflight_put_ops < 0:
            raise ValueError("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_OPS must be nonnegative")
        if (
            not np.isfinite(self._mooncake_max_inflight_put_cpu_ratio)
            or not 0.0 <= self._mooncake_max_inflight_put_cpu_ratio <= 1.0
        ):
            raise ValueError("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_CPU_RATIO must be in [0.0, 1.0]")

        #TODO move this to kvmanager.start()
        self.start()

        self._empty_get_return: Callable[[int], GetTransferPlan] = \
            lambda request_id: GetTransferPlan.empty()
        self._empty_put_return: Callable[[int], PutTransferPlan] = \
            lambda request_id: PutTransferPlan.empty()

        # Update initial mempool stats
        self._update_mempool_metrics()

    def _plan_cpu_numa_block_ranges(self) -> Tuple[Tuple[int, int, int], ...]:
        if not numa.numa_spread_enabled():
            return ()
        is_blockfirst = GLOBAL_CONFIG_FROM_ENV.cpu_layout_type == KVCacheLayoutType.BLOCKFIRST
        if not is_blockfirst:
            return ()
        cfg = self.cache_config
        model = self.model_config
        # PP stages can be uneven. Only TransferManager knows the registered
        # stage layout. Install its actual block ranges at readiness.
        if model.pp_size > 1:
            return ()
        layout = cpu_kv_layout(model, cfg, model.num_layers)
        page_align = numa.PAGE_SIZE
        if cfg.use_hugepage_cpu_buffer:
            hugepage_size = int(cfg.hugepage_size_bytes)
            mapping_alignment = os.getenv(
                "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES", str(hugepage_size))
            try:
                page_align = math.lcm(hugepage_size, int(mapping_alignment))
            except ValueError:
                # HugePageAllocator falls back to a regular CPU buffer.
                pass
        return tuple(numa.plan_cpu_pool_numa_block_ranges(
            cfg.num_cpu_blocks, _numa_block_bytes(layout, model.dtype),
            page_align, is_blockfirst=is_blockfirst))

    @_synchronized_cache_tree
    def confirm_cpu_numa_block_ranges(self, block_ranges: Tuple[Tuple[int, int, int], ...]) -> None:
        """Use the pool actually created by TransferManager before serving requests."""
        if block_ranges == self._cpu_numa_block_ranges:
            return
        pool = self.cpu_cache_engine.mempool
        if pool.num_used_blocks:
            raise RuntimeError("Cannot change NUMA placement after allocating CPU blocks")
        self.cpu_cache_engine.mempool = Mempool(pool.num_total_blocks, numa_block_ranges=block_ranges)
        self._cpu_numa_block_ranges = block_ranges

    def _client_preferred_numa_node(self, dp_client_id: int) -> Optional[int]:
        if dp_client_id not in self._client_numa_nodes:
            self._client_numa_nodes[dp_client_id] = numa.resolve_client_numa_node(
                dp_client_id, self.model_config.tp_size)
        return self._client_numa_nodes[dp_client_id]

    def _take_cpu_blocks(self, dp_client_id: int, **kwargs) -> np.ndarray:
        if getattr(self, "_cpu_numa_block_ranges", ()):
            return self.cpu_cache_engine.take(
                preferred_node=self._client_preferred_numa_node(dp_client_id), **kwargs)
        return self.cpu_cache_engine.take(**kwargs)

    def start(self) -> None:
        if self.cpu_cache_engine and self.cache_config.enable_p2p_cpu:
            self.cpu_cache_engine.start()
        if self.ssd_cache_engine and self.cache_config.enable_p2p_ssd:
            self.ssd_cache_engine.start()
        if self.remote_cache_engine and self.cache_config.enable_3rd_remote:
            self.remote_cache_engine.start()

    @_synchronized_cache_tree
    def reset(self) -> None:
        if (
            int(getattr(self, "_inflight_mooncake_put_ops", 0)) > 0
            or int(getattr(self, "_inflight_put_plans", 0)) > 0
            or int(getattr(self, "_inflight_mamba_plans", 0)) > 0
        ):
            raise RuntimeError(
                "GlobalCacheEngine.reset requires all in-flight PUT transfers to drain"
            )
        self._cache_reset_epoch = getattr(self, "_cache_reset_epoch", 0) + 1
        self._mooncake_put_epoch = getattr(self, "_mooncake_put_epoch", 0) + 1
        self._inflight_put_plans = 0
        self._inflight_mooncake_put_ops = 0
        self._inflight_mooncake_put_cpu_blocks = 0
        self._sync_mooncake_inflight_put_observability()
        if self.cpu_cache_engine:
            self.cpu_cache_engine.reset()
        if self.ssd_cache_engine:
            self.ssd_cache_engine.reset()
        if self.remote_cache_engine:
            self.remote_cache_engine.reset()
        self._update_mempool_metrics()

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
                mamba = getattr(engine, "mamba_pool", None)
                if mamba is not None:
                    self._metrics_collector.update_mempool_stats(
                        f"{device_label}_mamba", mamba.num_slots, mamba.num_free
                    )

    def _mamba_request_window(self, token_ids, token_mask, slot_mapping, namespace,
                              prepared, unbound, *, is_put):
        self._check_unbound_input(token_ids, token_mask)
        if not unbound:
            self._check_input(token_ids, token_mask, slot_mapping)
        start, stop = 0, len(token_ids)
        if token_mask is not None:
            positions = np.flatnonzero(token_mask)
            start, stop = (int(positions[0]), int(positions[positions.size - 1]) + 1) if positions.size else (0, 0)
            if positions.size != stop - start:
                raise ValueError("Mamba requires a contiguous token range")
        block_size = self.tokens_per_block
        if is_put and (start or stop % block_size):
            raise ValueError("Mamba PUT requires a contiguous block-aligned prefix")
        if start % block_size:
            raise ValueError("Mamba GET requires a block-aligned start")
        lo, hi = start // block_size, stop // block_size
        if prepared is None:
            prepared = SequenceMeta(token_ids[:hi * block_size], block_size, namespace)
        elif (prepared.tokens_per_block != block_size or tuple(prepared._namespace or ()) != tuple(namespace or ())
              or prepared.num_blocks < hi or not np.array_equal(
                  prepared.token_ids[:hi * block_size], token_ids[:hi * block_size])):
            raise ValueError("Prepared Mamba sequence does not match the requested prefix")
        blocks = (np.broadcast_to(_ZERO_BLOCK_ID, (hi - lo,)) if unbound
                  else self.slot_mapping_to_block_ids(slot_mapping, block_size)[:hi - lo])
        return MambaRequestWindow(lo, hi, blocks, prepared)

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
            prepared_sequence: Optional[SequenceMeta] = None,
            *,
            unbound_gpu_slots: bool = False,
            count_only: bool = False,
            mamba_aware: bool = False, mamba_draft_only: bool = False) \
                 -> Tuple[Optional[TransferOpGraph], Union[np.ndarray, PutTokenRange, int], Optional[Callable], Dict, int]:
        if mamba_draft_only:
            self._require_mamba_transfer(temp_cache_strategy, swa_aware, is_get=True)
            if (not getattr(self.cache_config.mamba, "draft_ring", False)
                    or token_mask is None or np.any(token_mask)
                    or len(token_ids) % self.tokens_per_block):
                raise ValueError("Draft-only GET requires a ring and an exact page-aligned checkpoint")
            sequence = SequenceMeta(token_ids, self.tokens_per_block, namespace)
            return self._get_mamba_draft_only(sequence, len(token_ids), dp_client_id)
        if mamba_aware:
            self._require_mamba_transfer(temp_cache_strategy, swa_aware, is_get=True)
            req = self._mamba_request_window(token_ids, token_mask, slot_mapping, namespace,
                                             prepared_sequence, unbound_gpu_slots, is_put=False)
            strategy = resolve_get_cache_strategy(self.use_mooncake_store_backend, temp_cache_strategy)
            return self._get_mamba(req, len(token_ids), dp_client_id, count_only, strategy)
        if unbound_gpu_slots and count_only and not temp_cache_strategy.ignore_gpu:
            self._check_unbound_input(token_ids, token_mask)
            aligned_length = (token_ids.shape[0] // self.tokens_per_block) * self.tokens_per_block
            if aligned_length == 0:
                return None, 0, None, {}, -1
            aligned_token_ids = token_ids[:aligned_length]
            if token_mask is None:
                block_start_idx = 0
                block_end_idx = aligned_length // self.tokens_per_block
            else:
                mask_view = token_mask[:aligned_length]
                if mask_view.dtype == np.bool_ and mask_view[aligned_length - 1]:
                    first = 0 if mask_view[0] else int(mask_view.argmax())
                    block_start_idx = first // self.tokens_per_block
                    block_end_idx = aligned_length // self.tokens_per_block
                else:
                    if not mask_view.any():
                        return None, 0, None, {}, -1
                    block_start_idx, block_end_idx = self._get_block_range(mask_view)
            if block_end_idx > aligned_length // self.tokens_per_block:
                raise ValueError("block_end_idx exceeds aligned block count")
            gpu_block_ids = np.broadcast_to(_ZERO_BLOCK_ID, (block_end_idx - block_start_idx,))
        else:
            self._check_input(token_ids, token_mask, slot_mapping)
            aligned_length = (token_ids.shape[0] // self.tokens_per_block) * self.tokens_per_block
            aligned_token_ids = token_ids[:aligned_length]
            token_mask[aligned_length:] = False
            if aligned_length == 0 or not token_mask.any():
                transfer_graph = TransferOpGraph.create_empty_graph()
                return_mask = np.zeros_like(token_mask, dtype=np.bool_)
                callback = partial(self._transfer_callback, node_to_unlock={}, buffer_to_free={})
                return transfer_graph, return_mask, callback, {}, -1
            block_start_idx, block_end_idx = self._get_block_range(token_mask)
            assert block_end_idx <= aligned_length // self.tokens_per_block
            gpu_block_ids = self.slot_mapping_to_block_ids(slot_mapping,
                                                           self.tokens_per_block)[:block_end_idx-block_start_idx]

        sequence_meta = prepared_sequence
        if sequence_meta is None:
            sequence_meta = SequenceMeta(
                token_ids=aligned_token_ids,
                tokens_per_block=self.cache_config.tokens_per_block,
                namespace=namespace,
            )

        temp_cache_strategy = resolve_get_cache_strategy(
            self.use_mooncake_store_backend, temp_cache_strategy)

        if not self.cache_config.enable_remote or temp_cache_strategy.ignore_remote:
            # from this entrance, we will also handle the case of peer_cpu and peer_ssd
            plan = self._get_impl_local(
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
            plan = self._get_impl_global(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
                swa_aware=swa_aware,
            )

        if (
            count_only
            and not temp_cache_strategy.ignore_gpu
            and plan.num_gpu_blocks_to_transfer == 0
            and plan.transfer_graph.num_ops == 0
            and not plan.finished_ops_ids
            and not plan.op_callback_dict
            and not plan.node_to_unlock
            and not plan.deferred_inserts
            and plan.swa_reservation is None
            and not any(len(bufs) > 0 for bufs in plan.buffer_to_free.values())
        ):
            return None, 0, None, {}, -1

        transfer_graph, task_end_op_id = add_virtual_op_for_multiple_finished_ops(
            plan.transfer_graph,
            plan.finished_ops_ids,
            dp_client_id,
            )

        if count_only and not (temp_cache_strategy.ignore_gpu and temp_cache_strategy.ignore_gds):
            mask_lo = block_start_idx * self.tokens_per_block
            mask_hi = (block_start_idx + plan.num_gpu_blocks_to_transfer) * self.tokens_per_block
            start, stop, _ = slice(mask_lo, mask_hi).indices(token_ids.size)
            return_mask = PutTokenRange(start, max(start, stop), token_ids.size)
        else:
            return_mask = np.zeros_like(token_mask, dtype=np.bool_)
            if temp_cache_strategy.ignore_gpu and temp_cache_strategy.ignore_gds:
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
            self.cache_engines[device_type].lock_node(plan.node_to_unlock[device_type][0])

        allow_partial_commit = any(
            pending.load_result is not None for pending in plan.deferred_inserts
        )
        callback = TransferPlanHandle(
            complete=partial(self._transfer_callback,
                             node_to_unlock=plan.node_to_unlock,
                             buffer_to_free=plan.buffer_to_free,
                             deferred_inserts=plan.deferred_inserts),
            abort=partial(self._abort_transfer_plan,
                          node_to_unlock=plan.node_to_unlock,
                          buffer_to_free=plan.buffer_to_free,
                          deferred_inserts=plan.deferred_inserts,
                          swa_reservation=plan.swa_reservation),
            allow_partial_commit=allow_partial_commit,
        )

        op_callback_dict = plan.op_callback_dict

        # Update mempool metrics after GET operation
        if self._metrics_collector is not None:
            self._update_mempool_metrics()

        return transfer_graph, return_mask, callback, op_callback_dict, task_end_op_id

    def _build_op_callback_dict(self, op_node_to_ready: Dict) -> Dict[int, Callable]:
        op_callback_dict = {}
        for op_id, (device_type, node_to_ready, ready_length) in op_node_to_ready.items():
            op_callback_dict[op_id] = partial(self._op_callback,
                                              device_type=device_type,
                                              node_to_ready=node_to_ready,
                                              ready_length=ready_length)
        return op_callback_dict

    @staticmethod
    def _append_op_callback(op_callback_dict: Dict[int, Callable],
                            op_id: int,
                            callback: Callable) -> None:
        """Append ``callback`` without overwriting another completion action."""
        previous = op_callback_dict.get(op_id)
        if previous is None:
            op_callback_dict[op_id] = callback
            return

        def combined_callback() -> None:
            previous()
            callback()

        op_callback_dict[op_id] = combined_callback

    @_synchronized_cache_tree
    def _publish_swa_put_slot(self,
                              device_type: DeviceType,
                              node,
                              slot: int,
                              slots_to_free: List[Tuple[DeviceType, int]],
                              nodes_to_unpin: Optional[List[Union[RadixNode, CRadixNode]]] = None,
                              ) -> None:
        """Transfer ownership to the radix node when the tier write completes."""
        assert node is not None
        if node.has_swa():
            # A concurrent PUT already published this boundary. Keep our slot
            # detached until any downstream storage reads of it have drained.
            return
        engine = self.cache_engines[device_type]
        engine.index.set_swa(node, int(slot))
        slots_to_free.remove((device_type, slot))
        if nodes_to_unpin is not None:
            # The plan already holds the Full lock. Also protect the mounted
            # slot from SWA-only eviction while storage ops read from it.
            node.inc_swa_lock_ref()
            nodes_to_unpin.append(node)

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

    def _get_impl_global(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int,
            swa_aware: bool = False) \
                 -> GetTransferPlan:
        """
        transfer pattern:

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
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_all_accel(sequence_meta)
        else:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_all(sequence_meta)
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
                cpu_matched_result.last_ready_node
                if cpu_matched_result.num_ready_matched_blocks > block_mask_start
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
            :cpu_matched_result.num_ready_matched_blocks][block_mask_start:block_mask_end]
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_result.num_ready_matched_blocks][block_mask_start:block_mask_end]
        remote_matched_blocks = remote_matched_result.physical_blocks[
            :remote_matched_result.num_ready_matched_blocks][block_mask_start:block_mask_end]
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
        defer_mooncake_commit = (
            self.use_mooncake_store_backend and fragment3_num_blocks > 0)

        fragment123_gpu_blocks = gpu_block_ids[:fragment123_num_blocks]
        fragment123_cpu_blocks = cpu_matched_blocks
        fragment2_ssd_blocks = ssd_matched_blocks[-fragment2_num_blocks:]
        fragment3_remote_blocks = remote_matched_blocks[-fragment3_num_blocks:]
        fragment3_remote_file_nodeids = None
        if shared_pcfs_read:
            fragment3_remote_file_nodeids = remote_file_nodeids[-fragment3_num_blocks:]
        cpu_node_to_unlock = cpu_matched_result.last_ready_node
        ssd_node_to_unlock = ssd_matched_result.last_ready_node
        remote_node_to_unlock = remote_matched_result.last_ready_node
        cpu_blocks_to_free = np.array([], dtype=np.int64)
        cpu_node_to_ready = None
        ssd_node_to_ready = None

        if fragment23_num_blocks > 0:
            num_extra_required_blocks = fragment23_num_blocks
            try:
                fragment23_cpu_blocks = self._take_cpu_blocks(
                    dp_client_id,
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
            # Mooncake can partially fail after match. Keep its staging blocks
            # detached until graph completion; the callback will fresh-rematch
            # and publish only the successfully loaded prefix.
            # Non-mooncake still inserts now (is_ready=False) and publishes via
            # cpu_node_to_ready after the host-stage virtual join completes.
            if not defer_mooncake_commit:
                if (cpu_matched_result.num_ready_matched_blocks >= block_mask_start and
                        cpu_matched_result.num_ready_matched_blocks ==
                        cpu_matched_result.num_matched_blocks):
                    cpu_node_to_unlock = self.cpu_cache_engine.insert(
                        sequence_meta,
                        fragment23_cpu_blocks,
                        num_insert_blocks=fragment123_num_blocks + block_mask_start,
                        is_ready=False,
                        match_result=cpu_matched_result,
                    )
                    cpu_node_to_ready = cpu_node_to_unlock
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

        op_disk2h = None
        if fragment2_num_blocks > 0:
            op_disk2h = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.DISK2H,
                src_block_ids = fragment2_ssd_blocks,
                dst_block_ids = fragment123_cpu_blocks[fragment1_num_blocks:fragment12_num_blocks],
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_disk2h)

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
                dst_block_ids = fragment123_cpu_blocks[-fragment3_num_blocks:],
                src_block_node_ids = fragment3_remote_file_nodeids,
                dp_client_id = dp_client_id,
                mooncake_store_block_hashes = mooncake_block_hashes,
            )
            transfer_graph.add_transfer_op(op_remote2h)

        # prepare ssd blocks to transfer
        write_ssd_blocks_from_remote = False
        if (enable_ssd and
            op_remote2h is not None and
            ssd_matched_result.num_ready_matched_blocks >= block_mask_start and
            ssd_matched_result.num_ready_matched_blocks == ssd_matched_result.num_matched_blocks and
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
                    src_block_ids = fragment123_cpu_blocks[-fragment3_num_blocks:],
                    dst_block_ids = fragment3_ssd_blocks,
                    dp_client_id = dp_client_id,
                )
                transfer_graph.add_transfer_op(op_h2disk)
                transfer_graph.add_dependency(op_h2disk.op_id, op_remote2h.op_id)

                if not defer_mooncake_commit:
                    ssd_node_to_unlock = self.ssd_cache_engine.insert(
                        sequence_meta,
                        fragment3_ssd_blocks,
                        num_insert_blocks=fragment123_num_blocks + block_mask_start,
                        is_ready=False,
                        match_result=ssd_matched_result,
                    )
                    ssd_node_to_ready = ssd_node_to_unlock

        # A prefetch has no H2D op, so its terminal op must be the host-stage
        # transfer itself.  The global path also inserts REMOTE2H/DISK2H
        # destinations into the CPU radix as ``is_ready=False``.  Publish that
        # node only after every host-stage fragment is complete; otherwise the
        # unready nodes accumulate, cannot be evicted, and eventually exhaust
        # the CPU pool.  A virtual join preserves parallel SSD and remote IO.
        # Mooncake insert-after skips plan-time insert, so cpu/ssd_node_to_ready
        # stay None and these set_ready callbacks are not registered.
        op_callback_dict = {}
        host_finished_ops_ids = [
            op.op_id for op in (op_disk2h, op_remote2h) if op is not None
        ]
        host_ready_op_id = -1
        if host_finished_ops_ids:
            transfer_graph, host_ready_op_id = add_virtual_op_for_multiple_finished_ops(
                transfer_graph, host_finished_ops_ids, dp_client_id
            )
            if not enable_gpu:
                finished_ops_ids.append(host_ready_op_id)
        if cpu_node_to_ready is not None:
            assert host_ready_op_id >= 0
            self._append_op_callback(
                op_callback_dict,
                host_ready_op_id,
                partial(
                    self._op_callback,
                    device_type=DeviceType.CPU,
                    node_to_ready=cpu_node_to_ready,
                    ready_length=cpu_node_to_ready.size(),
                ),
            )
        if ssd_node_to_ready is not None:
            assert op_h2disk is not None
            self._append_op_callback(
                op_callback_dict,
                op_h2disk.op_id,
                partial(
                    self._op_callback,
                    device_type=DeviceType.SSD,
                    node_to_ready=ssd_node_to_ready,
                    ready_length=ssd_node_to_ready.size(),
                ),
            )
        if enable_gpu:
            op_h2d = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.H2D,
                src_block_ids = fragment123_cpu_blocks,
                dst_block_ids = fragment123_gpu_blocks,
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_h2d)
            if op_disk2h is not None:
                transfer_graph.add_dependency(op_h2d.op_id, op_disk2h.op_id)
            if op_remote2h is not None:
                transfer_graph.add_dependency(op_h2d.op_id, op_remote2h.op_id)
            finished_ops_ids.append(op_h2d.op_id)

        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = (
                cpu_node_to_unlock,
                0 if defer_mooncake_commit else cpu_node_to_unlock.size(),
            )
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = (
                ssd_node_to_unlock,
                0 if defer_mooncake_commit else ssd_node_to_unlock.size(),
            )
        if remote_node_to_unlock is not None:
            node_to_unlock[DeviceType.REMOTE] = (remote_node_to_unlock, remote_node_to_unlock.size())

        buffer_to_free = {DeviceType.CPU: cpu_blocks_to_free}
        num_gpu_blocks_to_transfer = len(fragment123_gpu_blocks) if enable_gpu else 0
        deferred_inserts: List[DeferredCacheInsert] = []

        # construct the SWA op for joint prefetch
        joint_prefetch_swa_slot = -1
        joint_prefetch_swa_anchor = -1
        joint_prefetch_swa_load_result: Optional[MooncakeLoadResult] = None
        if (defer_mooncake_commit
                and swa_aware
                and not enable_gpu
                and swa_reservation is None
                and swa_read_source.found
                and swa_read_source.is_mooncake
                and self.swa_op_constructor.enabled):
            joint_prefetch_swa_slot = self.cpu_cache_engine._alloc_swa_slot(
                protected_node=cpu_matched_result.last_ready_node)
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

        if defer_mooncake_commit:
            assert op_remote2h is not None
            load_result = MooncakeLoadResult()
            # CPU publication drives prefetch return_mask; SSD commit is
            # independent and must not overwrite this tracker.
            publish_result = DeferredPublishResult()
            op_callback_dict[op_remote2h.op_id] = CompletionAwareCallback(
                load_result.record)
            remote_start_block = block_mask_start + fragment12_num_blocks
            requested_end_block = block_mask_start + fragment123_num_blocks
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
            ))
            if write_ssd_blocks_from_remote:
                deferred_inserts.append(DeferredCacheInsert(
                    device_type=DeviceType.SSD,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment3_ssd_blocks,
                    staged_start_block=remote_start_block,
                    remote_start_block=remote_start_block,
                    requested_end_block=requested_end_block,
                    load_result=load_result,
                ))
        elif joint_prefetch_swa_slot >= 0:
            # SWA op was planned but Full mooncake path was skipped
            # (defer_mooncake_commit False): no CPU pending will consume the
            # slot, so free it and drop the op-side callback wiring rather
            # than leak a slot into an untracked graph.
            self.cpu_cache_engine._free_swa_slot(joint_prefetch_swa_slot)
            joint_prefetch_swa_slot = -1
        if swa_reservation is not None:
            assert num_gpu_blocks_to_transfer > 0
            finished_ops_ids.append(swa_reservation.h2d_id)
            op_callback_dict[swa_reservation.h2d_id] = partial(
                self._swa_release_load_lock,
                node=swa_reservation.source.node,
                staging_slot=swa_reservation.staging_slot,
                engine=swa_reservation.source.engine,
                reservation=swa_reservation,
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

    def _get_impl_local(self,
                        request_id: int,
                        sequence_meta: SequenceMeta,
                        block_mask_start: int,
                        block_mask_end: int,
                        gpu_block_ids: np.ndarray,
                        temp_cache_strategy: CacheStrategy,
                        dp_client_id: int,
                        swa_aware: bool = False) \
                            -> GetTransferPlan:
        """
        transfer pattern:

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
            cpu_matched_result, ssd_matched_result = self.match_local_accel(
                sequence_meta,
                temp_cache_strategy,
                is_put=False,
                gpu_matched_blocks=block_mask_start,
                swa_bounds=(block_mask_start, block_mask_end) if swa_aware else None,
            )
            if (
                swa_aware
                and cpu_matched_result.num_matched_blocks == 0
                and ssd_matched_result.num_matched_blocks == 0
            ):
                nvtx.end_range(nvtx_range)
                return self._empty_get_return(request_id)
        else:
            cpu_matched_result, ssd_matched_result = self.match_local(sequence_meta, temp_cache_strategy)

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
                cpu_matched_result.last_ready_node
                if cpu_matched_result.num_ready_matched_blocks > block_mask_start
                else None
            )
            if enable_gpu:
                swa_reservation = self._reserve_swa_read_source(
                    transfer_graph, swa_read_source, protected_cpu_node, dp_client_id)
            # Align with _get_impl_global: only refuse Full-only restore when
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
        #          f"CPU={cpu_matched_result.num_matched_blocks}/{cpu_matched_result.num_ready_matched_blocks}, "
        #          f"SSD={ssd_matched_result.num_matched_blocks}/{ssd_matched_result.num_ready_matched_blocks}, "
        #          f"pos_CPU={cpu_matched_result.matched_pos}, pos_SSD={ssd_matched_result.matched_pos}")

        # tailor the blocks to assure:
        # the blocks are needed by the mask & the blocks are ready
        cpu_matched_blocks = cpu_matched_result.physical_blocks[:cpu_matched_result.num_ready_matched_blocks]
        cpu_matched_blocks = cpu_matched_blocks[block_mask_start:block_mask_end]
        # if ssd disabled, len(ssd_physical_blocks) is 0
        ssd_matched_blocks = ssd_matched_result.physical_blocks[:ssd_matched_result.num_ready_matched_blocks]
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
        op_node_to_ready = {}

        fragment12_gpu_blocks = gpu_block_ids[:fragment12_num_blocks]
        fragment2_ssd_blocks = ssd_matched_blocks[-fragment2_num_blocks:]
        fragment1_cpu_blocks = cpu_matched_blocks[:fragment1_num_blocks]

        cpu_node_to_unlock = cpu_matched_result.last_ready_node
        ssd_node_to_unlock = ssd_matched_result.last_ready_node

        # prepare cpu blocks to transfer
        cpu_blocks_to_free = np.array([], dtype=np.int64)
        op_disk2h = None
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
            allocated_cpu_blocks = self._take_cpu_blocks(
                dp_client_id,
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
            fragment1_cpu_blocks_local = allocated_cpu_blocks[-fragment1_num_blocks:]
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
            #TODO here assume all matched blocks are ready blocks for peer cpu
            if (cpu_matched_result.insert_to_local_cpu_index and
                cpu_matched_result.num_ready_matched_blocks >= block_mask_start and
                cpu_matched_result.num_ready_matched_blocks == cpu_matched_result.num_matched_blocks):
                cpu_node_to_unlock = self.cpu_cache_engine.insert(sequence_meta,
                                                                  fragment1_cpu_blocks_local,
                                                                  is_ready=False)
                op_node_to_ready[op_peerh2h.op_id] = (DeviceType.CPU, cpu_node_to_unlock, cpu_node_to_unlock.size())
            else:
                cpu_blocks_to_free = np.concatenate([cpu_blocks_to_free, fragment1_cpu_blocks_local])

        if fragment2_num_blocks > 0:
            if enable_gds:
                # For GDS, transfer directly from SSD to GPU using GDS transfer path (DISK2D)
                op_gds_transfer = TransferOp(
                    graph_id = transfer_graph.graph_id,
                    transfer_type = TransferType.DISK2D,
                    src_block_ids = fragment2_ssd_blocks,
                    dst_block_ids = fragment12_gpu_blocks[-fragment2_num_blocks:],
                    dp_client_id = dp_client_id,
                )
                transfer_graph.add_transfer_op(op_gds_transfer)
                finished_ops_ids.append(op_gds_transfer.op_id)
                op_node_to_ready[op_gds_transfer.op_id] = (DeviceType.SSD,
                                                           ssd_node_to_unlock,
                                                           ssd_node_to_unlock.size())
            else:
                fragment2_cpu_blocks = allocated_cpu_blocks[:fragment2_num_blocks]

                op_disk2h = TransferOp(
                    graph_id = transfer_graph.graph_id,
                    transfer_type = TransferType.PEERSSD2H
                        if ssd_matched_result.matched_pos == "remote" else TransferType.DISK2H,
                    src_block_ids = fragment2_ssd_blocks,
                    dst_block_ids = fragment2_cpu_blocks,
                    remote_node_ids = ssd_matched_result.matched_node_ids
                        if ssd_matched_result.matched_pos == "remote" else None,
                    src_block_node_ids = ssd_matched_result.matched_node_ids
                        if ssd_matched_result.matched_pos == "remote" else None,
                    dp_client_id = dp_client_id,
                )
                transfer_graph.add_transfer_op(op_disk2h)
                # we only insert the buffer blocks to cpu cache engine only:
                # 1. the cpu cache engine satisfies prefix cache after insertion
                # 2. the sequence is all ready blocks
                # TODO: for simplicity, if we use peer cpu results,
                # we dont insert the buffer ssd blocks to local cpu any more
                if (cpu_matched_result.matched_pos == "local" and
                    cpu_matched_result.num_ready_matched_blocks >= block_mask_start and
                    cpu_matched_result.num_ready_matched_blocks == cpu_matched_result.num_matched_blocks):
                    cpu_node_to_unlock = self.cpu_cache_engine.insert(sequence_meta,
                                                                    fragment2_cpu_blocks,
                                                                    num_insert_blocks=fragment12_num_blocks + \
                                                                        block_mask_start,
                                                                    is_ready=False,
                                                                    match_result=cpu_matched_result)
                    op_node_to_ready[op_disk2h.op_id] = (DeviceType.CPU, cpu_node_to_unlock, cpu_node_to_unlock.size())
                else:
                    cpu_blocks_to_free = np.concatenate([cpu_blocks_to_free, fragment2_cpu_blocks])
        if self.cache_config.enable_p2p_cpu and cpu_matched_result.matched_pos == "remote" and fragment1_num_blocks > 0:
            fragment1_cpu_blocks = fragment1_cpu_blocks_local

        if fragment2_cpu_blocks is not None:
            fragment12_cpu_blocks = np.concatenate([fragment1_cpu_blocks, fragment2_cpu_blocks])
        else:
            fragment12_cpu_blocks = fragment1_cpu_blocks

        if enable_gpu:
            op_h2d = TransferOp(
                graph_id = transfer_graph.graph_id,
                transfer_type = TransferType.H2D,
                src_block_ids = fragment12_cpu_blocks if not enable_gds else fragment1_cpu_blocks,
                dst_block_ids = fragment12_gpu_blocks if not enable_gds \
                    else fragment12_gpu_blocks[:fragment1_num_blocks],
                dp_client_id = dp_client_id,
            )
            transfer_graph.add_transfer_op(op_h2d)
            if op_disk2h is not None:
                transfer_graph.add_dependency(op_h2d.op_id, op_disk2h.op_id)
            if cpu_matched_result.matched_pos == "remote" and fragment1_num_blocks > 0:
                transfer_graph.add_dependency(op_h2d.op_id, op_peerh2h.op_id)
            finished_ops_ids.append(op_h2d.op_id)

        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = (cpu_node_to_unlock, cpu_node_to_unlock.size())
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = (ssd_node_to_unlock, ssd_node_to_unlock.size())
        buffer_to_free = {DeviceType.CPU: cpu_blocks_to_free}
        num_gpu_blocks_to_transfer = len(fragment12_gpu_blocks) if enable_gpu else 0
        op_callback_dict = self._build_op_callback_dict(op_node_to_ready)

        if swa_reservation is not None:
            assert num_gpu_blocks_to_transfer > 0
            finished_ops_ids.append(swa_reservation.h2d_id)
            op_callback_dict[swa_reservation.h2d_id] = partial(
                self._swa_release_load_lock,
                node=swa_reservation.source.node,
                staging_slot=swa_reservation.staging_slot,
                engine=swa_reservation.source.engine,
                reservation=swa_reservation,
            )
        nvtx.end_range(nvtx_range)
        return GetTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free=buffer_to_free,
            num_gpu_blocks_to_transfer=num_gpu_blocks_to_transfer,
            swa_reservation=swa_reservation,
        )

    @_synchronized_cache_tree
    def put(self,
            request_id: int,
            token_ids: np.ndarray,
            token_mask: Optional[np.ndarray],
            slot_mapping: np.ndarray,
            dp_client_id: int,
            temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
            namespace: Optional[List[str]] = None,
            *,
            compact_result: bool = False,
            unbound_gpu_slots: bool = False,
            prepared_remote_match: Optional[StoreMatch] = None,
            mamba_aware: bool = False) \
                -> Tuple[TransferOpGraph, Union[np.ndarray, PutTokenRange], Callable, Dict, int]:
        if mamba_aware:
            self._require_mamba_transfer(temp_cache_strategy)
            prepared = prepared_remote_match.sequence if isinstance(prepared_remote_match, PreparedStoreMatch) else None
            req = self._mamba_request_window(token_ids, token_mask, slot_mapping, namespace,
                                             prepared, unbound_gpu_slots, is_put=True)
            remote_match = prepared_remote_match
            if isinstance(prepared_remote_match, PreparedStoreMatch):
                remote_match = (prepared_remote_match.remote_match
                                if req.block_end_idx == prepared_remote_match.sequence.num_blocks else None)
            elif req.block_end_idx != len(token_ids) // self.tokens_per_block:
                remote_match = None
            return self._put_mamba(req, len(token_ids), dp_client_id, compact_result, temp_cache_strategy,
                                   prepared_remote_match=remote_match)
        self._check_input(token_ids, token_mask, slot_mapping)
        # ignore the last incomplete block
        aligned_length = (token_ids.shape[0] // self.tokens_per_block) * self.tokens_per_block
        aligned_token_ids = token_ids[:aligned_length]
        if token_mask is None:
            block_start_idx, block_end_idx = 0, aligned_length // self.tokens_per_block
        else:
            token_mask[aligned_length:] = False
            block_start_idx, block_end_idx = self._get_block_range(token_mask)
            assert block_start_idx == 0

        if unbound_gpu_slots:
            # Compact PUT match binds the real GPU blocks at launch.
            gpu_block_ids = np.zeros(block_end_idx - block_start_idx, dtype=slot_mapping.dtype)
        else:
            gpu_block_ids = self.slot_mapping_to_block_ids(
                slot_mapping, self.tokens_per_block
            )[:block_end_idx - block_start_idx]

        if isinstance(prepared_remote_match, PreparedStoreMatch):
            sequence_meta = prepared_remote_match.sequence
            if (sequence_meta.token_ids is not token_ids or sequence_meta.length != aligned_length
                    or sequence_meta.tokens_per_block != self.cache_config.tokens_per_block
                    or sequence_meta._namespace != namespace):
                raise ValueError("Prepared PUT sequence does not match the requested inputs")
            prepared_remote_match = prepared_remote_match.remote_match
        else:
            sequence_meta = SequenceMeta(token_ids=aligned_token_ids,
                                         tokens_per_block=self.cache_config.tokens_per_block,
                                         namespace=namespace)

        if token_mask is not None and block_end_idx < sequence_meta.num_blocks:
            # A masked PUT can end before the sequence. Match the actual
            # boundary so a deeper node's trailing SWA cannot satisfy it.
            sequence_meta = copy(sequence_meta)
            sequence_meta.token_ids = sequence_meta.token_ids[:block_end_idx * self.tokens_per_block]
            sequence_meta.block_hashes = sequence_meta.block_hashes[:block_end_idx]
            if getattr(sequence_meta, "_block_hashes_i64", None) is not None:
                sequence_meta._block_hashes_i64 = sequence_meta._block_hashes_i64[:block_end_idx]

        assert not temp_cache_strategy.ignore_gpu
        if not self.cache_config.enable_remote or temp_cache_strategy.ignore_remote:
            plan = self._put_impl_local(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
            )
        else:
            plan = self._put_impl_global(
                request_id,
                sequence_meta,
                block_start_idx,
                block_end_idx,
                gpu_block_ids,
                temp_cache_strategy,
                dp_client_id,
                prepared_remote_match=prepared_remote_match,
            )

        transfer_graph, task_end_op_id = add_virtual_op_for_multiple_finished_ops(
            plan.transfer_graph,
            plan.finished_ops_ids,
            dp_client_id,
        )
        mask_lo = (block_start_idx + plan.skipped_gpu_blocks) * self.tokens_per_block
        mask_hi = (block_start_idx + plan.skipped_gpu_blocks
                   + plan.num_gpu_blocks_to_transfer) * self.tokens_per_block
        if compact_result:
            start, stop, _ = slice(mask_lo, mask_hi).indices(token_ids.size)
            return_mask = PutTokenRange(start, max(start, stop), token_ids.size)
        else:
            return_mask = np.zeros_like(token_ids, dtype=np.bool_)
            return_mask[mask_lo:mask_hi] = True

        for device_type in plan.node_to_unlock:
            self.cache_engines[device_type].lock_node(plan.node_to_unlock[device_type][0])

        remote_put_credit: Optional[List[int]] = None
        if self.use_mooncake_store_backend and any(
            op.transfer_type == TransferType.H2REMOTE
            for op in transfer_graph._op_map.values()
        ):
            held = max(1, int(plan.remote_put_cpu_blocks_held))
            remote_put_credit = self._acquire_remote_put_credit(held)

        plan_epoch = int(getattr(self, "_cache_reset_epoch", 0))
        put_plan_credit: Optional[List[int]] = None
        if transfer_graph._op_map:
            self._inflight_put_plans = int(getattr(self, "_inflight_put_plans", 0)) + 1
            put_plan_credit = [plan_epoch, 1]
        callback = TransferPlanHandle(
            complete=partial(self._transfer_callback,
                             node_to_unlock=plan.node_to_unlock,
                             buffer_to_free=plan.buffer_to_free,
                             deferred_inserts=plan.deferred_inserts,
                             is_put=True,
                             swa_slots_to_free=plan.swa_slots_to_free,
                             swa_nodes_to_unpin=plan.swa_nodes_to_unpin,
                             remote_put_credit=remote_put_credit,
                             put_plan_credit=put_plan_credit,
                             plan_epoch=plan_epoch),
            abort=partial(self._abort_transfer_plan,
                          node_to_unlock=plan.node_to_unlock,
                          buffer_to_free=plan.buffer_to_free,
                          deferred_inserts=plan.deferred_inserts,
                          swa_slots_to_free=plan.swa_slots_to_free,
                          swa_nodes_to_unpin=plan.swa_nodes_to_unpin,
                          remote_put_credit=remote_put_credit,
                          put_plan_credit=put_plan_credit,
                          plan_epoch=plan_epoch),
        )

        op_callback_dict = plan.op_callback_dict

        # Update mempool metrics after PUT operation
        if self._metrics_collector is not None:
            self._update_mempool_metrics()

        return transfer_graph, return_mask, callback, op_callback_dict, task_end_op_id

    def _put_impl_global(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int,
            *,
            prepared_remote_match: Optional[MatchResultAccel] = None) \
                -> PutTransferPlan:
        """
        transfer pattern:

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

        defer_put_commit = self.use_mooncake_store_backend
        suppress_mooncake_remote = False
        match_strategy = temp_cache_strategy
        if defer_put_commit and not self._can_admit_mooncake_remote_put(block_mask_end):
            suppress_mooncake_remote = True
            self._record_mooncake_put_shed()
            match_strategy = replace(temp_cache_strategy, ignore_remote=True)

        if self.index_accel:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_all_accel(
                sequence_meta,
                temp_cache_strategy=match_strategy,
                is_get=False,
                prepared_remote_match=None if suppress_mooncake_remote else prepared_remote_match,
            )
        elif "match_all" in self.__dict__:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_all(
                sequence_meta,
                temp_cache_strategy=match_strategy,
            )
        else:
            cpu_matched_result, ssd_matched_result, remote_matched_result = self.match_all(
                sequence_meta,
                temp_cache_strategy=match_strategy,
                is_put=True,
            )
        if defer_put_commit and getattr(remote_matched_result, "remote_unavailable", False):
            suppress_mooncake_remote = True
        if defer_put_commit:
            # PUT sources must be addresses in this process's registered host
            # buffers. A hierarchical match may select a peer node, which is a
            # valid GET source but cannot back local H2DISK/H2REMOTE writes.
            match_cpu_local = getattr(self.cpu_cache_engine, "match_local", None)
            if callable(match_cpu_local):
                cpu_matched_result = match_cpu_local(sequence_meta)
            if enable_ssd:
                match_ssd_local = getattr(self.ssd_cache_engine, "match_local", None)
                if callable(match_ssd_local):
                    ssd_matched_result = match_ssd_local(sequence_meta)
        cpu_matched_count = (
            cpu_matched_result.num_ready_matched_blocks
            if defer_put_commit else cpu_matched_result.num_matched_blocks)
        ssd_matched_count = (
            ssd_matched_result.num_ready_matched_blocks
            if defer_put_commit else ssd_matched_result.num_matched_blocks)
        cpu_matched_blocks = cpu_matched_result.physical_blocks[
            :cpu_matched_count][block_mask_start:block_mask_end]
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_count][block_mask_start:block_mask_end]
        remote_matched_blocks = remote_matched_result.physical_blocks[
            :remote_matched_result.num_matched_blocks][block_mask_start:block_mask_end]

        num_skipped_blocks = len(cpu_matched_blocks)
        fragment12_num_blocks = len(gpu_block_ids) - num_skipped_blocks
        fragment2_num_blocks = len(gpu_block_ids) - len(ssd_matched_blocks)
        if not enable_ssd:
            fragment2_num_blocks = 0
        # NOTE: to avoid full kv repeating write in mooncake store.
        mooncake_missing_rel_indices: Optional[List[int]] = None
        remote_kv_exists = getattr(remote_matched_result, "remote_kv_exists", None)
        remote_swa_exists = getattr(remote_matched_result, "remote_swa_exists", None)
        if self.use_mooncake_store_backend:
            if suppress_mooncake_remote:
                remote_put_hit_blocks = len(gpu_block_ids)
                fragment3_num_blocks = 0
            elif remote_kv_exists is not None:
                mooncake_missing_rel_indices = [
                    rel_i
                    for rel_i in range(len(gpu_block_ids))
                    if (block_mask_start + rel_i) < len(remote_kv_exists)
                    and remote_kv_exists[block_mask_start + rel_i] == 0
                ]
                remote_put_hit_blocks = len(gpu_block_ids) - len(mooncake_missing_rel_indices)
                fragment3_num_blocks = len(mooncake_missing_rel_indices)
            else:
                kv_hit = int(getattr(remote_matched_result, "kv_matched_blocks", 0)
                             or remote_matched_result.num_matched_blocks)
                remote_put_hit_blocks = max(0, min(len(gpu_block_ids), kv_hit - block_mask_start))
                fragment3_num_blocks = len(gpu_block_ids) - remote_put_hit_blocks
        else:
            remote_put_hit_blocks = len(remote_matched_blocks)
            fragment3_num_blocks = len(gpu_block_ids) - len(remote_matched_blocks)

        requested_end = block_mask_end
        if (requested_end <= block_mask_start or
                (fragment12_num_blocks == 0
                 and cpu_matched_result.num_ready_matched_blocks < requested_end)):
            return self._empty_put_return(request_id)

        swa_enabled = self.swa_op_constructor.enabled
        cpu_boundary = None
        if swa_enabled and fragment12_num_blocks == 0:
            cpu_boundary = self._matched_boundary_node(cpu_matched_result, requested_end)
        repair_cpu_swa = swa_enabled and (cpu_boundary is None or not cpu_boundary.has_swa())

        mooncake_kv_prefix_has_error = bool(
            remote_kv_exists is not None
            and any(status not in (0, 1) for status in remote_kv_exists[:requested_end])
        )
        repair_remote_swa = False
        mooncake_swa_tail_hash: Optional[str] = None
        if (not suppress_mooncake_remote and swa_enabled and fragment3_num_blocks == 0
                and getattr(self.remote_cache_engine, "swa_enabled", False)):
            if defer_put_commit:
                remote_swa_end = int(getattr(remote_matched_result, "swa_hit_blocks", 0) or 0)
                if remote_swa_end != requested_end and not mooncake_kv_prefix_has_error:
                    tail_idx = requested_end - 1
                    if remote_swa_exists is not None and tail_idx < len(remote_swa_exists):
                        repair_remote_swa = remote_swa_exists[tail_idx] == 0
                    else:
                        tail_hash = format_hash_key(sequence_meta.block_hashes[tail_idx])
                        status_fn = getattr(self.remote_cache_engine, "swa_tail_key_status", None)
                        if callable(status_fn):
                            tail_status = status_fn(tail_hash)
                            repair_remote_swa = (
                                False if tail_status is None
                                else (remote_swa_end < requested_end or not tail_status)
                            )
                        else:
                            exists_fn = getattr(self.remote_cache_engine, "swa_tail_key_exists", None)
                            repair_remote_swa = (
                                remote_swa_end < requested_end or not callable(exists_fn)
                                or not exists_fn(tail_hash)
                            )
            elif remote_matched_result.num_ready_matched_blocks >= requested_end:
                boundary = self._matched_boundary_node(remote_matched_result, requested_end)
                repair_remote_swa = boundary is None or not boundary.has_swa()

        if not (fragment12_num_blocks or fragment2_num_blocks or fragment3_num_blocks
                or repair_cpu_swa or repair_remote_swa):
            return self._empty_put_return(request_id)

        fragment12_gpu_blocks = gpu_block_ids[num_skipped_blocks:]
        cpu_anchor = (cpu_matched_result.last_ready_node
                      if defer_put_commit else cpu_matched_result.last_node)
        anchor_extra = 0
        if (
            defer_put_commit
            and cpu_anchor is not None
            and len(cpu_matched_blocks) > 0
            and cpu_matched_result.num_matched_blocks == cpu_matched_count
        ):
            anchor_extra = max(
                0,
                int(cpu_anchor.size()) - int(cpu_matched_result.last_node_matched_length),
            )
        actual_pinned_blocks = max(1, requested_end + anchor_extra)
        if (
            defer_put_commit
            and not suppress_mooncake_remote
            and (fragment3_num_blocks > 0 or repair_remote_swa)
            and not self._can_admit_mooncake_remote_put(actual_pinned_blocks)
        ):
            suppress_mooncake_remote = True
            fragment3_num_blocks = 0
            repair_remote_swa = False
            self._record_mooncake_put_shed()
            if not (fragment12_num_blocks or fragment2_num_blocks or repair_cpu_swa):
                return self._empty_put_return(request_id)
        fragment12_cpu_blocks = (
            self._take_cpu_blocks(
                dp_client_id, num_required_blocks=fragment12_num_blocks,
                protected_node=cpu_anchor, strict=False,
            )
            if fragment12_num_blocks else np.empty(0, dtype=np.int64)
        )
        if len(fragment12_cpu_blocks) < fragment12_num_blocks:
            self.cpu_cache_engine.recycle(fragment12_cpu_blocks)
            return self._empty_put_return(request_id)
        put_to_ssd = False
        if enable_ssd and fragment2_num_blocks > 0:
            fragment2_ssd_blocks = self.ssd_cache_engine.take(
                num_required_blocks=fragment2_num_blocks,
                protected_node=(ssd_matched_result.last_ready_node
                                if defer_put_commit else ssd_matched_result.last_node),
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
        want_mooncake_swa_put = False
        if swa_enabled and self.use_mooncake_store_backend and (put_to_remote or repair_remote_swa):
            tail_idx = block_mask_start + len(gpu_block_ids) - 1
            want_mooncake_swa_put = not mooncake_kv_prefix_has_error and (
                remote_swa_exists is None
                or (tail_idx < len(remote_swa_exists) and remote_swa_exists[tail_idx] == 0)
            )
            if not want_mooncake_swa_put:
                repair_remote_swa = False

        need_remote_swa = (
            want_mooncake_swa_put
            if self.use_mooncake_store_backend
            else (put_to_remote or repair_remote_swa)
        )
        if swa_enabled and (repair_cpu_swa or put_to_ssd or need_remote_swa):
            cpu_swa_slot = self.cpu_cache_engine._alloc_swa_slot(cpu_anchor)
            if cpu_swa_slot >= 0 and put_to_ssd:
                ssd_swa_slot = self.ssd_cache_engine._alloc_swa_slot(
                    ssd_matched_result.last_ready_node
                    if defer_put_commit else ssd_matched_result.last_node)
            if (cpu_swa_slot >= 0 and
                    (not put_to_ssd or ssd_swa_slot >= 0) and
                    (put_to_remote or repair_remote_swa)):
                if self.use_mooncake_store_backend:
                    if want_mooncake_swa_put:
                        tail_idx = block_mask_start + len(gpu_block_ids) - 1
                        mooncake_swa_tail_hash = format_hash_key(
                            sequence_meta.block_hashes[tail_idx])
                else:
                    remote_swa_slot = self.remote_cache_engine._alloc_swa_slot(
                        remote_matched_result.last_node)
            if (cpu_swa_slot < 0 or
                    (put_to_ssd and ssd_swa_slot < 0) or
                    (not self.use_mooncake_store_backend
                     and (put_to_remote or repair_remote_swa)
                     and remote_swa_slot < 0)):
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

        if not (fragment12_num_blocks or put_to_ssd or put_to_remote or cpu_swa_slot >= 0):
            return self._empty_put_return(request_id)

        transfer_graph = TransferOpGraph()
        finished_ops_ids = []
        op_node_to_ready = {}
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
                fragment2_cpu_blocks = np.concatenate([cpu_matched_blocks[-num_needed_from_cpu_matched:], \
                    fragment12_cpu_blocks])
            else:
                fragment2_cpu_blocks = fragment12_cpu_blocks[-fragment2_num_blocks:]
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
            if mooncake_missing_rel_indices is not None:
                all_put_cpu_blocks = (
                    np.concatenate([cpu_matched_blocks, fragment12_cpu_blocks])
                    if len(cpu_matched_blocks) > 0
                    else fragment12_cpu_blocks
                )
                rel_idx_arr = np.asarray(mooncake_missing_rel_indices, dtype=np.int64)
                fragment3_cpu_blocks = all_put_cpu_blocks[rel_idx_arr]
                mooncake_block_hashes = sequence_meta.block_hashes[
                    block_mask_start + rel_idx_arr
                ]
            else:
                if fragment3_num_blocks > fragment12_num_blocks:
                    extra_num_cpu_blocks = fragment3_num_blocks - fragment12_num_blocks
                    fragment3_cpu_blocks = np.concatenate([cpu_matched_blocks[-extra_num_cpu_blocks:],
                                                           fragment12_cpu_blocks])
                else:
                    fragment3_cpu_blocks = fragment12_cpu_blocks[-fragment3_num_blocks:]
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
            if remote_swa_slot >= 0 or put_remote_via_mooncake:
                assert swa_ops.h2remote_id is not None
            finished_ops_ids.append(swa_ops.d2h_id)

        if not finished_ops_ids:
            # No GPU reader exists in this graph. Keep a storage completion
            # point for remote-only retries; never add it to a SWA D2H fence.
            if op_h2disk is not None:
                finished_ops_ids.append(op_h2disk.op_id)
            if op_h2remote is not None:
                finished_ops_ids.append(op_h2remote.op_id)

        if defer_put_commit:
            deferred_inserts: List[DeferredCacheInsert] = []
            node_to_unlock = {}
            op_callback_dict = {}
            swa_slots_to_free = []
            swa_nodes_to_unpin = []
            if fragment12_num_blocks > 0:
                deferred_inserts.append(DeferredCacheInsert(
                    device_type=DeviceType.CPU,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment12_cpu_blocks,
                    staged_start_block=block_mask_start + num_skipped_blocks,
                    remote_start_block=block_mask_start + num_skipped_blocks,
                    requested_end_block=requested_end,
                    swa_slot=cpu_swa_slot,
                    publish_to_peer=self.cache_config.enable_p2p_cpu,
                ))
            elif cpu_swa_slot >= 0:
                # The Full prefix is already ready. Its repaired SWA can be
                # published as soon as D2H completes, even if a storage tail fails.
                cpu_anchor = self._matched_boundary_node(
                    cpu_matched_result, requested_end, split_engine=self.cpu_cache_engine)
                assert cpu_anchor is not None
                swa_slots_to_free.append((DeviceType.CPU, cpu_swa_slot))
                op_callback_dict[swa_ops.d2h_id] = partial(
                    self._publish_swa_put_slot, DeviceType.CPU, cpu_anchor,
                    cpu_swa_slot, swa_slots_to_free,
                    swa_nodes_to_unpin if swa_ops.h2disk_id is not None or swa_ops.h2remote_id is not None else None,
                )
            if put_to_ssd:
                deferred_inserts.append(DeferredCacheInsert(
                    device_type=DeviceType.SSD,
                    sequence_meta=sequence_meta,
                    physical_blocks=fragment2_ssd_blocks,
                    staged_start_block=block_mask_start + len(ssd_matched_blocks),
                    remote_start_block=block_mask_start + len(ssd_matched_blocks),
                    requested_end_block=requested_end,
                    swa_slot=ssd_swa_slot,
                    publish_to_peer=self.cache_config.enable_p2p_ssd,
                ))

            # Existing ready CPU blocks may feed H2DISK/H2REMOTE while the graph
            # is running.  Pin their deepest node until every consumer finishes.
            if len(cpu_matched_blocks) > 0 and cpu_anchor is not None:
                node_to_unlock[DeviceType.CPU] = (cpu_anchor, 0)
            ssd_anchor = ssd_matched_result.last_ready_node
            if (put_to_ssd and len(ssd_matched_blocks) > 0
                    and ssd_anchor is not None):
                node_to_unlock[DeviceType.SSD] = (ssd_anchor, 0)
            skipped_gpu_blocks = len(cpu_matched_blocks)
            remote_held_blocks = (
                actual_pinned_blocks
                if (put_to_remote or (cpu_swa_slot >= 0 and swa_ops.h2remote_id is not None))
                else 0
            )
            buffer_to_free = {}
            has_storage_tail = (
                op_h2remote is not None or op_h2disk is not None
                or (cpu_swa_slot >= 0 and
                    (swa_ops.h2remote_id is not None or swa_ops.h2disk_id is not None))
            )
            if op_d2h is not None and has_storage_tail:
                # Register on the real FULL D2H op so batch merging and the
                # multi-rank completion reducer preserve the publication fence.
                pending = deferred_inserts[0]
                epoch = getattr(self, "_cache_reset_epoch", 0)
                full_d2h_id = op_d2h.op_id
                publish_full = partial(
                    self._publish_local_put, pending, deferred_inserts,
                    node_to_unlock, buffer_to_free, epoch,
                )
                op_callback_dict[full_d2h_id] = publish_full
                if cpu_swa_slot >= 0:
                    remaining_d2h = {full_d2h_id, swa_ops.d2h_id}

                    def on_local_d2h_done(op_id):
                        with self._cache_tree_lock:
                            if op_id not in remaining_d2h:
                                return
                            if op_id == full_d2h_id:
                                publish_full()
                            remaining_d2h.remove(op_id)
                            if not remaining_d2h:
                                self._publish_local_swa_put(
                                    pending, deferred_inserts, node_to_unlock,
                                    swa_slots_to_free, swa_nodes_to_unpin, epoch,
                                )

                    op_callback_dict[full_d2h_id] = partial(on_local_d2h_done, full_d2h_id)
                    op_callback_dict[swa_ops.d2h_id] = partial(on_local_d2h_done, swa_ops.d2h_id)
            return PutTransferPlan(
                transfer_graph=transfer_graph,
                finished_ops_ids=finished_ops_ids,
                node_to_unlock=node_to_unlock,
                op_callback_dict=op_callback_dict,
                buffer_to_free=buffer_to_free,
                num_gpu_blocks_to_transfer=len(fragment12_gpu_blocks),
                skipped_gpu_blocks=skipped_gpu_blocks,
                deferred_inserts=deferred_inserts,
                swa_slots_to_free=swa_slots_to_free,
                swa_nodes_to_unpin=swa_nodes_to_unpin,
                remote_put_cpu_blocks_held=remote_held_blocks,
            )

        cpu_node_to_unlock = cpu_anchor
        if op_d2h is not None:
            cpu_node_to_unlock = self.cpu_cache_engine.insert(
                sequence_meta,
                fragment12_cpu_blocks,
                is_ready=False,
                match_result=cpu_matched_result,
            )
            op_node_to_ready[op_d2h.op_id] = (
                DeviceType.CPU, cpu_node_to_unlock, cpu_node_to_unlock.size())
        elif cpu_swa_slot >= 0:
            cpu_node_to_unlock = self._matched_boundary_node(
                cpu_matched_result, requested_end, split_engine=self.cpu_cache_engine)
            assert cpu_node_to_unlock is not None
        ssd_node_to_unlock = None
        if put_to_ssd:
            ssd_node_to_unlock = self.ssd_cache_engine.insert(
                sequence_meta,
                fragment2_ssd_blocks,
                is_ready=False,
                match_result=ssd_matched_result,
            )
            op_node_to_ready[op_h2disk.op_id] = (
                DeviceType.SSD, ssd_node_to_unlock,
                ssd_node_to_unlock.size())
        remote_node_to_unlock = None
        if put_to_remote:
            remote_node_to_unlock = self.remote_cache_engine.insert(
                sequence_meta,
                fragment3_remote_blocks,
                is_ready=False,
                match_result=remote_matched_result,
            )
            op_node_to_ready[op_h2remote.op_id] = (
                DeviceType.REMOTE,
                remote_node_to_unlock,
                remote_node_to_unlock.size(),
            )
        elif repair_remote_swa:
            remote_node_to_unlock = self._matched_boundary_node(
                remote_matched_result, requested_end, split_engine=self.remote_cache_engine)
            assert remote_node_to_unlock is not None
        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = (
                cpu_node_to_unlock, cpu_node_to_unlock.size() if op_d2h is not None else 0)
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = (
                ssd_node_to_unlock, ssd_node_to_unlock.size())
        if remote_node_to_unlock is not None:
            node_to_unlock[DeviceType.REMOTE] = (
                remote_node_to_unlock, remote_node_to_unlock.size() if put_to_remote else 0)

        swa_slots_to_free = [(device_type, slot) for device_type, slot in
                             ((DeviceType.CPU, cpu_swa_slot),
                              (DeviceType.SSD, ssd_swa_slot),
                              (DeviceType.REMOTE, remote_swa_slot)) if slot >= 0]
        swa_nodes_to_unpin = []
        op_callback_dict = self._build_op_callback_dict(op_node_to_ready)
        if cpu_swa_slot >= 0:
            self._append_op_callback(
                op_callback_dict,
                swa_ops.d2h_id,
                partial(self._publish_swa_put_slot,
                        DeviceType.CPU, cpu_node_to_unlock, cpu_swa_slot, swa_slots_to_free,
                        swa_nodes_to_unpin if (ssd_swa_slot >= 0 or remote_swa_slot >= 0) else None),
            )
        if ssd_swa_slot >= 0:
            self._append_op_callback(
                op_callback_dict,
                swa_ops.h2disk_id,
                partial(self._publish_swa_put_slot,
                        DeviceType.SSD, ssd_node_to_unlock, ssd_swa_slot, swa_slots_to_free),
            )
        if remote_swa_slot >= 0:
            self._append_op_callback(
                op_callback_dict,
                swa_ops.h2remote_id,
                partial(self._publish_swa_put_slot,
                        DeviceType.REMOTE, remote_node_to_unlock,
                        remote_swa_slot, swa_slots_to_free),
            )
        skipped_gpu_blocks = len(cpu_matched_blocks)
        return PutTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free={},
            num_gpu_blocks_to_transfer=len(fragment12_gpu_blocks),
            skipped_gpu_blocks=skipped_gpu_blocks,
            swa_slots_to_free=swa_slots_to_free,
            swa_nodes_to_unpin=swa_nodes_to_unpin,
        )

    def _put_impl_local(self,
            request_id: int,
            sequence_meta: SequenceMeta,
            block_mask_start: int,
            block_mask_end: int,
            gpu_block_ids: np.ndarray,
            temp_cache_strategy: CacheStrategy,
            dp_client_id: int) \
                -> PutTransferPlan:
        """
        transfer pattern:

        GPU:   (skipped)  | fragment1      | fragment2      | (uncompleted block)
                                ↓                ↓
        CPU: (cpu cached) | fragment1(new) | fragment2(new) |
                                                 ↓
        SSD:          (ssd cached)         | fragment2(new) |

        """
        enable_gpu = not temp_cache_strategy.ignore_gpu
        enable_cpu = self.cache_config.enable_cpu
        enable_ssd = self.cache_config.enable_ssd and not temp_cache_strategy.ignore_ssd
        assert enable_gpu
        assert enable_cpu
        assert self.cpu_cache_engine is not None

        if self.index_accel:
            cpu_matched_result, ssd_matched_result = self.match_local_accel(sequence_meta,
                                                                            temp_cache_strategy=temp_cache_strategy,
                                                                            is_put=True)
        else:
            cpu_matched_result, ssd_matched_result = self.match_local(sequence_meta,
                                                                      temp_cache_strategy=temp_cache_strategy,
                                                                      is_put=True)
        cpu_matched_blocks = cpu_matched_result.physical_blocks[
            :cpu_matched_result.num_matched_blocks][block_mask_start:block_mask_end]
        ssd_matched_blocks = ssd_matched_result.physical_blocks[
            :ssd_matched_result.num_matched_blocks][block_mask_start:block_mask_end]

        num_skipped_blocks = len(cpu_matched_blocks)
        fragment12_num_blocks = len(gpu_block_ids) - num_skipped_blocks
        fragment2_num_blocks = len(gpu_block_ids) - len(ssd_matched_blocks) if enable_ssd else 0

        requested_end = block_mask_end
        if (requested_end <= block_mask_start or
                (fragment12_num_blocks == 0
                 and cpu_matched_result.num_ready_matched_blocks < requested_end)):
            return self._empty_put_return(request_id)
        swa_enabled = self.swa_op_constructor.enabled
        cpu_boundary = None
        if swa_enabled and fragment12_num_blocks == 0:
            cpu_boundary = self._matched_boundary_node(cpu_matched_result, requested_end)
        write_swa = swa_enabled and (
            cpu_boundary is None or not cpu_boundary.has_swa() or fragment2_num_blocks > 0
        )
        if not (fragment12_num_blocks or fragment2_num_blocks or write_swa):
            return self._empty_put_return(request_id)

        fragment12_gpu_blocks = gpu_block_ids[num_skipped_blocks:]
        fragment12_cpu_blocks = (
            self._take_cpu_blocks(
                dp_client_id, num_required_blocks=fragment12_num_blocks,
                protected_node=cpu_matched_result.last_node, strict=False,
            )
            if fragment12_num_blocks else np.empty(0, dtype=np.int64)
        )
        fragment2_ssd_blocks = (
            self.ssd_cache_engine.take(fragment2_num_blocks, ssd_matched_result.last_node, strict=False)
            if fragment2_num_blocks else np.empty(0, dtype=np.int64)
        )

        if len(fragment12_cpu_blocks) < fragment12_num_blocks or \
            len(fragment2_ssd_blocks) < fragment2_num_blocks:
            print(f"[WARNING] PUT request {request_id} FAILED: "
                  f"CPU={len(fragment12_cpu_blocks)}/{fragment12_num_blocks}, "
                  f"SSD={len(fragment2_ssd_blocks)}/{fragment2_num_blocks}")
            self.cpu_cache_engine.recycle(fragment12_cpu_blocks)
            if enable_ssd:
                self.ssd_cache_engine.recycle(fragment2_ssd_blocks)
            return self._empty_put_return(request_id)

        cpu_swa_slot = -1
        ssd_swa_slot = -1

        if write_swa:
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
        op_node_to_ready = {}

        op_d2h = None
        if fragment12_num_blocks > 0:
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
                fragment2_cpu_blocks = np.concatenate([cpu_matched_blocks[-num_needed_from_cpu_matched:], \
                    fragment12_cpu_blocks])
            else:
                fragment2_cpu_blocks = fragment12_cpu_blocks[-fragment2_num_blocks:]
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

        if not finished_ops_ids and op_h2disk is not None:
            finished_ops_ids.append(op_h2disk.op_id)

        cpu_node_to_unlock = cpu_matched_result.last_node
        if op_d2h is not None:
            cpu_node_to_unlock = self.cpu_cache_engine.insert(
                sequence_meta,
                fragment12_cpu_blocks,
                is_ready=False,
                match_result=cpu_matched_result,
            )
            op_node_to_ready[op_d2h.op_id] = (
                DeviceType.CPU, cpu_node_to_unlock, cpu_node_to_unlock.size())
        elif cpu_swa_slot >= 0:
            cpu_node_to_unlock = self._matched_boundary_node(
                cpu_matched_result, requested_end, split_engine=self.cpu_cache_engine)
            assert cpu_node_to_unlock is not None
        ssd_node_to_unlock = None
        if op_h2disk is not None:
            ssd_node_to_unlock = self.ssd_cache_engine.insert(
                sequence_meta,
                fragment2_ssd_blocks,
                is_ready=False,
                match_result=ssd_matched_result,
            )
            op_node_to_ready[op_h2disk.op_id] = (DeviceType.SSD, ssd_node_to_unlock, ssd_node_to_unlock.size())
        node_to_unlock = {}
        if cpu_node_to_unlock is not None:
            node_to_unlock[DeviceType.CPU] = (
                cpu_node_to_unlock, cpu_node_to_unlock.size() if op_d2h is not None else 0)
        if ssd_node_to_unlock is not None:
            node_to_unlock[DeviceType.SSD] = (ssd_node_to_unlock, ssd_node_to_unlock.size())

        swa_slots_to_free = [(device_type, slot) for device_type, slot in
                             ((DeviceType.CPU, cpu_swa_slot),
                              (DeviceType.SSD, ssd_swa_slot)) if slot >= 0]
        swa_nodes_to_unpin = []
        op_callback_dict = self._build_op_callback_dict(op_node_to_ready)
        if cpu_swa_slot >= 0:
            self._append_op_callback(
                op_callback_dict,
                swa_ops.d2h_id,
                partial(self._publish_swa_put_slot,
                        DeviceType.CPU, cpu_node_to_unlock, cpu_swa_slot, swa_slots_to_free,
                        swa_nodes_to_unpin if ssd_swa_slot >= 0 else None),
            )
        if ssd_swa_slot >= 0:
            self._append_op_callback(
                op_callback_dict,
                swa_ops.h2disk_id,
                partial(self._publish_swa_put_slot,
                        DeviceType.SSD, ssd_node_to_unlock, ssd_swa_slot, swa_slots_to_free),
            )
        skipped_gpu_blocks = len(cpu_matched_blocks)
        return PutTransferPlan(
            transfer_graph=transfer_graph,
            finished_ops_ids=finished_ops_ids,
            node_to_unlock=node_to_unlock,
            op_callback_dict=op_callback_dict,
            buffer_to_free={},
            num_gpu_blocks_to_transfer=len(fragment12_gpu_blocks),
            skipped_gpu_blocks=skipped_gpu_blocks,
            swa_slots_to_free=swa_slots_to_free,
            swa_nodes_to_unpin=swa_nodes_to_unpin,
        )

    @staticmethod
    def _matched_boundary_node(current_match, matched_blocks: int, *, split_engine=None):
        """Find the exact boundary of a ready prefix; optionally split it."""
        if (matched_blocks <= 0 or current_match.num_matched_blocks != matched_blocks
                or current_match.num_ready_matched_blocks < matched_blocks):
            return None
        node = current_match.last_node
        if node is None:
            return None
        length = int(current_match.last_node_matched_length)
        if length == node.size():
            return node
        if split_engine is not None and 0 < length < node.size():
            if isinstance(node, RadixNode):
                return split_engine.index.split_node(node, length)
            return node.split(length)
        return None

    @staticmethod
    def _release_pending_swa_slot(engine, pending: DeferredCacheInsert) -> None:
        if pending.swa_slot >= 0:
            engine._free_swa_slot(pending.swa_slot)

    def _discard_deferred_insert(
            self, engine, pending: DeferredCacheInsert,
            physical_blocks: np.ndarray) -> None:
        """Release staging that is still wholly owned by this request."""
        engine.recycle(physical_blocks)
        self._release_pending_swa_slot(engine, pending)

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

    @_synchronized_cache_tree
    def _publish_local_put(self, pending, deferred_inserts, node_to_unlock,
                           buffer_to_free, epoch):
        """Publish completed FULL D2H data without releasing storage-reader leases."""
        if (epoch != getattr(self, "_cache_reset_epoch", 0) or
                not deferred_inserts or deferred_inserts[0] is not pending):
            return
        original = deferred_inserts.pop(0)
        if pending.swa_slot >= 0:
            # SWA has its own D2H op, and storage may still be reading its slot.
            # Keep it detached until both local copies complete or the graph drains.
            deferred_inserts.insert(0, replace(
                pending, staged_start_block=pending.requested_end_block,
                remote_start_block=pending.requested_end_block,
                physical_blocks=pending.physical_blocks[:0], publish_to_peer=False,
            ))
            pending = replace(pending, swa_slot=-1)

        def hold_unused(blocks):
            # The graph still holds the original physical addresses, even when
            # a concurrent PUT won the radix rematch or early publish rolls back.
            # Recycle them at graph end after all storage readers drain.
            blocks = np.asarray(blocks, dtype=np.int64)
            if blocks.size == 0:
                return
            existing = buffer_to_free.get(DeviceType.CPU)
            if existing is not None and len(existing) > 0:
                buffer_to_free[DeviceType.CPU] = np.concatenate((existing, blocks))
            else:
                buffer_to_free[DeviceType.CPU] = blocks

        def pin_inserted(node):
            engine = self.cpu_cache_engine
            engine.lock_node(node)

            def commit_pin():
                previous = node_to_unlock.get(DeviceType.CPU)
                node_to_unlock[DeviceType.CPU] = (node, 0)
                if previous is not None:
                    engine.unlock(previous[0])

            return commit_pin

        try:
            result = self._commit_deferred_insert(pending, recycle_blocks=hold_unused,
                                                  pin_inserted=pin_inserted)
        except Exception:
            flexkv_logger.error(
                "Early local PUT publication failed: "
                f"device={pending.device_type.name}",
                exc_info=True,
            )
            return
        if result is _RETRY_AT_GRAPH_END:
            # A conflicting writer may finish before our storage tail does.
            # No staging ownership changed during the early attempt.
            if original.swa_slot >= 0:
                deferred_inserts.pop(0)
            deferred_inserts.insert(0, original)

    def _publish_local_swa_put(self, pending, deferred_inserts, node_to_unlock,
                               swa_slots_to_free, swa_nodes_to_unpin, epoch):
        """Mount SWA after both local copies, keeping its storage source pinned."""
        if epoch != getattr(self, "_cache_reset_epoch", 0) or not deferred_inserts:
            return
        swa_insert = deferred_inserts[0]
        if swa_insert is pending or swa_insert.swa_slot != pending.swa_slot:
            # An unsuccessful Full publication may still be retried at graph end.
            return
        engine = self.cpu_cache_engine
        match = self._match_deferred_prefix(engine, swa_insert)
        node = self._matched_boundary_node(
            match, swa_insert.requested_end_block, split_engine=engine,
        )
        if node is None:
            return
        if not node.has_swa():
            previous = node_to_unlock.get(DeviceType.CPU)
            if previous is None or previous[0] is not node:
                # A concurrent winner may have supplied the ready Full prefix.
                engine.lock_node(node)
                node_to_unlock[DeviceType.CPU] = (node, 0)
                if previous is not None:
                    engine.unlock(previous[0])

        # A duplicate may leave the slot detached, but storage still owns a
        # lease on that address. Graph completion/abort will reclaim it.
        slot = swa_insert.swa_slot
        swa_slots_to_free.append((DeviceType.CPU, slot))
        deferred_inserts.pop(0)
        self._publish_swa_put_slot(
            DeviceType.CPU, node, slot, swa_slots_to_free, swa_nodes_to_unpin,
        )

    @staticmethod
    def _match_deferred_prefix(engine, pending: DeferredCacheInsert):
        sequence = pending.sequence_meta
        if pending.requested_end_block < sequence.num_blocks:
            sequence = copy(sequence)
            sequence.token_ids = sequence.token_ids[:pending.requested_end_block * sequence.tokens_per_block]
            sequence.block_hashes = sequence.block_hashes[:pending.requested_end_block]
        match_local = getattr(engine, "match_local", None)
        return match_local(sequence) if callable(match_local) else engine.match(sequence)

    def _commit_deferred_insert(self, pending: DeferredCacheInsert, *,
                                recycle_blocks=None, pin_inserted=None):
        """Fresh-rematch and atomically publish one valid staging prefix.

        When ``pending.publish_result`` is set (CPU Mooncake loads), every
        normal return path records the published remote-block count so
        prefetch finalize can clamp ``return_mask`` to what the radix tree
        actually mounts — not only what REMOTE2H transferred.
        """
        engine = self.cache_engines[pending.device_type]
        physical_blocks = np.asarray(pending.physical_blocks, dtype=np.int64)
        if recycle_blocks is None:
            recycle_blocks = engine.recycle

        def discard_staging():
            recycle_blocks(physical_blocks)
            self._release_pending_swa_slot(engine, pending)

        staged_blocks = pending.requested_end_block - pending.staged_start_block
        remote_blocks = pending.requested_end_block - pending.remote_start_block
        if (staged_blocks != len(physical_blocks)
                or pending.staged_start_block > pending.remote_start_block
                or remote_blocks < 0):
            discard_staging()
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
        # This preserves the tree invariant "node has SWA => Full is ready up to
        # this node" (SWA-I1) at prefetch-commit time.
        if pending.swa_slot >= 0 and pending.swa_anchor_block >= 0:
            swa_covered = publish_end >= (pending.swa_anchor_block + 1)
            swa_ok = (
                pending.swa_load_result is not None
                and pending.swa_load_result.block_results is not None
                and len(pending.swa_load_result.block_results) > 0
                and all(pending.swa_load_result.block_results)
            )
            if not (swa_covered and swa_ok):
                engine._free_swa_slot(pending.swa_slot)
                pending = replace(pending, swa_slot=-1)

        # Hierarchical engines must rematch their local tree. Bound the match
        # to the published window so a later resident node cannot hide its anchor.
        try:
            current_match = self._match_deferred_prefix(engine, pending)
        except Exception:
            # No radix mutation has started, so all staging is still ours.
            discard_staging()
            self._record_deferred_publish(
                pending, pending.remote_start_block, "rematch_error", failed=True)
            raise
        current_blocks = int(current_match.num_matched_blocks)
        ready_blocks = int(current_match.num_ready_matched_blocks)

        # Never attach below, or mark ready through, another in-flight writer's
        # unready node. The staged allocation remains ours and is safe to recycle.
        if (current_blocks != ready_blocks
                or current_blocks < pending.staged_start_block):
            if pin_inserted is not None:
                return _RETRY_AT_GRAPH_END
            discard_staging()
            self._record_deferred_publish(
                pending, pending.remote_start_block, "rematch_stale")
            return None

        if current_blocks >= publish_end:
            recycle_blocks(physical_blocks)
            boundary_node = self._matched_boundary_node(
                current_match, pending.requested_end_block,
                split_engine=engine if pending.swa_slot >= 0 and publish_end == pending.requested_end_block else None,
            )
            if pending.swa_slot >= 0:
                if boundary_node is None or publish_end != pending.requested_end_block:
                    self._release_pending_swa_slot(engine, pending)
                else:
                    self._publish_pending_swa_slot(
                        engine, pending, boundary_node)
            # Tree already covers the transferred prefix — still usable.
            self._record_deferred_publish(
                pending, publish_end, "already_covered")
            return boundary_node

        successful_staged_blocks = publish_end - pending.staged_start_block
        if successful_staged_blocks <= 0:
            discard_staging()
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
                is_ready=False,
                match_result=current_match,
            )
        except RuntimeError as error:
            # The radix guard raises before any mutation and deliberately leaves
            # block ownership with the caller. Other insert failures may happen
            # after mutation, so keep those fail-closed.
            if not str(error).startswith("radix insert conflict:"):
                self._release_pending_swa_slot(engine, pending)
                self._record_deferred_publish(
                    pending, pending.remote_start_block, "insert_error", failed=True)
                raise
            discard_staging()
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_conflict")
            return None
        except Exception:
            self._release_pending_swa_slot(engine, pending)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_error", failed=True)
            raise
        if node is None:
            discard_staging()
            self._record_deferred_publish(
                pending, pending.remote_start_block, "insert_none")
            return None

        unused_blocks = np.concatenate((
            physical_blocks[:skipped_blocks],
            physical_blocks[successful_staged_blocks:],
        ))
        if len(unused_blocks) > 0:
            recycle_blocks(unused_blocks)

        # Keep the inserted length explicit. set_ready supports split fragments,
        # while this transaction keeps rematch, insert, pin, and readiness atomic.
        # Pin BEFORE marking ready: while is_ready is False the node is
        # non-evictable (in_use() == True), so a lock_node failure in pin_inserted
        # cannot expose an unlocked ready node whose pages are still being read by
        # H2REMOTE. On any failure, detach the unready leaf and hand its blocks to
        # recycle_blocks (immediate recycle at graph end; deferred in
        # buffer_to_free until H2REMOTE finishes during early D2H publish) so L2
        # capacity is never leaked while active readers remain protected.
        commit_pin = None
        locked_new_node = False
        try:
            if pin_inserted is not None:
                commit_pin = pin_inserted(node)
                locked_new_node = True
            engine.set_ready(node, True, len(blocks_to_insert))
        except Exception:
            if locked_new_node:
                try:
                    engine.unlock(node)
                except Exception:
                    flexkv_logger.error(
                        "Failed to unlock inserted node during rollback: "
                        f"device={pending.device_type.name}",
                        exc_info=True,
                    )
            detached = self._rollback_unready_node(engine, node, recycle_blocks)
            if locked_new_node and detached == 0:
                # set_ready mutated readiness before raising so the leaf was not
                # removed; re-pin it until graph end to protect active readers.
                try:
                    engine.lock_node(node)
                    if callable(commit_pin):
                        commit_pin()
                except Exception:
                    flexkv_logger.error(
                        "Failed to re-pin inserted node after set_ready error: "
                        f"device={pending.device_type.name}",
                        exc_info=True,
                    )
            self._release_pending_swa_slot(engine, pending)
            self._record_deferred_publish(
                pending, pending.remote_start_block, "set_ready_error", failed=True)
            raise
        if callable(commit_pin):
            commit_pin()

        if pending.swa_slot >= 0:
            if publish_end == pending.requested_end_block:
                self._publish_pending_swa_slot(engine, pending, node)
            else:
                self._release_pending_swa_slot(engine, pending)

        if pending.publish_to_peer:
            engine.local_index.insert_and_publish(node)
        self._record_deferred_publish(pending, publish_end, "ok")
        return node

    @staticmethod
    def _rollback_unready_node(engine, node, recycle_blocks) -> int:
        detach_fn = getattr(engine, "detach_unready_insert", None)
        if callable(detach_fn):
            freed = detach_fn(node)
            if freed is not None and len(freed) > 0:
                recycle_blocks(freed)
                return int(len(freed))
            return 0
        rollback_fn = getattr(engine, "rollback_unready_insert", None)
        if callable(rollback_fn) and recycle_blocks == getattr(engine, "recycle", None):
            return int(rollback_fn(node))
        return 0

    def _can_admit_mooncake_remote_put(self, required_cpu_blocks: int) -> bool:
        inflight_ops = int(getattr(self, "_inflight_mooncake_put_ops", 0))
        max_ops = getattr(self, "_mooncake_max_inflight_put_ops", None)
        if max_ops is None:
            max_ops = int(os.getenv("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_OPS", "16"))
        if max_ops > 0 and inflight_ops >= max_ops:
            return False
        max_ratio = getattr(self, "_mooncake_max_inflight_put_cpu_ratio", None)
        if max_ratio is None:
            max_ratio = float(os.getenv("FLEXKV_MOONCAKE_MAX_INFLIGHT_PUT_CPU_RATIO", "0.2"))
        if max_ratio > 0 and self.cpu_cache_engine is not None:
            total_cpu = int(getattr(self.cpu_cache_engine, "num_total_blocks", 0) or 0)
            if total_cpu > 0:
                block_cap = max(1, int(total_cpu * max_ratio))
                inflight_blocks = int(getattr(self, "_inflight_mooncake_put_cpu_blocks", 0))
                if inflight_blocks + max(0, int(required_cpu_blocks)) > block_cap:
                    return False
        return True

    def _record_mooncake_put_shed(self) -> None:
        self.shed_mooncake_put_ops = getattr(self, "shed_mooncake_put_ops", 0) + 1
        get_l3_fault_observer().record_mooncake_put_shed(
            id(self),
            inflight_ops=int(getattr(self, "_inflight_mooncake_put_ops", 0)),
            inflight_cpu_blocks=int(getattr(self, "_inflight_mooncake_put_cpu_blocks", 0)),
        )

    def _sync_mooncake_inflight_put_observability(self) -> None:
        get_l3_fault_observer().update_mooncake_inflight_put(
            id(self),
            inflight_ops=int(getattr(self, "_inflight_mooncake_put_ops", 0)),
            inflight_cpu_blocks=int(getattr(self, "_inflight_mooncake_put_cpu_blocks", 0)),
        )

    def _acquire_remote_put_credit(self, held: int) -> List[int]:
        put_epoch = int(getattr(self, "_mooncake_put_epoch", 0))
        self._inflight_mooncake_put_ops = getattr(self, "_inflight_mooncake_put_ops", 0) + 1
        self._inflight_mooncake_put_cpu_blocks = (
            getattr(self, "_inflight_mooncake_put_cpu_blocks", 0) + held
        )
        self._sync_mooncake_inflight_put_observability()
        return [put_epoch, held]

    def _release_remote_put_credit(self, remote_put_credit: Optional[List[int]]) -> None:
        if not remote_put_credit:
            return
        held = int(remote_put_credit.pop())
        credit_epoch = (
            int(remote_put_credit.pop())
            if remote_put_credit
            else int(getattr(self, "_mooncake_put_epoch", 0))
        )
        remote_put_credit.clear()
        if credit_epoch != int(getattr(self, "_mooncake_put_epoch", 0)):
            return
        self._inflight_mooncake_put_ops = max(
            0, int(getattr(self, "_inflight_mooncake_put_ops", 0)) - 1
        )
        self._inflight_mooncake_put_cpu_blocks = max(
            0, int(getattr(self, "_inflight_mooncake_put_cpu_blocks", 0)) - held
        )
        self._sync_mooncake_inflight_put_observability()

    def _release_put_plan_credit(self, put_plan_credit: Optional[List[int]]) -> None:
        if not put_plan_credit:
            return
        put_plan_credit.pop()
        credit_epoch = (
            int(put_plan_credit.pop())
            if put_plan_credit
            else int(getattr(self, "_cache_reset_epoch", 0))
        )
        put_plan_credit.clear()
        if credit_epoch != int(getattr(self, "_cache_reset_epoch", 0)):
            return
        self._inflight_put_plans = max(0, int(getattr(self, "_inflight_put_plans", 0)) - 1)

    @_synchronized_cache_tree
    def _transfer_callback(self,
                           node_to_unlock: Dict[DeviceType, Tuple[RadixNode, int]],
                           buffer_to_free: Optional[Dict[DeviceType, np.ndarray]] = None,
                           deferred_inserts: Optional[List[DeferredCacheInsert]] = None,
                           is_put: bool = False,
                           swa_slots_to_free: Optional[List[Tuple[DeviceType, int]]] = None,
                           swa_nodes_to_unpin: Optional[List[Union[RadixNode, CRadixNode]]] = None,
                           remote_put_credit: Optional[List[int]] = None,
                           put_plan_credit: Optional[List[int]] = None,
                           plan_epoch: Optional[int] = None) -> None:
        if plan_epoch is not None and plan_epoch != int(getattr(self, "_cache_reset_epoch", 0)):
            self._release_remote_put_credit(remote_put_credit)
            self._release_put_plan_credit(put_plan_credit)
            return
        try:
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
            if is_put and deferred_inserts is not None:
                deferred_inserts.clear()
            self._release_remote_put_credit(remote_put_credit)
            self._release_put_plan_credit(put_plan_credit)
            for node in swa_nodes_to_unpin or ():
                node.dec_swa_lock_ref()
            for device_type, slot in swa_slots_to_free or ():
                self.cache_engines[device_type]._free_swa_slot(slot)
            if DeviceType.CPU in node_to_unlock:
                assert self.cpu_cache_engine is not None
                cpu_node = node_to_unlock[DeviceType.CPU][0]
                try:
                    ready_length = node_to_unlock[DeviceType.CPU][1]
                    if ready_length > 0:
                        self.cpu_cache_engine.set_ready(cpu_node, True, ready_length)
                    if (is_put and ready_length > 0
                            and self.cache_config.enable_p2p_cpu):
                        self.cpu_cache_engine.local_index.insert_and_publish(cpu_node)
                finally:
                    self.cpu_cache_engine.unlock(cpu_node)
            if DeviceType.SSD in node_to_unlock:
                assert self.ssd_cache_engine is not None
                ssd_node = node_to_unlock[DeviceType.SSD][0]
                try:
                    ready_length = node_to_unlock[DeviceType.SSD][1]
                    if ready_length > 0:
                        self.ssd_cache_engine.set_ready(ssd_node, True, ready_length)
                    if (is_put and ready_length > 0
                            and self.cache_config.enable_p2p_ssd):
                        self.ssd_cache_engine.local_index.insert_and_publish(node_to_unlock[DeviceType.SSD][0])
                finally:
                    self.ssd_cache_engine.unlock(ssd_node)
            if DeviceType.REMOTE in node_to_unlock:
                assert self.remote_cache_engine is not None
                remote_node, ready_length = node_to_unlock[DeviceType.REMOTE]
                try:
                    if ready_length > 0:
                        self.remote_cache_engine.set_ready(remote_node, True, ready_length)
                    if is_put and self.enable_kv_sharing:
                        self.remote_cache_engine.insert_and_publish(remote_node)
                finally:
                    self.remote_cache_engine.unlock(remote_node)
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
                             node_to_unlock: Dict[DeviceType, Tuple[RadixNode, int]],
                             buffer_to_free: Optional[Dict[DeviceType, np.ndarray]] = None,
                             deferred_inserts: Optional[List[DeferredCacheInsert]] = None,
                             swa_reservation: Optional[SWAReadReservation] = None,
                             swa_slots_to_free: Optional[List[Tuple[DeviceType, int]]] = None,
                             swa_nodes_to_unpin: Optional[List[Union[RadixNode, CRadixNode]]] = None,
                             remote_put_credit: Optional[List[int]] = None,
                             put_plan_credit: Optional[List[int]] = None,
                             plan_epoch: Optional[int] = None) -> None:
        """Release an unlaunched plan or a failed graph after its workers drain.

        Ready nodes and their published slots survive. Unready inserts and
        detached staging are eligible for rollback.
        """
        self._release_remote_put_credit(remote_put_credit)
        self._release_put_plan_credit(put_plan_credit)
        if plan_epoch is not None and plan_epoch != int(getattr(self, "_cache_reset_epoch", 0)):
            return
        for node in swa_nodes_to_unpin or ():
            node.dec_swa_lock_ref()
        for device_type, (node, ready_length) in node_to_unlock.items():
            engine = self.cache_engines[device_type]
            try:
                if ready_length > 0:
                    engine.rollback_unready_insert(node)
            finally:
                engine.unlock(node)
        if buffer_to_free is not None:
            for device_type, blocks in buffer_to_free.items():
                if blocks is not None and len(blocks) > 0:
                    self.cache_engines[device_type].recycle(blocks)
        for pending in deferred_inserts or []:
            engine = self.cache_engines[pending.device_type]
            physical_blocks = np.asarray(
                pending.physical_blocks, dtype=np.int64)
            self._discard_deferred_insert(engine, pending, physical_blocks)
        if put_plan_credit is not None and deferred_inserts is not None:
            deferred_inserts.clear()
        if swa_reservation is not None:
            self._release_swa_read_reservation(swa_reservation)
        # Publication removes slots from this list. The tree can keep those
        # slots alive or reclaim them in rollback/eviction.
        for device_type, slot in swa_slots_to_free or ():
            self.cache_engines[device_type]._free_swa_slot(slot)

    @_synchronized_cache_tree
    def _op_callback(self, device_type: DeviceType, node_to_ready: RadixNode, ready_length: int) -> None:
        if device_type == DeviceType.CPU:
            assert self.cpu_cache_engine is not None
            self.cpu_cache_engine.set_ready(node_to_ready, True, ready_length)
        elif device_type == DeviceType.SSD:
            assert self.ssd_cache_engine is not None
            self.ssd_cache_engine.set_ready(node_to_ready, True, ready_length)
        elif device_type == DeviceType.REMOTE:
            assert self.remote_cache_engine is not None
            self.remote_cache_engine.set_ready(node_to_ready, True, ready_length)

    @staticmethod
    def _match_for_put(engine, sequence_meta: SequenceMeta):
        match = getattr(engine, "match_for_insert", engine.match)
        return match(sequence_meta)

    @nvtx.annotate("Match Prefix Accel", color="yellow")
    def match_local_accel(self,
                        sequence_meta: SequenceMeta,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        is_put: bool = False,
                        gpu_matched_blocks: int = 0,
                        swa_bounds: Optional[Tuple[int, int]] = None) \
                            -> Tuple[MatchResultAccel, MatchResultAccel]:
        #from flexkv.common.debug import flexkv_logger, summarize_id_tensor
        cpu_matched_result = MatchResultAccel()
        ssd_matched_result = MatchResultAccel()
        if self.cpu_cache_engine:
            if not self.cache_config.enable_p2p_cpu:
                if (
                    swa_bounds is not None
                    and (self.ssd_cache_engine is None or temp_cache_strategy.ignore_ssd)
                    and type(self.cpu_cache_engine) is CacheEngineAccel
                ):
                    raw = self.cpu_cache_engine._match_index(sequence_meta)
                    swa_end = int(getattr(raw, "swa_hit_blocks", 0) or 0)
                    if not swa_bounds[0] < swa_end <= swa_bounds[1]:
                        return cpu_matched_result, ssd_matched_result
                    cpu_matched_result = self.cpu_cache_engine._materialize_match(raw)
                else:
                    cpu_matched_result = (
                        self._match_for_put(self.cpu_cache_engine, sequence_meta)
                        if is_put else self.cpu_cache_engine.match(sequence_meta)
                    )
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
                ssd_matched_result = (
                    self._match_for_put(self.ssd_cache_engine, sequence_meta)
                    if is_put else self.ssd_cache_engine.match(sequence_meta)
                )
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
                tail_hash = format_hash_key(sequence_meta.block_hashes[usable_end - 1])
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
        if reservation is None or reservation.released:
            return
        self._swa_release_load_lock(
            node=reservation.source.node,
            staging_slot=reservation.staging_slot,
            engine=reservation.source.engine,
            reservation=reservation,
        )

    # The GPU-side SWA slot is a size-1 placeholder here (window == one page ==
    # one slot on DSv4). It is rebound late from the request's swa_slot_mapping
    # via TransferOpGraph.set_swa_gpu_blocks() in launch, mirroring the Full-KV
    # GPU late-bind.

    _SWA_GPU_PLACEHOLDER = np.array([0], dtype=np.int64)

    @_synchronized_cache_tree
    def _swa_release_load_lock(
        self,
        node,
        staging_slot: int = -1,
        engine=None,
        reservation: Optional[SWAReadReservation] = None,
    ) -> None:
        """SWA H2D completion callback: release the source pin and free any
        transient CPU staging slot.

        For a CPU-sourced load, ``node`` is the matched CPU SWA node and its pin
        is dropped with the plain dec (dec_swa_lock_ref, NOT dec_swa_lock_only):
        the loaded window stays cached for future reuse. For a staged
        (SSD/REMOTE) source, ``node`` is the source-tier node (same pin release)
        and ``staging_slot`` is the transient CPU SWA slot used as the DISK2H/
        REMOTE2H destination — it is unmounted (not a cached entry), so free it
        back to the CPU SWA pool. No-op on parts that are absent.

        When called with ``reservation``, release is idempotent so a partial
        GET failure (SWA H2D succeeded, Full H2D failed -> ``_abort_transfer_plan``)
        never double-decrements ``swa_lock_ref``/``lock_cnt`` or frees another
        request's active staging slot."""
        if reservation is not None:
            if reservation.released:
                return
            reservation.released = True
        try:
            if node is not None and getattr(node, "swa_lock_ref", 0) > 0:
                node.dec_swa_lock_ref()
                if engine is not None:
                    engine.unlock(node)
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
    def match_local(self,
                    sequence_meta: SequenceMeta,
                    temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                    is_put: bool = False) \
                        -> Tuple[MatchResult, MatchResult]:
        cpu_matched_result = MatchResult()
        ssd_matched_result = MatchResult()
        if self.cpu_cache_engine:
            cpu_matched_result = (
                self._match_for_put(self.cpu_cache_engine, sequence_meta)
                if is_put else self.cpu_cache_engine.match(sequence_meta)
            )
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = (
                self._match_for_put(self.ssd_cache_engine, sequence_meta)
                if is_put else self.ssd_cache_engine.match(sequence_meta)
            )

        return cpu_matched_result, ssd_matched_result

    @nvtx.annotate("Match All Prefix accel", color="yellow")
    def match_all_accel(self,
                        sequence_meta: SequenceMeta,
                        temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                        is_get: bool = True,
                        *,
                        prepared_remote_match: Optional[MatchResultAccel] = None) \
                            -> Tuple[MatchResultAccel, MatchResultAccel, MatchResultAccel]:
        cpu_matched_result = MatchResultAccel()
        ssd_matched_result = MatchResultAccel()
        remote_matched_result = MatchResultAccel()
        if self.cpu_cache_engine:
            cpu_matched_result = (
                self._match_for_put(self.cpu_cache_engine, sequence_meta)
                if not is_get else self.cpu_cache_engine.match(sequence_meta)
            )
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = (
                self._match_for_put(self.ssd_cache_engine, sequence_meta)
                if not is_get else self.ssd_cache_engine.match(sequence_meta)
            )
        if self.remote_cache_engine and not temp_cache_strategy.ignore_remote:
            if prepared_remote_match is not None:
                remote_matched_result = prepared_remote_match
            elif self.enable_kv_sharing:
                if is_get:
                    remote_matched_result = self.remote_cache_engine.match_all(sequence_meta)
                else:
                    remote_matched_result = self.remote_cache_engine.match_local(sequence_meta)
            else:
                remote_matched_result = self.remote_cache_engine.match(sequence_meta)

        return cpu_matched_result, ssd_matched_result, remote_matched_result

    @nvtx.annotate("Match All Prefix", color="yellow")
    def match_all(self,
                  sequence_meta: SequenceMeta,
                  temp_cache_strategy: CacheStrategy = DEFAULT_CACHE_STRATEGY,
                  *, is_put: bool = False) \
                      -> Tuple[MatchResult, MatchResult, MatchResult]:
        cpu_matched_result = MatchResult()
        ssd_matched_result = MatchResult()
        remote_matched_result = MatchResult()
        if self.cpu_cache_engine:
            cpu_matched_result = (
                self._match_for_put(self.cpu_cache_engine, sequence_meta)
                if is_put else self.cpu_cache_engine.match(sequence_meta)
            )
        if self.ssd_cache_engine and not temp_cache_strategy.ignore_ssd:
            ssd_matched_result = (
                self._match_for_put(self.ssd_cache_engine, sequence_meta)
                if is_put else self.ssd_cache_engine.match(sequence_meta)
            )
        if self.remote_cache_engine and not temp_cache_strategy.ignore_remote:
            remote_matched_result = self.remote_cache_engine.match(sequence_meta)

        return cpu_matched_result, ssd_matched_result, remote_matched_result

    @staticmethod
    def _check_unbound_input(
        token_ids: np.ndarray,
        token_mask: Optional[np.ndarray],
    ) -> None:
        if not isinstance(token_ids, np.ndarray) or token_ids.dtype != np.int64 or token_ids.ndim != 1:
            raise ValueError(
                f"token_ids must be a 1-D int64 ndarray, got {type(token_ids).__name__} "
                f"dtype={getattr(token_ids, 'dtype', None)} ndim={getattr(token_ids, 'ndim', None)}"
            )
        if token_mask is not None:
            if not isinstance(token_mask, np.ndarray) or token_mask.ndim != 1 or token_ids.size != token_mask.size:
                raise ValueError(
                    f"token_mask must be a 1-D ndarray matching token_ids.size={token_ids.size}, "
                    f"got {type(token_mask).__name__} shape={getattr(token_mask, 'shape', None)}"
                )

    def _check_input(self,
                      token_ids: np.ndarray,
                      token_mask: Optional[np.ndarray],
                      slot_mapping: np.ndarray) -> None:
        assert token_ids.dtype == np.int64
        # assert token_mask.dtype == np.bool_, f"token_mask.dtype={token_mask.dtype}"
        assert slot_mapping.dtype == np.int64
        assert token_ids.ndim == 1
        assert slot_mapping.ndim == 1
        if token_mask is None:
            assert slot_mapping.size == token_ids.size
            return
        assert token_mask.ndim == 1
        assert token_ids.size == token_mask.size, f"token_ids.size={token_ids.size}, token_mask.size={token_mask.size}"
        assert slot_mapping.size == (
            np.count_nonzero(token_mask) if token_mask.dtype == np.bool_ else token_mask.sum()
        ), f"slot_mapping.size={slot_mapping.size}, token_mask.sum()={token_mask.sum()}"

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
            # The final token already gives the upper bound, even with holes.
            first = int(token_mask.argmax())
            return first // self.tokens_per_block, (token_mask.size - 1) // self.tokens_per_block + 1
        mask_idx = np.where(token_mask)[0]
        if len(mask_idx) == 0:
            return 0, 0
        start_idx = mask_idx[0].item() // self.tokens_per_block
        end_idx = mask_idx[mask_idx.size - 1].item() // self.tokens_per_block
        return start_idx, end_idx + 1

    @_synchronized_cache_tree
    def peek_cpu_prefix_batch(self, specs):
        """Read one local metadata snapshot without LRU promotion or pinning.

        No GET plan, task, allocation, SWA reservation, remote IO or lease is
        created. The observations must be revalidated by normal admission.
        """
        if not self.index_accel or self.cache_config.enable_p2p_cpu:
            raise NotImplementedError("local no-pin probe requires CacheEngineAccel without P2P")
        hits, errors = [], []
        for spec in specs:
            try:
                hashes = spec.block_hashes
                begin, end = spec.block_start, spec.block_end
                if (isinstance(spec.tokens_per_block, (bool, np.bool_))
                        or not isinstance(spec.tokens_per_block, (int, np.integer))
                        or spec.tokens_per_block != self.tokens_per_block):
                    raise ValueError("probe page size differs from cache geometry")
                if (not isinstance(hashes, np.ndarray) or hashes.dtype != np.int64
                        or hashes.ndim != 2 or hashes.shape[1] != 2):
                    raise ValueError("probe hashes must be a two-dimensional (N, 2) int64 array")
                if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (begin, end)):
                    raise ValueError("probe bounds must be integers")
                if not 0 <= begin <= end <= len(hashes):
                    raise ValueError("probe block range outside sequence")
                if not isinstance(spec.swa_aware, bool):
                    raise ValueError("swa_aware must be bool")
                cpu = self.cpu_cache_engine
                if begin == end or cpu is None or not self.cache_config.enable_cpu:
                    hit = 0
                else:
                    # False is essential: observation must not promote either
                    # Full-KV or SWA LRU entries as though they were consumed.
                    index = cast(CacheEngineAccel, cpu).index
                    match = index.match_prefix(torch.from_numpy(hashes), len(hashes), False)
                    usable = min(int(match.num_ready_matched_blocks), end)
                    if spec.swa_aware:
                        swa_end = int(getattr(match, "swa_hit_blocks", 0))
                        source = getattr(match, "last_swa_node", None)
                        if (not self.swa_op_constructor.enabled or not cpu.swa_enabled
                                or source is None or not begin < swa_end <= end
                                or int(source.swa_host_slot) < 0):
                            usable = begin
                        else:
                            usable = min(usable, swa_end)
                    hit = max(0, usable - begin) * self.tokens_per_block
                hits.append(int(hit))
                errors.append(None)
            except Exception as exc:
                hits.append(None)
                errors.append(f"{type(exc).__name__}: {exc}")
        return hits, errors
