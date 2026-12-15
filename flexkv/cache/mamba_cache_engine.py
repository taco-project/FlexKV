# SPDX-License-Identifier: Apache-2.0
"""Independent Mamba pools with the Full/SWA tier-management policy.

Each radix tier owns its own checkpoint slots. A checkpoint belongs to one
exact Full prefix; it is never rounded, clamped, or aliased to an SWA slot.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.pool import PoolId
from flexkv.common.transfer import (
    CompletionAwareCallback, DeviceType, TransferOp, TransferOpGraph,
    TransferType, add_virtual_op_for_multiple_finished_ops,
)
from flexkv.common.type import PutTokenRange


class MambaSlotPool:
    """Slot allocator with independent capacity and double-free detection."""

    def __init__(self, num_slots: int):
        if num_slots <= 0:
            raise ValueError("Mamba num_cpu_slots must be positive")
        self.num_slots = int(num_slots)
        self._pool = Mempool(self.num_slots)

    @property
    def num_free(self):
        return self._pool.num_free_blocks

    @property
    def num_used(self):
        return self.num_slots - self.num_free

    def allocate(self):
        if self.num_free == 0:
            return None
        return int(self._pool.allocate_blocks(1)[0])

    def free(self, slot):
        self._pool.recycle_blocks(np.array([slot], dtype=np.int64))

    def reset(self):
        self._pool.reset()


class MambaCacheEngineMixin:
    """Same allocator contract for Python and native radix engines."""

    def init_mamba(self, config):
        if not getattr(config, "enabled", False):
            return
        if not callable(getattr(self.index, "set_mamba", None)):
            raise NotImplementedError("Rebuild the native index with independent Mamba support")
        # for_cache_tier resolves the tier's capacity into num_cpu_slots.
        # Each engine has its own tree, so mamba_host_slot stays tier-local.
        self.mamba_pool = MambaSlotPool(config.num_cpu_slots)

    @property
    def mamba_enabled(self):
        return getattr(self, "mamba_pool", None) is not None

    def _pin_mamba_node(self, node):
        self.lock_node(node)
        try:
            node.inc_mamba_lock_ref()
        except Exception:
            self.unlock(node)
            raise

    def _alloc_mamba_slot(self, protected_node=None):
        if not self.mamba_enabled:
            return -1
        slot = self.mamba_pool.allocate()
        if slot is not None:
            return slot
        if protected_node is not None:
            self.lock_node(protected_node)
        try:
            self._evict_mamba_slots(1)
        finally:
            if protected_node is not None:
                self.unlock(protected_node)
        slot = self.mamba_pool.allocate()
        return -1 if slot is None else slot

    def _free_mamba_slot(self, slot):
        self.mamba_pool.free(int(slot))

    def _drain_unmounted_mamba_slots(self):
        if self.mamba_enabled:
            for slot in self.index.drain_freed_mamba_slots():
                self._free_mamba_slot(slot)

    def _evict_mamba_slots(self, count):
        if not self.mamba_enabled:
            return 0
        if isinstance(self.index, RadixTreeIndex):
            blocks, freed = self.index.evict_mamba(count)
        else:
            import torch
            output = torch.empty(0, dtype=torch.int64)
            freed = self.index.evict_mamba(output, count)
            blocks = output.numpy()
        self.mempool.recycle_blocks(blocks)
        self._drain_unmounted_swa_slots()
        metrics = getattr(self, "_metrics_collector", None)
        if metrics is not None and freed:
            from flexkv.cache.cache_engine import DEVICE_TYPE

            device = DEVICE_TYPE[self.device_type].lower()
            metrics.record_eviction(f"{device}_mamba", freed)
            if len(blocks):
                metrics.record_eviction(device, len(blocks))
        return freed


@dataclass(frozen=True)
class MambaRequestWindow:
    block_start_idx: int
    block_end_idx: int
    gpu_block_ids: np.ndarray
    sequence_meta: SequenceMeta


class _MambaPlanResources:
    """Own detached staging and pins until the entire DMA graph drains.

    Publication uses the same fresh-rematch Full transaction and deferred
    recycling as SWA. Only the sidecar mount differs: Mamba's independent read
    pin lets a completed CPU checkpoint become visible immediately, while L3
    writers continue reading it. Losing racing-writer buffers remain detached
    (not recycled) until the last consumer finishes.
    """

    def __init__(self, planner):
        self.planner = planner
        self.retired_blocks = []
        self.remote_credit = None
        planner._inflight_mamba_plans = getattr(planner, "_inflight_mamba_plans", 0) + 1
        self.stages = []
        self.pins = []
        self.completed = {}
        self.closed = False

    def pin(self, engine, node, state=False):
        if node is None:
            return
        if state:
            engine._pin_mamba_node(node)
        else:
            engine.lock_node(node)
        self.pins.append((engine, node, state))

    def stage(self, engine, sequence, start, end, blocks, slot):
        from flexkv.cache.cache_engine import DeferredCacheInsert
        stage = dict(
            engine=engine, slot=slot, mounted=False, handled=False,
            writers=set(), pending=DeferredCacheInsert(
                device_type=engine.device_type, sequence_meta=sequence,
                physical_blocks=blocks, staged_start_block=start,
                remote_start_block=start, requested_end_block=end))
        self.stages.append(stage)
        return stage

    def on_writer(self, op, completed_op=None):
        with self.planner._cache_tree_lock:
            if self.closed or op.op_id in self.completed:
                return
            results = getattr(completed_op, "block_results", None)
            failed = bool(getattr(completed_op, "failed", False))
            invalid_result = results is not None and len(results) != len(op.src_block_ids)
            if results is not None:
                failed |= invalid_result or not all(results)
            # A key-addressed get is partial-capable: no result is not a hit.
            if (op.transfer_type == TransferType.REMOTE2H
                    and op.mooncake_store_block_hashes is not None
                    and results is None):
                failed = True
            self.completed[op.op_id] = not failed
            if invalid_result:
                # The task engine also checks False bits, but all([]) is True:
                # a malformed bitmap must explicitly fail the request callback.
                raise ValueError("Mamba transfer returned an incomplete result bitmap")
            for stage in self.stages:
                writers = stage["writers"]
                if (stage["handled"] or not writers
                        or not writers.issubset(self.completed)
                        or not all(self.completed[i] for i in writers)):
                    continue
                self.publish(stage)

    def publish(self, stage):
        # Ownership of Full blocks passes to the common transaction, which
        # retains all rejected/duplicate blocks in release until graph drain.
        stage["handled"] = True
        planner, engine = self.planner, stage["engine"]
        pending = stage["pending"]
        planner._commit_deferred_insert(
            pending, recycle_blocks=lambda blocks: self.retired_blocks.append((engine, blocks)))
        current = engine.match(pending.sequence_meta)
        node = planner._matched_boundary_node(
            current, pending.requested_end_block, split_engine=engine)
        if node is None:
            return
        if not node.has_mamba():
            engine.index.set_mamba(node, stage["slot"])
            stage["mounted"] = True
        self.pin(engine, node, state=stage["mounted"])

    def callbacks(self, graph):
        return {op.op_id: CompletionAwareCallback(partial(self.on_writer, op))
                for op in graph._op_map.values()
                if op.transfer_type != TransferType.VIRTUAL}

    def finish(self):
        """Normal completion and abort both run only after in-flight DMA drains."""
        with self.planner._cache_tree_lock:
            if self.closed:
                return
            self.closed = True
            try:
                for stage in self.stages:
                    engine = stage["engine"]
                    if not stage["handled"]:
                        engine.recycle(stage["pending"].physical_blocks)
                    if not stage["mounted"]:
                        engine._free_mamba_slot(stage["slot"])
                for engine, blocks in self.retired_blocks:
                    engine.recycle(blocks)
                self.retired_blocks.clear()
            finally:
                for engine, node, state in reversed(self.pins):
                    if state:
                        node.dec_mamba_lock_ref()
                    engine.unlock(node)
                    engine._drain_unmounted_mamba_slots()
                self.pins.clear()
                self.planner._release_remote_put_credit(self.remote_credit)
                self.planner._inflight_mamba_plans -= 1
                self.planner._update_mempool_metrics()


class MambaPlannerMixin:
    def _validate_mamba_config(self):
        cfg = self.cache_config
        enabled = bool(getattr(getattr(cfg, "mamba", None), "enabled", False))
        transfer = bool(getattr(cfg, "enable_mamba_transfer", False))
        if transfer and not enabled:
            raise ValueError("enable_mamba_transfer requires an enabled Mamba pool")
        if not enabled:
            return
        if not cfg.enable_cpu:
            raise NotImplementedError("Mamba checkpoints require the CPU cache")
        unsupported = ("enable_p2p_cpu", "enable_p2p_ssd",
                       "enable_kv_sharing", "enable_3rd_remote", "enable_gds")
        if any(getattr(cfg, name, False) for name in unsupported):
            raise NotImplementedError("Mamba P2P, KV sharing and GDS are not implemented")
        if transfer and getattr(cfg, "enable_swa_transfer", False):
            raise NotImplementedError("Joint SWA+Mamba transfer is not implemented")
        if (transfer and GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer
                and cfg.enable_remote and not cfg.use_mooncake_store_backend):
            raise NotImplementedError("Mamba layerwise remote restore is not implemented")

    def _require_mamba_transfer(self, strategy, swa_aware=False, *, is_get=False):
        self._validate_mamba_config()
        if swa_aware:
            raise NotImplementedError("Joint SWA+Mamba matching is not implemented")
        if (not getattr(self.cache_config, "enable_mamba_transfer", False)
                or not getattr(self.cpu_cache_engine, "mamba_enabled", False)):
            raise ValueError("Mamba-aware requests require enabled CPU Mamba transfer")
        if strategy.ignore_gpu and not (is_get and self.use_mooncake_store_backend):
            raise NotImplementedError("Mamba prefetch without GPU restore is not implemented")

    def _mamba_sequence(self, req, end=None):
        # Never min()/clamp a deeper checkpoint to a requested interior point.
        end = req.block_end_idx if end is None else end
        if req.sequence_meta.num_blocks == end:
            return req.sequence_meta
        return SequenceMeta(
            token_ids=req.sequence_meta.token_ids[:end * self.tokens_per_block],
            tokens_per_block=self.tokens_per_block,
            namespace=req.sequence_meta._namespace, precomputed_hashes=req.sequence_meta.block_hashes[:end])

    def _mamba_tiers(self, strategy=None):
        yield DeviceType.CPU, self.cpu_cache_engine
        for device, name in ((DeviceType.SSD, "ssd"), (DeviceType.REMOTE, "remote")):
            if (getattr(self.cache_config, "enable_" + name, False)
                    and not getattr(strategy, "ignore_" + name, False)):
                engine = self.cache_engines.get(device)
                if engine is not None and getattr(engine, "mamba_enabled", False):
                    yield device, engine

    def _mamba_is_mooncake(self, device):
        return (device == DeviceType.REMOTE
                and getattr(self, "use_mooncake_store_backend", False))

    @staticmethod
    def _mamba_mask(token_count, lo, hi, compact):
        if compact:
            return PutTokenRange(lo, hi, token_count)
        mask = np.zeros(token_count, dtype=np.bool_)
        mask[lo:hi] = True
        return mask

    def _mamba_empty(self, token_count, compact=False, get=False):
        if get and compact:
            return None, 0, None, {}, -1
        return (TransferOpGraph.create_empty_graph(),
                self._mamba_mask(token_count, 0, 0, compact), lambda: None, {}, -1)

    def _mamba_reserve(self, resources, engine, sequence, start, end, client,
                       protected=None):
        slot = engine._alloc_mamba_slot(protected)
        if slot < 0:
            return None
        blocks = np.empty(0, dtype=np.int64)
        try:
            if end > start:
                kwargs = dict(num_required_blocks=end - start,
                              protected_node=protected, strict=False)
                blocks = (self._take_cpu_blocks(client, **kwargs)
                          if engine.device_type == DeviceType.CPU
                          else engine.take(**kwargs))
                if len(blocks) != end - start:
                    engine.recycle(blocks)
                    engine._free_mamba_slot(slot)
                    return None
            return resources.stage(engine, sequence, start, end, blocks, slot)
        except Exception:
            engine.recycle(blocks)
            engine._free_mamba_slot(slot)
            raise

    @staticmethod
    def _mamba_full_op(graph, transfer_type, src, dst, client, hashes=None):
        op = TransferOp(
            graph_id=graph.graph_id, transfer_type=transfer_type,
            src_block_ids=np.asarray(src, dtype=np.int64),
            dst_block_ids=np.asarray(dst, dtype=np.int64),
            dp_client_id=client, mooncake_store_block_hashes=hashes)
        graph.add_transfer_op(op)
        return op.op_id

    @staticmethod
    def _mamba_depend(graph, successors, predecessors):
        for successor in successors:
            for predecessor in predecessors:
                if successor is not None and predecessor is not None:
                    graph.add_dependency(successor, predecessor)

    def _get_mamba_draft_only(self, sequence, token_count, dp_client_id):
        from flexkv.cache.cache_engine import TransferPlanHandle

        end = sequence.num_blocks
        if not end:
            return self._mamba_empty(token_count, compact=True, get=True)
        cpu = self.cpu_cache_engine
        match = cpu.match(sequence)
        node = getattr(match, "last_mamba_node", None)
        if node is None or int(match.mamba_hit_blocks) != end or int(match.num_ready_matched_blocks) != end:
            return self._mamba_empty(token_count, compact=True, get=True)
        graph = TransferOpGraph()
        empty = np.empty(0, dtype=np.int64)
        op = TransferOp(graph_id=graph.graph_id, transfer_type=TransferType.H2D,
                        src_block_ids=empty, dst_block_ids=empty, pool_id=PoolId.MAMBA,
                        dp_client_id=dp_client_id, mamba_draft_only_slot=node.mamba_host_slot,
                        mamba_draft_range=(0, 0, min(end, self.cache_config.mamba.draft_tail_pages)))
        graph.add_transfer_op(op)
        resources = _MambaPlanResources(self)
        resources.pin(cpu, node, state=True)
        mask = np.zeros(token_count, dtype=np.bool_)
        return graph, mask, TransferPlanHandle(resources.finish, resources.finish), {}, op.op_id

    def _get_mamba(self, req, token_count, dp_client_id, count_only=False,
                    strategy=None):
        from flexkv.cache.cache_engine import TransferPlanHandle
        ignore_gpu = bool(getattr(strategy, "ignore_gpu", False))
        # A prefetch mutates its accounting mask when publication completes.
        count_only = count_only and not ignore_gpu
        sequence = self._mamba_sequence(req)
        source = None
        cpu_match = None
        for device, engine in self._mamba_tiers(strategy):
            if ignore_gpu and device == DeviceType.SSD:
                continue
            match = engine.match(sequence)
            if device == DeviceType.CPU:
                cpu_match = match
            end = int(match.mamba_hit_blocks)
            if end <= req.block_start_idx:
                continue
            if end > req.block_end_idx or end > int(match.num_ready_matched_blocks):
                raise RuntimeError("Invalid Mamba checkpoint boundary from cache index")
            mooncake = self._mamba_is_mooncake(device)
            node = getattr(match, "last_mamba_node", None)
            if not mooncake and node is None:
                continue
            # Iteration order supplies CPU preference on equal-depth hits.
            if source is None or end > source[3]:
                source = (device, engine, match, end, node, mooncake)
        if source is None:
            return self._mamba_empty(token_count, count_only, get=True)
        device, engine, match, end, node, mooncake = source
        if ignore_gpu and device == DeviceType.CPU:
            # Already present at the deepest hit in CPU L2; nothing to prefetch.
            return self._mamba_empty(token_count, count_only, get=True)
        count = end - req.block_start_idx
        if not ignore_gpu and len(req.gpu_block_ids) < count:
            raise ValueError("Insufficient Full GPU mappings for Mamba restore")
        sequence = self._mamba_sequence(req, end)
        resources = _MambaPlanResources(self)
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        try:
            if not mooncake:
                resources.pin(engine, node, state=True)
            if device == DeviceType.CPU:
                blocks, slot = match.physical_blocks[:end], node.mamba_host_slot
                reads = []
                state_id = sidecar.build_get_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64), dp_client_id=dp_client_id)
            else:
                cpu = self.cpu_cache_engine
                start = 0
                protected = None
                if ignore_gpu and cpu_match is not None:
                    # Preserve the resident Full prefix across allocation and
                    # DMA. The checkpoint can advance beyond the local state.
                    start = min(end, int(cpu_match.num_ready_matched_blocks))
                    if start > 0:
                        protected = cpu_match.last_ready_node
                        resources.pin(cpu, protected)
                stage = self._mamba_reserve(
                    resources, cpu, sequence, start, end, dp_client_id,
                    protected=protected)
                if stage is None:
                    resources.finish()
                    return self._mamba_empty(token_count, count_only, get=True)
                blocks, slot = stage["pending"].physical_blocks, stage["slot"]
                transfer = (TransferType.DISK2H if device == DeviceType.SSD
                            else TransferType.REMOTE2H)
                reads = []
                if start < end:
                    reads.append(self._mamba_full_op(
                        graph, transfer, match.physical_blocks[start:end], blocks,
                        dp_client_id,
                        hashes=sequence.block_hashes[start:end] if mooncake else None))
                remote_slot = np.array([0 if mooncake else node.mamba_host_slot], dtype=np.int64)
                if ignore_gpu:
                    state_read = sidecar.build_swa_op(
                        graph, transfer, remote_slot, np.array([slot], dtype=np.int64),
                        dp_client_id=dp_client_id,
                        mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
                    reads.append(state_read)
                    stage["writers"] = set(reads)
                    graph, end_id = add_virtual_op_for_multiple_finished_ops(
                        graph, reads, dp_client_id)
                    callbacks = resources.callbacks(graph)
                    mask = self._mamba_mask(token_count,
                                            max(start, req.block_start_idx) * self.tokens_per_block,
                                            end * self.tokens_per_block, count_only)

                    def finish_prefetch():
                        # A discarded or duplicate insertion adds no usable L3 tokens.
                        if not stage["mounted"]:
                            mask.fill(False)
                        resources.finish()

                    def abort_prefetch():
                        mask.fill(False)
                        resources.finish()

                    handle = TransferPlanHandle(finish_prefetch, abort_prefetch)
                    return graph, mask, handle, callbacks, end_id
                before = set(graph._op_map)
                state_id = sidecar.build_get_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64),
                    ssd_slot_ids=remote_slot if device == DeviceType.SSD else None,
                    remote_slot_ids=remote_slot if device == DeviceType.REMOTE else None,
                    dp_client_id=dp_client_id,
                    mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
                state_read = next(i for i in graph._op_map
                                  if i not in before and i != state_id)
                reads.append(state_read)
                stage["writers"] = set(reads)
            full_id = self._mamba_full_op(
                graph, TransferType.H2D, blocks[req.block_start_idx:end],
                req.gpu_block_ids[:count], dp_client_id)
            tail_pages = getattr(self.cache_config.mamba, "draft_tail_pages", 0)
            if tail_pages:
                # CPU slot ordinals start at the checkpoint's own tail origin.
                # The GPU mapping starts after the existing L1 checkpoint.
                tail_start = max(0, end - tail_pages)
                if getattr(self.cache_config.mamba, "draft_ring", False):
                    graph._op_map[state_id].mamba_draft_range = (0, 0, end - tail_start)
                else:
                    draft_start = max(tail_start, req.block_start_idx)
                    graph._op_map[state_id].mamba_draft_range = (
                        draft_start - req.block_start_idx, draft_start - tail_start,
                        end - draft_start)
            # Neither GPU lane may be considered complete before both staging
            # reads have succeeded. A partial remote result fails the task.
            self._mamba_depend(graph, [full_id, state_id], reads)
            graph, end_id = add_virtual_op_for_multiple_finished_ops(
                graph, [full_id, state_id], dp_client_id)
            callbacks = resources.callbacks(graph)
        except Exception:
            resources.finish()
            raise
        handle = TransferPlanHandle(resources.finish, resources.finish)
        mask = self._mamba_mask(token_count,
                                req.block_start_idx * self.tokens_per_block,
                                end * self.tokens_per_block, count_only)
        return graph, mask, handle, callbacks, end_id

    def _put_mamba(self, req, token_count, dp_client_id, compact_result=False,
                   strategy=None, *, prepared_remote_match=None):
        from flexkv.cache.cache_engine import TransferPlanHandle
        sequence, end = self._mamba_sequence(req), req.block_end_idx
        if end == 0:
            return self._mamba_empty(token_count, compact_result)
        cpu = self.cpu_cache_engine
        match = cpu.match_for_insert(sequence)
        start = int(match.num_ready_matched_blocks)
        if start != int(match.num_matched_blocks):
            return self._mamba_empty(token_count, compact_result)
        # Missing masked-out Full blocks cannot be invented from a GPU mapping.
        if start < req.block_start_idx:
            return self._mamba_empty(token_count, compact_result)
        offset = start - req.block_start_idx
        if len(req.gpu_block_ids) < offset + end - start:
            raise ValueError("Insufficient Full GPU mappings for Mamba store")
        boundary = self._matched_boundary_node(match, end)
        cached_state = boundary is not None and boundary.has_mamba()
        resources = _MambaPlanResources(self)
        graph = TransferOpGraph()
        sidecar = SWAOpConstructor(self, pool_id=PoolId.MAMBA)
        cpu_writers, l3_writers = [], []
        try:
            pinned = match.last_node if start > 0 else None
            resources.pin(cpu, pinned, state=cached_state)
            if cached_state:
                blocks, slot = match.physical_blocks[:end], boundary.mamba_host_slot
            else:
                stage = self._mamba_reserve(
                    resources, cpu, sequence, start, end, dp_client_id, pinned)
                if stage is None:
                    resources.finish()
                    return self._mamba_empty(token_count, compact_result)
                new_blocks, slot = stage["pending"].physical_blocks, stage["slot"]
                blocks = np.concatenate((match.physical_blocks[:start], new_blocks))
                if len(new_blocks):
                    cpu_writers.append(self._mamba_full_op(
                        graph, TransferType.D2H,
                        req.gpu_block_ids[offset:offset + end - start],
                        new_blocks, dp_client_id))
                state_id = sidecar.build_put_chain(
                    graph, np.array([-1], dtype=np.int64),
                    np.array([slot], dtype=np.int64), dp_client_id=dp_client_id)
                tail_pages = getattr(self.cache_config.mamba, "draft_tail_pages", 0)
                if tail_pages:
                    tail_start = max(0, end - tail_pages)
                    # Ring tables contain just the checkpoint's tail, whereas
                    # the shared-slot layout takes the whole Full page table.
                    offset = 0 if getattr(self.cache_config.mamba, "draft_ring", False) else tail_start
                    graph._op_map[state_id].mamba_draft_range = (offset, 0, end - tail_start)
                cpu_writers.append(state_id)
                stage["writers"] = set(cpu_writers)

            for device, engine in self._mamba_tiers(strategy):
                if device == DeviceType.CPU:
                    continue
                mooncake = self._mamba_is_mooncake(device)
                if mooncake:
                    if not self._can_admit_mooncake_remote_put(end):
                        self._record_mooncake_put_shed()
                        continue
                    target = prepared_remote_match if prepared_remote_match is not None else engine.match(sequence)
                else:
                    target = engine.match_for_insert(sequence)
                target_start = int(target.num_ready_matched_blocks)
                if target_start != int(target.num_matched_blocks) or getattr(target, "remote_unavailable", False):
                    continue
                if mooncake:
                    state_status = getattr(target, "remote_mamba_exists", None)
                    if state_status is not None and state_status[end - 1] not in (0, 1):
                        continue
                    if int(target.mamba_hit_blocks) == end:
                        continue
                    # A key-addressed tier has neither a local pool nor a tree.
                    target_blocks = np.arange(target_start, end, dtype=np.int64)
                    statuses = getattr(target, "remote_kv_exists", None)
                    if statuses is not None:
                        if any(status not in (0, 1) for status in statuses[:end]):
                            continue
                        target_blocks = target_blocks[np.asarray(statuses[target_start:end]) == 0]
                    # Data can stay pinned until the final remote writer drains.
                    resources.remote_credit = self._acquire_remote_put_credit(end)
                    target_slot, tier_stage = 0, None
                else:
                    target_node = self._matched_boundary_node(target, end)
                    if target_node is not None and target_node.has_mamba():
                        continue
                    protected = target.last_node if target_start > 0 else None
                    resources.pin(engine, protected)
                    tier_stage = self._mamba_reserve(
                        resources, engine, sequence, target_start, end,
                        dp_client_id, protected)
                    if tier_stage is None:
                        continue
                    target_blocks = tier_stage["pending"].physical_blocks
                    target_slot = tier_stage["slot"]
                transfer = (TransferType.H2DISK if device == DeviceType.SSD
                            else TransferType.H2REMOTE)
                writers = []
                if len(target_blocks):
                    writers.append(self._mamba_full_op(
                        graph, transfer, blocks[target_blocks] if mooncake else blocks[target_start:end], target_blocks,
                        dp_client_id,
                        hashes=sequence.block_hashes[target_blocks] if mooncake else None))
                state_id = sidecar.build_swa_op(
                    graph, transfer, np.array([slot], dtype=np.int64),
                    np.array([target_slot], dtype=np.int64), dp_client_id=dp_client_id,
                    mooncake_tail_hashes=list(sequence.block_hashes[end - 1:end]) if mooncake else None)
                # Order the Mooncake checkpoint after the Full writer. A
                # partial Full result may still run its successors; the joint
                # remote probe independently verifies the complete Full prefix.
                if mooncake:
                    self._mamba_depend(graph, [state_id], writers)
                writers.append(state_id)
                self._mamba_depend(graph, writers, cpu_writers)
                if tier_stage is not None:
                    tier_stage["writers"] = set(cpu_writers + writers)
                l3_writers.extend(writers)
            if graph.num_ops == 0:
                resources.finish()
                return self._mamba_empty(token_count, compact_result)
            # As with SWA, CPU completion releases the user's GPU source early;
            # resources.finish is the separate, entire-DAG lifetime barrier.
            graph, end_id = add_virtual_op_for_multiple_finished_ops(
                graph, cpu_writers or l3_writers, dp_client_id)
            callbacks = resources.callbacks(graph)
        except Exception:
            resources.finish()
            raise
        handle = TransferPlanHandle(resources.finish, resources.finish)
        mask = self._mamba_mask(token_count, start * self.tokens_per_block,
                                end * self.tokens_per_block, compact_result)
        return graph, mask, handle, callbacks, end_id
