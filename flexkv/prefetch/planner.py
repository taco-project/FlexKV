"""Mooncake chunk planner using existing transfer graphs and deferred publication.

Only detached CPU staging is allocated, lazily per window. Full sequence hashes
are constructed once. Completion and publication are deliberately separate.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
import os
import threading
from types import SimpleNamespace
from typing import Any, Optional, Tuple, TYPE_CHECKING

import numpy as np

from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.common.pool import PoolId
from flexkv.common.block import SequenceMeta, as_immutable_int64_tokens
from flexkv.common.transfer import DeviceType, TransferOp, TransferOpGraph, TransferType
from flexkv.prefetch.types import PrefetchCapacityExhausted

if TYPE_CHECKING:
    from flexkv.cache.cache_engine import DeferredCacheInsert


@dataclass
class PrefetchContext:
    tokens: np.ndarray
    namespace: Optional[list[str]]
    client_id: int
    future: Optional[Future] = None
    sequence: Optional[SequenceMeta] = None
    node: Any = None
    swa_node: Any = None
    swa_aware: bool = False
    min_load_tokens: int = 0
    bootstrap: bool = False
    bootstrap_prefix: Any = None
    checkpoints: Tuple[int, ...] = ()
    reusable_end: int = 0
    pinned_bytes: int = 0
    released: bool = False
    cancel_query: threading.Event = field(default_factory=threading.Event)
    # Blocks whose existence is already known. The query thread publishes this
    # after every 256-block window so RDMA can start before later windows return.
    # query_published distinguishes that publication from a prepared hash that
    # begin() stored before any exists window returned.
    confirmed_blocks: int = 0
    confirmed_cover_tokens: Optional[int] = None
    query_published: bool = False
    prefix_pinned: bool = False
    query_lock: threading.Lock = field(default_factory=threading.Lock)
    mamba_aware: bool = False
    mamba_node: Any = None

    @property
    def needs_checkpoint(self):
        return self.swa_aware or self.mamba_aware



@dataclass
class PrefetchChunk:
    begin: int
    end: int
    nbytes: int
    graph: TransferOpGraph
    pending: DeferredCacheInsert
    op_id: int
    done: bool = False
    failed: bool = False
    completion: Any = None
    resolved: bool = False
    swa_op_id: Optional[int] = None
    swa_completion: Any = None
    mamba_slot: int = -1


class MooncakeChunkPlanner:
    def __init__(self, engine):
        self.engine = engine
        self.cache = engine.cache_engine
        from flexkv.prefetch.budget import resolve_prefetch_budget

        budget = resolve_prefetch_budget(
            engine.model_config, engine.cache_config,
            cpu_blocks=self.cache.cpu_cache_engine.num_total_blocks,
        )
        self.block_size = budget.tokens_per_block
        self.block_bytes = budget.block_bytes
        self.swa_slot_bytes = budget.swa_slot_bytes
        self.mamba_slot_bytes = budget.mamba_slot_bytes
        self.mamba_op_constructor = (SWAOpConstructor(self.cache, PoolId.MAMBA)
                                     if self.mamba_slot_bytes else None)
        self.max_pinned_bytes = budget.byte_limit
        self.pinned_bytes = 0
        self._init_query_workers()

    @staticmethod
    def _local_checkpoint(context, match):
        if getattr(context, "mamba_aware", False):
            return int(match.mamba_hit_blocks), match.last_mamba_node
        if context.swa_aware:
            return int(match.swa_hit_blocks), match.last_swa_node
        return int(match.num_ready_matched_blocks), None

    def _init_query_workers(self) -> None:
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="flexkv-prefetch-query"
        )
        self._query_client = None
        self._bootstrap_workers = int(os.getenv("FLEXKV_PREFETCH_BOOTSTRAP_QUERY_WORKERS", "1"))
        if not 1 <= self._bootstrap_workers <= 8:
            raise ValueError("FLEXKV_PREFETCH_BOOTSTRAP_QUERY_WORKERS must be in [1, 8]")
        self._bootstrap_executor = ThreadPoolExecutor(
            max_workers=self._bootstrap_workers, thread_name_prefix="flexkv-bootstrap-query"
        )
        self._bootstrap_query_client = None
        self._query_lane = SimpleNamespace()
        self._bootstrap_lanes = {}
        self._query_state_lock = threading.Lock()
        self._client_setup_guard = threading.Lock()
        self._fallback_client = None
        self._queries_closing = False

    def begin(self, tokens, namespace, client_id, options, *, prepared_prefix=None,
              bootstrap_query=None):
        minimum = self.block_bytes + (self.swa_slot_bytes if options.swa_aware else 0)
        if getattr(options, "mamba_aware", False):
            if self.mamba_op_constructor is None or not self.mamba_op_constructor.enabled:
                raise ValueError("Mamba prefetch requires registered checkpoint geometry and transfer")
            minimum += self.mamba_slot_bytes
        if self.max_pinned_bytes < minimum:
            raise PrefetchCapacityExhausted("L2 pool cannot fit a speculative block")
        if options.swa_aware and not self.cache.swa_op_constructor.enabled:
            raise ValueError("SWA prefetch requires enabled SWA storage and transfer")
        if not isinstance(tokens, np.ndarray):
            tokens = np.asarray(tokens)
        if tokens.ndim != 1 or tokens.dtype != np.int64:
            raise ValueError("prefetch token_ids must be a one-dimensional int64 array")
        if options.candidate_start_token > len(tokens):
            raise ValueError("candidate_start_token exceeds request length")
        tokens = as_immutable_int64_tokens(tokens)
        context = PrefetchContext(
            tokens,
            list(namespace) if namespace else None,
            client_id,
            swa_aware=options.swa_aware,
            mamba_aware=options.mamba_aware,
            min_load_tokens=options.min_load_tokens,
            bootstrap=bootstrap_query is not None,
            bootstrap_prefix=prepared_prefix,
        )
        # A retry of the data transfer (including a shorter byte reservation)
        # can reuse the original remote observation. The owner still validates
        # current L2 readiness, pins, GET status and checkpoint publication.
        observation = getattr(prepared_prefix, "remote_observation", None)
        observation_pool = PoolId.MAMBA if options.mamba_aware else options.swa_aware
        if observation is not None:
            covered, pool, remote_blocks, checkpoints = observation
            if (
                len(tokens) <= covered
                and pool == observation_pool
                and prepared_prefix.covers(tokens, self.block_size, namespace)
            ):
                sequence = prepared_prefix.match(tokens, self.block_size, namespace)
                blocks = min(sequence.num_blocks, remote_blocks)
                context.checkpoints = tuple(end for end in checkpoints if end <= len(tokens))
                if context.needs_checkpoint:
                    ends = context.checkpoints
                    blocks = ends[len(ends) - 1] // self.block_size if ends else 0
                context.sequence = sequence
                context.future = Future()
                if bootstrap_query is not None:
                    bootstrap_query.matched_tokens = blocks * self.block_size
                context.future.set_result((sequence, blocks))
                return context
        if bootstrap_query is None:
            if prepared_prefix is not None:
                context.sequence = prepared_prefix.match(tokens, self.block_size, namespace)
            context.future = self.executor.submit(self._query, context)
        else:
            def query_and_publish():
                sequence, blocks = self._query(context)
                if sequence is not None and not context.cancel_query.is_set():
                    covered_tokens = (
                        len(tokens)
                        if context.confirmed_cover_tokens is None
                        else int(context.confirmed_cover_tokens)
                    )
                    if (
                        covered_tokens > 0
                        and getattr(prepared_prefix, "cache_remote", False)
                        and prepared_prefix.covers(tokens, self.block_size, namespace)
                    ):
                        prepared_prefix.remote_observation = (
                            covered_tokens,
                            observation_pool,
                            blocks,
                            tuple(context.checkpoints),
                        )
                    bootstrap_query.matched_tokens = blocks * self.block_size
                return sequence, blocks

            context.future = self._bootstrap_executor.submit(query_and_publish)
        return context

    def begin_bypass(self, tokens, namespace, client_id, options, *, bootstrap_query=None):
        """Construct an immediately settled empty context without issuing remote RPCs."""
        if not isinstance(tokens, np.ndarray):
            tokens = np.asarray(tokens)
        if tokens.ndim != 1 or tokens.dtype != np.int64:
            raise ValueError("prefetch token_ids must be a one-dimensional int64 array")
        if options.candidate_start_token > len(tokens):
            raise ValueError("candidate_start_token exceeds request length")
        tokens = as_immutable_int64_tokens(tokens)
        future: Future = Future()
        future.set_result((None, 0))
        if bootstrap_query is not None:
            bootstrap_query.matched_tokens = 0
            bootstrap_query.no_load_needed = True
        return PrefetchContext(
            tokens,
            list(namespace) if namespace else None,
            client_id,
            future=future,
            swa_aware=options.swa_aware,
            mamba_aware=options.mamba_aware,
            min_load_tokens=options.min_load_tokens,
            bootstrap=bootstrap_query is not None,
        )

    def _publish_query(
        self,
        context: PrefetchContext,
        sequence: SequenceMeta,
        confirmed_blocks: int,
        checkpoints: list,
    ) -> None:
        with context.query_lock:
            context.sequence = sequence
            context.confirmed_blocks = int(confirmed_blocks)
            context.checkpoints = tuple(checkpoints)
            context.query_published = True

    def remote_match_tokens(self, context: PrefetchContext) -> Optional[int]:
        """Remote prefix length in tokens, or None while the first window is in flight.

        A finished query reports its final length. A query still walking later
        windows reports the prefix already confirmed, so the owner can read
        that prefix while the next exists batch runs.
        """
        future = context.future
        if future is not None and future.done():
            sequence, matched = future.result()
            if sequence is None:
                return 0
            context.sequence = sequence
            return int(matched) * self.block_size
        with context.query_lock:
            # A prepared hash fills sequence before the first exists window.
            # That is not a zero-block hit.
            if context.sequence is None or not context.query_published:
                return None
            blocks = context.confirmed_blocks
            sequence = context.sequence
        context.sequence = sequence
        return int(blocks) * self.block_size

    def _setup_fallback_client(self):
        from flexkv.external.mooncake_store_utils import (
            MooncakeStoreClient, MooncakeStoreConfig, close_client_bounded_metadata_rpc,
        )

        # Setup runs on a bounded daemon lane. A late result is shared by all
        # workers, even when the caller that initiated setup already timed out.
        with self._client_setup_guard:
            if self._queries_closing:
                return None
            if self._fallback_client is None:
                config = MooncakeStoreConfig.from_file(
                    self.engine.cache_config, override_global_segment_size=0
                )
                client = MooncakeStoreClient(config, query_only=True)
                # Shutdown can fence publication without waiting for native setup.
                with self._query_state_lock:
                    if not self._queries_closing:
                        self._fallback_client = client
                        return client
                close_client_bounded_metadata_rpc(client)
                return None
            return self._fallback_client

    def _query_lane_owner(self, bootstrap):
        if not bootstrap:
            return self._query_lane
        with self._query_state_lock:
            if self._queries_closing:
                return None
            return self._bootstrap_lanes.setdefault(threading.current_thread(), SimpleNamespace())

    def _query(self, context: PrefetchContext) -> Tuple[Optional[SequenceMeta], int]:
        from flexkv.external.mooncake_store_keys import PoolKind, format_hash_key
        from flexkv.external.mooncake_store_utils import (
            MooncakeStoreCacheEngine, run_client_bounded_metadata_rpc,
        )

        if context.cancel_query.is_set():
            return None, 0
        sequence = context.sequence
        if context.bootstrap_prefix is not None:
            # Build the lazy hash on the worker, outside both the scheduler and owner.
            sequence = context.bootstrap_prefix.match(
                context.tokens, self.block_size, context.namespace
            )
        if sequence is None:
            sequence = SequenceMeta(context.tokens, self.block_size, context.namespace)
        remote = self.cache.remote_cache_engine
        rpc_timeout_s = getattr(remote, "_metadata_timeout_s", None)
        lane_owner = self._query_lane_owner(context.bootstrap)
        if lane_owner is None or self._queries_closing:
            context.confirmed_cover_tokens = 0
            context.checkpoints = ()
            return sequence, 0
        client = self._bootstrap_query_client if context.bootstrap else self._query_client
        if client is None:
            if isinstance(remote, MooncakeStoreCacheEngine):
                client = remote.get_query_client()
            else:
                client = getattr(remote, "mooncake_store_client", None)
                if client is None:
                    client = self._fallback_client
                if client is None:
                    _, client = run_client_bounded_metadata_rpc(
                        lane_owner, self._setup_fallback_client, timeout_s=rpc_timeout_s,
                    )
        if client is None:
            context.confirmed_cover_tokens = 0
            context.checkpoints = ()
            return sequence, 0
        checkpoint_kind = (PoolKind.MAMBA if getattr(context, "mamba_aware", False) else
                           PoolKind.SWA if context.swa_aware else None)
        matched = 0
        checkpoints = []
        first_uncertain_block: Optional[int] = None
        for begin in range(0, sequence.num_blocks, 256):
            if self._queries_closing or context.cancel_query.is_set():
                if first_uncertain_block is None:
                    first_uncertain_block = matched
                break
            hashes = sequence.block_hashes[begin : begin + 256]
            batch_key_fn = getattr(remote, "_build_pool_keys_batch", None)
            if callable(batch_key_fn):
                keys = batch_key_fn(hashes, PoolKind.KV)
            else:
                keys = [remote._build_pool_key(format_hash_key(h), PoolKind.KV) for h in hashes]
            stop_status = 1
            swa_err_idx = None
            if checkpoint_kind is not None:
                if callable(batch_key_fn):
                    swa_keys = batch_key_fn(hashes, checkpoint_kind)
                else:
                    swa_keys = [
                        remote._build_pool_key(format_hash_key(h), checkpoint_kind) for h in hashes
                    ]
                ok, exists = run_client_bounded_metadata_rpc(
                    client, client.batch_exists_impl, keys + swa_keys,
                    timeout_s=rpc_timeout_s, lane_owner=lane_owner,
                )
                if not ok or exists is None:
                    if first_uncertain_block is None:
                        first_uncertain_block = matched
                    break
                if len(exists) != 2 * len(keys):
                    raise RuntimeError("invalid Mooncake checkpoint metadata result")
                count = next(
                    (i for i, found in enumerate(exists[: len(keys)]) if found != 1),
                    len(keys),
                )
                if count < len(keys):
                    stop_status = int(exists[count])
                swa_slice = exists[len(keys) : len(keys) + count]
                swa_err_idx = next(
                    (i for i, found in enumerate(swa_slice) if found not in (0, 1)),
                    None,
                )
                checkpoints.extend(
                    (begin + i + 1) * self.block_size
                    for i, found in enumerate(swa_slice)
                    if found == 1
                )
            else:
                if hasattr(client, "batch_exists_impl"):
                    ok, exists = run_client_bounded_metadata_rpc(
                        client, client.batch_exists_impl, keys,
                        timeout_s=rpc_timeout_s, lane_owner=lane_owner,
                    )
                    if not ok or exists is None:
                        if first_uncertain_block is None:
                            first_uncertain_block = matched
                        break
                    if len(exists) != len(keys):
                        raise RuntimeError("invalid Mooncake metadata result")
                    count = next(
                        (i for i, found in enumerate(exists) if found != 1),
                        len(keys),
                    )
                    if count < len(keys):
                        stop_status = int(exists[count])
                else:
                    ok, count_raw = run_client_bounded_metadata_rpc(
                        client, client.batch_exists, keys,
                        timeout_s=rpc_timeout_s, lane_owner=lane_owner,
                    )
                    if not ok or count_raw is None:
                        if first_uncertain_block is None:
                            first_uncertain_block = matched
                        break
                    count = int(count_raw)
                    if count < len(keys):
                        stop_status = 0
            if not 0 <= count <= len(keys):
                raise RuntimeError("invalid Mooncake metadata result")
            matched += count
            if swa_err_idx is not None and first_uncertain_block is None:
                first_uncertain_block = begin + swa_err_idx
            elif count < len(keys) and stop_status != 0 and first_uncertain_block is None:
                first_uncertain_block = matched
            usable = matched
            if checkpoint_kind is not None:
                usable = (
                    checkpoints[len(checkpoints) - 1] // self.block_size
                    if checkpoints else 0
                )
            # Publish before the next window's RPC so its exists overlaps RDMA.
            self._publish_query(context, sequence, usable, checkpoints)
            if count != len(keys):
                break
        context.confirmed_cover_tokens = (
            len(context.tokens)
            if first_uncertain_block is None
            else first_uncertain_block * self.block_size
        )
        context.checkpoints = tuple(checkpoints)
        if checkpoint_kind is not None:
            matched = checkpoints[len(checkpoints) - 1] // self.block_size if checkpoints else 0
        return sequence, matched

    def resolve(self, context: PrefetchContext) -> Optional[Tuple[int, int]]:
        remote_tokens = self.remote_match_tokens(context)
        if remote_tokens is None:
            return None
        if context.sequence is None:
            return 0, 0
        with self.cache._cache_tree_lock:
            local = self.cache.cpu_cache_engine.match(context.sequence)
            ready = int(local.num_ready_matched_blocks)
            start = min(ready, self._local_checkpoint(context, local)[0])
            start *= self.block_size
            target = max(start, remote_tokens)
            if target - start < context.min_load_tokens:
                return start, start
            if context.bootstrap and target == start:
                return start, start
            if not self._pin_prefix(context, start, initial=True):
                return None
        return start, target

    def _match_prefix(self, context: PrefetchContext, end: int):
        prefix = copy(context.sequence)
        prefix.token_ids = prefix.token_ids[:end]
        prefix.block_hashes = prefix.block_hashes[: end // self.block_size]
        return self.cache.cpu_cache_engine.match(prefix)

    def _pin_prefix(
        self, context: PrefetchContext, end: int, reserved_to_release: int = 0,
        *, initial: bool = False,
    ) -> bool:
        cpu = self.cache.cpu_cache_engine
        local = self._match_prefix(context, end)
        if int(local.num_ready_matched_blocks) * self.block_size != end:
            raise RuntimeError("prefetch published prefix is not resident")
        node = local.last_ready_node
        # Locks protect whole nodes/ancestors, including a ready suffix beyond
        # our requested boundary. Charge that actual span, without splitting
        # existing nodes just for accounting.
        blocks, ancestor = 0, node
        while ancestor is not None:
            blocks += ancestor.size()
            ancestor = ancestor.parent
        hit_blocks, checkpoint_node = self._local_checkpoint(context, local)
        snapshot_bytes = self.mamba_slot_bytes if getattr(context, "mamba_aware", False) else self.swa_slot_bytes
        amount = blocks * self.block_bytes + (snapshot_bytes if checkpoint_node is not None else 0)
        delta = amount - context.pinned_bytes
        reserved = self.engine._prefetch.reserved_bytes - reserved_to_release
        if self.pinned_bytes + delta + reserved > self.max_pinned_bytes:
            if initial and self.pinned_bytes + delta > self.max_pinned_bytes:
                raise PrefetchCapacityExhausted(
                    "prefetch pinned-prefix capacity exhausted"
                )
            return False
        if node is not None:
            cpu.lock_node(node)
        try:
            if checkpoint_node is not None:
                if context.mamba_aware:
                    cpu._pin_mamba_node(checkpoint_node)
                else:
                    cpu._pin_swa_node(checkpoint_node)
        except Exception:
            if node is not None:
                cpu.unlock(node)
            raise
        if context.node is not None:
            cpu.unlock(context.node)
        self._unlock_checkpoint(cpu, context)
        context.node = node
        if getattr(context, "mamba_aware", False):
            context.mamba_node = checkpoint_node
        else:
            context.swa_node = checkpoint_node
        context.reusable_end = hit_blocks * self.block_size
        self.pinned_bytes += delta
        context.pinned_bytes = amount
        context.prefix_pinned = True
        return True

    @staticmethod
    def _unlock_checkpoint(cpu, context):
        if getattr(context, "mamba_node", None) is not None:
            context.mamba_node.dec_mamba_lock_ref()
            cpu.unlock(context.mamba_node)
            context.mamba_node = None
        if context.swa_node is not None:
            context.swa_node.dec_swa_lock_ref()
            cpu.index.unlock(context.swa_node)
            context.swa_node = None

    def ensure_prefix_pinned(self, context: PrefetchContext, start: int) -> Optional[int]:
        """Pin the still-resident prefix before the first read, returning its end."""
        with self.cache._cache_tree_lock:
            if context.prefix_pinned:
                return start
            if start > 0:
                local = self._match_prefix(context, start)
                ready = int(local.num_ready_matched_blocks)
                ready = min(ready, self._local_checkpoint(context, local)[0])
                start = ready * self.block_size
                if start > 0 and not self._pin_prefix(context, start, initial=True):
                    return None
            if start == 0:
                context.prefix_pinned = True
            return start

    def reserve(self, context, begin, target, options, available_bytes):
        from flexkv.cache.cache_engine import DeferredCacheInsert, DeferredPublishResult, MooncakeLoadResult

        block_bytes = self.block_bytes
        # Reserve enough pin budget for *all* detached buffers too: multiple
        # inflight chunks must not collectively exceed the future pin budget.
        remaining_pin = (
            self.max_pinned_bytes
            - self.pinned_bytes
            - self.engine._prefetch.reserved_bytes
        )
        available_bytes = min(available_bytes, remaining_pin)
        # Leave room for a complete SWA/state snapshot in a checkpoint chunk.
        snapshot_bytes = (self.mamba_slot_bytes if context.mamba_aware else
                          self.swa_slot_bytes if context.swa_aware else 0)
        available_bytes -= snapshot_bytes
        blocks = min(
            options.chunk_max_blocks,
            available_bytes // block_bytes,
            (target - begin) // self.block_size,
        )
        if blocks <= 0:
            return None
        end = begin + blocks * self.block_size
        checkpoints = [point for point in context.checkpoints if begin < point <= end]
        if checkpoints:
            end = checkpoints[len(checkpoints) - 1]
            blocks = (end - begin) // self.block_size
        needs_snapshot = context.needs_checkpoint and end in context.checkpoints
        with self.cache._cache_tree_lock:
            cpu = self.cache.cpu_cache_engine
            try:
                physical = self.cache._take_cpu_blocks(
                    context.client_id,
                    num_required_blocks=blocks,
                    protected_node=context.node,
                    strict=True,
                )
            except RuntimeError:
                return None
            swa_slot = -1
            if needs_snapshot:
                allocate = cpu._alloc_mamba_slot if context.mamba_aware else cpu._alloc_swa_slot
                swa_slot = allocate(protected_node=context.node)
                if swa_slot < 0:
                    cpu.recycle(physical)
                    return None
            try:
                graph = TransferOpGraph()
                start_block, end_block = (
                    begin // self.block_size,
                    end // self.block_size,
                )
                op = TransferOp(
                    graph_id=graph.graph_id,
                    transfer_type=TransferType.REMOTE2H,
                    src_block_ids=np.arange(start_block, end_block, dtype=np.int64),
                    dst_block_ids=physical,
                    dp_client_id=context.client_id,
                    mooncake_store_block_hashes=context.sequence.block_hashes[
                        start_block:end_block
                    ],
                )
                graph.add_transfer_op(op)
                pending = DeferredCacheInsert(
                    device_type=DeviceType.CPU,
                    sequence_meta=context.sequence,
                    physical_blocks=physical,
                    staged_start_block=start_block,
                    remote_start_block=start_block,
                    requested_end_block=end_block,
                    load_result=MooncakeLoadResult(),
                    publish_result=DeferredPublishResult(),
                )
                swa_op_id = None
                if needs_snapshot:
                    from flexkv.external.mooncake_store_keys import format_hash_key
                    constructor = self.mamba_op_constructor if context.mamba_aware else self.cache.swa_op_constructor
                    tail_hash = context.sequence.block_hashes[end_block - 1]
                    swa_op_id = constructor.build_swa_op(
                        graph,
                        TransferType.REMOTE2H,
                        src_slot_ids=np.array([0], dtype=np.int64),
                        dst_slot_ids=np.array([swa_slot], dtype=np.int64),
                        dp_client_id=context.client_id,
                        mooncake_tail_hashes=[tail_hash if context.mamba_aware else format_hash_key(tail_hash)],
                    )
                    if swa_op_id is None:
                        raise RuntimeError("could not construct checkpoint load")
                    if context.swa_aware:
                        pending = replace(
                            pending,
                            swa_slot=swa_slot,
                            swa_anchor_block=end_block - 1,
                            swa_load_result=MooncakeLoadResult(),
                        )
                return PrefetchChunk(
                    begin,
                    end,
                    blocks * block_bytes + (snapshot_bytes if needs_snapshot else 0),
                    graph,
                    pending,
                    op.op_id,
                    swa_op_id=swa_op_id,
                    mamba_slot=swa_slot if context.mamba_aware else -1,
                )
            except BaseException:
                cpu.recycle(physical)
                if swa_slot >= 0:
                    free_slot = cpu._free_mamba_slot if context.mamba_aware else cpu._free_swa_slot
                    free_slot(swa_slot)
                raise

    def submit_batch(self, chunks):
        graphs = [chunk.graph for chunk in chunks]
        for handle in self.engine.transfer_handles:
            handle.submit_batch(graphs)

    @staticmethod
    def complete(chunk, completion):
        if completion.op_id == -1:
            chunk.done = True
            chunk.failed = completion.failed
        elif completion.op_id == chunk.op_id:
            chunk.completion = completion
        elif completion.op_id == chunk.swa_op_id:
            chunk.swa_completion = completion

    def commit(self, context, chunk):
        if chunk.resolved:
            raise RuntimeError("prefetch chunk resolved twice")
        completion = chunk.completion
        expected = (chunk.end - chunk.begin) // self.block_size
        bitmap = None if completion is None else completion.block_results
        if chunk.failed or bitmap is None or len(bitmap) != expected:
            self.discard(context, chunk)
            return chunk.begin
        chunk.pending.load_result.record(completion)
        swa_completion = chunk.swa_completion
        # One peer op restores exactly one snapshot slot.
        if (
            chunk.pending.swa_load_result is not None
            and swa_completion is not None
            and swa_completion.block_results is not None
            and len(swa_completion.block_results) == 1
        ):
            chunk.pending.swa_load_result.record(swa_completion)
        with self.cache._cache_tree_lock:
            try:
                self.cache._commit_deferred_insert(chunk.pending)
                chunk.resolved = True
                result = chunk.pending.publish_result
                published = 0 if result.failed else (result.published_remote_blocks or 0)
                end = chunk.begin + published * self.block_size
                if (chunk.mamba_slot >= 0 and end == chunk.end and swa_completion is not None
                        and not swa_completion.failed and swa_completion.block_results == (True,)):
                    cpu = self.cache.cpu_cache_engine
                    local = self._match_prefix(context, end)
                    node = self.cache._matched_boundary_node(local, end // self.block_size, split_engine=cpu)
                    if node is not None and not node.has_mamba():
                        cpu.index.set_mamba(node, chunk.mamba_slot)
                        chunk.mamba_slot = -1
            finally:
                self._free_staged_mamba(chunk)
            if not self._pin_prefix(context, end, reserved_to_release=chunk.nbytes):
                # Concurrent publication may extend the node we would lock.
                # The new bytes stay cached, but only the existing lease is
                # guaranteed for this result; never overrun the pin budget.
                return chunk.begin
            return end

    def _free_staged_mamba(self, chunk):
        if chunk.mamba_slot >= 0:
            self.cache.cpu_cache_engine._free_mamba_slot(chunk.mamba_slot)
            chunk.mamba_slot = -1

    def discard(self, context, chunk):
        if chunk.resolved:
            return
        with self.cache._cache_tree_lock:
            self.cache.cpu_cache_engine.recycle(chunk.pending.physical_blocks)
            self._free_staged_mamba(chunk)
            if chunk.pending.swa_slot >= 0:
                self.cache.cpu_cache_engine._free_swa_slot(chunk.pending.swa_slot)
            chunk.resolved = True

    @staticmethod
    def result_end(context: PrefetchContext, committed: int) -> int:
        """Only a resident Full+SWA boundary can resume an SWA request."""
        return min(committed, context.reusable_end) if context.needs_checkpoint else committed

    def release(self, context: PrefetchContext) -> None:
        if context.released:
            return
        context.released = True
        context.cancel_query.set()
        context.future.cancel()
        with self.cache._cache_tree_lock:
            if context.node is not None:
                self.cache.cpu_cache_engine.unlock(context.node)
                context.node = None
            self._unlock_checkpoint(self.cache.cpu_cache_engine, context)
            self.pinned_bytes -= context.pinned_bytes
            context.pinned_bytes = 0

    @staticmethod
    def cancel_query(context: PrefetchContext) -> None:
        context.cancel_query.set()
        context.future.cancel()

    def shutdown(self) -> None:
        from contextlib import nullcontext
        from flexkv.external.mooncake_store_utils import close_client_bounded_metadata_rpc

        with getattr(self, "_query_state_lock", nullcontext()):
            self._queries_closing = True
            owners = [getattr(self, "_query_lane", None), getattr(self, "_fallback_client", None)]
            lanes = getattr(self, "_bootstrap_lanes", {})
            owners.extend(lanes.values())
            lanes.clear()
        for owner in owners:
            if owner is not None:
                close_client_bounded_metadata_rpc(owner)
        for executor in (getattr(self, "_bootstrap_executor", None), getattr(self, "executor", None)):
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
