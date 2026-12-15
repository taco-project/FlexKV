# SPDX-License-Identifier: Apache-2.0
# cython: boundscheck=True, wraparound=True
"""
The radixshmem CPU tier: one process's `radixshmem.RadixClient` on the node's
radix-server (the operator's process: index shm + SlotStore + RDMA engine; the
attach and the geometry hand-off are in `flexkv.server.shm_radix_bootstrap`).
Used only by `flexkv.cache.radix_shmem_planner.RadixShmemCacheEngine`.

Contracts:

1. Publish after transfer: `take()` -> transfer -> `insert()`. A block is
   servable by being in the tree, so `insert()` runs from the completion
   callback (`StagedRadixInsert`). Slots neither inserted nor recycled leak.
2. A match is a pin: `ShmRadixMatch.release()` must run on every path, or the
   prefix stays pinned for the life of the region.
3. `match()` is local only. Peer blocks arrive through `prefetch()`
   (`RadixClient.pull_async`), which publishes them into the local tree.

A region may carry an SWA pool next to FULL. `FULL|SWA` queries return the
joint hit plus the W-block window ending there; SWA slots are addressed by
`component=` and publish only after the Full path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Tuple

import numpy as np

from flexkv.common.debug import flexkv_logger
from flexkv.common.transfer import DeviceType

if TYPE_CHECKING:  # these pull in the C++ extension; keep them off import time
    from flexkv.common.block import SequenceMeta
    from flexkv.common.config import SWAPoolConfig
    from flexkv.integration.dynamo.collector import KVEventCollector

try:
    import radixshmem
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "radixshmem is not installed; install it from the radixshmem repo "
        "(pip install -e radixshmem/python)") from e

COMPONENT_MASK_FULL = int(radixshmem.COMPONENT_MASK_FULL)
COMPONENT_MASK_SWA = int(radixshmem.COMPONENT_MASK_SWA)
COMPONENT_FULL = radixshmem.ComponentType.FULL
COMPONENT_SWA = radixshmem.ComponentType.SWA


def _empty_i64() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


@dataclass
class ShmRadixMatch:
    """One local prefix query, pinned until `release()`.

    `local_slots[i]` holds block `i` of the hit. A local-only match covers the
    whole `num_matched_blocks`-block hit with them; a cluster-wide one
    (`match(local_only=False)`) may end in a peer's run: `remote_slots` are
    peer `remote_rank`'s slots for blocks `[len(local_slots),
    num_matched_blocks)`. On a `FULL|SWA` query the hit is the joint one and
    `swa_slots` cover `[swa_start, num_matched_blocks)` on `swa_rank`'s
    pool; both are empty otherwise.
    """
    num_matched_blocks: int = 0
    local_slots: np.ndarray = field(default_factory=_empty_i64)
    swa_start: int = 0
    swa_slots: np.ndarray = field(default_factory=_empty_i64)
    finalize: Optional[Callable[[], None]] = None
    remote_rank: int = -1
    remote_slots: np.ndarray = field(default_factory=_empty_i64)
    swa_rank: int = -1

    @property
    def num_local_blocks(self) -> int:
        return len(self.local_slots)

    def local_range(self, first: int, last: int) -> np.ndarray:
        """Slots of block range [first, last), clipped to the hit."""
        return self.local_slots[first:last]

    def release(self) -> None:
        """Drop the pin. Idempotent."""
        finalize, self.finalize = self.finalize, None
        if finalize is not None:
            finalize()


class StagedRadixInsert:
    """Staged slots waiting for their transfer. Exactly one of `publish()`
    (graph completed) or `abort()` (graph never ran) must run; both then drop
    `holds`, the match pin `publish` needs while it inserts.

    A Full+SWA PUT arms two instances, FULL first: SWA's insert refuses paths
    the Full tree does not reach yet.
    """

    def __init__(self,
                 engine: CacheEngineRadixShmem,
                 sequence_meta: SequenceMeta,
                 slots: np.ndarray,
                 path_end: int,
                 label: str,
                 holds: Sequence[Callable[[], None]] = (),
                 component: radixshmem.ComponentType = COMPONENT_FULL,
                 unused_out: Optional[list] = None) -> None:
        self._engine = engine
        self._unused_out = unused_out
        self._sequence_meta = sequence_meta
        self._slots = slots
        self._path_end = path_end
        self._label = label
        self._holds = list(holds)
        self._component = component
        self._settled = False
        self.landed = 0  # blocks the publish actually put on the tree

    @property
    def path_end(self) -> int:
        return self._path_end

    def publish(self) -> None:
        if self._settled:
            return
        self._settled = True
        try:
            extra = {} if self._unused_out is None else {"unused_out": self._unused_out}
            self.landed = self._engine.insert(self._sequence_meta, self._slots,
                                              num_insert_blocks=self._path_end,
                                              component=self._component, **extra)
        except Exception as e:
            flexkv_logger.error(
                f"radixshmem {self._label}: insert of {len(self._slots)} "
                f"staged slots failed: {e}; returning them to the mempool")
            self._engine.recycle(self._slots, component=self._component)
        finally:
            self._release_holds()

    def abort(self) -> None:
        if self._settled:
            return
        self._settled = True
        try:
            self._engine.recycle(self._slots, component=self._component)
        except Exception as e:
            flexkv_logger.error(
                f"radixshmem {self._label}: recycle of {len(self._slots)} "
                f"staged slots failed: {e}")
        finally:
            self._release_holds()

    def _release_holds(self) -> None:
        holds, self._holds = self._holds, []
        for release in holds:
            try:
                release()
            except Exception as e:  # keep releasing: a held ref pins for good
                flexkv_logger.error(
                    f"radixshmem {self._label}: ref release failed: {e}")


class CacheEngineRadixShmem:
    """One process's attachment to the node's radix-server. Several instances
    (one per DP scheduler process) share a server and operate concurrently."""

    def __init__(self,
                 server_name: str,
                 *,
                 tokens_per_block: int,
                 num_total_blocks: int,
                 geometry: Any = None,
                 peer_enabled: Optional[bool] = None,
                 swa_config: Optional[SWAPoolConfig] = None,
                 event_collector: Optional[KVEventCollector] = None,
                 metrics_collector=None,
                 client: Any = None,
                 device_type: DeviceType = DeviceType.CPU):
        """`server_name` is the radix-server's ``--name``; the server is the
        operator's process, running but not necessarily ready. With
        `geometry` (FlexKV's `RadixGeometry` or a `radixshmem.Geometry`) the
        attach hands it FlexKV's slot shape (idempotent) and waits for it to
        come up. `peer_enabled` None = follow the region: peer reuse whenever
        the server is part of a cluster; False switches it off.
        `num_total_blocks` is FlexKV's expectation; the region's capacity is
        authoritative. `client` is an already attached `RadixClient` (the SSD
        tier's index-only server, see `attach_ssd_index_client`);
        `device_type` the FlexKV tier this index backs (CPU or SSD)."""
        from flexkv.server.shm_radix_bootstrap import attach_radix_client, register_chunk_blocks

        self.device_type = device_type
        self.medium = device_type.name
        self.event_collector = event_collector if device_type == DeviceType.CPU else None
        self._metrics_collector = metrics_collector
        tier_swa = swa_config.for_cache_tier(device_type) if swa_config is not None else None
        self.swa_enabled = tier_swa is not None and tier_swa.num_slots > 0

        if client is None:
            client = attach_radix_client(server_name, geometry=geometry, attach_index=True,
                                         label="CacheEngineRadixShmem")
        self._client = client
        self._tree = self._client  # index ops pass through the client
        self.shm_name = self._client.info.index_name  # node-suffixed when distributed
        self.is_distributed = bool(self._client.is_distributed())
        if peer_enabled is None:
            peer_enabled = self.is_distributed
        self.peer_enabled = bool(peer_enabled) and self.is_distributed
        self.rank = int(self._client.info.rank) if self.is_distributed else 0
        if peer_enabled and not self.is_distributed:
            flexkv_logger.warning(
                f"radixshmem peer reuse is enabled for {self.shm_name} but the "
                f"attached region has world_size=1; prefetch stays local-only")

        region_tpb = int(self._client.block_size())
        if region_tpb != int(tokens_per_block):
            raise ValueError(
                f"radix-server {self.shm_name} has tokens_per_block={region_tpb}, "
                f"FlexKV is configured with {tokens_per_block}")
        self.tokens_per_block = int(tokens_per_block)
        self.register_chunk_tokens = int(
            (self._client.geometry or {}).get("register_chunk_tokens", 0))
        self.register_chunk_blocks = register_chunk_blocks(self.register_chunk_tokens,
                                                           self.tokens_per_block)
        capacity = int(self._client.mempool_total())
        if num_total_blocks > 0 and capacity != int(num_total_blocks):
            flexkv_logger.warning(
                f"radix-server {self.shm_name} has {capacity} FULL slots, FlexKV "
                f"expected {num_total_blocks} {self.medium} blocks; the index is authoritative")
        self.num_total_blocks = capacity

    @property
    def client(self):
        return self._client

    @property
    def num_free_blocks(self) -> int:
        return int(self._tree.mempool_free())

    def reset(self) -> None:
        """Clear the tree. Invalidates outstanding slot ids and matches."""
        self._tree.reset()

    def close(self) -> None:
        client, self._client, self._tree = self._client, None, None
        if client is not None:
            client.close()
        if getattr(self, "_ssd_guard", None) is not None:
            self._ssd_guard.close()

    @staticmethod
    def _hashes(sequence_meta: SequenceMeta, query_end: Optional[int]) -> np.ndarray:
        sequence_meta.gen_hashes()
        hashes = sequence_meta.block_hashes.view(np.uint64)  # int64 -> uint64, same width
        return hashes if query_end is None else hashes[:query_end]

    def match(self,
              sequence_meta: SequenceMeta,
              *,
              component_mask: int = COMPONENT_MASK_FULL,
              query_end: Optional[int] = None,
              local_only: bool = True) -> ShmRadixMatch:
        """Pinned prefix match. `query_end` caps the queried path so the SWA
        window ends where the caller's restore will. `local_only=False` (a
        cluster member only) lets the hit continue on one peer: the local run
        `[0, a)` plus that peer's run `[a, common_hit)`, both pinned until
        `release()` (the peer's with RDMA FAA, so it cannot evict them)."""
        hashes = self._hashes(sequence_meta, query_end)
        local_only = local_only or not self.peer_enabled
        qr = self._tree.query(hashes, mask=component_mask,
                              local_only=local_only, lock=True)
        common_hit = int(qr.common_hit)

        local_slots = _empty_i64()
        remote_slots = _empty_i64()
        remote_rank = -1
        covered = 0
        for rank, offset, slots in list(qr.full_fragments):
            rank, offset = int(rank), int(offset)
            slots = np.asarray(slots, dtype=np.int64)
            if offset != covered:
                self._finalize_and_raise(
                    qr, f"radixshmem {self.medium} query fragments are not contiguous: "
                        f"a run starts at {offset}, expected {covered}")
            if rank == self.rank and remote_rank < 0 and offset == 0:
                local_slots = slots
            elif remote_rank < 0 and not local_only:
                remote_rank, remote_slots = rank, slots
            else:
                self._finalize_and_raise(
                    qr, f"radixshmem {self.medium} query returned an unexpected run "
                        f"(rank={rank}, offset={offset}, local_only={local_only})")
            covered += len(slots)
        if covered != common_hit:
            self._finalize_and_raise(
                qr, f"radixshmem {self.medium} query covers {covered} blocks "
                    f"of a {common_hit}-block hit")

        swa_slots = np.asarray(qr.swa_slots, dtype=np.int64)
        swa_start = int(qr.swa_start) if len(swa_slots) > 0 else 0
        swa_rank = -1
        if len(swa_slots) > 0:
            if swa_start + len(swa_slots) != common_hit:
                self._finalize_and_raise(
                    qr, f"radixshmem returned {len(swa_slots)} SWA slots at "
                        f"swa_start={swa_start} for a {common_hit}-block joint hit")
            swa_rank = int(getattr(qr, "swa_source_rank", self.rank))
            if swa_rank < 0:
                swa_rank = self.rank

        return ShmRadixMatch(num_matched_blocks=common_hit,
                             local_slots=local_slots,
                             swa_start=swa_start,
                             swa_slots=swa_slots,
                             finalize=qr.finalize,
                             remote_rank=remote_rank,
                             remote_slots=remote_slots,
                             swa_rank=swa_rank)

    @staticmethod
    def _finalize_and_raise(qr, message: str) -> None:
        if qr.finalize is not None:  # never propagate with the prefix pinned
            qr.finalize()
        raise RuntimeError(message)

    def prefetch(self,
                 sequence_meta: SequenceMeta,
                 *,
                 component_mask: int = COMPONENT_MASK_FULL,
                 query_end: Optional[int] = None,
                 timeout_ms: int = 30000) -> Any:
        """Start `pull_async` for the prefix; None when the region has no peers.

        The server pulls one peer's run into local slots and the client publishes
        it into the local tree on completion. `lock=False`: nothing stays pinned.
        `block=False`: a saturated client completes the job with the local hit.
        """
        if not self.peer_enabled:
            return None
        hashes = self._hashes(sequence_meta, query_end)
        job = self._client.pull_async(hashes, component_mask, lock=False,
                                      timeout_ms=int(timeout_ms), block=False)
        flexkv_logger.debug(
            f"radixshmem prefetch on {self.shm_name}: mask={component_mask:#x} "
            f"blocks={len(hashes)} local_hit={job.local_hit} "
            f"planned_hit={job.planned_hit} job={job.job_id}")
        return job

    def insert(self,
               sequence_meta: SequenceMeta,
               physical_block_ids: np.ndarray,
               num_insert_blocks: int,
               component: radixshmem.ComponentType = COMPONENT_FULL,
               unused_out: Optional[list] = None) -> int:
        """Attach transferred slots: `physical_block_ids[i]` is block
        `num_insert_blocks - len(physical_block_ids) + i`. Ownership passes to
        radixshmem (`auto_recycle=True`); do not recycle these slots again.
        With `unused_out` the slots the tree did not take (it held those
        blocks already) are appended there instead, still allocated, for the
        caller to recycle once nothing reads them any more.
        Returns how many of them landed on the tree."""
        sequence_meta.gen_hashes()
        hashes = sequence_meta.block_hashes.view(np.uint64)

        slots = np.ascontiguousarray(physical_block_ids, dtype=np.int32)
        num_slots = len(slots)
        if num_slots == 0:
            return 0

        path_end = min(int(num_insert_blocks), len(hashes))
        start = path_end - num_slots
        if start < 0:  # caller bug; raising keeps slot ownership with the caller
            raise ValueError(
                f"radixshmem insert of {num_slots} slots overruns the "
                f"{path_end}-block path on {self.shm_name}")

        tree_start = start if component == COMPONENT_FULL else 0
        result = self._tree.insert(hashes[:path_end], slots, start=tree_start,
                                   auto_recycle=unused_out is None, component=component)

        landed = num_slots - len(result.unused_slots)
        if unused_out is not None and len(result.unused_slots) > 0:
            unused_out.append(np.asarray(result.unused_slots, dtype=np.int64))
        if result.error == radixshmem.InsertError.FULL_PATH_MISSING:
            flexkv_logger.warning(
                f"radixshmem {component} insert on {self.shm_name}: full path "
                f"[0, {path_end}) was evicted before the window published")
        elif result.error != radixshmem.InsertError.OK:
            flexkv_logger.warning(
                f"radixshmem {component} insert on {self.shm_name} returned "
                f"{result.error}: {landed}/{num_slots} blocks landed at "
                f"start={start}")
        if landed <= 0:
            return 0

        if self.peer_enabled and component == COMPONENT_FULL:
            try:
                self._tree.flush()  # make the new blocks visible cluster-wide
            except Exception as e:
                flexkv_logger.warning(
                    f"radixshmem insert on {self.shm_name}: {landed} blocks landed "
                    f"locally but the cluster-wide publish failed: {e}")

        if (self.event_collector is not None and component == COMPONENT_FULL
                and result.error == radixshmem.InsertError.OK
                and self.device_type == DeviceType.CPU):
            self.event_collector.publish_stored(
                block_hashes=sequence_meta.block_hashes[path_end - landed:path_end],
                block_size=self.tokens_per_block,
                medium="CPU")
        return landed

    # -- a peer's pools (SSD global dedup) ----------------------------------
    def remote_take(self, rank: int, num_full: int,
                    num_swa: int = 0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Any, str]:
        """Allocate `num_full` FULL (and `num_swa` SWA) slots in peer `rank`'s
        pools, all or none, evicting there as `take` does here. Returns
        (full, swa, target, "") or (None, None, None, reason)."""
        comps = [(COMPONENT_FULL, int(num_full))]
        if num_swa > 0:
            comps.append((COMPONENT_SWA, int(num_swa)))
        try:
            rep = self._client.remote_allocate_components(int(rank), comps)
        except Exception as e:  # noqa: BLE001 - the caller writes locally instead
            return None, None, None, f"allocate raised {e!r}"
        if rep.status != radixshmem.RemoteStatus.OK:
            return None, None, None, f"allocate status {rep.status}"
        if not rep.target.index_id:
            return None, None, None, "allocate missing target identity"
        slots = list(rep.slots)
        if (rep.error != radixshmem.InsertError.OK or len(slots) != len(comps)
                or any(len(s) != n for s, (_, n) in zip(slots, comps))):
            for s, (comp, _) in zip(slots, comps):  # all-or-none: nothing to hold
                if len(s) > 0:
                    self.remote_recycle(rank, s, comp, target=rep.target)
            return None, None, None, f"allocate error {rep.error}"
        full = np.asarray(slots[0], dtype=np.int64)
        swa = np.asarray(slots[1], dtype=np.int64) if num_swa > 0 else None
        return full, swa, rep.target, ""

    def remote_insert(self, rank: int, sequence_meta: SequenceMeta, path_end: int,
                      full_slots: np.ndarray,
                      swa_slots: Optional[np.ndarray] = None, *, target: Any) -> int:
        """Publish blocks `[path_end - len(full_slots), path_end)` (and the
        SWA window ending at `path_end`) in peer `rank`'s tree, which must
        hold `[0, path_end - len(full_slots))`. The peer keeps what it holds
        already and recycles the surplus. Returns the FULL blocks landed;
        raises when the request did not reach the peer (slots stay allocated)."""
        hashes = self._hashes(sequence_meta, int(path_end))
        start = int(path_end) - len(full_slots)
        runs = []
        if swa_slots is not None and len(swa_slots) > 0:
            runs.append((COMPONENT_SWA, int(path_end),
                         np.ascontiguousarray(swa_slots, dtype=np.int32)))
        res = self._client.remote_insert_path(
            int(rank), np.ascontiguousarray(hashes), start,
            np.ascontiguousarray(full_slots, dtype=np.int32), runs, True, target)
        if res.remote_status != radixshmem.RemoteStatus.OK:
            raise RuntimeError(f"remote insert on rank {rank}: {res.remote_status}")
        landed = len(full_slots) - len(res.full.unused_slots)
        if res.full.error != radixshmem.InsertError.OK:
            flexkv_logger.warning(
                f"radixshmem {self.medium} insert on rank {rank} returned "
                f"{res.full.error}: {landed}/{len(full_slots)} blocks landed at start={start}")
        return landed

    def remote_recycle(self, rank: int, slots: np.ndarray,
                       component: radixshmem.ComponentType = COMPONENT_FULL, *, target: Any) -> bool:
        if slots is None or len(slots) == 0:
            return True
        try:
            st = self._client.remote_recycle(
                int(rank), np.ascontiguousarray(slots, dtype=np.int32), component, target)
        except Exception as e:  # noqa: BLE001
            flexkv_logger.error(f"radixshmem {self.medium}: recycle of {len(slots)} "
                                f"{component} slots on rank {rank} raised {e!r}")
            return False
        if st != radixshmem.RemoteStatus.OK:
            flexkv_logger.error(f"radixshmem {self.medium}: recycle of {len(slots)} "
                                f"{component} slots on rank {rank} returned {st}")
            return False
        return True

    def take(self,
             num_required_blocks: int,
             component: radixshmem.ComponentType = COMPONENT_FULL) -> np.ndarray:
        """Allocate up to `num_required_blocks` slots, evicting unpinned LRU
        blocks as needed; fewer come back when the pool cannot supply them
        (the SWA pool is all-or-none). A request above the pool's size is
        clamped to it: radixshmem refuses such a request outright
        (`allocate_slots` raises), and a refusal here would leak whatever the
        caller took before."""
        total = self._pool_total(component)
        n = int(num_required_blocks)
        if total is not None and n > total:
            n = total
        if n <= 0:
            return _empty_i64()
        try:
            slots = np.asarray(self._tree.allocate_slots(n, component=component),
                               dtype=np.int64)
        except ValueError as e:
            flexkv_logger.warning(
                f"radix-server {self.shm_name} refused a {n}-slot {component} "
                f"allocation: {e}")
            return _empty_i64()
        if (self._metrics_collector is not None and len(slots) > 0
                and component == COMPONENT_FULL):  # SWA has its own pool
            self._metrics_collector.record_allocation(self.medium.lower(), len(slots))
        return slots

    def _pool_total(self, component: radixshmem.ComponentType) -> Optional[int]:
        """Slots in `component`'s pool, None when the index has no such pool."""
        if component == COMPONENT_FULL:
            return int(self._tree.mempool_total())
        if component == COMPONENT_SWA:
            return int(self._tree.swa_mempool_total())
        return None

    def recycle(self,
                physical_blocks: np.ndarray,
                component: radixshmem.ComponentType = COMPONENT_FULL) -> None:
        if physical_blocks is None or len(physical_blocks) == 0:
            return
        self._tree.recycle_slots(np.ascontiguousarray(physical_blocks, dtype=np.int32),
                                 component=component)
