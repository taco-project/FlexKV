"""Communication helpers for the FlexKV connector.

FlexKV runs a single KVManager per DP group (typically the TP/CP/PP
sync leader's process). Every other rank in the same KV-cache-sharing
fan-out must be told the leader's decisions: which prefix matched in
FlexKV, which task id the leader allocated, which slot mappings to
send, etc.

This file provides:

* ``FlexKVComm`` — a 3-axis (PP × CP × TP) hierarchical sync context
  built on torch.distributed (gloo CPU groups). Exposes ``scatter``,
  ``scatter_pp``, ``barrier`` and ``all_reduce_min`` plus role flags
  (``is_sync_leader`` etc.) that the connector branches on.
* libc / ``eventfd`` shims used by the layerwise transfer worker
  socket handshake.
* ``FlexKVLayerLoadingEvent`` and ``FlexKVLayerDoneCounter`` — the
  eventfd-backed per-layer completion structures that the FlexKV
  layerwise transfer worker signals into. Hooked into sglang's
  ``register_layer_transfer_counter`` so each layer's forward waits
  for its own host→device copy.
"""

from __future__ import annotations

import ctypes
from contextlib import suppress
import errno
import logging
import os
import pickle
import socket
import struct
import time
from enum import Enum
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist

try:
    from flexkv.c_ext import wait_control_sends as _native_wait_control_sends
except ImportError:
    try:
        from flexkv._control_wait import wait_control_sends as _native_wait_control_sends
    except ImportError:
        _native_wait_control_sends = None

logger = logging.getLogger(__name__)

CMD_LAYERWISE = 3


class FlexKVScatterChannel(str, Enum):
    """Logical channels multiplexed over the hierarchical P2P fan-out."""

    LOOKUP = "lookup"
    LOOKUP_RESULT = "lookup_result"
    LOAD_COMPLETION = "load_completion"
    LAYERWISE_MANIFEST = "layerwise_manifest"
    LAYERWISE_BATCH = "layerwise_batch"
    STORE_COMPLETION = "store_completion"
    PREFETCH_START = "prefetch_start"
    PREFETCH_PROGRESS = "prefetch_progress"
    PREFETCH_BATCH = "prefetch_batch"
    CPU_PREFIX_PROBE = "cpu_prefix_probe"
    RESET = "reset"
    STORE_START = "store_start"
    STORE_RESET = "store_reset"
    STORE_READY = "store_ready"
    STORE_EVENTS = "store_events"


_SCATTER_CHANNEL_OFFSETS = {
    FlexKVScatterChannel.LOOKUP: 1,
    FlexKVScatterChannel.LAYERWISE_MANIFEST: 2,
    FlexKVScatterChannel.STORE_COMPLETION: 3,
    FlexKVScatterChannel.PREFETCH_START: 4,
    FlexKVScatterChannel.PREFETCH_PROGRESS: 5,
    FlexKVScatterChannel.RESET: 6,
    FlexKVScatterChannel.STORE_START: 7,
    FlexKVScatterChannel.STORE_RESET: 8,
    FlexKVScatterChannel.STORE_READY: 9,
    FlexKVScatterChannel.LAYERWISE_BATCH: 10,
    FlexKVScatterChannel.PREFETCH_BATCH: 11,
    FlexKVScatterChannel.CPU_PREFIX_PROBE: 12,
    FlexKVScatterChannel.LOOKUP_RESULT: 13,
    FlexKVScatterChannel.LOAD_COMPLETION: 14,
    FlexKVScatterChannel.STORE_EVENTS: 15,
}
_SCATTER_CHANNEL_TYPES = {
    FlexKVScatterChannel.LOOKUP: dict,
    FlexKVScatterChannel.LOOKUP_RESULT: torch.Tensor,
    FlexKVScatterChannel.LOAD_COMPLETION: dict,
    FlexKVScatterChannel.LAYERWISE_MANIFEST: dict,
    FlexKVScatterChannel.STORE_COMPLETION: list,
    FlexKVScatterChannel.PREFETCH_START: dict,
    FlexKVScatterChannel.PREFETCH_PROGRESS: dict,
    FlexKVScatterChannel.PREFETCH_BATCH: dict,
    FlexKVScatterChannel.CPU_PREFIX_PROBE: dict,
    FlexKVScatterChannel.RESET: dict,
    FlexKVScatterChannel.STORE_START: dict,
    FlexKVScatterChannel.STORE_RESET: dict,
    FlexKVScatterChannel.STORE_READY: list,
    FlexKVScatterChannel.STORE_EVENTS: dict,
    FlexKVScatterChannel.LAYERWISE_BATCH: dict,
}


class FlexKVComm:
    """3-axis (PP × CP × TP) hierarchical sync for the FlexKV connector.

    Notation:
      * "sync leader" is the unique rank that talks to the FlexKV
        KVManager: pp_rank=0, attn_cp_rank=0, attn_tp_rank=0.
      * "PP stage leader" is the (cp=0, tp=0) rank within a PP stage —
        it does cross-PP P2P (``scatter_pp``).
      * Every rank participates in collective layers it belongs to.

    Communication strategy:
      * P2P (send/recv/isend/irecv) on CPU tensors → ``world_cpu_group``
        (the global gloo group). Sub-group cpu_groups have unreliable
        TCP pairs for direct P2P.
      * Collectives (all_reduce / barrier) → sglang's sub-group
        cpu_groups (fine for collectives).
    """

    # P2P tags. World group is shared with sglang's own P2P, so we pick
    # 4-byte tags that won't collide.
    _TAG_SCATTER = int.from_bytes(b"FxSc", byteorder="big")
    _TAG_PP = int.from_bytes(b"FxPP", byteorder="big")
    _TAG_CP = int.from_bytes(b"FxCP", byteorder="big")
    _TAG_TP = int.from_bytes(b"FxTP", byteorder="big")
    _TAG_PP_AR_MIN = int.from_bytes(b"FxA2", byteorder="big")
    _TAG_PP_BARRIER = int.from_bytes(b"FxB2", byteorder="big")
    _TAG_PP_BARRIER_BCAST = int.from_bytes(b"FxB3", byteorder="big")
    _TAG_AR_BCAST = int.from_bytes(b"FxAR", byteorder="big")

    # Gloo P2P Work completion is advanced by wait(), not by polling.
    # A short wait(timeout) expiry aborts the shared Gloo transport. Bound
    # retained work by applying backpressure to the oldest send using the
    # normal process-group timeout, and propagate actual communication errors.
    _REAP_HIGH_BASE = 1024
    _REAP_MAX_DRAIN = 512
    _REAP_LOG_EVERY = 64
    _DEFAULT_LOCAL_LOOKUP_TIMEOUT_S = 30.0

    @classmethod
    def _resolve_local_lookup_timeout_s(cls, world_cpu_group) -> float:
        """Bound default LocalLookupChannel timeout instead of inheriting 1800s Gloo timeout."""
        env_timeout = os.getenv("FLEXKV_LOCAL_LOOKUP_TIMEOUT_S")
        if env_timeout is not None:
            return float(env_timeout)
        try:
            gloo_timeout = float(
                world_cpu_group._get_backend(torch.device("cpu"))
                .options._timeout.total_seconds()
            )
        except Exception:
            gloo_timeout = 1800.0
        if gloo_timeout <= 0.0:
            return cls._DEFAULT_LOCAL_LOOKUP_TIMEOUT_S
        return min(gloo_timeout, cls._DEFAULT_LOCAL_LOOKUP_TIMEOUT_S)

    def __init__(
        self,
        rank_info,
        world_rank: int,
        pp_group=None,
        attn_tp_group=None,
        attn_cp_group=None,
        world_group=None,
        *,
        enable_collective_sync: bool = True,
    ):
        model_config = rank_info.model_config
        self.world_rank = world_rank
        self._world_group = world_group
        self._async_works: List = []
        self._reap_high: int = self._REAP_HIGH_BASE
        self._reap_calls: int = 0
        self._reap_drained_total: int = 0

        # Accept either GroupCoordinator wrappers (has ``.cpu_group``) or
        # raw ProcessGroups.
        self.pp_cpu_group = (
            getattr(pp_group, "cpu_group", pp_group) if pp_group is not None else None
        )
        self.attn_tp_cpu_group = (
            getattr(attn_tp_group, "cpu_group", attn_tp_group)
            if attn_tp_group is not None
            else None
        )
        self.attn_cp_cpu_group = (
            getattr(attn_cp_group, "cpu_group", attn_cp_group)
            if attn_cp_group is not None
            else None
        )

        self.pp_size = model_config.pp_size
        self.attn_tp_size = model_config.attn_tp_size
        self.attn_cp_size = model_config.attn_cp_size

        self.pp_rank = rank_info.pp_rank
        self.attn_tp_rank = rank_info.attn_tp_rank
        self.attn_cp_rank = rank_info.attn_cp_rank

        self.is_pp_stage_leader = self.attn_tp_rank == 0 and self.attn_cp_rank == 0
        self.is_sync_leader = self.pp_rank == 0 and self.is_pp_stage_leader
        self.is_pp_leader = self.pp_rank == 0 and self.is_pp_stage_leader
        self.is_cp_leader = self.attn_cp_rank == 0
        self.is_tp_leader = self.attn_tp_rank == 0

        # P2P routing tables (computed once).
        stride = self.attn_tp_size * self.attn_cp_size
        self._pp_stage_leader_ranks = [s * stride for s in range(self.pp_size)]
        pp_stage_offset = self.pp_rank * stride
        self._cp_leader_ranks = (
            [
                pp_stage_offset + cp * self.attn_tp_size
                for cp in range(self.attn_cp_size)
            ]
            if self.attn_cp_size > 1
            else []
        )
        if self.attn_tp_size > 1:
            if self.attn_tp_cpu_group is None:
                raise RuntimeError(
                    f"[FlexKV] attn_tp_size={self.attn_tp_size} > 1 but "
                    f"attn_tp_cpu_group is None — TP CPU group is required "
                    f"for scatter/collectives."
                )
            self._tp_group_ranks = [
                dist.get_global_rank(self.attn_tp_cpu_group, i)
                for i in range(self.attn_tp_cpu_group.size())
            ]
        else:
            self._tp_group_ranks = []
        self._pp_group_global_ranks = (
            [
                dist.get_global_rank(self.pp_cpu_group, i)
                for i in range(self.pp_cpu_group.size())
            ]
            if self.pp_size > 1 and self.pp_cpu_group is not None
            else []
        )
        self._pp_stage_member_ranks = list(
            range(pp_stage_offset, pp_stage_offset + stride)
        )

        # Enable only on a homogeneous node-local fan-out. Every rank must
        # use the same framing; leave cross-node PP on the established wire.
        self._control_inline_bytes = int(os.getenv("FLEXKV_CONTROL_INLINE_BYTES", "0"))
        if self._control_inline_bytes not in (0, 256, 512, 1024, 4096):
            raise ValueError("FLEXKV_CONTROL_INLINE_BYTES must be 0/256/512/1024/4096")
        if self._control_inline_bytes and self.pp_size > 1:
            raise ValueError("inline control framing requires node-local PP=1")

        self.needs_sync_without_pp = enable_collective_sync and (
            self.attn_tp_size > 1 or self.attn_cp_size > 1
        )
        self.needs_sync = enable_collective_sync and (
            self.pp_size > 1 or self.attn_tp_size > 1 or self.attn_cp_size > 1
        )

        self._world_cpu_group = self._resolve_world_cpu_group()
        self.local_lookup = None
        if (
            self.needs_sync and self.pp_size == 1
            and dist.get_world_size(self._world_cpu_group) == stride
        ):
            from flexkv.integration.sglang.local_lookup import LocalLookupChannel

            default_local_lookup = "1" if os.getenv("FLEXKV_L2_PROFILE") == "dsv41" else "0"
            timeout_s = self._resolve_local_lookup_timeout_s(self._world_cpu_group)
            self.local_lookup = LocalLookupChannel.create(
                self._world_cpu_group, timeout_s,
                writer=self.is_sync_leader,
                enabled=os.getenv("FLEXKV_LOCAL_LOOKUP", default_local_lookup) == "1",
            )
            if self.is_sync_leader:
                logger.info("[FlexKV] local lookup channel enabled=%s", self.local_lookup is not None)

        self.pp_group = (
            self.pp_cpu_group
            if (self.pp_size > 1 and self.is_pp_stage_leader)
            else None
        )
        self.is_pp_active = self.pp_size > 1
        self.is_pp_sender = self.is_pp_leader
        self.is_pp_receiver = self.is_pp_stage_leader and not self.is_pp_leader

        self.is_cross_node_pp = self.pp_size > rank_info.pp_size_per_node
        self.should_send_slot_mapping_to_remote = (
            self.is_pp_receiver and self.is_cross_node_pp
        )

        logger.info(
            "[FlexKV] Comm init: rank=%d, pp=%d/%d, tp=%d/%d, cp=%d/%d, "
            "sync_leader=%s, stage_leader=%s, cross_node_pp=%s",
            world_rank,
            self.pp_rank,
            self.pp_size,
            self.attn_tp_rank,
            self.attn_tp_size,
            self.attn_cp_rank,
            self.attn_cp_size,
            self.is_sync_leader,
            self.is_pp_stage_leader,
            self.is_cross_node_pp,
        )

    # ------------------------------------------------------------------
    # World CPU group resolution
    # ------------------------------------------------------------------

    def _resolve_world_cpu_group(self):
        """Return the world CPU group, preferring the injected ``world_group``.

        When ``world_group`` is not injected by the caller (legacy sglang
        path), fall back to sglang's ``get_world_group()`` via a delayed
        import so this module does not require sglang at import time.
        """
        world_group = self._world_group
        if world_group is None:
            from sglang.srt.distributed.parallel_state import get_world_group

            world_group = get_world_group()
        return getattr(world_group, "cpu_group", world_group)

    # ------------------------------------------------------------------
    # Public collectives
    # ------------------------------------------------------------------

    def disable_local_lookup(self, *, failed_seq: int, reason: str) -> None:
        """Collectively align all ranks at ``failed_seq`` and switch to Gloo scatter."""
        channel = self.local_lookup
        self.local_lookup = None
        if channel is None:
            return
        try:
            group = self._world_cpu_group
            if group is not None and dist.is_initialized():
                size = dist.get_world_size(group)
                states = [None] * size
                dist.all_gather_object(
                    states, (int(failed_seq), str(reason)), group=group
                )
                seqs = {item[0] for item in states if item is not None}
                if len(seqs) > 1:
                    raise RuntimeError(
                        f"[FlexKV] local lookup fallback seq mismatch across ranks: {states}"
                    )
                if self.is_sync_leader:
                    reasons = sorted({item[1] for item in states if item and item[1]})
                    logger.warning(
                        "[FlexKV] Disabling local shm lookup at seq=%d and falling back "
                        "to Gloo scatter (%s)",
                        failed_seq,
                        "; ".join(reasons) or reason,
                    )
        finally:
            channel.close()

    def scatter(
        self,
        data: Any,
        *,
        channel: FlexKVScatterChannel,
        blocking: bool = False,
        skip_pp: bool = False,
    ) -> Any:
        """Hierarchical fan-out: sync_leader → PP stage leaders →
        CP leaders → TP ranks. Returns the leader's payload on every rank.

        Logical operations use distinct P2P tags. Scheduler ticks are not a
        collective clock: for example, one CP rank can poll store completion
        before another rank enters prefix lookup. Sharing one tag for both
        operations lets the lookup receive a pending completion list instead
        of its task-id dictionary.

        ``blocking=False`` queues isends and reaps later — fine for the
        hot path; ``True`` blocks until the leader's sends drain (used
        on shutdown / barriers).

        ``LOOKUP_RESULT`` sends a fixed CPU int64[2] tensor without object
        serialization. Its buffer must remain immutable until sends complete.
        """
        channel = self._normalize_scatter_channel(channel)
        self._validate_scatter_payload(data, channel, source="local")
        scatter_group = (
            self._scatter_tensor_group
            if channel == FlexKVScatterChannel.LOOKUP_RESULT
            else self._scatter_group
        )
        if not skip_pp and self.pp_size > 1 and self.is_pp_stage_leader:
            data = scatter_group(
                data,
                self._pp_stage_leader_ranks,
                self.is_pp_leader,
                self._scatter_tag(self._TAG_PP, channel),
                blocking,
            )
        if self._cp_leader_ranks:
            data = scatter_group(
                data,
                self._cp_leader_ranks,
                self.is_cp_leader,
                self._scatter_tag(self._TAG_CP, channel),
                blocking,
            )
        if self._tp_group_ranks:
            data = scatter_group(
                data,
                self._tp_group_ranks,
                self.is_tp_leader,
                self._scatter_tag(self._TAG_TP, channel),
                blocking,
            )
        self._validate_scatter_payload(data, channel, source="received")
        return data

    @staticmethod
    def _normalize_scatter_channel(channel: Any) -> FlexKVScatterChannel:
        try:
            return FlexKVScatterChannel(channel)
        except (TypeError, ValueError) as exc:
            valid = ", ".join(item.value for item in FlexKVScatterChannel)
            raise ValueError(
                f"Unknown FlexKV scatter channel {channel!r}; expected one of {valid}"
            ) from exc

    @staticmethod
    def _scatter_tag(base_tag: int, channel: FlexKVScatterChannel) -> int:
        return base_tag + _SCATTER_CHANNEL_OFFSETS[channel]

    def _validate_scatter_payload(
        self,
        data: Any,
        channel: FlexKVScatterChannel,
        *,
        source: str,
    ) -> None:
        expected_type = _SCATTER_CHANNEL_TYPES[channel]
        if isinstance(data, expected_type):
            if channel == FlexKVScatterChannel.STORE_EVENTS and (
                not isinstance(data.get("completed_rids"), list)
                or not isinstance(data.get("ready_rids"), list)
            ):
                raise TypeError(
                    "[FlexKV] invalid store event frame: "
                    f"rank={self.world_rank} source={source}"
                )
            if channel == FlexKVScatterChannel.LOOKUP_RESULT and (
                data.device.type != "cpu"
                or data.dtype != torch.int64
                or data.shape != (2,)
                or not data.is_contiguous()
            ):
                raise TypeError(
                    "[FlexKV] scatter protocol mismatch: "
                    f"rank={self.world_rank} channel={channel.value} source={source} "
                    "expected=contiguous CPU int64 tensor with shape (2,)"
                )
            return
        raise TypeError(
            "[FlexKV] scatter protocol mismatch: "
            f"rank={self.world_rank} channel={channel.value} source={source} "
            f"expected={expected_type.__name__} got={type(data).__name__}"
        )

    def scatter_pp(self, data: Any) -> Any:
        """PP-only fan-out across PP stages (only stage leaders participate)."""
        if not self._pp_group_global_ranks:
            return data
        is_leader = self._pp_group_global_ranks[0] == self.world_rank
        return self._scatter_group(
            data,
            self._pp_group_global_ranks,
            is_leader,
            self._TAG_SCATTER,
            blocking=False,
        )

    def all_gather_pp(self, data: Any) -> List[Any]:
        """Gather one object from each PP stage leader, returned in pp_rank order
        on every rank of the replica. Startup-only."""
        if self.pp_size <= 1:
            return [data]
        gathered: List[Any] = [None] * self.pp_size
        if self.is_pp_stage_leader:
            if self.pp_cpu_group is not None:
                dist.all_gather_object(gathered, data, group=self.pp_cpu_group)
            else:
                raise RuntimeError("PP stage leaders require a CPU process group for layout exchange")
        if self._cp_leader_ranks:
            gathered = self._scatter_group(
                gathered,
                self._cp_leader_ranks,
                self.is_cp_leader,
                self._TAG_CP + 90,
                blocking=True,
            )
        if self._tp_group_ranks:
            gathered = self._scatter_group(
                gathered,
                self._tp_group_ranks,
                self.is_tp_leader,
                self._TAG_TP + 90,
                blocking=True,
            )
        return gathered

    def all_reduce_min(self, value: int, *, skip_pp: bool = False) -> int:
        """Hierarchical all_reduce(MIN) across TP, CP, PP.

        Used to align FlexKV block-count limits across all ranks that
        will register GPU buffers (each rank computes the maximum it can
        support, and we take the MIN to land on a value everyone can
        honor).
        """
        tensor = torch.tensor(value, dtype=torch.int64)
        if self.attn_tp_size > 1 and self.attn_tp_cpu_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=self.attn_tp_cpu_group)
        if self.attn_cp_size > 1 and self.attn_cp_cpu_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=self.attn_cp_cpu_group)
        if not skip_pp and self.pp_size > 1 and self.is_pp_stage_leader:
            self._pp_all_reduce_min_p2p(tensor)
        if not skip_pp and self.pp_size > 1:
            self._bcast_to_stage_members(tensor, self._TAG_AR_BCAST)
        return int(tensor.item())

    def all_reduce_minmax(self, value: int) -> tuple[int, int]:
        """Agree on a host-side length with one collective per topology axis."""
        (low,), (high,) = self.all_reduce_minmax_values((value,))
        return low, high

    def all_reduce_minmax_values(
        self, values: tuple[int, ...], *, skip_pp: bool = False
    ) -> tuple[list[int], list[int]]:
        tensor = torch.tensor([values, tuple(-value for value in values)], dtype=torch.int64)
        if self.attn_tp_size > 1 and self.attn_tp_cpu_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=self.attn_tp_cpu_group)
        if self.attn_cp_size > 1 and self.attn_cp_cpu_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=self.attn_cp_cpu_group)
        if not skip_pp and self.pp_size > 1 and self.is_pp_stage_leader:
            self._pp_all_reduce_min_p2p(tensor)
        if not skip_pp and self.pp_size > 1:
            self._bcast_to_stage_members(tensor, self._TAG_AR_BCAST)
        low, negative_high = tensor.tolist()
        return low, [-value for value in negative_high]

    def barrier(self, *, skip_pp: bool = False) -> None:
        if self.attn_tp_size > 1 and self.attn_tp_cpu_group is not None:
            dist.barrier(group=self.attn_tp_cpu_group)
        if self.attn_cp_size > 1 and self.attn_cp_cpu_group is not None:
            dist.barrier(group=self.attn_cp_cpu_group)
        if not skip_pp and self.pp_size > 1 and self.is_pp_stage_leader:
            self._pp_barrier_p2p()
        if not skip_pp and self.pp_size > 1:
            dummy = torch.tensor([0], dtype=torch.int64)
            self._bcast_to_stage_members(dummy, self._TAG_PP_BARRIER_BCAST)

    # ------------------------------------------------------------------
    # Internal scatter helper
    # ------------------------------------------------------------------

    def _scatter_group(
        self,
        data: Any,
        group_ranks: List[int],
        is_leader: bool,
        tag: int,
        blocking: bool = False,
    ) -> Any:
        if not group_ranks or self.world_rank not in group_ranks:
            return data
        if is_leader:
            dsts = [r for r in group_ranks if r != self.world_rank]
            works = []
            # Serialize once for the whole fan-out. The tensors remain immutable
            # and each Gloo Work retains its send buffers through completion.
            buffers = self._pack_control_payload(data) if dsts else []
            for dst in dsts:
                works.extend(self._isend_buffers(dst, buffers, tag, self._world_cpu_group))
            if blocking:
                for w in works:
                    w.wait()
            else:
                self._reap_completed_async_works()
                self._async_works.extend(works)
            return data
        return self._recv(group_ranks[0], tag, self._world_cpu_group)

    def _scatter_tensor_group(
        self,
        data: torch.Tensor,
        group_ranks: List[int],
        is_leader: bool,
        tag: int,
        blocking: bool = False,
    ) -> torch.Tensor:
        if not group_ranks or self.world_rank not in group_ranks:
            return data
        if is_leader:
            works = []
            for dst in group_ranks:
                if dst != self.world_rank:
                    works.extend(
                        self._isend_buffers(dst, [data], tag, self._world_cpu_group)
                    )
            if blocking:
                for work in works:
                    work.wait()
            else:
                self._reap_completed_async_works()
                self._async_works.extend(works)
        else:
            dist.irecv(
                data, src=group_ranks[0], tag=tag, group=self._world_cpu_group
            ).wait()
        return data

    def _wait_control_sends(self, limit: int) -> int:
        if (_native_wait_control_sends is not None and min(limit, len(self._async_works)) >= 32
                and isinstance(self._async_works[0], dist.Work)):
            return _native_wait_control_sends(self._async_works, limit)
        drained = 0
        try:
            for work in self._async_works[:limit]:
                work.wait()
                drained += 1
        finally:
            # Keep the failed work and its successors owned on error.
            del self._async_works[:drained]
        return drained

    def drain_profile_work(self) -> int:
        """End outstanding scheduler-side Gloo records before profiler transitions."""
        return self._wait_control_sends(len(self._async_works))

    def _reap_completed_async_works(self) -> None:
        n = len(self._async_works)
        if n <= self._reap_high:
            return

        drained = self._wait_control_sends(self._REAP_MAX_DRAIN)

        self._reap_calls += 1
        self._reap_drained_total += drained
        if self._reap_calls % self._REAP_LOG_EVERY == 0:
            logger.debug(
                "[FlexKV] reap stats rank=%d calls=%d drained=%d "
                "backlog=%d high=%d",
                self.world_rank,
                self._reap_calls,
                self._reap_drained_total,
                len(self._async_works),
                self._reap_high,
            )

    # ------------------------------------------------------------------
    # Low-level send / recv on the world cpu group
    # ------------------------------------------------------------------

    def _pack_control_payload(self, data: Any) -> list:
        serialized = bytearray(pickle.dumps(data))
        inline_bytes = getattr(self, "_control_inline_bytes", 0)
        if inline_bytes:
            frame = bytearray(inline_bytes)
            struct.pack_into("!Q", frame, 0, len(serialized))
            header = torch.frombuffer(frame, dtype=torch.uint8)
            if len(serialized) <= inline_bytes - 8:
                frame[8:8 + len(serialized)] = serialized
                return [header]
            return [header, torch.frombuffer(serialized, dtype=torch.uint8)]
        return [torch.tensor([len(serialized)], dtype=torch.long),
                torch.frombuffer(serialized, dtype=torch.uint8)]

    def _isend_buffers(self, dst: int, buffers: list, tag: int = 0, group=None) -> list:
        return [dist.isend(buffer, dst=dst, tag=tag, group=group) for buffer in buffers]

    def _isend(self, dst: int, data: Any, tag: int = 0, group=None) -> list:
        return self._isend_buffers(dst, self._pack_control_payload(data), tag, group)

    def _recv(self, src: int, tag: int = 0, group=None) -> Any:
        inline_bytes = getattr(self, "_control_inline_bytes", 0)
        if inline_bytes:
            header = torch.empty(inline_bytes, dtype=torch.uint8)
            dist.irecv(header, src=src, tag=tag, group=group).wait()
            raw = header.numpy().tobytes()
            size = struct.unpack_from("!Q", raw)[0]
            if 0 < size <= inline_bytes - 8:
                return pickle.loads(raw[8:8 + size])
        else:
            t_size = torch.tensor([0], dtype=torch.long)
            dist.irecv(t_size, src=src, tag=tag, group=group).wait()
            size = int(t_size.item())
        if size <= 0:
            raise RuntimeError(
                "[FlexKV] received invalid serialized payload size: "
                f"rank={self.world_rank} src={src} tag={tag} size={size}"
            )
        t_data = torch.empty(size, dtype=torch.uint8)
        dist.irecv(t_data, src=src, tag=tag, group=group).wait()
        return pickle.loads(t_data.numpy().tobytes())

    def _send_tensor(
        self, tensor: torch.Tensor, dst: int, tag: int = 0, group=None
    ) -> None:
        dist.send(tensor, dst=dst, tag=tag, group=group)

    def _recv_tensor(
        self, tensor: torch.Tensor, src: int, tag: int = 0, group=None
    ) -> None:
        dist.recv(tensor, src=src, tag=tag, group=group)

    def _bcast_to_stage_members(self, tensor: torch.Tensor, tag: int) -> None:
        if not self.is_pp_stage_leader:
            self._recv_tensor(
                tensor,
                src=self._pp_stage_leader_ranks[self.pp_rank],
                tag=tag,
                group=self._world_cpu_group,
            )
            return
        for rank in self._pp_stage_member_ranks:
            if rank != self.world_rank:
                self._send_tensor(
                    tensor, dst=rank, tag=tag, group=self._world_cpu_group
                )

    def _pp_all_reduce_min_p2p(self, tensor: torch.Tensor) -> None:
        leader_rank = self._pp_stage_leader_ranks[0]
        other_leaders = self._pp_stage_leader_ranks[1:]
        tag = self._TAG_PP_AR_MIN
        if self.world_rank == leader_rank:
            other = torch.empty_like(tensor)
            for src in other_leaders:
                self._recv_tensor(other, src=src, tag=tag, group=self._world_cpu_group)
                torch.minimum(tensor, other, out=tensor)
            for dst in other_leaders:
                self._send_tensor(tensor, dst=dst, tag=tag, group=self._world_cpu_group)
        else:
            self._send_tensor(
                tensor, dst=leader_rank, tag=tag, group=self._world_cpu_group
            )
            self._recv_tensor(
                tensor, src=leader_rank, tag=tag, group=self._world_cpu_group
            )

    def _pp_barrier_p2p(self) -> None:
        leader_rank = self._pp_stage_leader_ranks[0]
        other_leaders = self._pp_stage_leader_ranks[1:]
        tag = self._TAG_PP_BARRIER
        dummy = torch.tensor([1], dtype=torch.int64)
        if self.world_rank == leader_rank:
            for src in other_leaders:
                self._recv_tensor(dummy, src=src, tag=tag, group=self._world_cpu_group)
            for dst in other_leaders:
                self._send_tensor(dummy, dst=dst, tag=tag, group=self._world_cpu_group)
        else:
            self._send_tensor(
                dummy, dst=leader_rank, tag=tag, group=self._world_cpu_group
            )
            self._recv_tensor(
                dummy, src=leader_rank, tag=tag, group=self._world_cpu_group
            )


# ----------------------------------------------------------------------
# libc / eventfd / SCM_RIGHTS shims for the layerwise UDS handshake
# ----------------------------------------------------------------------

try:
    _libc = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:
    _libc = ctypes.CDLL(None, use_errno=True)
if hasattr(_libc, "eventfd"):
    _libc.eventfd.argtypes = [ctypes.c_uint, ctypes.c_int]
    _libc.eventfd.restype = ctypes.c_int
_libc.read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
_libc.read.restype = ctypes.c_ssize_t
_libc.write.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
_libc.write.restype = ctypes.c_ssize_t

EFD_SEMAPHORE = 0x1
EFD_NONBLOCK = 0x800


def eventfd(initval: int = 0, flags: int = 0) -> int:
    if not hasattr(_libc, "eventfd"):
        raise OSError(errno.ENOSYS, "eventfd requires Linux")
    fd = _libc.eventfd(ctypes.c_uint(initval), ctypes.c_int(flags))
    if fd == -1:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def eventfd_write(fd: int, val: int) -> None:
    v = ctypes.c_uint64(val)
    n = _libc.write(fd, ctypes.byref(v), ctypes.sizeof(v))
    if n != ctypes.sizeof(v):
        err = ctypes.get_errno()
        raise OSError(err, f"eventfd write failed: {os.strerror(err)}")


def eventfd_read(fd: int) -> int:
    v = ctypes.c_uint64()
    n = _libc.read(fd, ctypes.byref(v), ctypes.sizeof(v))
    if n != ctypes.sizeof(v):
        err = ctypes.get_errno()
        if err == errno.EAGAIN:
            return 0
        raise OSError(err, f"eventfd read failed: {os.strerror(err)}")
    return v.value


def send_fds(sock: socket.socket, fds: list, extra_data: bytes = b"x") -> None:
    """SCM_RIGHTS-send a list of file descriptors over a UDS socket."""
    fds_packed = struct.pack(f"{len(fds)}i", *fds)
    ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds_packed)]
    sock.sendmsg([extra_data], ancdata)


# ----------------------------------------------------------------------
# Layerwise transfer signaling (eventfd-backed)
# ----------------------------------------------------------------------


class FlexKVLayerLoadingEvent:
    """One per producer slot. Holds ``num_layers`` semaphore eventfds —
    the FlexKV layerwise worker writes 1 to each as the corresponding
    layer's H2D copy completes; the consumer (sglang's
    ``register_layer_transfer_counter`` hook) reads to wait for them."""

    def __init__(self, num_layers: int):
        self._num_layers = num_layers
        self.worker_failure_reader = None
        # Semaphore mode so each read consumes exactly one signal. NONBLOCK
        # lets ``reset_for_new_transfer`` drain leftover counter values
        # without blocking; ``wait`` re-arms the fd to blocking before
        # reading so consumers still get the desired blocking semantics.
        self.load_event_fds: List[int] = [
            eventfd(0, EFD_SEMAPHORE | EFD_NONBLOCK) for _ in range(num_layers)
        ]
        self._finished = True
        self._wait_started = False
        self.wait_remaining: List[int] = [0] * num_layers
        self._source_reuse_quiescent = False
        self._source_reuse_wait_active = False
        self._source_reuse_wait_failed = False

    def _drain(self) -> None:
        """Consume all pending eventfd signals without blocking."""
        import os

        for fd in self.load_event_fds:
            while True:
                try:
                    if not os.read(fd, 8):
                        break
                except BlockingIOError:
                    break
                except OSError:
                    break

    def reset_for_new_transfer(self) -> None:
        """Drain any leftover signals from prior transfers, then arm.

        Without this drain, a previous transfer that wrote N eventfd
        signals but only had N-K reads (e.g. because the attention
        backend skipped a layer's ``get_key_buffer`` call) leaves K
        pending. The next transfer's first ``wait(layer)`` returns
        immediately reading one of those stale signals, even though
        the FlexKV worker hasn't actually finished that layer's H2D
        yet — and forward proceeds with wrong KV data.
        """
        self._drain()
        self._finished = False
        self._wait_started = False
        self.wait_remaining = [0] * self._num_layers
        self._source_reuse_quiescent = False
        self._source_reuse_wait_active = False
        self._source_reuse_wait_failed = False

    def add_transfer(self) -> None:
        """Add one load to the current prefill batch.

        Several requests may restore into the same SGLang prefill batch. They
        share one eventfd set, and the layer hook consumes one signal per load
        before allowing that layer's forward to proceed.
        """
        if self._finished or self._wait_started:
            raise RuntimeError("Cannot add a transfer after layer waits have started")
        self._source_reuse_quiescent = False
        for layer_index in range(self._num_layers):
            self.wait_remaining[layer_index] += 1

    def mark_reusable(self) -> None:
        """Return this slot to the producer ring after transfer quiescence.

        The caller must first ensure that the FlexKV worker can no longer write
        to this event set. This method is used by the connector's flush path
        after it has completely waited for every launched layerwise task.
        """
        self._drain()
        self._finished = True
        self._wait_started = False
        self.wait_remaining = [0] * self._num_layers
        self._source_reuse_quiescent = False
        self._source_reuse_wait_active = False
        self._source_reuse_wait_failed = False

    def pending_transfers(self) -> int:
        """Return the number of signals still expected for every layer."""
        if self._wait_started:
            raise RuntimeError("Layer waits have already started")
        counts = set(self.wait_remaining)
        if len(counts) != 1:
            raise RuntimeError(
                "Layerwise event has inconsistent per-layer transfer counts"
            )
        return self.wait_remaining[0]

    def transfers_quiescent(self) -> bool:
        """Peek completed copy notifications without consuming model fences.

        With one merged operation, readability of every outstanding semaphore
        proves all layer copies have completed. Multiple signals cannot be
        counted non-destructively, so retain the conservative path for them.
        No task, counter, host block or GPU lease is retired by this query.
        """
        import select

        if self._source_reuse_wait_active or self._source_reuse_wait_failed:
            return False
        pending = [(fd, count) for fd, count in zip(self.load_event_fds, self.wait_remaining, strict=False)
                   if count]
        if not pending:
            return True
        if any(count != 1 for _, count in pending):
            return False
        if self._source_reuse_quiescent:
            return True
        try:
            poller = select.poll()
            for fd, _ in pending:
                poller.register(fd, select.POLLIN)
            ready = poller.poll(0)
        except (OSError, ValueError):
            return False
        errors = select.POLLERR | select.POLLHUP | select.POLLNVAL
        if len(ready) != len(pending) or any(
            not flags & select.POLLIN or flags & errors for _, flags in ready
        ):
            return False
        self._source_reuse_quiescent = True
        return True

    def remove_transfer(self) -> None:
        """Undo one pre-launch ``add_transfer`` during coordinated rollback."""
        if self._wait_started:
            raise RuntimeError(
                "Cannot remove a transfer after layer waits have started"
            )
        if self.pending_transfers() <= 0:
            raise RuntimeError("Layerwise event has no transfer to remove")
        self.wait_remaining = [count - 1 for count in self.wait_remaining]

    def wait(
        self,
        layer_index: int,
        count: int = 1,
        timeout_s: Optional[float] = None,
    ) -> None:
        """Block until the FlexKV worker signals layer ``layer_index``.

        The fd was created with EFD_NONBLOCK so reset can drain it. We
        re-introduce the blocking semantics with ``poll`` on a
        NONBLOCK fd: the read after poll is guaranteed to consume one
        signal.
        """
        import os
        import select

        assert 0 <= layer_index < self._num_layers
        assert count > 0
        self._wait_started = True
        fd = self.load_event_fds[layer_index]
        failure = self.worker_failure_reader
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        if failure is not None:
            poller.register(failure, select.POLLIN)
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        for _ in range(count):
            while True:
                timeout = None
                if deadline is not None:
                    timeout = max(0.0, deadline - time.monotonic()) * 1000
                readable = poller.poll(timeout)
                if failure is not None and any(
                    key == failure.fileno() for key, _ in readable
                ):
                    raise RuntimeError("FlexKV layerwise worker failed before KV was ready")
                if not readable:
                    raise TimeoutError(
                        "Timed out waiting for a FlexKV layerwise eventfd signal"
                    )
                try:
                    buf = os.read(fd, 8)
                    if buf:
                        break
                except BlockingIOError:
                    # Spurious wakeup; loop and re-select.
                    continue
        if layer_index == self._num_layers - 1:
            self._finished = True

    def close(self) -> None:
        self.worker_failure_reader = None
        for fd in self.load_event_fds:
            with suppress(Exception):
                os.close(fd)
        self.load_event_fds.clear()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class FlexKVLayerDoneCounter:
    """Triple-buffered slot-based layerwise counter.

    The KV pool calls ``wait_until(layer_id)`` once per layer during forward.
    All restores collected while SGLang builds one prefill batch share a
    producer slot. The layer hook consumes one eventfd signal per submitted
    operation for each layer. The connector coalesces prepared request counts
    to one before submitting a merged operation. Producer rotation happens per
    prefill batch, and the fixed-size ring remains sufficient for large batches.
    """

    def __init__(self, num_layers: int, num_counters: int = 3, world_rank: int = -1):
        self.num_layers = num_layers
        self.num_counters = num_counters
        self.world_rank = world_rank
        timeout_raw = os.environ.get("FLEXKV_LAYERWISE_WAIT_TIMEOUT_S", "240")
        try:
            timeout_s = float(timeout_raw)
        except ValueError:
            logger.warning(
                "[FlexKV] Invalid FLEXKV_LAYERWISE_WAIT_TIMEOUT_S=%r; using 240s",
                timeout_raw,
            )
            timeout_s = 240.0
        self.wait_timeout_s: Optional[float] = timeout_s if timeout_s > 0 else None
        self.events: List[FlexKVLayerLoadingEvent] = [
            FlexKVLayerLoadingEvent(num_layers) for _ in range(num_counters)
        ]
        self.producer_index = -1
        self.consumer_index = -1
        self._forward_counter_id: Optional[int] = None
        self._sealed_batches: Dict[int, tuple[int, ...]] = {}
        self._task_to_producer: Dict[int, int] = {}
        self._consumer_task_ids: List[int] = []

    def register_task(self, task_id: int, producer_id: int) -> None:
        if task_id in self._task_to_producer:
            raise RuntimeError(f"Task {task_id} is already registered")
        self._task_to_producer[task_id] = producer_id

    def expected_transfer_count(
        self, counter_id: int, *, allow_unclaimed_active: bool = False
    ) -> int:
        """Validate a counter selection without mutating local state.

        The sync leader may have just armed a fresh producer event, while
        followers only accept either their current open batch or a reusable
        event.  Returning the next signal count lets the connector detect
        rank-skewed batch boundaries before launching FlexKV.
        """
        if not 0 <= counter_id < self.num_counters:
            raise ValueError(
                f"Invalid counter_id={counter_id}, must be in [0, {self.num_counters})"
            )
        event = self.events[counter_id]
        if self.consumer_index == counter_id:
            if event._finished:
                raise RuntimeError(
                    f"Counter {counter_id} is marked finished but is still the consumer"
                )
            if event._wait_started:
                raise RuntimeError(
                    f"Counter {counter_id} has already started layer waits"
                )
            return event.pending_transfers() + 1

        if self.consumer_index >= 0:
            raise RuntimeError(
                f"Counter {self.consumer_index} is still the active consumer; "
                f"cannot select counter {counter_id}"
            )

        if event._finished:
            return 1

        if event._wait_started:
            raise RuntimeError(f"Counter {counter_id} has already started layer waits")

        if allow_unclaimed_active and self.producer_index == counter_id:
            pending = event.pending_transfers()
            if pending != 0:
                raise RuntimeError(
                    f"Unclaimed counter {counter_id} unexpectedly has {pending} transfers"
                )
            return 1

        raise RuntimeError(f"Counter {counter_id} is still active on a previous batch")

    def register_task_with_explicit_counter_id(
        self, task_id: int, counter_id: int
    ) -> None:
        if counter_id in getattr(self, "_sealed_batches", {}):
            raise RuntimeError("Layerwise counter is still owned by a sealed batch")
        self.expected_transfer_count(counter_id)
        if task_id in self._task_to_producer:
            raise RuntimeError(f"Task {task_id} is already registered")
        event = self.events[counter_id]
        if event._finished:
            event.reset_for_new_transfer()
        self._task_to_producer[task_id] = counter_id

    def update_producer(self) -> int:
        if self.consumer_index >= 0:
            event = self.events[self.consumer_index]
            if not event._finished and not event._wait_started:
                return self.consumer_index

        self.producer_index = (self.producer_index + 1) % self.num_counters
        if self.producer_index in getattr(self, "_sealed_batches", {}):
            raise RuntimeError("Layerwise producer ring is full of unconsumed batches")
        assert self.events[
            self.producer_index
        ]._finished, "Producer event should be finished before reuse"
        self.events[self.producer_index].reset_for_new_transfer()
        return self.producer_index

    def set_consumer(self, task_id: int) -> None:
        if task_id < 0:
            return
        producer_id = self._task_to_producer.pop(task_id, None)
        if producer_id is None:
            return
        if self.consumer_index < 0:
            self.consumer_index = producer_id
        elif self.consumer_index != producer_id:
            raise RuntimeError(
                "FlexKV restores from different producer slots cannot share "
                "one prefill batch"
            )
        self.events[producer_id].add_transfer()
        self._consumer_task_ids.append(task_id)

    def rollback_prepared_transfer(
        self, task_id: int, producer_id: int, *, transfer_added: bool
    ) -> None:
        """Undo local counter state when an all-rank preflight fails."""
        if not 0 <= producer_id < self.num_counters:
            raise ValueError(
                f"Invalid producer_id={producer_id}, must be in "
                f"[0, {self.num_counters})"
            )
        self._task_to_producer.pop(task_id, None)
        event = self.events[producer_id]
        if transfer_added:
            event.remove_transfer()
            try:
                self._consumer_task_ids.remove(task_id)
            except ValueError as exc:
                raise RuntimeError(
                    f"Task {task_id} is missing from the active consumer batch"
                ) from exc

        if not event._wait_started and event.pending_transfers() == 0:
            if self.consumer_index == producer_id:
                self.consumer_index = -1
            event.mark_reusable()

    def validate_prepared_batch(self, task_ids: List[int], producer_id: int) -> None:
        """Require one complete, unlaunched consumer batch before coalescing."""
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise RuntimeError("A layerwise batch needs distinct prepared tasks")
        if self.consumer_index != producer_id:
            raise RuntimeError("Layerwise batch is not the active consumer")
        if self._consumer_task_ids != task_ids:
            raise RuntimeError("Layerwise batch does not cover all prepared transfers")
        if self.events[producer_id].pending_transfers() != len(task_ids):
            raise RuntimeError("Layerwise batch transfer count differs from its members")

    def coalesce_prepared_batch(self, task_ids: List[int], producer_id: int) -> None:
        """One merged LAYERWISE op emits one signal per layer, not per child.

        The connector must complete all-rank preflight first, and no member
        may have been submitted to a transfer worker yet.
        """
        self.validate_prepared_batch(task_ids, producer_id)
        self.events[producer_id].wait_remaining = [1] * self.num_layers

    def rollback_coalesced_batch(self, task_ids: List[int], producer_id: int) -> None:
        """Undo a coalesced pre-launch batch after a confirmed pre-dispatch failure."""
        if not 0 <= producer_id < self.num_counters:
            raise ValueError(
                f"Invalid producer_id={producer_id}, must be in "
                f"[0, {self.num_counters})"
            )
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise RuntimeError("A layerwise batch needs distinct prepared tasks")
        if self.consumer_index != producer_id:
            raise RuntimeError("Layerwise batch is not the active consumer")
        if self._consumer_task_ids != task_ids:
            raise RuntimeError("Layerwise batch does not cover all prepared transfers")
        event = self.events[producer_id]
        if event._wait_started:
            raise RuntimeError("Cannot roll back a layerwise batch after waits started")
        if event.pending_transfers() != 1:
            raise RuntimeError(
                "Coalesced layerwise batch must have pending_transfers == 1"
            )
        for task_id in task_ids:
            self._task_to_producer.pop(task_id, None)
        self._consumer_task_ids.clear()
        self.consumer_index = -1
        event.mark_reusable()

    def abort_unregistered_selection(self, producer_id: int) -> None:
        """Release a freshly selected leader counter before registration."""
        if not 0 <= producer_id < self.num_counters:
            raise ValueError(
                f"Invalid producer_id={producer_id}, must be in "
                f"[0, {self.num_counters})"
            )
        event = self.events[producer_id]
        if self.consumer_index == producer_id or event._wait_started:
            raise RuntimeError(f"Counter {producer_id} is already being consumed")
        if event.pending_transfers() != 0:
            raise RuntimeError(
                f"Counter {producer_id} already has registered transfers"
            )
        event.mark_reusable()

    def seal_producer(self) -> int:
        """Detach the assembled batch so another producer can use its own eventfds."""
        counter_id = self.consumer_index
        if counter_id < 0:
            return -1
        if self.events[counter_id]._wait_started:
            raise RuntimeError("Cannot seal a layerwise batch after the forward has started")
        self._sealed_batches[counter_id] = tuple(self._consumer_task_ids)
        self.consumer_index = -1
        self._consumer_task_ids.clear()
        return counter_id

    def wait_sealed_layer(self, counter_id: int, layer: int) -> None:
        """Fence a checkpoint that the scheduler can read before consumer activation."""
        if counter_id not in self._sealed_batches or not 0 <= layer < self.num_layers:
            raise ValueError("Invalid sealed batch layer")
        event = self.events[counter_id]
        remaining = event.wait_remaining[layer]
        if remaining:
            try:
                event.wait(layer, remaining, timeout_s=self.wait_timeout_s)
            except BaseException:
                event._source_reuse_wait_failed = True
                raise
            event.wait_remaining[layer] = 0

    def activate_consumer(self, counter_id: int) -> None:
        """Select the eventfds for the batch entering the model forward."""
        previous = self._forward_counter_id
        if previous is not None and previous >= 0 and previous != counter_id:
            # A backend can omit a pool read for the final layer. The preceding
            # forward has returned, but pending notifications must drain before
            # another transfer can reuse these eventfds.
            for layer in range(self.num_layers):
                self.wait_sealed_layer(previous, layer)
            self.events[previous].mark_reusable()
            self._sealed_batches.pop(previous)
        if counter_id != -1 and counter_id not in self._sealed_batches:
            raise ValueError(f"Layerwise counter {counter_id} has no sealed batch")
        self._forward_counter_id = counter_id

    def wait_until(self, threshold: int) -> None:
        # Existing adapters start immediately after set_consumer. An adapter
        # with a seal hook selects its forward independently from assembly.
        forward = getattr(self, "_forward_counter_id", None)
        counter_id = self.consumer_index if forward is None else forward
        if counter_id < 0:
            return
        event = self.events[counter_id]
        if getattr(event, "_source_reuse_wait_failed", False):
            raise RuntimeError("A previous FlexKV layerwise wait failed on this counter")
        wait_count = event.wait_remaining[threshold]
        if wait_count <= 0:
            return
        tracking = hasattr(event, "_source_reuse_wait_active")
        if tracking:
            event._source_reuse_wait_active = True
        try:
            event.wait(
                threshold,
                wait_count,
                timeout_s=getattr(self, "wait_timeout_s", None),
            )
        except TimeoutError as exc:
            if tracking:
                event._source_reuse_wait_failed = True
            task_ids = list(self._sealed_batches[counter_id] if forward is not None else self._consumer_task_ids)
            rank = getattr(self, "world_rank", -1)
            timeout_s = getattr(self, "wait_timeout_s", None)
            logger.error(
                "[ERROR][FlexKV-SGLang] operation=load act=wait "
                "status=timeout direction=H2D flexkv_task_ids=%s "
                "mode=layerwise rank=%d counter_id=%d layer=%d "
                "wait_count=%d timeout=%s",
                task_ids,
                rank,
                counter_id,
                threshold,
                wait_count,
                "-" if timeout_s is None else f"{timeout_s}s",
            )
            raise TimeoutError(
                "FlexKV layerwise wait timed out: "
                f"rank={rank}, task_ids={task_ids}, counter_id={counter_id}, "
                f"layer={threshold}, wait_count={wait_count}"
            ) from exc
        except BaseException:
            if tracking:
                event._source_reuse_wait_failed = True
            raise
        finally:
            if tracking:
                event._source_reuse_wait_active = False
        event.wait_remaining[threshold] = 0
        if threshold == self.num_layers - 1:
            if forward is None:
                self.consumer_index = -1
                self._consumer_task_ids.clear()
            else:
                self._sealed_batches.pop(counter_id)
                self._forward_counter_id = -1

    def can_reuse_dequant_source(self) -> bool:
        """Prove copy quiescence while preserving every ordinary layer wait."""
        for event in self.events:
            query = getattr(event, "transfers_quiescent", None)
            if not callable(query) or query() is not True:
                return False
        return True

    def reset(self) -> None:
        # FlexKVConnector.reset() completely waits for every launched transfer
        # before calling this method, so no worker can signal these eventfds
        # after they are drained and returned to the producer ring.
        for event in self.events:
            event.mark_reusable()
        self.producer_index = -1
        self.consumer_index = -1
        self._forward_counter_id = None
        getattr(self, "_sealed_batches", {}).clear()
        self._task_to_producer.clear()
        self._consumer_task_ids.clear()

    def __del__(self) -> None:
        try:
            for event in self.events:
                event.close()
            self.events.clear()
        except Exception:
            pass
