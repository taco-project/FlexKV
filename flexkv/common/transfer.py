import threading
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import ClassVar, List, Set, Dict, Callable, Tuple, Optional

import numpy as np

from flexkv.common.pool import PoolId
from flexkv.common.debug import flexkv_logger


@dataclass(frozen=True)
class WorkerKey:
    """Immutable, hashable key that uniquely identifies a worker by
    ``(dp_client_id, pp_rank)``."""
    dp_client_id: int = 0
    pp_rank: int = 0


@dataclass(frozen=True)
class CompletedOp:
    graph_id: int
    op_id: int
    # Transfer metrics fields (populated when op completes, for post-completion metrics)
    transfer_type: Optional[str] = None
    num_blocks: int = 0
    num_bytes: int = 0
    # Per-block completion status for backends that can partially succeed.
    # ``None`` preserves the all-or-nothing contract of existing workers.
    block_results: Optional[Tuple[bool, ...]] = None
    # True on the graph-level message that reports the graph terminated because
    # one of its ops failed. Defaults False so the message stays pickle- and
    # constructor-compatible with existing producers/consumers.
    failed: bool = False
    native_bw_bps: float = 0.0
    # The read returned at least one cache miss without a transport error.
    clean_cache_miss: bool = False

    def is_graph_completed(self) -> bool:
        return self.op_id == -1 and not self.failed

    def is_graph_failed(self) -> bool:
        return self.op_id == -1 and self.failed

    def slice_blocks(self, offset: int, count: int) -> 'CompletedOp':
        """Return this completion restricted to one pre-merge op span."""
        if self.block_results is None:
            return self
        end = offset + count
        if offset < 0 or count < 0 or end > len(self.block_results):
            raise ValueError(
                f"Invalid completion slice [{offset}:{end}] for "
                f"{len(self.block_results)} block results")
        return replace(
            self,
            num_blocks=count,
            block_results=self.block_results[offset:end],
        )

    def to_tuple(self) -> Tuple[int, int]:
        return (self.graph_id, self.op_id)

    @classmethod
    def from_tuple(cls, data: Tuple[int, int]) -> 'CompletedOp':
        return cls(graph_id=data[0], op_id=data[1])

    @classmethod
    def completed_graph(cls, graph_id: int) -> 'CompletedOp':
        return cls(graph_id=graph_id, op_id=-1)

    @classmethod
    def failed_graph(cls, graph_id: int) -> 'CompletedOp':
        return cls(graph_id=graph_id, op_id=-1, failed=True)


@dataclass(frozen=True)
class CompletionAwareCallback:
    """Opt-in wrapper for callbacks that consume a ``CompletedOp`` result."""

    callback: Callable[[Optional[CompletedOp]], None]

    def __call__(self, completed_op: Optional[CompletedOp] = None) -> None:
        self.callback(completed_op)


def invoke_op_callback(callback: Callable,
                       completed_op: Optional[CompletedOp] = None) -> None:
    """Invoke old zero-argument callbacks and result-aware callbacks uniformly."""
    if isinstance(callback, CompletionAwareCallback):
        callback(completed_op)
    else:
        callback()


class DeviceType(IntEnum):
    CPU = 0
    GPU = 1
    SSD = 2
    REMOTE = 3
    PEERCPU = 4
    PEERSSD = 5

class TransferType(Enum):
    H2D    = "H2D"
    D2H    = "D2H"
    DISK2H = "DISK2H"
    H2DISK = "H2DISK"
    DISK2D = "DISK2D"
    D2DISK = "D2DISK"
    REMOTE2H = "REMOTE2H"
    H2REMOTE = "H2REMOTE"
    PEERH2H = "PEERH2H"
    H2PEERH = "H2PEERH"
    PEERSSD2H = "PEERSSD2H"
    H2PEERSSD = "H2PEERSSD"

    # if we need to return a results when trasnfer op 1 and op 2 are completed
    # we can add a virtual transfer op 3 that depends on op 1 and op 2
    # so that the op 3 will not be executed actually, but can indicate the completion of
    # a group of transfer ops
    VIRTUAL = "Virtual"
    LAYERWISE = "LAYERWISE"

# class DistType(Enum):
#     DISTH = "DISTH"
#     DISTSSD = "DISTSSD"

class PartitionBlockType(Enum):
    ROUND_ROBIN = 0
    SEQUENTIAL = 1

class TransferOpStatus(Enum):
    PENDING = 0
    RUNNING = 1
    COMPLETED = 2

@dataclass
class TransferOp:
    _next_op_id: ClassVar[int] = 0
    _lock: ClassVar[threading.Lock] = threading.Lock()

    op_id: int = field(init=False)
    graph_id: int
    transfer_type: TransferType
    src_block_ids: np.ndarray
    dst_block_ids: np.ndarray
    # src_block_node_ids: Optional[np.ndarray] = None
    # this will change dynamically as transfer ops executed
    predecessors: Set[int] = field(default_factory=set)
    # this will keep the full info
    successors: Set[int] = field(default_factory=set)
    status: TransferOpStatus = TransferOpStatus.PENDING
    dp_client_id: int = 0
    # used for get block ids inner worker process
    src_slot_id: int = -1
    dst_slot_id: int = -1
    valid_block_num: int = 0
    remote_node_ids: Optional[np.ndarray] = None
    # used for distributed cpu and ssd
    src_block_node_ids: Optional[np.ndarray] = None
    pending_count: int = 0
    native_bw_bps: float = field(default=0.0, init=False)
    # ---- SWA (Sliding Window Attention) routing -------------------------------
    # When True, this op moves SWA KV (an independent GPU/CPU/SSD/REMOTE pool with
    # its own slot-id space), so the transfer engine routes it to the dedicated
    # SWA worker (_swa_worker_map) instead of the main-KV worker. The op reuses the
    # standard transfer_type (D2H/H2D/DISK2H/H2DISK/REMOTE2H/H2REMOTE); src/dst
    # block ids are SWA-pool slot ids, NOT full-KV block ids.
    is_swa: bool = False
    # Block content hashes for mooncake-store key-based addressing (main KV).
    mooncake_store_block_hashes: Optional[np.ndarray] = None
    # Tail-hash list for SWA mooncake REMOTE2H/H2REMOTE (one entry per SWA slot).
    mooncake_store_swa_block_hashes: Optional[List[str]] = None
    # Filled by the scheduler as partial-capable worker completions arrive.
    block_results: Optional[Tuple[bool, ...]] = field(default=None, init=False)
    clean_cache_miss: bool = field(default=False, init=False)

    pool_id: PoolId = PoolId.FULL_KV
    mamba_draft_range: Optional[Tuple[int, int, int]] = None
    mamba_draft_only_slot: Optional[int] = None
    mamba_draft_pages: Optional[np.ndarray] = None
    pp_gpu_block_ids: Optional[Dict[int, np.ndarray]] = None
    target_pp_rank: Optional[int] = None
    gpu_bind_offset: Optional[int] = None
    src_is_staged: bool = False
    layer_id: int = 0
    layer_granularity: int = -1

    def __post_init__(self) -> None:
        self.pool_id = PoolId(self.pool_id)
        if self.is_swa and self.pool_id == PoolId.MAMBA:
            raise ValueError("conflicting SWA and Mamba pool selectors")
        if self.is_swa:
            self.pool_id = PoolId.SWA
        self.is_swa = self.pool_id == PoolId.SWA
        if self.transfer_type != TransferType.VIRTUAL and \
            self.src_block_ids.size != self.dst_block_ids.size:
            raise ValueError(f"src_block_ids and dst_block_ids must have the same number of physical blocks, but got "
                             f"src_block_ids.size={self.src_block_ids.size}, "
                             f"dst_block_ids.size={self.dst_block_ids.size}")
        with TransferOp._lock:
            self.op_id = TransferOp._next_op_id
            TransferOp._next_op_id += 1
        assert self.src_block_ids.dtype == np.int64
        assert self.dst_block_ids.dtype == np.int64
        self.valid_block_num = self.src_block_ids.size

@dataclass
class LayerwiseTransferOp(TransferOp):

    src_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    dst_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    src_block_ids_disk2h: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    dst_block_ids_disk2h: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    # SWA fields
    swa_src_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    swa_dst_block_ids_h2d: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    swa_src_block_ids_disk2h: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    swa_dst_block_ids_disk2h: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    counter_id: int = 0  # Counter set index for triple buffering eventfd notification

    def __init__(self,
                graph_id: int,
                src_block_ids_h2d: np.ndarray,
                dst_block_ids_h2d: np.ndarray,
                src_block_ids_disk2h: Optional[np.ndarray] = None,
                dst_block_ids_disk2h: Optional[np.ndarray] = None,
                swa_src_block_ids_h2d: Optional[np.ndarray] = None,
                swa_dst_block_ids_h2d: Optional[np.ndarray] = None,
                swa_src_block_ids_disk2h: Optional[np.ndarray] = None,
                swa_dst_block_ids_disk2h: Optional[np.ndarray] = None,
                dp_client_id: int = 0,
                counter_id: int = 0,
                mamba_src_block_ids_h2d: Optional[np.ndarray] = None,
                mamba_dst_block_ids_h2d: Optional[np.ndarray] = None,
                target_pp_rank: Optional[int] = None) -> None:
        self.src_block_ids_h2d = src_block_ids_h2d
        self.dst_block_ids_h2d = dst_block_ids_h2d
        self.src_block_ids_disk2h = (src_block_ids_disk2h if src_block_ids_disk2h is not None
                                    else np.empty(0, dtype=np.int64))
        self.dst_block_ids_disk2h = (dst_block_ids_disk2h if dst_block_ids_disk2h is not None
                                    else np.empty(0, dtype=np.int64))
        # SWA ids default to empty arrays so callers that only need the main-KV
        # path can omit them and __post_init__ assertions still hold (.size on None
        # would AttributeError). Empty SWA arrays drive the cpp fused layer loop
        # to skip the SWA branch entirely (has_swa=False at submit time).
        _empty = lambda: np.array([], dtype=np.int64)
        self.swa_src_block_ids_h2d = swa_src_block_ids_h2d if swa_src_block_ids_h2d is not None else _empty()
        self.swa_dst_block_ids_h2d = swa_dst_block_ids_h2d if swa_dst_block_ids_h2d is not None else _empty()
        self.swa_src_block_ids_disk2h = swa_src_block_ids_disk2h if swa_src_block_ids_disk2h is not None else _empty()
        self.swa_dst_block_ids_disk2h = swa_dst_block_ids_disk2h if swa_dst_block_ids_disk2h is not None else _empty()
        self.mamba_src_block_ids_h2d = mamba_src_block_ids_h2d if mamba_src_block_ids_h2d is not None else _empty()
        self.mamba_dst_block_ids_h2d = mamba_dst_block_ids_h2d if mamba_dst_block_ids_h2d is not None else _empty()
        if (self.mamba_src_block_ids_h2d.shape != self.mamba_dst_block_ids_h2d.shape
                or self.mamba_src_block_ids_h2d.ndim != 1
                or self.mamba_src_block_ids_h2d.dtype != np.int64
                or self.mamba_dst_block_ids_h2d.dtype != np.int64):
            raise ValueError("Mamba layerwise IDs must be matching 1D int64 arrays")
        if self.mamba_src_block_ids_h2d.size and self.swa_src_block_ids_h2d.size:
            raise ValueError("SWA + Mamba transfer is not supported")
        self.counter_id = counter_id

        super().__init__(
            graph_id=graph_id,
            transfer_type=TransferType.LAYERWISE,
            src_block_ids=np.array([], dtype=np.int64),
            dst_block_ids=np.array([], dtype=np.int64),
            dp_client_id=dp_client_id,
            target_pp_rank=target_pp_rank,
        )

    def __post_init__(self) -> None:
        super().__post_init__()

        assert self.src_block_ids_h2d.size == self.dst_block_ids_h2d.size
        assert self.src_block_ids_disk2h.size == self.dst_block_ids_disk2h.size
        assert self.swa_src_block_ids_h2d.size == self.swa_dst_block_ids_h2d.size
        assert self.swa_src_block_ids_disk2h.size == self.swa_dst_block_ids_disk2h.size

        assert self.src_block_ids_h2d.dtype == np.int64
        assert self.dst_block_ids_h2d.dtype == np.int64
        assert self.src_block_ids_disk2h.dtype == np.int64
        assert self.dst_block_ids_disk2h.dtype == np.int64
        assert self.swa_src_block_ids_h2d.dtype == np.int64
        assert self.swa_dst_block_ids_h2d.dtype == np.int64
        assert self.swa_src_block_ids_disk2h.dtype == np.int64
        assert self.swa_dst_block_ids_disk2h.dtype == np.int64


class TransferOpGraph:
    _next_graph_id = 0
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.graph_id = self._get_graph_id()
        self._op_map: Dict[int, TransferOp] = {}
        self._ready_ops: Set[int] = set()
        self._trigger_ops: Set[int] = set()
        self._gpu_transfer_op_id: List[int] = []
        # SWA GPU-transfer ops (is_swa=True, GPU on one side). Bound LATE via
        # set_swa_gpu_blocks() from the request's SWA-pool slot_mapping, exactly
        # as _gpu_transfer_op_id is bound from the full-KV slot_mapping. Kept in a
        # SEPARATE list because SWA lives in its own GPU pool / slot-id space and
        # must never be rebound with full-KV block ids (see add_transfer_op).
        self._swa_gpu_transfer_op_id: List[int] = []
        self._source_gpu_ops: Dict[int, Tuple[int, int]] = {}

    @classmethod
    def _get_graph_id(cls) -> int:
        with cls._lock:
            graph_id = cls._next_graph_id
            cls._next_graph_id += 1
            return graph_id

    def set_graph_id(self, graph_id: int) -> None:
        self.graph_id = graph_id

    @classmethod
    def create_empty_graph(cls) -> "TransferOpGraph":
        return cls()

    def add_virtual_op(self, op: TransferOp, need_trigger: bool = False) -> None:
        op.graph_id = self.graph_id
        op.transfer_type = TransferType.VIRTUAL
        self._op_map[op.op_id] = op
        if need_trigger:
            self._trigger_ops.add(op.op_id)
        else:
            self._ready_ops.add(op.op_id)

    def trigger_op(self, op_id: int) -> None:
        self._trigger_ops.remove(op_id)
        self._ready_ops.discard(op_id)
        self.mark_completed(op_id)

    def add_transfer_op(self, op: TransferOp) -> None:
        op.graph_id = self.graph_id
        self._op_map[op.op_id] = op
        if op.transfer_type in (TransferType.H2D, TransferType.D2H,
                                TransferType.D2DISK, TransferType.DISK2D):
            self._gpu_transfer_op_id.append(op.op_id)
            if op.is_swa:
                self._swa_gpu_transfer_op_id.append(op.op_id)
        self._ready_ops.add(op.op_id)

    def add_dependency(self, successor_op_id: int, predecessor_op_id: int) -> None:
        """successor_op_id depends on predecessor_op_id"""
        assert successor_op_id in self._op_map and predecessor_op_id in self._op_map
        self._op_map[successor_op_id].predecessors.add(predecessor_op_id)
        self._op_map[predecessor_op_id].successors.add(successor_op_id)
        self._ready_ops.discard(successor_op_id)

    def mark_completed(self, op_id: int) -> None:
        """mark an op as completed"""
        if op_id in self._op_map:
            assert self._op_map[op_id].status == TransferOpStatus.RUNNING
            self._op_map[op_id].status = TransferOpStatus.COMPLETED
            my_successors = self._op_map[op_id].successors
            for successor_id in my_successors:
                self._op_map[successor_id].predecessors.remove(op_id)

    def take_ready_ops(self) -> List[int]:
        """get a list of op ids that are ready to execute"""
        ready_ops = []
        to_remove = []
        to_add = []
        for op_id in self._ready_ops:
            op = self._op_map[op_id]
            if op.status == TransferOpStatus.COMPLETED:
                to_remove.append(op_id)
                for successor_id in op.successors:
                    if (self._op_map[successor_id].status == TransferOpStatus.PENDING and
                        len(self._op_map[successor_id].predecessors) == 0):
                        ready_ops.append(successor_id)
                        self._op_map[successor_id].status = TransferOpStatus.RUNNING
                        to_add.append(successor_id)
            elif op.status == TransferOpStatus.PENDING: # not supposed to happen now
                ready_ops.append(op_id)
                self._op_map[op_id].status = TransferOpStatus.RUNNING
                to_add.append(op_id)

        self._ready_ops.difference_update(to_remove)
        self._ready_ops.update(to_add)
        return ready_ops

    def all_transfer_ops_completed(self) -> bool:
        """check if all transfer ops are completed"""
        return all(op.status == TransferOpStatus.COMPLETED
                   for op in self._op_map.values())

    def set_gpu_blocks(self,
                       gpu_blocks: np.ndarray,
                       swa_gpu_blocks: Optional[np.ndarray] = None,
                       mamba_gpu_slots: Optional[np.ndarray] = None,
                       pp_gpu_blocks: Optional[Dict[int, np.ndarray]] = None,
                       pp_mamba_gpu_slots: Optional[Dict[int, np.ndarray]] = None,
                       mamba_draft_gpu_blocks: Optional[np.ndarray] = None) -> None:
        """Bind Full KV and, when supplied, the independent SWA mapping."""
        if swa_gpu_blocks is not None:
            self.set_swa_gpu_blocks(swa_gpu_blocks)
        has_mamba = any(self._op_map[i].pool_id == PoolId.MAMBA for i in self._gpu_transfer_op_id)
        if not has_mamba and pp_gpu_blocks is None:
            self.set_full_gpu_blocks(gpu_blocks)
            return
        if has_mamba and mamba_gpu_slots is not None:
            count = sum((op.src_block_ids.size if field == "dst_block_ids" else op.dst_block_ids.size)
                        for op, field, _ in self.gpu_block_spans() if op.pool_id == PoolId.MAMBA)
            for mapping in [mamba_gpu_slots, *(pp_mamba_gpu_slots or {}).values()]:
                if mapping.shape != (count,) or mapping.dtype != np.int64 or np.any(mapping < 0):
                    raise ValueError(f"Expected {count} non-negative int64 Mamba GPU slots")
        for op, operand, span in self.gpu_block_spans():
            if op.pool_id == PoolId.SWA:
                continue
            count = op.src_block_ids.size if operand == "dst_block_ids" else op.dst_block_ids.size
            is_mamba = op.pool_id == PoolId.MAMBA
            ids = mamba_gpu_slots if is_mamba else gpu_blocks
            if is_mamba and op.mamba_draft_range is not None:
                offset, ordinal, n = op.mamba_draft_range
                cpu_slots = (np.array([op.mamba_draft_only_slot], dtype=np.int64)
                             if op.mamba_draft_only_slot is not None else
                             op.src_block_ids if op.transfer_type == TransferType.H2D else op.dst_block_ids)
                if (mamba_draft_gpu_blocks is None or cpu_slots.size != 1
                        or mamba_draft_gpu_blocks.ndim != 1 or mamba_draft_gpu_blocks.dtype != np.int64
                        or min(offset, ordinal, n) < 0 or offset + n > mamba_draft_gpu_blocks.size
                        or ((op.transfer_type == TransferType.D2H or op.mamba_draft_only_slot is not None)
                            and offset + n != mamba_draft_gpu_blocks.size)):
                    raise ValueError("Mamba draft transfer needs its checkpoint's Full GPU page mapping")
                gpu_ids = mamba_draft_gpu_blocks[offset:offset + n]
                if np.any(gpu_ids < 0):
                    raise ValueError("Mamba draft GPU pages must be non-negative")
                pages = np.empty((n, 3), dtype=np.int64)
                pages[:, 0] = cpu_slots[0]
                pages[:, 1] = np.arange(ordinal, ordinal + n)
                pages[:, 2] = gpu_ids
                op.mamba_draft_pages = pages
                if op.mamba_draft_only_slot is not None:
                    continue
            if ids is None:
                raise ValueError("Mamba transfer requires explicit GPU state slot ids")
            stages = pp_mamba_gpu_slots if is_mamba else pp_gpu_blocks
            setattr(op, operand, self._select_gpu_ids(ids, span, count))
            op.pp_gpu_block_ids = ({rank: self._select_gpu_ids(values, span, count) for rank, values in stages.items()}
                                   if stages is not None else None)

    @staticmethod
    def _select_gpu_ids(mapping, span, count):
        selected = mapping[span]
        if selected.shape != (count,) or selected.dtype != np.int64 or np.any(selected < 0):
            raise ValueError(f"Invalid GPU binding for {count} blocks")
        return selected

    @property
    def has_swa_gpu_ops(self) -> bool:
        return bool(self._swa_gpu_transfer_op_id)

    def gpu_block_spans(self):
        """Yield each GPU operand and its slice of a task's FULL or SWA pages."""
        swa_offset = 0
        mamba_offset = 0
        for op_id in self._gpu_transfer_op_id:
            op = self._op_map[op_id]
            gpu_is_dst = op.transfer_type.name.endswith("2D")
            count = op.src_block_ids.size if gpu_is_dst else op.dst_block_ids.size
            field = "dst_block_ids" if gpu_is_dst else "src_block_ids"
            if op.is_swa:
                span = slice(swa_offset, swa_offset + count)
                swa_offset += count
            elif op.pool_id == PoolId.MAMBA:
                span = slice(mamba_offset, mamba_offset + count)
                mamba_offset += count
            elif op.gpu_bind_offset is not None:
                span = slice(op.gpu_bind_offset, op.gpu_bind_offset + count)
            elif count and op.transfer_type in (TransferType.DISK2D, TransferType.D2DISK):
                span = slice(-count, None)
            else:
                span = slice(0, count)
            yield op, field, span

    def set_full_gpu_blocks(self, gpu_blocks: np.ndarray) -> None:
        """Rebind Full KV on a remote PP stage with SWA IDs already bound."""
        for op, operand, span in self.gpu_block_spans():
            if op.pool_id != PoolId.FULL_KV:
                continue
            setattr(op, operand, gpu_blocks[span])
            if op.src_block_ids.size != op.dst_block_ids.size:
                raise ValueError("Full KV mapping does not cover every block in the transfer")

    def clear_gpu_blocks(self) -> None:
        """Clear GPU block_ids from the graph.
        """
        for op_id in self._gpu_transfer_op_id:
            op = self._op_map[op_id]
            if op.pool_id != PoolId.FULL_KV:
                continue
            # Replace with empty arrays; set_gpu_blocks() will fill them later
            if op.src_block_ids.size > 0:
                op.src_block_ids = np.array([], dtype=op.src_block_ids.dtype)
            if op.dst_block_ids.size > 0:
                op.dst_block_ids = np.array([], dtype=op.dst_block_ids.dtype)

    def set_swa_gpu_blocks(self, swa_gpu_blocks: Optional[np.ndarray]) -> None:
        """Bind the GPU-side SWA-pool slot ids for every SWA GPU-transfer op.

        Mirror of :meth:`set_gpu_blocks` for the SWA channel: for an SWA ``H2D``
        the GPU pool is the destination, for an SWA ``D2H`` it is the source.
        ``swa_gpu_blocks`` are SWA-pool slot ids (already converted from the
        connector's swa_slot_mapping). The CPU/SSD/REMOTE side of each SWA op was
        set at build time (node-mounted radix slot) and is left untouched."""
        if swa_gpu_blocks is None:
            raise ValueError("SWA GPU blocks are required for this graph")
        if not self.has_swa_gpu_ops:
            return
        bindings = []
        offset = 0
        for op_id in self._swa_gpu_transfer_op_id:
            op = self._op_map[op_id]
            gpu_is_dst = op.transfer_type.name.endswith("2D")
            count = op.src_block_ids.size if gpu_is_dst else op.dst_block_ids.size
            bindings.append((op, gpu_is_dst, offset, offset + count))
            offset += count
        if offset != swa_gpu_blocks.size:
            raise ValueError(
                f"SWA GPU block count mismatch: expected {offset}, got {swa_gpu_blocks.size}"
            )
        for op, gpu_is_dst, start, end in bindings:
            if gpu_is_dst:
                op.dst_block_ids = swa_gpu_blocks[start:end]
            else:
                op.src_block_ids = swa_gpu_blocks[start:end]

    def clear_swa_gpu_blocks(self) -> None:
        """Clear the GPU-side SWA slot ids (mirror of clear_gpu_blocks for SWA)."""
        for op_id in self._swa_gpu_transfer_op_id:
            op = self._op_map[op_id]
            if op.transfer_type.name.endswith("2D"):
                if op.dst_block_ids.size > 0:
                    op.dst_block_ids = np.array([], dtype=op.dst_block_ids.dtype)
            else:
                if op.src_block_ids.size > 0:
                    op.src_block_ids = np.array([], dtype=op.src_block_ids.dtype)

    @property
    def num_ops(self) -> int:
        return len(self._op_map)

    def visualize(self) -> str:
        """
        Visualize the transfer op graph in a readable format.
        Returns a string representation of the graph.
        """
        lines = []
        lines.append(f"╔{'═' * 70}╗")
        lines.append(f"║ TransferOpGraph (graph_id={self.graph_id}, num_ops={self.num_ops})".ljust(71) + "║")
        lines.append(f"╠{'═' * 70}╣")

        if not self._op_map:
            lines.append("║ (empty graph)".ljust(71) + "║")
            lines.append(f"╚{'═' * 70}╝")
            return "\n".join(lines)

        # Sort ops by op_id for consistent display
        sorted_ops = sorted(self._op_map.values(), key=lambda op: op.op_id)

        for i, op in enumerate(sorted_ops):
            # Op header
            status_symbol = {"PENDING": "○", "RUNNING": "◐", "COMPLETED": "●"}.get(op.status.name, "?")
            lines.append(f"║ [{status_symbol}] Op {op.op_id}: {op.transfer_type.value}".ljust(71) + "║")

            # Dependencies
            if op.predecessors:
                pred_str = ", ".join(str(p) for p in sorted(op.predecessors))
                lines.append(f"║     ├─ predecessors: [{pred_str}]".ljust(71) + "║")
            else:
                lines.append("║     ├─ predecessors: (none - ready)".ljust(71) + "║")

            if op.successors:
                succ_str = ", ".join(str(s) for s in sorted(op.successors))
                lines.append(f"║     ├─ successors:   [{succ_str}]".ljust(71) + "║")

            # Block info (truncate if too long)
            if op.transfer_type != TransferType.VIRTUAL:
                src_size = op.src_block_ids.size
                dst_size = op.dst_block_ids.size

                # Show first few and last few block ids
                def format_blocks(block_ids, max_show=4):
                    if block_ids.size == 0:
                        return "[]"
                    elif block_ids.size <= max_show * 2:
                        return str(block_ids.tolist())
                    else:
                        first = block_ids[:max_show].tolist()
                        last = block_ids[-max_show:].tolist()
                        # Avoid list[:-1]/list[-1]: Cython wraparound=False.
                        return (
                            f"{first[: len(first) - 1]}...{last[len(last) - 1]}] "
                            f"(n={block_ids.size})"
                        )

                src_str = format_blocks(op.src_block_ids)
                dst_str = format_blocks(op.dst_block_ids)
                lines.append(f"║     ├─ src_blocks:   {src_str}".ljust(71) + "║")
                lines.append(f"║     ├─ dst_blocks:   {dst_str}".ljust(71) + "║")
                lines.append(f"║     └─ dp_client_id={op.dp_client_id}".ljust(71) + "║")
            else:
                lines.append("║     └─ (VIRTUAL - no blocks)".ljust(71) + "║")

            # Separator between ops
            if i < len(sorted_ops) - 1:
                lines.append(f"║{'-' * 70}║")

        # Show ready ops
        lines.append(f"╠{'═' * 70}╣")
        ready_str = ", ".join(str(op_id) for op_id in sorted(self._ready_ops)) if self._ready_ops else "(none)"
        lines.append(f"║ Ready ops: [{ready_str}]".ljust(71) + "║")

        if self._trigger_ops:
            trigger_str = ", ".join(str(op_id) for op_id in sorted(self._trigger_ops))
            lines.append(f"║ Trigger ops: [{trigger_str}]".ljust(71) + "║")

        lines.append(f"╚{'═' * 70}╝")

        result = "\n".join(lines)
        print(result)
        return result

# (op id, GPU operand) -> the corresponding slices of each task's local mapping.
RemoteGpuBindings = Dict[Tuple[int, str], List[Tuple[int, bool | PoolId, slice]]]


def remote_gpu_bindings(
    graph: TransferOpGraph, task_graphs: List[Tuple[int, TransferOpGraph]]
) -> RemoteGpuBindings:
    """Describe how to bind a remote graph using the original task IDs."""
    def binding(task_id, op, span):
        # Keep the established boolean wire format for Full/SWA clients.
        return (task_id, PoolId.MAMBA if op.pool_id == PoolId.MAMBA else op.is_swa, span)

    if len(task_graphs) == 1 and task_graphs[0][1] is graph:
        task_id = task_graphs[0][0]
        return {
            (op.op_id, field): [binding(task_id, op, span)]
            for op, field, span in graph.gpu_block_spans()
        }

    if graph._source_gpu_ops:
        child_bindings = [
            {op.op_id: (field, binding(task_id, op, span)) for op, field, span in child.gpu_block_spans()}
            for task_id, child in task_graphs
        ]
        result = {}
        for merged_id, (child_index, old_id) in graph._source_gpu_ops.items():
            field, child_binding = child_bindings[child_index][old_id]
            result[merged_id, field] = [child_binding]
        return result

    # The batch merger concatenates operands in child order for each lane.
    lanes: Dict[Tuple[TransferType, PoolId], List[Tuple[int, PoolId, slice]]] = {}
    for task_id, child in task_graphs:
        for op, _, span in child.gpu_block_spans():
            lanes.setdefault((op.transfer_type, op.pool_id), []).append(binding(task_id, op, span))
    bindings = {
        (op.op_id, field): lanes[(op.transfer_type, op.pool_id)]
        for op, field, _ in graph.gpu_block_spans()
    }
    for op in graph._op_map.values():
        if op.transfer_type == TransferType.LAYERWISE:
            for swa, field in ((PoolId.FULL_KV, "dst_block_ids_h2d"), (PoolId.SWA, "swa_dst_block_ids_h2d"),
                               (PoolId.MAMBA, "mamba_dst_block_ids_h2d")):
                if swa == PoolId.MAMBA and not op.mamba_dst_block_ids_h2d.size:
                    continue
                bindings[op.op_id, field] = lanes.get((TransferType.H2D, swa), [])
    return bindings


def _make_combined_callback(
    callbacks: List[Callable],
    block_spans: Optional[List[Tuple[int, int]]] = None,
) -> Callable:
    """Combine callbacks, slicing merged per-block results when requested."""
    if block_spans is not None and len(block_spans) != len(callbacks):
        raise ValueError("callbacks and block_spans must have the same length")

    def combined_callback(completed_op: Optional[CompletedOp]) -> None:
        for idx, cb in enumerate(callbacks):
            child_completion = completed_op
            if completed_op is not None and block_spans is not None:
                offset, count = block_spans[idx]
                child_completion = completed_op.slice_blocks(offset, count)
            invoke_op_callback(cb, child_completion)

    return CompletionAwareCallback(combined_callback)


def _attach_combined_callback(op: TransferOp,
                              callbacks: List[Callable],
                              op_callback_dict: Dict[int, Callable]) -> None:
    if not callbacks:
        return
    if len(callbacks) == 1:
        op_callback_dict[op.op_id] = callbacks[0]
    else:
        op_callback_dict[op.op_id] = _make_combined_callback(callbacks)


def _attach_merged_callbacks(
    merged_op: TransferOp,
    source_ops: List[TransferOp],
    callbacks: List[Tuple[TransferOp, Callable]],
    op_callback_dict: Dict[int, Callable],
) -> None:
    """Attach callbacks with their per-source spans in the merged op."""
    if not callbacks:
        return

    callback_by_op_id = {op.op_id: callback for op, callback in callbacks}
    merged_callbacks: List[Callable] = []
    block_spans: List[Tuple[int, int]] = []
    offset = 0
    for op in source_ops:
        callback = callback_by_op_id.get(op.op_id)
        if callback is not None:
            merged_callbacks.append(callback)
            block_spans.append((offset, len(op.src_block_ids)))
        offset += len(op.src_block_ids)

    if len(source_ops) == 1:
        op_callback_dict[merged_op.op_id] = merged_callbacks[0]
    else:
        op_callback_dict[merged_op.op_id] = _make_combined_callback(
            merged_callbacks, block_spans)


def add_virtual_op_for_multiple_finished_ops(
    graph: TransferOpGraph,
    finished_ops_ids: List[int],
    dp_client_id: int,
) -> Tuple[TransferOpGraph, int]:
    """Return one task-end op for zero, one, or multiple terminal ops."""
    if len(finished_ops_ids) == 0:
        return graph, -1
    if len(finished_ops_ids) == 1:
        return graph, finished_ops_ids[0]

    op = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.VIRTUAL,
        src_block_ids=np.array([], dtype=np.int64),
        dst_block_ids=np.array([], dtype=np.int64),
        dp_client_id=dp_client_id,
    )
    graph.add_transfer_op(op)
    for op_id in finished_ops_ids:
        graph.add_dependency(op.op_id, op_id)
    return graph, op.op_id


def _merge_ops(ops: List[TransferOp], transfer_type: TransferType,
               graph: TransferOpGraph,
               callbacks: List[Tuple[TransferOp, Callable]],
               op_callback_dict: Dict[int, Callable]) -> Optional[TransferOp]:
    """Merge main-KV ops. Concatenates block ids and ``mooncake_store_block_hashes``
    (H2REMOTE / REMOTE2H) in the same order. Rejects SWA ops (use ``_merge_swa_ops``)
    and refuses to mix mooncake and non-mooncake ops in the same batch.
    """
    if not ops:
        return None
    if any(getattr(op, "is_swa", False) for op in ops):
        raise ValueError(
            f"_merge_ops[{transfer_type.name}]: SWA ops must go through _merge_swa_ops"
        )
    if any(op.mooncake_store_swa_block_hashes is not None for op in ops):
        raise ValueError(
            f"_merge_ops[{transfer_type.name}]: unexpected mooncake_store_swa_block_hashes "
            f"on main-KV op; use _merge_swa_ops"
        )
    src_blocks = np.concatenate([op.src_block_ids for op in ops])
    dst_blocks = np.concatenate([op.dst_block_ids for op in ops])

    merged_kv_hashes: Optional[np.ndarray] = None
    has_hashes = [op.mooncake_store_block_hashes is not None for op in ops]
    if any(has_hashes):
        if not all(has_hashes):
            raise ValueError(
                f"_merge_ops[{transfer_type.name}]: cannot merge mooncake and "
                f"non-mooncake ops in the same batch (has_hashes={has_hashes})"
            )
        merged_kv_hashes = np.concatenate(
            [np.asarray(op.mooncake_store_block_hashes) for op in ops]
        )

    merged_op = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=transfer_type,
        src_block_ids=src_blocks,
        dst_block_ids=dst_blocks,
        dp_client_id=ops[0].dp_client_id,
        mooncake_store_block_hashes=merged_kv_hashes,
    )
    _attach_merged_callbacks(
        merged_op, ops, callbacks, op_callback_dict)
    return merged_op


def _merge_swa_ops(ops: List[TransferOp], transfer_type: TransferType,
                   graph: TransferOpGraph,
                   callbacks: List[Tuple[TransferOp, Callable]],
                   op_callback_dict: Dict[int, Callable]) -> Optional[TransferOp]:
    """Merge SWA-lane ops. Local lanes carry no mooncake hash. Remote lanes
    (H2REMOTE / REMOTE2H) concatenate ``mooncake_store_swa_block_hashes``.
    """
    if not ops:
        return None
    if any(op.pool_id != ops[0].pool_id or op.pool_id == PoolId.FULL_KV for op in ops):
        raise ValueError(
            f"_merge_swa_ops[{transfer_type.name}]: all ops must have is_swa=True"
        )
    if any(op.mooncake_store_block_hashes is not None for op in ops):
        raise ValueError(
            f"_merge_swa_ops[{transfer_type.name}]: unexpected mooncake_store_block_hashes "
            f"on SWA op; use main-KV _merge_ops"
        )
    src_blocks = np.concatenate([op.src_block_ids for op in ops])
    dst_blocks = np.concatenate([op.dst_block_ids for op in ops])

    merged_swa_hashes: Optional[List[str]] = None
    if transfer_type in (TransferType.H2REMOTE, TransferType.REMOTE2H):
        merged_swa_hashes = []
        for op in ops:
            tails = op.mooncake_store_swa_block_hashes
            if tails is None:
                raise ValueError(
                    f"_merge_swa_ops[{transfer_type.name}]: SWA mooncake op missing "
                    f"mooncake_store_swa_block_hashes (op_id={op.op_id})"
                )
            merged_swa_hashes.extend(str(h) for h in tails)
    elif any(op.mooncake_store_swa_block_hashes is not None for op in ops):
        raise ValueError(
            f"_merge_swa_ops[{transfer_type.name}]: mooncake_store_swa_block_hashes "
            f"only allowed on H2REMOTE / REMOTE2H"
        )

    merged_op = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=transfer_type,
        src_block_ids=src_blocks,
        dst_block_ids=dst_blocks,
        dp_client_id=ops[0].dp_client_id,
        pool_id=ops[0].pool_id,
        mooncake_store_swa_block_hashes=merged_swa_hashes,
    )
    _attach_merged_callbacks(
        merged_op, ops, callbacks, op_callback_dict)
    return merged_op


def _bucket_has(*types: TransferType, ops_by_type: Dict[TransferType, List[TransferOp]],
                     swa_ops_by_type: Dict[TransferType, List[TransferOp]]) -> bool:
    return any(ops_by_type[t] or swa_ops_by_type[t] for t in types)


def _pick_dp_client_id(ops_by_type: Dict[TransferType, List[TransferOp]],
                       swa_ops_by_type: Dict[TransferType, List[TransferOp]]) -> int:
    for tt in (TransferType.H2D, TransferType.D2H):
        if ops_by_type[tt]:
            return ops_by_type[tt][0].dp_client_id
        if swa_ops_by_type[tt]:
            return swa_ops_by_type[tt][0].dp_client_id
    return 0


def _add_batch_sink(graph: TransferOpGraph, terminals: List[int],
                    dp_client_id: int) -> int:
    """Materialize the batch sink.

    * 0 terminals    -> -1 (nothing scheduled).
    * 1 terminal     -> return it directly (no VIRTUAL needed).
    * >= 2 terminals -> add a VIRTUAL op depending on all of them.
    """
    terminals = [t for t in terminals if t is not None and t >= 0]
    if not terminals:
        return -1
    if len(terminals) == 1:
        return terminals[0]
    sink = TransferOp(
        graph_id=graph.graph_id,
        transfer_type=TransferType.VIRTUAL,
        src_block_ids=np.array([], dtype=np.int64),
        dst_block_ids=np.array([], dtype=np.int64),
        dp_client_id=dp_client_id,
    )
    graph.add_transfer_op(sink)
    for term in terminals:
        graph.add_dependency(sink.op_id, term)
    return sink.op_id


def _merge_mamba_draft_pages(ops: List[TransferOp]) -> Optional[np.ndarray]:
    batches = [op.mamba_draft_pages for op in ops if op.mamba_draft_pages is not None]
    return np.concatenate(batches) if batches else None


def merge_to_batch_graph(batch_id: int,
                         transfer_graphs: List[TransferOpGraph],
                         task_end_op_ids: List[int],
                         op_callback_dict: Dict[int, Callable],
                         layerwise_transfer: bool = False,
                         counter_id: int = 0,
                         ) -> Tuple[TransferOpGraph, int, Dict[int, Callable]]:
    """
    Merge multiple TransferOpGraphs into a single batch graph.

    Supported patterns:
      GET: DISK2H / REMOTE2H (optional) -> H2D
      PUT: D2H -> H2DISK / H2REMOTE (optional)
      layerwise GET: fused LAYERWISE (+ REMOTE2H predecessors when present);
          SWA local lanes always fold into LAYERWISE when layerwise is on.

    Args:
        batch_id: ID of the batch task. Retained for API compatibility; graph
            identity is allocated independently by TransferOpGraph.
        transfer_graphs: List of graphs to merge
        task_end_op_ids: List of end op IDs for each task (one per graph)
        op_callback_dict: Dict mapping old op_id -> callback
        layerwise_transfer: Whether to merge the graphs into a layerwise transfer op
        counter_id: Counter id attached to the fused LAYERWISE op

    Returns:
        (merged_graph, batch_end_op_id, new_op_callback_dict)

    The input task-end ids belong to graphs that are discarded during fusion;
    they are retained in the API for caller compatibility.  The merged graph
    rebuilds its completion contract from its supported shape:
      GET: full H2D + SWA H2D
      PUT: full D2H + SWA D2H
      layerwise GET: the fused LAYERWISE op
    """
    if not transfer_graphs:
        return TransferOpGraph(), -1, {}
    if len(transfer_graphs) != len(task_end_op_ids):
        raise ValueError(
            "transfer_graphs and task_end_op_ids must have the same length")

    merged_graph = TransferOpGraph()

    # Preserve Mamba's pool identity and completion barriers. CPU-only batches
    # can fuse lanes; tiered graphs retain their exact dependency structure.
    all_ops = [op for graph in transfer_graphs for op in graph._op_map.values()
               if op.transfer_type != TransferType.VIRTUAL]
    has_mamba = any(op.pool_id == PoolId.MAMBA for op in all_ops)
    target_pp_rank = None
    if has_mamba or layerwise_transfer:
        if len({op.dp_client_id for op in all_ops}) > 1:
            raise ValueError("Layerwise/Mamba batches must share one DP client")
        targets = {op.target_pp_rank for op in all_ops}
        if len(targets) > 1:
            raise ValueError("Layerwise/Mamba batches must share one target_pp_rank")
        target_pp_rank = next(iter(targets), None)
    if has_mamba:
        directions = {op.transfer_type for op in all_ops}
        get_types = {TransferType.H2D, TransferType.DISK2H, TransferType.REMOTE2H}
        put_types = {TransferType.D2H, TransferType.H2DISK, TransferType.H2REMOTE}
        if not (directions <= get_types or directions <= put_types):
            raise ValueError("Mamba batches require a single GET or PUT direction")
        if any(op.pool_id not in (PoolId.FULL_KV, PoolId.MAMBA) for op in all_ops):
            raise ValueError("SWA + Mamba transfer is not supported")
        if layerwise_transfer:
            if directions & {TransferType.REMOTE2H, TransferType.H2REMOTE}:
                raise ValueError("Mamba layerwise remote GET is not supported")
            if not directions <= {TransferType.H2D, TransferType.DISK2H}:
                raise ValueError("Mamba layerwise batches require local GET ops")
            if any(op.pp_gpu_block_ids is not None and op.target_pp_rank is None
                   for op in all_ops):
                raise ValueError(
                    "Mamba layerwise GET requires stage-local IDs and target_pp_rank, "
                    "not PP fan-out mappings")
    if not layerwise_transfer and (has_mamba or any(op.pp_gpu_block_ids is not None for op in all_ops)):
        # Concatenating by direction would destroy per-tier and cross-pool
        # dependencies (e.g. publish a remote state key only after Full).
        # Clone each DAG instead, keeping callbacks and per-key results
        # local to their original op. A batch ends at the original task
        # barriers; background L3 writers remain part of the graph drain.
        callbacks = {}
        terminals = []
        for child_idx, (graph, end_id) in enumerate(zip(transfer_graphs, task_end_op_ids, strict=True)):
            if graph._trigger_ops:
                raise ValueError("Mamba tier batches do not support trigger ops")
            if not graph._op_map:
                if end_id != -1:
                    raise ValueError("Empty Mamba graph has a task-end op")
                continue
            if end_id not in graph._op_map:
                raise ValueError("Mamba task-end op must belong to its graph")
            mapping = {}
            for old_id, op in graph._op_map.items():
                if op.status != TransferOpStatus.PENDING:
                    raise ValueError("Cannot batch an already started Mamba graph")
                clone = replace(op, predecessors=set(), successors=set())
                merged_graph.add_transfer_op(clone)
                mapping[old_id] = clone.op_id
                if old_id in graph._gpu_transfer_op_id:
                    merged_graph._source_gpu_ops[clone.op_id] = child_idx, old_id
                if old_id in op_callback_dict:
                    callbacks[clone.op_id] = op_callback_dict[old_id]
            for old_id, op in graph._op_map.items():
                for predecessor in op.predecessors:
                    if predecessor not in mapping:
                        raise ValueError("Mamba dependency crosses source graphs")
                    merged_graph.add_dependency(mapping[old_id], mapping[predecessor])
            terminals.append(mapping[end_id])
        end = _add_batch_sink(merged_graph, terminals, all_ops[0].dp_client_id)
        return merged_graph, end, callbacks

    ops_by_type: Dict[TransferType, List[TransferOp]] = {}
    callbacks_by_type: Dict[TransferType, List[Tuple[TransferOp, Callable]]] = {}
    swa_ops_by_type: Dict[TransferType, List[TransferOp]] = {}
    swa_callbacks_by_type: Dict[TransferType, List[Tuple[TransferOp, Callable]]] = {}
    supported_types = {TransferType.DISK2H, TransferType.H2D,
                       TransferType.D2H, TransferType.H2DISK,
                       TransferType.H2REMOTE, TransferType.REMOTE2H}

    for tt in supported_types:
        ops_by_type[tt] = []
        callbacks_by_type[tt] = []
        swa_ops_by_type[tt] = []
        swa_callbacks_by_type[tt] = []

    for graph in transfer_graphs:
        for op_id, op in graph._op_map.items():
            if op.transfer_type == TransferType.VIRTUAL:
                continue
            if op.transfer_type not in supported_types:
                raise NotImplementedError(
                    f"Batch merge does not support transfer type: {op.transfer_type}. "
                    f"Only DISK2H, H2D, D2H, H2DISK, REMOTE2H, and H2REMOTE are supported."
                )
            if op.pool_id != PoolId.FULL_KV:
                swa_ops_by_type[op.transfer_type].append(op)
                if op.op_id in op_callback_dict:
                    swa_callbacks_by_type[op.transfer_type].append(
                        (op, op_callback_dict[op.op_id]))
            else:
                ops_by_type[op.transfer_type].append(op)
                if op.op_id in op_callback_dict:
                    callbacks_by_type[op.transfer_type].append(
                        (op, op_callback_dict[op.op_id]))

    new_op_callback_dict: Dict[int, Callable] = {}
    # Layerwise folds local DISK2H/H2D into LAYERWISE: merge those ops with a
    # throwaway callback dict (block ids only), then reattach callbacks onto
    # LAYERWISE. REMOTE2H stays on new_op_callback_dict as a predecessor.
    layerwise_local_cb_dict: Dict[int, Callable] = {}
    local_cb_dict = (layerwise_local_cb_dict if layerwise_transfer
                     else new_op_callback_dict)

    has_get = _bucket_has(TransferType.H2D, TransferType.DISK2H, TransferType.REMOTE2H,
                          ops_by_type=ops_by_type, swa_ops_by_type=swa_ops_by_type)
    has_put = _bucket_has(TransferType.D2H, TransferType.H2DISK, TransferType.H2REMOTE,
                          ops_by_type=ops_by_type, swa_ops_by_type=swa_ops_by_type)

    if layerwise_transfer:
        if not has_get:
            raise ValueError("layerwise batch must contain GET ops")
        if has_put:
            raise ValueError("layerwise batch must not mix PUT ops")
    elif has_get and has_put:
        raise ValueError(
            "batch merge cannot mix GET and PUT ops in the same batch")

    dp_client_id = _pick_dp_client_id(
        ops_by_type=ops_by_type, swa_ops_by_type=swa_ops_by_type)

    if has_get:
        merged_disk2h_op = _merge_ops(
            ops_by_type[TransferType.DISK2H], TransferType.DISK2H,
            merged_graph, callbacks_by_type[TransferType.DISK2H],
            local_cb_dict)
        merged_h2d_op = _merge_ops(
            ops_by_type[TransferType.H2D], TransferType.H2D,
            merged_graph, callbacks_by_type[TransferType.H2D],
            local_cb_dict)
        merged_remote2h_op = _merge_ops(
            ops_by_type[TransferType.REMOTE2H], TransferType.REMOTE2H,
            merged_graph, callbacks_by_type[TransferType.REMOTE2H],
            new_op_callback_dict)
        merged_swa_disk2h_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.DISK2H], TransferType.DISK2H,
            merged_graph, swa_callbacks_by_type[TransferType.DISK2H],
            local_cb_dict)
        merged_swa_h2d_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.H2D], TransferType.H2D,
            merged_graph, swa_callbacks_by_type[TransferType.H2D],
            local_cb_dict)
        merged_swa_remote2h_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.REMOTE2H], TransferType.REMOTE2H,
            merged_graph, swa_callbacks_by_type[TransferType.REMOTE2H],
            new_op_callback_dict)
        if layerwise_transfer:
            for op in (merged_remote2h_op, merged_swa_remote2h_op):
                if op is not None:
                    merged_graph.add_transfer_op(op)

            assert merged_h2d_op is not None or merged_swa_h2d_op is not None, \
                "layerwise GET requires an H2D (main or SWA)"

            layerwise_transfer_op = LayerwiseTransferOp(
                graph_id=merged_graph.graph_id,
                src_block_ids_h2d=merged_h2d_op.src_block_ids if merged_h2d_op is not None
                    else np.array([], dtype=np.int64),
                dst_block_ids_h2d=merged_h2d_op.dst_block_ids if merged_h2d_op is not None
                    else np.array([], dtype=np.int64),
                src_block_ids_disk2h=merged_disk2h_op.src_block_ids
                    if merged_disk2h_op is not None
                    else np.array([], dtype=np.int64),
                dst_block_ids_disk2h=merged_disk2h_op.dst_block_ids
                    if merged_disk2h_op is not None
                    else np.array([], dtype=np.int64),
                swa_src_block_ids_h2d=merged_swa_h2d_op.src_block_ids
                    if merged_swa_h2d_op is not None and not has_mamba
                    else np.array([], dtype=np.int64),
                swa_dst_block_ids_h2d=merged_swa_h2d_op.dst_block_ids
                    if merged_swa_h2d_op is not None and not has_mamba
                    else np.array([], dtype=np.int64),
                swa_src_block_ids_disk2h=merged_swa_disk2h_op.src_block_ids
                    if merged_swa_disk2h_op is not None
                    else np.array([], dtype=np.int64),
                swa_dst_block_ids_disk2h=merged_swa_disk2h_op.dst_block_ids
                    if merged_swa_disk2h_op is not None
                    else np.array([], dtype=np.int64),
                dp_client_id=dp_client_id,
                counter_id=counter_id,
                target_pp_rank=target_pp_rank,
                mamba_src_block_ids_h2d=merged_swa_h2d_op.src_block_ids if has_mamba and merged_swa_h2d_op else None,
                mamba_dst_block_ids_h2d=merged_swa_h2d_op.dst_block_ids if has_mamba and merged_swa_h2d_op else None,
            )
            merged_graph.add_transfer_op(layerwise_transfer_op)
            if has_mamba:
                pages = _merge_mamba_draft_pages(swa_ops_by_type[TransferType.H2D])
                if pages is not None:
                    # PP staging has populated CPU slots before stage dispatch.
                    # Draft uses a different page table than KDA. Fence its DMA
                    # before the first eventfd can expose a restored layer.
                    if target_pp_rank is None or merged_swa_disk2h_op is not None:
                        raise ValueError("Joint draft requires a staged PP restore")
                    draft = TransferOp(
                        graph_id=merged_graph.graph_id, transfer_type=TransferType.H2D,
                        pool_id=PoolId.MAMBA, target_pp_rank=target_pp_rank,
                        src_block_ids=np.empty(0, dtype=np.int64),
                        dst_block_ids=np.empty(0, dtype=np.int64),
                        dp_client_id=dp_client_id, mamba_draft_pages=pages,
                    )
                    merged_graph.add_transfer_op(draft)
                    merged_graph.add_dependency(layerwise_transfer_op.op_id, draft.op_id)

            if merged_remote2h_op is not None:
                merged_graph.add_dependency(
                    layerwise_transfer_op.op_id, merged_remote2h_op.op_id)
            if merged_swa_remote2h_op is not None:
                merged_graph.add_dependency(
                    layerwise_transfer_op.op_id, merged_swa_remote2h_op.op_id)

            layerwise_callbacks: List[Callable] = []
            layerwise_callbacks.extend(
                callback for _, callback in callbacks_by_type[TransferType.DISK2H])
            layerwise_callbacks.extend(
                callback for _, callback in callbacks_by_type[TransferType.H2D])
            layerwise_callbacks.extend(
                callback for _, callback in swa_callbacks_by_type[TransferType.DISK2H])
            layerwise_callbacks.extend(
                callback for _, callback in swa_callbacks_by_type[TransferType.H2D])
            _attach_combined_callback(
                layerwise_transfer_op, layerwise_callbacks, new_op_callback_dict)
            batch_end_op_id = layerwise_transfer_op.op_id
        else:
            for op in (merged_disk2h_op, merged_h2d_op, merged_remote2h_op,
                       merged_swa_disk2h_op, merged_swa_h2d_op,
                       merged_swa_remote2h_op):
                if op is not None:
                    merged_graph.add_transfer_op(op)

            if merged_h2d_op is not None:
                if merged_disk2h_op is not None:
                    merged_graph.add_dependency(
                        merged_h2d_op.op_id, merged_disk2h_op.op_id)
                if merged_remote2h_op is not None:
                    merged_graph.add_dependency(
                        merged_h2d_op.op_id, merged_remote2h_op.op_id)
            if merged_swa_h2d_op is not None:
                if merged_swa_disk2h_op is not None:
                    merged_graph.add_dependency(
                        merged_swa_h2d_op.op_id, merged_swa_disk2h_op.op_id)
                if merged_swa_remote2h_op is not None:
                    merged_graph.add_dependency(
                        merged_swa_h2d_op.op_id, merged_swa_remote2h_op.op_id)

            get_sinks: List[int] = []
            if merged_h2d_op is not None:
                get_sinks.append(merged_h2d_op.op_id)
            if merged_swa_h2d_op is not None:
                get_sinks.append(merged_swa_h2d_op.op_id)
            if not get_sinks:
                # No GPU sink (e.g. prefetch / CPU-only): every independent
                # full-KV and SWA leaf must be a terminal. Taking only the first
                # would mark the batch done while another REMOTE2H/DISK2H lane
                # is still in flight.
                for op in (merged_remote2h_op, merged_swa_remote2h_op,
                           merged_disk2h_op, merged_swa_disk2h_op):
                    if op is not None:
                        get_sinks.append(op.op_id)
            batch_end_op_id = _add_batch_sink(
                merged_graph, get_sinks, dp_client_id)

    elif has_put:
        merged_d2h_op = _merge_ops(
            ops_by_type[TransferType.D2H], TransferType.D2H,
            merged_graph, callbacks_by_type[TransferType.D2H],
            new_op_callback_dict)
        merged_h2disk_op = _merge_ops(
            ops_by_type[TransferType.H2DISK], TransferType.H2DISK,
            merged_graph, callbacks_by_type[TransferType.H2DISK],
            new_op_callback_dict)
        merged_h2remote_op = _merge_ops(
            ops_by_type[TransferType.H2REMOTE], TransferType.H2REMOTE,
            merged_graph, callbacks_by_type[TransferType.H2REMOTE],
            new_op_callback_dict)
        merged_swa_d2h_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.D2H], TransferType.D2H,
            merged_graph, swa_callbacks_by_type[TransferType.D2H],
            new_op_callback_dict)
        merged_swa_h2disk_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.H2DISK], TransferType.H2DISK,
            merged_graph, swa_callbacks_by_type[TransferType.H2DISK],
            new_op_callback_dict)
        merged_swa_h2remote_op = _merge_swa_ops(
            swa_ops_by_type[TransferType.H2REMOTE], TransferType.H2REMOTE,
            merged_graph, swa_callbacks_by_type[TransferType.H2REMOTE],
            new_op_callback_dict)

        for op in (merged_d2h_op, merged_swa_d2h_op, merged_h2disk_op,
                   merged_swa_h2disk_op, merged_h2remote_op, merged_swa_h2remote_op):
            if op is not None:
                merged_graph.add_transfer_op(op)

        if merged_d2h_op is not None:
            if merged_h2disk_op is not None:
                merged_graph.add_dependency(merged_h2disk_op.op_id, merged_d2h_op.op_id)
            if merged_h2remote_op is not None:
                merged_graph.add_dependency(merged_h2remote_op.op_id, merged_d2h_op.op_id)
        if merged_swa_d2h_op is not None:
            if merged_swa_h2disk_op is not None:
                merged_graph.add_dependency(
                    merged_swa_h2disk_op.op_id, merged_swa_d2h_op.op_id)
            if merged_swa_h2remote_op is not None:
                merged_graph.add_dependency(
                    merged_swa_h2remote_op.op_id, merged_swa_d2h_op.op_id)

        put_sinks: List[int] = []
        if merged_d2h_op is not None:
            put_sinks.append(merged_d2h_op.op_id)
        if merged_swa_d2h_op is not None:
            put_sinks.append(merged_swa_d2h_op.op_id)
        if not put_sinks:
            # No D2H sink: wait for every independent full-KV / SWA leaf
            # (H2DISK and/or H2REMOTE). 
            for op in (merged_h2disk_op, merged_swa_h2disk_op,
                       merged_h2remote_op, merged_swa_h2remote_op):
                if op is not None:
                    put_sinks.append(op.op_id)
        batch_end_op_id = _add_batch_sink(merged_graph, put_sinks, dp_client_id)

    else:
        batch_end_op_id = -1

    return merged_graph, batch_end_op_id, new_op_callback_dict



def get_nvtx_default_color() -> int:
    return 0xD3D3D3

def get_nvtx_range_color(number: int) -> int:
    color = (number * 0x9e3779b1) % 0xffffff
    return color
