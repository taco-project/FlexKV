from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from flexkv.common.transfer import TransferOp, TransferType, LayerwiseTransferOp


class TransferWorkerError(RuntimeError):
    """The engine lost a worker and cannot certify ownership of in-flight buffers."""


@dataclass(frozen=True)
class WorkerTransferResult:
    """Worker-to-scheduler completion with optional per-block outcomes."""

    transfer_op_id: int
    block_results: Optional[Tuple[bool, ...]] = None
    native_bw_bps: float = 0.0
    clean_cache_miss: bool = False


@dataclass
class WorkerTransferOp:
    transfer_op_id: int
    transfer_graph_id: int
    transfer_type: TransferType
    src_slot_id: int
    dst_slot_id: int
    valid_block_num: int
    src_block_ids: np.ndarray
    dst_block_ids: np.ndarray
    src_block_node_ids: Optional[np.ndarray]
    mooncake_store_block_hashes: Optional[np.ndarray] = None
    mooncake_store_swa_block_hashes: Optional[list] = None
    mamba_draft_pages: Optional[np.ndarray] = None
    prof_submitted_ns: int = 0

    def __init__(self, transfer_op: TransferOp):
        self.mamba_draft_pages = getattr(transfer_op, "mamba_draft_pages", None)
        self.transfer_op_id = transfer_op.op_id
        self.transfer_graph_id = transfer_op.graph_id
        self.transfer_type = transfer_op.transfer_type
        self.src_slot_id = transfer_op.src_slot_id
        self.dst_slot_id = transfer_op.dst_slot_id
        self.valid_block_num = transfer_op.valid_block_num
        # Always preserve optional src_block_node_ids from TransferOp
        self.src_block_node_ids = transfer_op.src_block_node_ids
        self.mooncake_store_block_hashes = transfer_op.mooncake_store_block_hashes
        self.mooncake_store_swa_block_hashes = transfer_op.mooncake_store_swa_block_hashes

        if self.src_slot_id == -1 or self.dst_slot_id == -1:
            self.src_block_ids = transfer_op.src_block_ids
            self.dst_block_ids = transfer_op.dst_block_ids
        elif (transfer_op.mooncake_store_block_hashes is not None
              or transfer_op.mooncake_store_swa_block_hashes is not None):
            # Mooncake ops need block ids even when slot ids are set.
            self.src_block_ids = transfer_op.src_block_ids
            self.dst_block_ids = transfer_op.dst_block_ids
        else:
            self.src_block_ids = np.empty(0)
            self.dst_block_ids = np.empty(0)


@dataclass
class WorkerLayerwiseTransferOp:
    transfer_op_id: int
    transfer_graph_id: int
    transfer_type: TransferType
    src_block_ids_h2d: np.ndarray
    dst_block_ids_h2d: np.ndarray
    src_block_ids_disk2h: np.ndarray
    dst_block_ids_disk2h: np.ndarray
    # Always non-None: LayerwiseTransferOp normalizes missing SWA ids to empty
    # np.int64 arrays. Empty arrays signal cpp that this transfer carries no SWA.
    swa_src_block_ids_h2d: np.ndarray
    swa_dst_block_ids_h2d: np.ndarray
    swa_src_block_ids_disk2h: np.ndarray
    swa_dst_block_ids_disk2h: np.ndarray
    counter_id: int  # Counter set index for triple buffering eventfd notification
    prof_submitted_ns: int = 0

    def __init__(self, transfer_op: LayerwiseTransferOp):
        self.transfer_op_id = transfer_op.op_id
        self.transfer_graph_id = transfer_op.graph_id
        assert transfer_op.transfer_type == TransferType.LAYERWISE
        self.transfer_type = transfer_op.transfer_type
        self.src_block_ids_h2d = transfer_op.src_block_ids_h2d
        self.dst_block_ids_h2d = transfer_op.dst_block_ids_h2d
        self.src_block_ids_disk2h = transfer_op.src_block_ids_disk2h
        self.dst_block_ids_disk2h = transfer_op.dst_block_ids_disk2h
        self.swa_src_block_ids_h2d = transfer_op.swa_src_block_ids_h2d
        self.swa_dst_block_ids_h2d = transfer_op.swa_dst_block_ids_h2d
        # The fused worker binds its single sidecar lane to the registered
        # pool. SWA and recurrent state are mutually exclusive at startup.
        if transfer_op.mamba_src_block_ids_h2d.size:
            self.swa_src_block_ids_h2d = transfer_op.mamba_src_block_ids_h2d
            self.swa_dst_block_ids_h2d = transfer_op.mamba_dst_block_ids_h2d
        self.swa_src_block_ids_disk2h = transfer_op.swa_src_block_ids_disk2h
        self.swa_dst_block_ids_disk2h = transfer_op.swa_dst_block_ids_disk2h
        self.counter_id = transfer_op.counter_id
