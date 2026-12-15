from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from flexkv.common.pool import PoolId
from flexkv.common.transfer import TransferOp, TransferType, LayerwiseTransferOp


@dataclass(frozen=True)
class WorkerTransferResult:
    """Worker-to-scheduler completion with optional per-block outcomes."""

    transfer_op_id: int
    block_results: Optional[Tuple[bool, ...]] = None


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
    ssd_index_id: Optional[str] = None
    ssd_block_hashes: Optional[np.ndarray] = None
    mooncake_store_block_hashes: Optional[np.ndarray] = None
    mooncake_store_swa_block_hashes: Optional[list] = None
    # Which KV pool this op's block ids index. Not a different kind of
    # transfer -- same direction, same layout -- so it travels with the op and
    # selects the pool binding on the worker side, instead of being inferred
    # from which worker the engine happened to pick.
    pool_id: PoolId = PoolId.FULL_KV
    layer_id: int = 0
    layer_granularity: int = -1
    prof_submitted_ns: int = 0

    @property
    def is_swa(self) -> bool:
        """Kept for the readers that predate ``pool_id``; see PoolId."""
        return self.pool_id is PoolId.SWA

    def __init__(self, transfer_op: TransferOp):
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
        self.ssd_index_id = getattr(transfer_op, "ssd_index_id", None)
        self.ssd_block_hashes = getattr(transfer_op, "ssd_block_hashes", None)
        self.pool_id = getattr(transfer_op, "pool_id", PoolId.FULL_KV)
        self.layer_id = int(getattr(transfer_op, "layer_id", 0) or 0)
        self.layer_granularity = int(
            getattr(transfer_op, "layer_granularity", -1) or -1)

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
    # Always non-None: LayerwiseTransferOp normalizes missing SWA ids to empty
    # np.int64 arrays. Empty arrays signal cpp that this transfer carries no SWA.
    swa_src_block_ids_h2d: np.ndarray
    swa_dst_block_ids_h2d: np.ndarray
    counter_id: int  # Counter set index for triple buffering eventfd notification
    layer_id: int = 0
    layer_granularity: int = -1
    prof_submitted_ns: int = 0

    def __init__(self, transfer_op: LayerwiseTransferOp):
        self.transfer_op_id = transfer_op.op_id
        self.transfer_graph_id = transfer_op.graph_id
        assert transfer_op.transfer_type == TransferType.LAYERWISE
        self.transfer_type = transfer_op.transfer_type
        self.src_block_ids_h2d = transfer_op.src_block_ids_h2d
        self.dst_block_ids_h2d = transfer_op.dst_block_ids_h2d
        self.swa_src_block_ids_h2d = transfer_op.swa_src_block_ids_h2d
        self.swa_dst_block_ids_h2d = transfer_op.swa_dst_block_ids_h2d
        self.counter_id = transfer_op.counter_id
        self.layer_id = int(getattr(transfer_op, "layer_id", 0) or 0)
        self.layer_granularity = int(
            getattr(transfer_op, "layer_granularity", -1) or -1)
