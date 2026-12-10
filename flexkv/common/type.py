from dataclasses import dataclass, field
from typing import Optional, Tuple, TYPE_CHECKING, Union
import numpy as np

if TYPE_CHECKING:
    from flexkv.c_ext import CRadixNode
    from flexkv.common.block import SequenceMeta


@dataclass(frozen=True)
class PutTokenRange:
    """Contiguous FULL token positions selected by a PUT plan."""

    start: int
    stop: int
    size: int

    def to_mask(self) -> np.ndarray:
        mask = np.zeros(self.size, dtype=np.bool_)
        mask[self.start:self.stop] = True
        return mask


@dataclass
class MatchResultAccel:
    num_ready_matched_blocks: int = 0
    num_matched_blocks: int = 0
    # Mooncake-store only: main KV longest prefix (may exceed num_matched_blocks
    # when SWA joint hit is shorter). PUT uses this to skip existing KV keys.
    kv_matched_blocks: int = 0
    last_ready_node: Optional['CRadixNode'] = None
    last_node: Optional['CRadixNode'] = None
    last_node_matched_length: int = 0
    physical_blocks: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    block_node_ids: Optional[np.ndarray] = None
    matched_pos: Optional[str] = None
    matched_node_ids: Optional[np.ndarray] = None #TODO id or ids? should we allow one req match results on multiple nodes?
    insert_to_local_cpu_index: bool = True
    # ===== SWA (node-mounted) — passed through from CMatchResult so GET can
    # select the SWA source from the same forward match instead of re-walking
    # the tree. The deepest fully-matched ready node carrying a live SWA slot,
    # and the ready-prefix block count ending at it. None / 0 when no SWA on
    # the matched path.
    last_swa_node: Optional['CRadixNode'] = None
    swa_hit_blocks: int = 0
    # True when a remote metadata lookup timed out or failed open so callers
    # can preserve local L2 caching while shedding remote L3 operations.
    remote_unavailable: bool = False
    # Per-block raw status codes from Mooncake metadata lookup (1=exists,
    # 0=missing, <0=query error) so PUT only uploads explicitly missing (0) keys.
    remote_kv_exists: Optional[Tuple[int, ...]] = None
    remote_swa_exists: Optional[Tuple[int, ...]] = None
    last_mamba_node: Optional['CRadixNode'] = None
    mamba_hit_blocks: int = 0
    remote_mamba_exists: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        assert self.physical_blocks.ndim == 1


@dataclass(frozen=True)
class PreparedStoreMatch:
    """Remote match and its page-aligned sequence from the same background PUT."""

    sequence: "SequenceMeta"
    remote_match: MatchResultAccel


StoreMatch = Union[MatchResultAccel, PreparedStoreMatch]
