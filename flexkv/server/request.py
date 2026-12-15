from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from flexkv.common.config import ModelConfig, LayerGroupSpec
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout
from flexkv.common.request import KVResponseStatus


RegistrationKey = Tuple[int, int]

# Task IDs remain signed int64 for callers that exchange them as tensors.
# The server assigns generations globally, so the upper bits also distinguish DP clients.
DP_TASK_SEQUENCE_BITS = 32
# Client sequences grow from zero. The server allocates PP child sequences
# from the upper half of the same generation.
PP_STAGE_SEQUENCE_START = 1 << (DP_TASK_SEQUENCE_BITS - 1)
MAX_DP_CLIENT_GENERATION = (1 << (63 - DP_TASK_SEQUENCE_BITS)) - 1


@dataclass(kw_only=True)
class DPRequest:
    rpc_id: int = 0
    client_generation: int = 0
    server_instance_id: str = ""


@dataclass
class PrefetchControlRequest(DPRequest):
    dp_client_id: int
    reply_port: str
    action: str
    payload: dict = field(default_factory=dict)
    protocol_version: int = 1


@dataclass
class PrefetchControlResponse:
    result: object = None
    error: Optional[str] = None
    rpc_id: int = 0


@dataclass
class RegisterDPClientRequest(DPRequest):
    dp_client_id: int
    model_config: ModelConfig
    client_recv_port: str
    swa_enabled: Optional[bool] = None
    mamba_enabled: Optional[bool] = None


@dataclass
class RegisterDPClientResponse:
    dp_client_id: int
    client_generation: int
    server_instance_id: str
    rpc_id: int = 0
    error_msg: Optional[str] = None


@dataclass
class RegisterTPClientRequest:
    dp_client_id: int
    pp_rank: int
    intra_client_id: int
    device_id: int
    handles: List[TensorSharedHandle]
    gpu_layout: KVCacheLayout
    # Multi-group fields for heterogeneous KV cache layouts (including
    # DSA/NSA indexer-as-group). When None, the request describes a uniform
    # single-shape model and the legacy ``handles``/``gpu_layout`` path is used.
    layer_groups: Optional[List[LayerGroupSpec]] = None
    gpu_layouts: Optional[List[KVCacheLayout]] = None
    handles_per_group: Optional[List[List[TensorSharedHandle]]] = None
    # SWA transfer fileds
    swa_handles: Optional[List[TensorSharedHandle]] = None
    swa_layout: Optional[KVCacheLayout] = None
    # Optional heterogeneous groups sharing the SWA page id space.  These are
    # used by DSv4 to move SWA KV together with attention/indexer compress
    # states, whose GPU page widths and dtypes differ from SWA KV.
    swa_layer_groups: Optional[List[LayerGroupSpec]] = None
    swa_gpu_layouts: Optional[List[KVCacheLayout]] = None
    swa_handles_per_group: Optional[List[List[TensorSharedHandle]]] = None
    mamba_layer_groups: Optional[List[LayerGroupSpec]] = None
    mamba_gpu_layouts: Optional[List[KVCacheLayout]] = None
    mamba_handles_per_group: Optional[List[List[TensorSharedHandle]]] = None

    @property
    def registration_key(self) -> RegistrationKey:
        return (self.dp_client_id, self.intra_client_id)


@dataclass
class IsReadyRequest(DPRequest):
    dp_client_id: int


@dataclass
class PutRequest(DPRequest):
    dp_client_id: int
    token_ids: np.ndarray
    slot_mapping: np.ndarray
    token_mask: Optional[np.ndarray]
    task_id: int = -1
    namespace: Optional[List[str]] = None


@dataclass
class GetRequest(DPRequest):
    dp_client_id: int
    token_ids: np.ndarray
    slot_mapping: np.ndarray
    token_mask: Optional[np.ndarray]
    task_id: int = -1
    namespace: Optional[List[str]] = None


@dataclass
class PrefetchRequest(DPRequest):
    dp_client_id: int
    token_ids: np.ndarray
    task_id: int = -1
    namespace: Optional[List[str]] = None
    # Joint Full+SWA prefetch (mooncake): plan SWA REMOTE2H alongside Full.
    swa_aware: bool = False
    mamba_aware: bool = False


@dataclass
class PutMatchRequest(DPRequest):
    dp_client_id: int
    token_ids: np.ndarray
    token_mask: Optional[np.ndarray]
    task_id: int = -1
    namespace: Optional[List[str]] = None
    skip_empty: bool = False
    mamba_aware: bool = False


@dataclass
class PutMatchBatchRequest(DPRequest):
    dp_client_id: int
    requests: List[dict]


@dataclass
class PutMatchBatchResponse:
    results: Optional[list] = None
    error_msg: Optional[str] = None
    rpc_id: int = 0


@dataclass
class GetMatchRequest(DPRequest):
    dp_client_id: int
    token_ids: np.ndarray
    token_mask: Optional[np.ndarray]
    cpu_only: bool = False
    task_id: int = -1
    namespace: Optional[List[str]] = None
    # SWA-aware match: clamp the Full-KV transfer to the reusable SWA window; the
    # SWA window is the trailing block of the returned mask.
    swa_aware: bool = False
    prepared_prefix: object = None
    count_only: bool = False
    mamba_aware: bool = False
    mamba_draft_only: bool = False



@dataclass
class LaunchTaskRequest(DPRequest):
    dp_client_id: int
    task_ids: List[int]
    slot_mappings: List[np.ndarray]
    as_batch: bool = False
    batch_id: int = -1
    layerwise_transfer: bool = False
    counter_id: int = 0  # Counter set index for triple buffering eventfd notification
    swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None
    mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None


@dataclass
class ReportPPStageMappingRequest(DPRequest):
    dp_client_id: int
    task_id: int
    pp_rank: int
    slot_mapping: Optional[np.ndarray] = None
    mamba_slot_mapping: Optional[np.ndarray] = None
    failed: bool = False
    error: Optional[str] = None
    as_batch: bool = False
    layerwise_transfer: bool = False
    counter_id: int = 0
    mamba_draft_gpu_blocks: Optional[np.ndarray] = None


@dataclass
class LaunchPPStageLoadRequest(DPRequest):
    dp_client_id: int
    task_id: int
    pp_rank: int
    slot_mapping: np.ndarray
    mamba_slot_mapping: Optional[np.ndarray] = None
    reply_addr: str = ""
    layerwise_transfer: bool = False
    counter_id: int = 0
    mamba_draft_gpu_blocks: Optional[np.ndarray] = None


@dataclass
class WaitPPStageLoadRequest(DPRequest):
    dp_client_id: int
    wait_task_ids: List[int]
    wait_timeout: float = 30.0
    completely: bool = True
    reply_addr: str = ""


@dataclass
class CancelPPStageLoadRequest(DPRequest):
    dp_client_id: int
    task_id: int
    pp_rank: int
    reason: str = ""


@dataclass
class LaunchTaskResponse:
    task_ids: Optional[List[int]] = None
    error_msg: Optional[str] = None
    pre_dispatch: bool = False
    rpc_id: int = 0


@dataclass
class CancelTaskRequest(DPRequest):
    dp_client_id: int
    task_ids: List[int]


@dataclass
class WaitRequest(DPRequest):
    dp_client_id: int
    wait_task_ids: List[int]
    wait_timeout: float = 20.0
    completely: bool = False


# Used for async put/get
@dataclass
class TryWaitRequest(DPRequest):
    dp_client_id: int
    try_wait_task_ids: List[int]


@dataclass
class Response:
    dp_client_id: int
    task_id: Optional[int] = None
    mask: Optional[Dict[int, np.ndarray]] = None
    status: Optional[Dict[int, KVResponseStatus]] = None
    is_ready: bool = False
    error_msg: Optional[str] = None
    rpc_id: int = 0

    @property
    def success(self) -> bool:
        return self.status is not None and \
               all(self.status[task_id] == KVResponseStatus.SUCCESS for task_id in self.status)


@dataclass
class StartRequest(DPRequest):
    dp_client_id: int


@dataclass
class ShutdownRequest(DPRequest):
    dp_client_id: int


@dataclass
class UnregisterDPClientRequest(DPRequest):
    dp_client_id: int


@dataclass
class ResetRequest(DPRequest):
    dp_client_id: int


@dataclass
class CheckRunningRequest(DPRequest):
    dp_client_id: int


@dataclass
class CpuPrefixProbeSpec:
    # Same namespace-seeded cumulative hashes generated by SequenceMeta.
    block_hashes: np.ndarray
    block_start: int
    block_end: int
    tokens_per_block: int
    swa_aware: bool = False


@dataclass
class CpuPrefixProbeRequest(DPRequest):
    dp_client_id: int
    specs: List[CpuPrefixProbeSpec]
    protocol_version: int = 1


@dataclass
class CpuPrefixProbeResponse:
    # Each item is an observation, never a lease or a prepared GET task.
    hits: List[Optional[int]] = field(default_factory=list)
    errors: List[Optional[str]] = field(default_factory=list)
    error_msg: Optional[str] = None
    rpc_id: int = 0
