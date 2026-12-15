import time
import os
import socket
import struct
from contextlib import suppress
from torch.multiprocessing import Queue as MPQueue
from multiprocessing.connection import Connection
from typing import List, Any, Dict, Union, Optional, Tuple

import torch

from flexkv.c_ext import LayerwiseTransferGroup
from flexkv.common.debug import flexkv_logger
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.config import (
    ModelConfig, GLOBAL_CONFIG_FROM_ENV,
    LayerGroupSpec, build_layer_member_map,
)
from flexkv.common.transfer import WorkerKey
from flexkv.storage.allocator import HugePageTensorHandle, materialize_worker_tensor

from flexkv.transfer.worker_op import WorkerLayerwiseTransferOp
from flexkv.transfer.host_buffer import host_register_align_bytes
from flexkv.transfer.worker import TransferWorkerBase, validate_state_buffers


def build_layerwise_eventfd_socket_path(
    dp_client_id: int,
    pp_rank: int,
    model_config: ModelConfig,
) -> str:
    """Construct the LayerwiseWorker's UDS socket path."""
    base = os.environ.get(
        'FLEXKV_LAYERWISE_EVENTFD_SOCKET',
        '/tmp/flexkv_layerwise_eventfd.sock',
    )
    suffix = ""
    if model_config.pp_size > 1:
        suffix += f"_pp{pp_rank}"
    if model_config.instance_num > 1 or model_config.dp_size > 1:
        suffix += f"_dp{dp_client_id}"
    if not suffix:
        return base
    root, ext = os.path.splitext(base)
    return f"{root}{suffix}{ext}"


def _recv_fds(sock: socket.socket, num_fds: int) -> Tuple[List[int], bytes]:
    """Receive multiple fds + extra_data via Unix domain socket (SCM_RIGHTS)."""
    data_buf = bytearray(struct.calcsize("i"))
    anc_buf_size = socket.CMSG_SPACE(num_fds * struct.calcsize("i"))

    nbytes, ancdata, flags, addr = sock.recvmsg_into([data_buf], anc_buf_size, 0)
    data = bytes(data_buf[:nbytes])

    fds = []
    for level, ctype, cdata in ancdata:
        if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
            num_received = len(cdata) // struct.calcsize("i")
            fds = list(struct.unpack(f"{num_received}i", cdata[:num_received * struct.calcsize("i")]))
            break
    if len(fds) != num_fds or flags & socket.MSG_CTRUNC or len(data) != len(data_buf):
        for fd in fds:
            os.close(fd)
        raise RuntimeError("incomplete layer eventfd registration")
    return fds, data

class LayerwiseTransferWorker(TransferWorkerBase):
    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 gpu_blocks: List[List[TensorSharedHandle]],
                 cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
                 ssd_files: Dict[int, List[str]],
                 gpu_kv_layouts: List[KVCacheLayout],
                 cpu_kv_layout: KVCacheLayout,
                 ssd_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 tp_group_size: int,
                 layerwise_eventfd_socket: str,
                 num_blocks_per_file: int,
                 use_ce_transfer_h2d: bool = False,
                 use_ce_transfer_d2h: bool = False,
                 h2d_cta_num: int = 4,
                 d2h_cta_num: int = 4,
                 enable_eventfd: bool = True,
                 layer_groups: Optional[List[LayerGroupSpec]] = None,
                 gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 swa_gpu_blocks: Optional[List[List[TensorSharedHandle]]] = None,
                 swa_cpu_blocks: Optional[Union[torch.Tensor, HugePageTensorHandle]] = None,
                 swa_gpu_kv_layouts: Optional[List[KVCacheLayout]] = None,
                 swa_cpu_kv_layout:  Optional[KVCacheLayout] = None,
                 swa_dtype: Optional[torch.dtype] = None,
                 swa_ssd_files:  Optional[Dict[int, List[str]]] = None,
                 swa_ssd_kv_layout:  Optional[KVCacheLayout] = None,
                 swa_num_blocks_per_file: int = 0,
                 # Heterogeneous SWA/state sidecars (mutually exclusive with
                 # uniform swa_gpu_blocks / swa_gpu_kv_layouts above).
                 swa_layer_groups: Optional[List[LayerGroupSpec]] = None,
                 swa_gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 swa_gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 stage_num_layers: Optional[int] = None,
                 stage_host_offset: int = 0,
                 sidecar_host_offset: int = 0,
                 rank_sharded_state: bool = False,
                 ) -> None:
        self._stage_host_offset = stage_host_offset
        self._sidecar_host_offset = sidecar_host_offset
        self._rank_sharded_state = rank_sharded_state
        flexkv_logger.debug(
            f"[LayerwiseWorker] __init__ started: worker_id={worker_id}, "
            f"tp_group_size={tp_group_size}, "
            f"enable_eventfd={enable_eventfd}, "
            f"num_gpu_blocks={[len(b) for b in gpu_blocks]}, "
            f"multi_group={'yes' if layer_groups is not None else 'no'}")
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        assert len(gpu_blocks) == tp_group_size, f"len(gpu_blocks) = {len(gpu_blocks)}, tp_group_size = {tp_group_size}"
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        # Bind CUDA device before any CUDA API (host-register / IPC import).
        # Under DP each LayerwiseWorker owns one GPU; without this every worker
        # would create a default context on GPU0 and starve it.
        if gpu_blocks and gpu_blocks[0]:
            self._ensure_cuda_device(gpu_blocks[0][0].device)
        # Layerwise ops carry their block IDs directly; launch_transfer pins
        # those per-op tensors. No GPU work reads the shared op buffer here.
        # Registering it would expose this worker's queues to unrelated
        # USERPTR invalidations of the shared buffer on ROCm.
        imported_gpu_blocks = []
        for handles_in_one_gpu in gpu_blocks:
            imported_gpu_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
        self.gpu_blocks = imported_gpu_blocks
        self.dtype = dtype # note this should be quantized data type (uint8 in multi-group)
        self.kv_dim = gpu_kv_layouts[0].kv_dim
        self.num_kv_heads = gpu_kv_layouts[0].num_kv_heads
        self._mixed_rank_layout = bool(
            self.num_kv_heads == 1 and gpu_layouts_per_group
            and any(group[0].num_kv_heads > 1 for group in gpu_layouts_per_group)
        )
        if self._mixed_rank_layout and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "all_write":
            raise ValueError("Mixed private and shared layerwise groups require shared host rows")
        if self._mixed_rank_layout or (layer_groups and any(g.tp_replicated for g in layer_groups)):
            # Native H2D uses each group's rank stride in this mode. Shared
            # regions have zero stride, including next to private draft rows.
            self.num_kv_heads = max(2, self.num_kv_heads)

        self.num_gpus = len(self.gpu_blocks)
        self.tp_group_size = tp_group_size
        # Pre-computed UDS socket path.  Both ends (this worker and the
        # sglang connector) derive the path from the same ModelConfig
        # fields (pp_rank / dp_rank / node_rank / is_multinode_tp), so no
        # env-var plumbing between processes is required.
        self.layerwise_eventfd_socket = layerwise_eventfd_socket

        # ``num_layers`` is the *original* layer count for this PP stage —
        # the framework's per-layer eventfd index space. Same field is used
        # in both single-group and multi-group modes.  In multi-group mode
        # ``cpu_kv_layout.num_layer`` is the authoritative full-stage count
        # (set by storage_engine to ``num_layers_per_pp_stage``); per-group
        # ``gpu_kv_layouts[gi].num_layer`` is the GROUP's layer count (subset
        # of full stage), so we must NOT use it as the original-layer index
        # space — that would make ``layer_indices`` go out of range.
        if layer_groups is not None:
            self.num_layers = stage_num_layers if stage_num_layers is not None else cpu_kv_layout.num_layer
        else:
            self.num_layers = gpu_kv_layouts[0].num_layer

        self.has_multi_group = (
            layer_groups is not None
            and gpu_blocks_per_group is not None
            and gpu_layouts_per_group is not None
        )

        num_blocks_first_gpu = len(imported_gpu_blocks[0]) if imported_gpu_blocks else 0
        if num_blocks_first_gpu == 1:
            self.gpu_block_type_ = 1  # TRTLLM
        elif num_blocks_first_gpu == self.num_layers:
            self.gpu_block_type_ = 0  # VLLM
        elif num_blocks_first_gpu == self.num_layers * 2:
            self.gpu_block_type_ = 2  # SGLANG
        elif self.has_multi_group:
            # In multi-group mode the legacy ``gpu_blocks`` list is the
            # aggregated per-rank view; per-group tensors live in
            # ``gpu_blocks_per_group``. Skip the legacy-shape check.
            self.gpu_block_type_ = -1
        else:
            raise ValueError(f"Invalid GPU block type: {num_blocks_first_gpu}")

        flexkv_logger.debug(f"[LayerwiseWorker] About to receive eventfds, enable_eventfd={enable_eventfd}")
        if enable_eventfd:
            layer_eventfds_tensor = self._receive_eventfds_from_sglang(tp_group_size)
        else:
            layer_eventfds_tensor = torch.empty(0, dtype=torch.int32)
        flexkv_logger.debug(f"[LayerwiseWorker] Eventfds received, tensor shape={layer_eventfds_tensor.shape}")

        # initialize CPU storage
        flexkv_logger.info(f"[LayerwiseWorker] Pinning CPU Memory: "
                           f"{cpu_blocks.numel() * cpu_blocks.element_size() / (1024 ** 3):.2f} GB")
        self._register_host_tensor(
            cpu_blocks,
            "layerwise_cpu_kv_pool",
            align_bytes=host_register_align_bytes(cpu_kv_layout, dtype),
        )
        flexkv_logger.debug("[LayerwiseWorker] CPU memory pinned successfully")
        self.cpu_blocks = cpu_blocks

        self.has_swa_multi_group = (
            swa_layer_groups is not None
            and swa_gpu_blocks_per_group is not None
            and swa_gpu_layouts_per_group is not None
            and swa_cpu_blocks is not None
        )
        if self.has_swa_multi_group and swa_gpu_blocks is not None:
            raise ValueError(
                "[LayerwiseWorker] pass either uniform swa_gpu_blocks or "
                "swa_layer_groups/swa_gpu_blocks_per_group, not both"
            )

        self.has_swa = (
            (swa_gpu_blocks is not None and swa_cpu_blocks is not None)
            or self.has_swa_multi_group
        )
        self._swa_layer_groups = swa_layer_groups
        self._swa_gpu_blocks_per_group = swa_gpu_blocks_per_group
        self._swa_gpu_layouts_per_group = swa_gpu_layouts_per_group

        if self.has_swa_multi_group:
            assert swa_cpu_blocks is not None
            swa_cpu_blocks = materialize_worker_tensor(swa_cpu_blocks)
            swa_align_dtype = swa_dtype if swa_dtype is not None else dtype
            assert swa_cpu_kv_layout is not None
            self._register_host_tensor(
                swa_cpu_blocks,
                "layerwise_swa_cpu_pool",
                align_bytes=host_register_align_bytes(
                    swa_cpu_kv_layout, swa_align_dtype
                ),
            )
            flexkv_logger.info(
                "[LayerwiseWorker] SWA multi-group CPU memory pinned successfully")
            self.swa_cpu_blocks = swa_cpu_blocks
            self._swa_cpu_kv_layout = swa_cpu_kv_layout
            self._swa_ssd_files = swa_ssd_files if swa_ssd_files is not None else {}
            self._swa_ssd_kv_layout = swa_ssd_kv_layout
            self._swa_num_blocks_per_file = swa_num_blocks_per_file
            self._swa_enable_ssd = len(self._swa_ssd_files) > 0
        elif self.has_swa:
            assert swa_gpu_blocks is not None
            assert len(swa_gpu_blocks) == self.num_gpus, (
                f"len(swa_gpu_blocks)={len(swa_gpu_blocks)} != num_gpus={self.num_gpus}"
            )
            imported_swa_gpu_blocks: List[List[torch.Tensor]] = []
            for handles_in_one_gpu in swa_gpu_blocks:
                imported_swa_gpu_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
            self.swa_gpu_blocks = imported_swa_gpu_blocks
            swa_cpu_blocks = materialize_worker_tensor(swa_cpu_blocks)
            self.swa_dtype = swa_dtype if swa_dtype is not None else self.dtype
            assert swa_cpu_kv_layout is not None
            self._register_host_tensor(
                swa_cpu_blocks,
                "layerwise_swa_cpu_pool",
                align_bytes=host_register_align_bytes(
                    swa_cpu_kv_layout, self.swa_dtype
                ),
            )
            flexkv_logger.info("[LayerwiseWorker] SWA CPU memory pinned successfully")
            self.swa_cpu_blocks = swa_cpu_blocks
            self.swa_num_layers = swa_cpu_kv_layout.num_layer

            # Keep layouts/dtype on self for stride derivation in _init_single_group
            self._swa_gpu_kv_layouts = swa_gpu_kv_layouts
            self._swa_cpu_kv_layout = swa_cpu_kv_layout

            # SSD-side SWA (optional; mirrors main-KV ssd handling)
            self._swa_ssd_files = swa_ssd_files if swa_ssd_files is not None else {}
            self._swa_ssd_kv_layout = swa_ssd_kv_layout
            self._swa_num_blocks_per_file = swa_num_blocks_per_file
            self._swa_enable_ssd = len(self._swa_ssd_files) > 0
            self._swa_num_files = sum(len(fl) for fl in self._swa_ssd_files.values()) \
                                        if self._swa_enable_ssd else 0
        else:
            self._swa_enable_ssd = False

        if self.has_swa and not self.has_swa_multi_group:
            self._init_swa_strides()

        self.use_ce_transfer_h2d = use_ce_transfer_h2d
        self.use_ce_transfer_d2h = use_ce_transfer_d2h
        self.h2d_cta_num = h2d_cta_num
        self.d2h_cta_num = d2h_cta_num
        self.kv_shared_across_ranks_mode = GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode
        if layer_groups and any(getattr(g, "layer_shard_size", 1) > 1 for g in layer_groups):
            self.kv_shared_across_ranks_mode = "layer_sharded"
        self.layerwise_notify_mode = GLOBAL_CONFIG_FROM_ENV.layerwise_notify_mode

        # initialize SSD storage (file count etc. — strides handled per-group below)
        self.enable_ssd = len(ssd_files) > 0
        self.ssd_files = ssd_files
        if self.enable_ssd:
            self.num_blocks_per_file = num_blocks_per_file
            self.num_files = sum(len(file_list) for file_list in ssd_files.values())
            self.round_robin = 1
        else:
            self.num_blocks_per_file = 0
            self.round_robin = 1

        if self.has_multi_group:
            self._init_multi_group(
                cpu_kv_layout=cpu_kv_layout,
                ssd_kv_layout=ssd_kv_layout,
                ssd_files=ssd_files,
                layer_groups=layer_groups,
                gpu_blocks_per_group=gpu_blocks_per_group,
                gpu_layouts_per_group=gpu_layouts_per_group,
                cpu_blocks=cpu_blocks,
                layer_eventfds_tensor=layer_eventfds_tensor,
                tp_group_size=tp_group_size,
            )
        else:
            self._init_single_group(
                gpu_kv_layouts=gpu_kv_layouts,
                cpu_kv_layout=cpu_kv_layout,
                ssd_kv_layout=ssd_kv_layout,
                ssd_files=ssd_files,
                cpu_blocks=cpu_blocks,
                layer_eventfds_tensor=layer_eventfds_tensor,
                tp_group_size=tp_group_size,
            )

        self._bytes_per_block = getattr(self, "cpu_chunk_size_in_bytes", 0) * self.num_layers * self.kv_dim

        if self.has_swa_multi_group:
            self._bind_swa_multi_group(tp_group_size)
        if self.has_multi_group:
            self._init_hsa_backend(tp_group_size)

        flexkv_logger.info(f"[LayerwiseWorker] __init__ completed successfully, worker_id={worker_id}")

    def _init_swa_strides(self) -> None:
        """Derive SWA byte strides (shared by single- and multi-group paths)."""
        swa_cpu_layout = self._swa_cpu_kv_layout
        swa_dtype_size = self.swa_dtype.itemsize if self.swa_dtype is not None else self.dtype.itemsize

        self.swa_gpu_chunk_sizes_in_bytes = [
            layout.get_chunk_size() * swa_dtype_size for layout in self._swa_gpu_kv_layouts]
        self.swa_gpu_kv_strides_in_bytes = [
            layout.get_kv_stride() * swa_dtype_size for layout in self._swa_gpu_kv_layouts]
        self.swa_gpu_block_strides_in_bytes = [
            layout.get_block_stride() * swa_dtype_size for layout in self._swa_gpu_kv_layouts]
        self.swa_gpu_layer_strides_in_bytes = [
            layout.get_layer_stride() * swa_dtype_size for layout in self._swa_gpu_kv_layouts]

        self.swa_cpu_chunk_size_in_bytes = swa_cpu_layout.get_chunk_size() * swa_dtype_size
        self.swa_cpu_block_stride_in_bytes = swa_cpu_layout.get_block_stride() * swa_dtype_size
        self.swa_cpu_kv_stride_in_bytes = swa_cpu_layout.get_kv_stride() * swa_dtype_size
        self.swa_cpu_layer_stride_in_bytes = swa_cpu_layout.get_layer_stride() * swa_dtype_size
        self.swa_h2d_cpu_kv_stride_in_bytes = self.swa_cpu_kv_stride_in_bytes
        self.swa_h2d_cpu_layer_stride_in_bytes = self.swa_cpu_layer_stride_in_bytes
        self.swa_cpu_tp_stride_in_bytes = self.swa_cpu_block_stride_in_bytes // self.tp_group_size

        if self._swa_enable_ssd:
            swa_ssd_per_file = self._swa_ssd_kv_layout.div_block(
                self._swa_num_files, padding=True)
            self.swa_ssd_kv_stride_in_bytes = swa_ssd_per_file.get_kv_stride() * swa_dtype_size
            self.swa_ssd_layer_stride_in_bytes = swa_ssd_per_file.get_layer_stride() * swa_dtype_size
            self.swa_ssd_block_stride_in_bytes = swa_ssd_per_file.get_block_stride() * swa_dtype_size
        else:
            self.swa_ssd_kv_stride_in_bytes = 0
            self.swa_ssd_layer_stride_in_bytes = 0
            self.swa_ssd_block_stride_in_bytes = 0

        self.swa_gpu_kv_strides_tensor = torch.tensor(
            self.swa_gpu_kv_strides_in_bytes, dtype=torch.int64)
        self.swa_gpu_block_strides_tensor = torch.tensor(
            self.swa_gpu_block_strides_in_bytes, dtype=torch.int64)
        self.swa_gpu_layer_strides_tensor = torch.tensor(
            self.swa_gpu_layer_strides_in_bytes, dtype=torch.int64)
        self.swa_gpu_chunk_sizes_tensor = torch.tensor(
            self.swa_gpu_chunk_sizes_in_bytes, dtype=torch.int64)

        assert self.swa_num_layers == self.num_layers, (
            f"SWA num_layers ({self.swa_num_layers}) must equal main-KV num_layers "
            f"({self.num_layers}) for fused layerwise — per-layer eventfd index space is shared")

        flexkv_logger.info(
            f"[LayerwiseWorker] SWA strides ready: "
            f"cpu_block_stride={self.swa_cpu_block_stride_in_bytes}, "
            f"cpu_layer_stride={self.swa_cpu_layer_stride_in_bytes}, "
            f"cpu_chunk={self.swa_cpu_chunk_size_in_bytes}, "
            f"swa_ssd={self._swa_enable_ssd}, multi_group={self.has_multi_group}")

    def _swa_init_kwargs(self) -> Dict[str, Any]:
        # Heterogeneous SWA/state is bound via init_swa_multi_group() after the
        # LayerwiseTransferGroup is constructed; do not pass uniform sidecar args.
        if not self.has_swa or self.has_swa_multi_group:
            return {"has_swa": False}
        return dict(
            has_swa=True,
            swa_gpu_blocks=self.swa_gpu_blocks,
            swa_cpu_blocks=self.swa_cpu_blocks,
            swa_ssd_files=self._swa_ssd_files,
            swa_gpu_kv_strides_tensor=self.swa_gpu_kv_strides_tensor,
            swa_gpu_block_strides_tensor=self.swa_gpu_block_strides_tensor,
            swa_gpu_layer_strides_tensor=self.swa_gpu_layer_strides_tensor,
            swa_gpu_chunk_sizes_tensor=self.swa_gpu_chunk_sizes_tensor,
        )

    def _swa_transfer_kwargs(
        self,
        swa_src_h2d: Optional[torch.Tensor],
        swa_dst_h2d: Optional[torch.Tensor],
        swa_src_disk2h: Optional[torch.Tensor],
        swa_dst_disk2h: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        empty = torch.empty(0, dtype=torch.int64)
        if not self.has_swa:
            # pybind cannot match layerwise_transfer_multi_group when the four
            # SWA tensor kwargs are omitted; pass explicit empty tensors.
            return dict(
                swa_h2d_src=empty,
                swa_h2d_dst=empty,
                swa_disk2h_src=empty,
                swa_disk2h_dst=empty,
                swa_cpu_kv_stride_in_bytes=0,
                swa_cpu_layer_stride_in_bytes=0,
                swa_cpu_block_stride_in_bytes=0,
                swa_cpu_chunk_size_in_bytes=0,
                swa_h2d_cpu_kv_stride_in_bytes=0,
                swa_h2d_cpu_layer_stride_in_bytes=0,
                swa_cpu_tp_stride_in_bytes=0,
                swa_ssd_layer_stride_in_bytes=0,
                swa_ssd_kv_stride_in_bytes=0,
                swa_num_blocks_per_file=0,
            )
        # Multi-group SWA/state reads strides from GroupParams at init time;
        # only block ids matter for the transfer call.
        if self.has_swa_multi_group:
            return dict(
                swa_h2d_src=swa_src_h2d if swa_src_h2d is not None else empty,
                swa_h2d_dst=swa_dst_h2d if swa_dst_h2d is not None else empty,
                swa_disk2h_src=swa_src_disk2h if swa_src_disk2h is not None else empty,
                swa_disk2h_dst=swa_dst_disk2h if swa_dst_disk2h is not None else empty,
                swa_cpu_kv_stride_in_bytes=0,
                swa_cpu_layer_stride_in_bytes=0,
                swa_cpu_block_stride_in_bytes=0,
                swa_cpu_chunk_size_in_bytes=0,
                swa_h2d_cpu_kv_stride_in_bytes=0,
                swa_h2d_cpu_layer_stride_in_bytes=0,
                swa_cpu_tp_stride_in_bytes=0,
                swa_ssd_layer_stride_in_bytes=0,
                swa_ssd_kv_stride_in_bytes=0,
                swa_num_blocks_per_file=self._swa_num_blocks_per_file,
            )
        return dict(
            swa_h2d_src=swa_src_h2d if swa_src_h2d is not None else empty,
            swa_h2d_dst=swa_dst_h2d if swa_dst_h2d is not None else empty,
            swa_disk2h_src=swa_src_disk2h if swa_src_disk2h is not None else empty,
            swa_disk2h_dst=swa_dst_disk2h if swa_dst_disk2h is not None else empty,
            swa_cpu_kv_stride_in_bytes=self.swa_cpu_kv_stride_in_bytes,
            swa_cpu_layer_stride_in_bytes=self.swa_cpu_layer_stride_in_bytes,
            swa_cpu_block_stride_in_bytes=self.swa_cpu_block_stride_in_bytes,
            swa_cpu_chunk_size_in_bytes=self.swa_cpu_chunk_size_in_bytes,
            swa_h2d_cpu_kv_stride_in_bytes=self.swa_h2d_cpu_kv_stride_in_bytes,
            swa_h2d_cpu_layer_stride_in_bytes=self.swa_h2d_cpu_layer_stride_in_bytes,
            swa_cpu_tp_stride_in_bytes=self.swa_cpu_tp_stride_in_bytes,
            swa_ssd_layer_stride_in_bytes=self.swa_ssd_layer_stride_in_bytes,
            swa_ssd_kv_stride_in_bytes=self.swa_ssd_kv_stride_in_bytes,
            swa_num_blocks_per_file=self._swa_num_blocks_per_file,
        )

    def _compute_multi_group_tables(
        self,
        layer_groups: List[LayerGroupSpec],
        gpu_blocks_per_group: List[List[List[TensorSharedHandle]]],
        gpu_layouts_per_group: List[List[KVCacheLayout]],
        cpu_kv_layout: KVCacheLayout,
        tp_group_size: int,
        host_offset: int = 0,
        rank_sharded_state: bool = False,
    ) -> Dict[str, Any]:
        """Build stride/offset tables + imported GPU tensors for one multi-group pool."""
        if cpu_kv_layout.type != KVCacheLayoutType.BLOCKFIRST:
            raise ValueError(
                "[LayerwiseWorker multi-group] only BLOCKFIRST CPU layout is "
                f"supported, got {cpu_kv_layout.type}"
            )
        kv_dim = 1 if rank_sharded_state else self.kv_dim
        tpb = cpu_kv_layout.tokens_per_block
        num_original_layers = self.num_layers
        layer_member_map = build_layer_member_map(layer_groups, num_original_layers)
        layer_members = [list(m) for m in layer_member_map.members]

        cpu_block_stride = cpu_kv_layout.get_block_stride()
        cpu_tp_stride = cpu_block_stride // tp_group_size

        group_num_layers: List[int] = []
        group_cpu_offset_bytes: List[int] = []
        group_ssd_offset_bytes: List[int] = []
        group_cpu_layer_strides: List[int] = []
        group_cpu_kv_strides: List[int] = []
        group_ssd_layer_strides: List[int] = []
        group_ssd_kv_strides: List[int] = []
        group_chunk_sizes: List[int] = []
        group_h2d_cpu_kv_strides: List[int] = []
        group_h2d_cpu_layer_strides: List[int] = []
        group_cpu_block_strides: List[int] = []
        group_cpu_tp_strides: List[int] = []
        group_gpu_kv_strides: List[int] = []
        group_gpu_block_strides: List[int] = []
        group_gpu_layer_strides: List[int] = []
        group_gpu_chunk_sizes: List[int] = []
        gpu_blocks_per_group_tensors: List[List[List[torch.Tensor]]] = []

        offset_bytes = host_offset
        for gi, g in enumerate(layer_groups):
            dtype_size_g = (g.dtype or self.dtype).itemsize
            tpb_g = tpb // g.compress_ratio
            chunk_elements = tpb_g * g.num_kv_heads * g.head_size
            chunk_size_bytes = chunk_elements * dtype_size_g
            layer_stride_bytes = kv_dim * chunk_size_bytes
            kv_stride_bytes = chunk_size_bytes

            group_num_layers.append(g.num_layers)
            group_cpu_offset_bytes.append(offset_bytes)
            group_ssd_offset_bytes.append(offset_bytes)
            group_cpu_layer_strides.append(layer_stride_bytes)
            group_cpu_kv_strides.append(kv_stride_bytes)
            group_ssd_layer_strides.append(layer_stride_bytes)
            group_ssd_kv_strides.append(kv_stride_bytes)
            group_chunk_sizes.append(chunk_size_bytes)
            group_h2d_cpu_kv_strides.append(kv_stride_bytes)
            group_h2d_cpu_layer_strides.append(layer_stride_bytes)
            group_cpu_block_strides.append(cpu_block_stride)
            group_stride, group_span = cpu_tp_stride, g.num_layers * layer_stride_bytes
            if any(group.tp_replicated for group in (cpu_kv_layout.layer_groups or ())):
                group_stride, group_span = cpu_kv_layout.group_region(g)
            elif (not rank_sharded_state and getattr(self, "_mixed_rank_layout", False)
                  and gpu_layouts_per_group[gi][0].num_kv_heads == 1):
                group_stride = 0
            group_cpu_tp_strides.append(group_stride)

            group_blocks_per_device = gpu_blocks_per_group[gi]
            group_layouts_per_device = gpu_layouts_per_group[gi]
            if len(group_blocks_per_device) != self.num_gpus:
                raise ValueError(
                    f"[LayerwiseWorker multi-group] gpu_blocks_per_group[{gi}] "
                    f"has {len(group_blocks_per_device)} devices, expected "
                    f"{self.num_gpus}"
                )

            imported_group_blocks: List[List[torch.Tensor]] = []
            for handles_for_device in group_blocks_per_device:
                imported_group_blocks.append(self._import_tensor_handles(handles_for_device))
            if rank_sharded_state:
                for buffers, layout in zip(imported_group_blocks, group_layouts_per_device, strict=True):
                    validate_state_buffers(buffers, g, layout)
            gpu_blocks_per_group_tensors.append(imported_group_blocks)

            for layout in group_layouts_per_device:
                group_gpu_kv_strides.append(layout.get_kv_stride() * dtype_size_g)
                group_gpu_block_strides.append(layout.get_block_stride() * dtype_size_g)
                group_gpu_layer_strides.append(layout.get_layer_stride() * dtype_size_g)
                group_gpu_chunk_sizes.append(layout.get_chunk_size() * dtype_size_g)

            offset_bytes += group_span

        return dict(
            layer_members=layer_members,
            group_num_layers=group_num_layers,
            group_cpu_offset_bytes=group_cpu_offset_bytes,
            group_ssd_offset_bytes=group_ssd_offset_bytes,
            group_cpu_layer_strides=group_cpu_layer_strides,
            group_cpu_kv_strides=group_cpu_kv_strides,
            group_ssd_layer_strides=group_ssd_layer_strides,
            group_ssd_kv_strides=group_ssd_kv_strides,
            group_chunk_sizes=group_chunk_sizes,
            group_h2d_cpu_kv_strides=group_h2d_cpu_kv_strides,
            group_h2d_cpu_layer_strides=group_h2d_cpu_layer_strides,
            group_cpu_block_strides=group_cpu_block_strides,
            group_cpu_tp_strides=group_cpu_tp_strides,
            group_gpu_kv_strides=group_gpu_kv_strides,
            group_gpu_block_strides=group_gpu_block_strides,
            group_gpu_layer_strides=group_gpu_layer_strides,
            group_gpu_chunk_sizes=group_gpu_chunk_sizes,
            gpu_blocks_per_group_tensors=gpu_blocks_per_group_tensors,
            cpu_block_stride=cpu_block_stride,
            cpu_tp_stride=cpu_tp_stride,
        )

    def _bind_swa_multi_group(self, tp_group_size: int) -> None:
        """Attach heterogeneous SWA/state groups onto the C++ transfer group."""
        if not self.has_multi_group:
            raise ValueError(
                "[LayerwiseWorker] SWA/state multi-group requires main-KV "
                "multi-group (layerwise_transfer_multi_group path)"
            )
        assert self._swa_layer_groups is not None
        assert self._swa_gpu_blocks_per_group is not None
        assert self._swa_gpu_layouts_per_group is not None
        assert self._swa_cpu_kv_layout is not None

        tables = self._compute_multi_group_tables(
            layer_groups=self._swa_layer_groups,
            gpu_blocks_per_group=self._swa_gpu_blocks_per_group,
            gpu_layouts_per_group=self._swa_gpu_layouts_per_group,
            cpu_kv_layout=self._swa_cpu_kv_layout,
            tp_group_size=tp_group_size,
            host_offset=getattr(self, "_sidecar_host_offset", 0),
            rank_sharded_state=getattr(self, "_rank_sharded_state", False),
        )
        # Same IPC lifetime rule as main multi-group: C++ stores raw
        # data_ptr only, so Python must retain the imported tensors.
        self.swa_gpu_blocks_per_group_tensors = tables[
            "gpu_blocks_per_group_tensors"
        ]
        self._hsa_swa_tables = tables
        flexkv_logger.info(
            f"[LayerwiseWorker] Binding SWA multi-group: "
            f"{len(self._swa_layer_groups)} groups, "
            f"block_stride={tables['cpu_block_stride']}"
        )
        self.layerwise_transfer_group.init_swa_multi_group(
            swa_gpu_blocks_per_group=self.swa_gpu_blocks_per_group_tensors,
            swa_cpu_blocks=self.swa_cpu_blocks,
            swa_ssd_files=self._swa_ssd_files,
            swa_layer_members=tables["layer_members"],
            swa_group_num_layers=tables["group_num_layers"],
            swa_group_cpu_offset_bytes=tables["group_cpu_offset_bytes"],
            swa_group_ssd_offset_bytes=tables["group_ssd_offset_bytes"],
            swa_group_cpu_layer_strides=tables["group_cpu_layer_strides"],
            swa_group_cpu_kv_strides=tables["group_cpu_kv_strides"],
            swa_group_ssd_layer_strides=tables["group_ssd_layer_strides"],
            swa_group_ssd_kv_strides=tables["group_ssd_kv_strides"],
            swa_group_chunk_sizes=tables["group_chunk_sizes"],
            swa_group_h2d_cpu_kv_strides=tables["group_h2d_cpu_kv_strides"],
            swa_group_h2d_cpu_layer_strides=tables["group_h2d_cpu_layer_strides"],
            swa_group_cpu_block_strides=tables["group_cpu_block_strides"],
            swa_group_cpu_tp_strides=tables["group_cpu_tp_strides"],
            swa_group_gpu_kv_strides=tables["group_gpu_kv_strides"],
            swa_group_gpu_block_strides=tables["group_gpu_block_strides"],
            swa_group_gpu_layer_strides=tables["group_gpu_layer_strides"],
            swa_group_gpu_chunk_sizes=tables["group_gpu_chunk_sizes"],
            iouring_entries=GLOBAL_CONFIG_FROM_ENV.iouring_entries,
            iouring_flags=GLOBAL_CONFIG_FROM_ENV.iouring_flags,
            **({"rank_sharded_state": True} if getattr(self, "_rank_sharded_state", False) else {}),
        )

    # ------------------------------------------------------------------
    # Single-group init (legacy)
    # ------------------------------------------------------------------
    def _init_single_group(
        self,
        gpu_kv_layouts: List[KVCacheLayout],
        cpu_kv_layout: KVCacheLayout,
        ssd_kv_layout: KVCacheLayout,
        ssd_files: Dict[int, List[str]],
        cpu_blocks: torch.Tensor,
        layer_eventfds_tensor: torch.Tensor,
        tp_group_size: int,
    ) -> None:
        # here the chunk size doesn't include the layer info
        self.gpu_chunk_sizes_in_bytes = [gpu_kv_layout.get_chunk_size() * self.dtype.itemsize \
                                for gpu_kv_layout in gpu_kv_layouts]
        self.gpu_kv_strides_in_bytes = [gpu_kv_layout.get_kv_stride() * self.dtype.itemsize \
                                for gpu_kv_layout in gpu_kv_layouts]
        self.gpu_block_strides_in_bytes = [gpu_kv_layout.get_block_stride() * self.dtype.itemsize \
                                for gpu_kv_layout in gpu_kv_layouts]
        self.gpu_layer_strides_in_bytes = [gpu_kv_layout.get_layer_stride() * self.dtype.itemsize \
                                for gpu_kv_layout in gpu_kv_layouts]

        self.cpu_chunk_size_in_bytes = cpu_kv_layout.get_chunk_size() * self.dtype.itemsize
        self.cpu_block_stride_in_bytes = cpu_kv_layout.get_block_stride() * self.dtype.itemsize
        # Full CPU strides (for SSD->CPU, which transfers all TP ranks' data)
        self.cpu_kv_stride_in_bytes = cpu_kv_layout.get_kv_stride() * self.dtype.itemsize
        self.cpu_layer_stride_in_bytes = cpu_kv_layout.get_layer_stride() * self.dtype.itemsize
        # TP-divided CPU strides (for CPU->GPU, each rank reads its own portion)
        if cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST and self.num_kv_heads > 1:
            cpu_kv_layout_tp = cpu_kv_layout.div_head(self.tp_group_size)
        else:
            cpu_kv_layout_tp = cpu_kv_layout
        self.cpu_tp_stride_in_bytes = self.cpu_block_stride_in_bytes // self.tp_group_size
        self.h2d_cpu_kv_stride_in_bytes = cpu_kv_layout_tp.get_kv_stride() * self.dtype.itemsize
        self.h2d_cpu_layer_stride_in_bytes = cpu_kv_layout_tp.get_layer_stride() * self.dtype.itemsize

        if self.enable_ssd:
            ssd_kv_layout_per_file = ssd_kv_layout.div_block(self.num_files, padding=True)
            self.ssd_kv_stride_in_bytes = ssd_kv_layout_per_file.get_kv_stride() * self.dtype.itemsize
            self.ssd_layer_stride_in_bytes = ssd_kv_layout_per_file.get_layer_stride() * self.dtype.itemsize
            self.ssd_block_stride_in_bytes = ssd_kv_layout_per_file.get_block_stride() * self.dtype.itemsize
        else:
            self.ssd_kv_stride_in_bytes = 0
            self.ssd_layer_stride_in_bytes = 0
            self.ssd_block_stride_in_bytes = 0

        gpu_kv_strides_tensor = torch.tensor(self.gpu_kv_strides_in_bytes, dtype=torch.int64)
        gpu_block_strides_tensor = torch.tensor(self.gpu_block_strides_in_bytes, dtype=torch.int64)
        gpu_chunk_sizes_tensor = torch.tensor(self.gpu_chunk_sizes_in_bytes, dtype=torch.int64)
        gpu_layer_strides_tensor = torch.tensor(self.gpu_layer_strides_in_bytes, dtype=torch.int64)

        flexkv_logger.debug("[LayerwiseWorker] Creating LayerwiseTransferGroup (single-group)...")

        self.layerwise_transfer_group = LayerwiseTransferGroup(
            self.num_gpus, self.gpu_blocks, cpu_blocks, ssd_files,
            self.num_layers,
            gpu_kv_strides_tensor, gpu_block_strides_tensor,
            gpu_layer_strides_tensor, gpu_chunk_sizes_tensor,
            GLOBAL_CONFIG_FROM_ENV.iouring_entries,
            GLOBAL_CONFIG_FROM_ENV.iouring_flags,
            layer_eventfds_tensor, tp_group_size,
            GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
            GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
            GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
            (cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST),
            self.num_kv_heads,
            ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
            ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
            ssd_io_opt=GLOBAL_CONFIG_FROM_ENV.ssd_io_opt,
            **self._swa_init_kwargs(),
        )

    # ------------------------------------------------------------------
    # Multi-group init
    # ------------------------------------------------------------------
    def _init_multi_group(
        self,
        cpu_kv_layout: KVCacheLayout,
        ssd_kv_layout: KVCacheLayout,
        ssd_files: Dict[int, List[str]],
        layer_groups: List[LayerGroupSpec],
        gpu_blocks_per_group: List[List[List[TensorSharedHandle]]],
        gpu_layouts_per_group: List[List[KVCacheLayout]],
        cpu_blocks: torch.Tensor,
        layer_eventfds_tensor: torch.Tensor,
        tp_group_size: int,
    ) -> None:
        """Initialize per-group params for the multi-group LayerwiseTransferGroup.

        CPU/SSD buffers are byte-flat (uint8) in multi-group mode. Each group's
        CPU region starts at ``cpu_offset_bytes`` inside a block and is sized
        per ``g.num_kv_heads * g.head_size * dtype_size_g`` (per-token). The
        SSD layout mirrors the CPU layout.
        """
        if self.enable_ssd and ssd_kv_layout.type != KVCacheLayoutType.BLOCKFIRST:
            raise ValueError(
                "[LayerwiseWorker multi-group] only BLOCKFIRST SSD layout is "
                f"supported, got {ssd_kv_layout.type}"
            )

        tables = self._compute_multi_group_tables(
            layer_groups=layer_groups,
            gpu_blocks_per_group=gpu_blocks_per_group,
            gpu_layouts_per_group=gpu_layouts_per_group,
            cpu_kv_layout=cpu_kv_layout,
            tp_group_size=tp_group_size,
            host_offset=getattr(self, "_stage_host_offset", 0),
        )

        self.layer_groups = layer_groups
        self.group_cpu_block_stride = tables["cpu_block_stride"]
        self.layer_member_map = build_layer_member_map(layer_groups, self.num_layers)
        # Keep imported CUDA IPC tensors alive: C++ only stores data_ptr().
        # Dropping these refs closes the IPC mapping and causes illegal
        # memory access on the next H2D/D2H launch.
        self.gpu_blocks_per_group_tensors = tables["gpu_blocks_per_group_tensors"]

        flexkv_logger.info(
            f"[LayerwiseWorker multi-group] {len(layer_groups)} groups, "
            f"num_original_layers={self.num_layers}, "
            f"block_stride={tables['cpu_block_stride']}, "
            f"tp_stride={tables['cpu_tp_stride']}"
        )

        flexkv_logger.debug("[LayerwiseWorker] Creating LayerwiseTransferGroup (multi-group)...")
        self.layerwise_transfer_group = LayerwiseTransferGroup(
            num_gpus=self.num_gpus,
            gpu_blocks_per_group=self.gpu_blocks_per_group_tensors,
            cpu_blocks=cpu_blocks,
            ssd_files=ssd_files,
            num_original_layers=self.num_layers,
            layer_members=tables["layer_members"],
            group_num_layers=tables["group_num_layers"],
            group_cpu_offset_bytes=tables["group_cpu_offset_bytes"],
            group_ssd_offset_bytes=tables["group_ssd_offset_bytes"],
            group_cpu_layer_strides=tables["group_cpu_layer_strides"],
            group_cpu_kv_strides=tables["group_cpu_kv_strides"],
            group_ssd_layer_strides=tables["group_ssd_layer_strides"],
            group_ssd_kv_strides=tables["group_ssd_kv_strides"],
            group_chunk_sizes=tables["group_chunk_sizes"],
            group_h2d_cpu_kv_strides=tables["group_h2d_cpu_kv_strides"],
            group_h2d_cpu_layer_strides=tables["group_h2d_cpu_layer_strides"],
            group_cpu_block_strides=tables["group_cpu_block_strides"],
            group_cpu_tp_strides=tables["group_cpu_tp_strides"],
            group_gpu_kv_strides=tables["group_gpu_kv_strides"],
            group_gpu_block_strides=tables["group_gpu_block_strides"],
            group_gpu_layer_strides=tables["group_gpu_layer_strides"],
            group_gpu_chunk_sizes=tables["group_gpu_chunk_sizes"],
            iouring_entries=GLOBAL_CONFIG_FROM_ENV.iouring_entries,
            iouring_flags=GLOBAL_CONFIG_FROM_ENV.iouring_flags,
            layer_eventfds_tensor=layer_eventfds_tensor,
            tp_size=tp_group_size,
            ce_segment_threshold=GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
            ce_path_opt=GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
            ce_enable_memcpy2d=GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
            is_blockfirst=(cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST),
            num_kv_heads=self.num_kv_heads,
            ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
            ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
            ssd_io_opt=GLOBAL_CONFIG_FROM_ENV.ssd_io_opt,
            **self._swa_init_kwargs(),
        )

        self._hsa_main_tables = tables
        self._hsa_main_cpu_blocks = cpu_blocks
        self._hsa_eventfds = layer_eventfds_tensor
        self._hsa_backend = None

    def _init_hsa_backend(self, tp_group_size: int) -> None:
        if GLOBAL_CONFIG_FROM_ENV.rocm_layerwise_hsa and not getattr(self, "_rank_sharded_state", False):
            from flexkv.transfer.hsa_layerwise import HsaLayerwiseBackend, UnsupportedLayout
            reason = None
            if not (torch.version.hip and not self.enable_ssd and not self._swa_enable_ssd
                    and self.use_ce_transfer_h2d and self.kv_dim == 1
                    and self.num_kv_heads == 1
                    and self.kv_shared_across_ranks_mode in ('layer_sharded', 'sharded')
                    and self.layerwise_notify_mode == 'hostfunc'
                    and self.num_gpus == tp_group_size
                    and GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d
                    and GLOBAL_CONFIG_FROM_ENV.ce_path_opt):
                reason = 'requires_rocm_sharded_l2_ce_rectangles'
            else:
                try:
                    self._hsa_backend = HsaLayerwiseBackend(
                        self._hsa_main_cpu_blocks, self._hsa_main_tables, self._hsa_eventfds,
                        self.num_gpus, self.num_layers,
                        segment_threshold=GLOBAL_CONFIG_FROM_ENV.rocm_hsa_segment_threshold,
                        timeout_ms=GLOBAL_CONFIG_FROM_ENV.rocm_hsa_timeout_ms,
                        kv_shared_across_ranks_mode=self.kv_shared_across_ranks_mode,
                        swa_pool=(self.swa_cpu_blocks, self._hsa_swa_tables_for_backend()) if self.has_swa else None)
                except UnsupportedLayout as e:
                    reason = str(e)
            flexkv_logger.info(f'[LayerwiseWorker] HSA backend '
                               f'{"enabled" if reason is None else "fallback=" + reason}')

    def _hsa_swa_tables_for_backend(self) -> dict:
        if self.has_swa_multi_group:
            return self._hsa_swa_tables
        # Uniform SWA is layer-first in host memory. Keep its own independent
        # source IDs, layer pitch and registered allocation in the HSA plan.
        return dict(
            gpu_blocks_per_group_tensors=[self.swa_gpu_blocks],
            group_num_layers=[self.swa_num_layers],
            layer_members=[[(0, layer)] for layer in range(self.swa_num_layers)],
            group_gpu_chunk_sizes=self.swa_gpu_chunk_sizes_in_bytes,
            group_gpu_block_strides=self.swa_gpu_block_strides_in_bytes,
            group_cpu_block_strides=[self.swa_cpu_block_stride_in_bytes],
            group_cpu_tp_strides=[self.swa_cpu_tp_stride_in_bytes],
            group_cpu_offset_bytes=[0],
            group_h2d_cpu_layer_strides=[self.swa_h2d_cpu_layer_stride_in_bytes],
        )

    def _receive_eventfds_from_sglang(self, tp_group_size: int,
                                       max_retries: int = 180,
                                       retry_interval: float = 1.0) -> torch.Tensor:
        """Receive eventfds from SGLang via Unix socket (FlexKV as server)."""
        socket_path = self.layerwise_eventfd_socket

        def cleanup_socket():
            try:
                if os.path.exists(socket_path):
                    os.unlink(socket_path)
            except OSError:
                pass

        cleanup_socket()
        server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server_sock.bind(socket_path)
            # Use a larger backlog to accommodate client retries on failed connections
            server_sock.listen(tp_group_size * 3)
            os.chmod(socket_path, 0o777)
            flexkv_logger.info(
                f"[LayerwiseWorker] Eventfd server created: "
                f"socket={socket_path}, waiting for {tp_group_size} connection(s)")
        except Exception as e:
            flexkv_logger.error(
                f"[LayerwiseWorker] Failed to bind/listen on {socket_path}: {e}")
            server_sock.close()
            raise

        # Use a per-connection timeout instead of a global one so that
        # failed connections can be retried by the client without the server
        # giving up too early.  The total deadline is still bounded.
        per_conn_timeout = 30  # seconds per accept() call
        total_deadline = time.time() + max_retries * retry_interval
        server_sock.settimeout(per_conn_timeout)
        all_rank_eventfds: Dict[int, Dict[int, List[int]]] = {}
        num_layers, num_counters = self.num_layers, 3
        conn_idx = 0
        # All ranks observe EOF on the same pipe on failure or process death.
        failure_read, failure_write = os.pipe()
        self._layer_failure_writer = os.fdopen(failure_write, "wb", buffering=0)

        try:
            # Keep accepting until we have eventfds from all ranks or deadline.
            while len(all_rank_eventfds) < tp_group_size:
                if time.time() > total_deadline:
                    flexkv_logger.error(
                        f"[LayerwiseWorker] Deadline exceeded on {socket_path}, "
                        f"received {len(all_rank_eventfds)}/{tp_group_size} ranks")
                    break

                remaining = total_deadline - time.time()
                server_sock.settimeout(min(per_conn_timeout, max(remaining, 1)))

                try:
                    conn, _ = server_sock.accept()
                    conn_idx += 1
                    flexkv_logger.info(
                        f"[LayerwiseWorker] Accepted connection "
                        f"{conn_idx} (registered {len(all_rank_eventfds)}/{tp_group_size}) "
                        f"on {socket_path}")
                except socket.timeout:
                    flexkv_logger.warning(
                        f"[LayerwiseWorker] Timeout waiting for connection on {socket_path}, "
                        f"registered {len(all_rank_eventfds)}/{tp_group_size}, retrying...")
                    continue

                rank_eventfds = {}
                try:
                    with conn:
                        conn.settimeout(min(per_conn_timeout, max(0.001, total_deadline - time.time())))
                        # Receive 16-byte metadata: effective_tp_rank, effective_tp_size_per_node,
                        # num_layers, num_counters
                        metadata = conn.recv(16, socket.MSG_WAITALL)
                        if len(metadata) < 16:
                            flexkv_logger.error(
                                f"[LayerwiseWorker] Incomplete metadata on {socket_path}: "
                                f"expected 16 bytes, got {len(metadata)}")
                            continue

                        rank_key, effective_tp_size_per_node_recv, recv_num_layers, recv_num_counters = \
                            struct.unpack("iiii", metadata[:16])

                        if not all_rank_eventfds:
                            num_layers, num_counters = recv_num_layers, recv_num_counters
                        if not (
                            0 <= rank_key < tp_group_size
                            and recv_num_layers == num_layers > 0
                            and recv_num_counters == num_counters > 0
                        ):
                            raise RuntimeError("inconsistent layer eventfd metadata")

                        flexkv_logger.debug(
                            f"[LayerwiseWorker] Connection {conn_idx}: "
                            f"effective_tp_rank={rank_key}, "
                            f"effective_tp_size_per_node={effective_tp_size_per_node_recv}, "
                            f"num_layers={recv_num_layers}, "
                            f"num_counters={recv_num_counters}")

                        for _ in range(recv_num_counters):
                            fds, extra_data = _recv_fds(conn, recv_num_layers)
                            counter_id = struct.unpack("i", extra_data[:4])[0]
                            if counter_id in rank_eventfds or not 0 <= counter_id < num_counters:
                                for fd in fds:
                                    os.close(fd)
                                raise RuntimeError(f"invalid eventfd counter {counter_id}")
                            rank_eventfds[counter_id] = fds
                            flexkv_logger.debug(
                                f"[LayerwiseWorker] Received counter_id={counter_id}, "
                                f"num_fds={len(fds)} from tp_rank_per_node={rank_key}")

                        # Legacy clients read only the ACK byte and discard the fd.
                        socket.send_fds(conn, [b"\x01"], [failure_read])
                        old = all_rank_eventfds.get(rank_key, {})
                        for fds in old.values():
                            for fd in fds:
                                os.close(fd)
                        all_rank_eventfds[rank_key] = rank_eventfds
                except Exception as e:
                    for fds in rank_eventfds.values():
                        for fd in fds:
                            os.close(fd)
                    # Send NACK so client knows to retry
                    with suppress(Exception):
                        conn.sendall(b"\x00")
                    flexkv_logger.warning(
                        f"[LayerwiseWorker] Failed to receive eventfds from connection {conn_idx} "
                        f"on {socket_path}: {e}. "
                        f"Client will retry, continuing accept loop...")
                    continue
        except Exception as e:
            flexkv_logger.error(
                f"[LayerwiseWorker] Fatal error in accept loop on {socket_path}: {e}")
        finally:
            os.close(failure_read)
            server_sock.close()
            cleanup_socket()

        if len(all_rank_eventfds) != tp_group_size:
            self._layer_failure_writer.close()
            for counters in all_rank_eventfds.values():
                for fds in counters.values():
                    for fd in fds:
                        os.close(fd)
            raise RuntimeError(
                f"Incomplete layer eventfd group on {socket_path}: "
                f"{len(all_rank_eventfds)}/{tp_group_size} ranks"
            )

        # Build tensor: [num_counters, tp_size, num_layers]
        eventfds_list = []
        for counter_id in range(num_counters):
            for tp_rank in range(tp_group_size):
                fds = all_rank_eventfds[tp_rank][counter_id]
                eventfds_list.extend(fds)

        tensor = torch.tensor(eventfds_list, dtype=torch.int32)
        flexkv_logger.info(
            f"[LayerwiseWorker] Eventfd setup complete: "
            f"socket={socket_path}, tensor_shape={tensor.shape}, "
            f"counters={num_counters}, tp_size_per_rank={tp_group_size}, layers={num_layers}"
        )
        return tensor

    def _transfer_impl(self,
                      src_block_ids_h2d: torch.Tensor,
                      dst_block_ids_h2d: torch.Tensor,
                      src_block_ids_disk2h: Optional[torch.Tensor],
                      dst_block_ids_disk2h: Optional[torch.Tensor],
                      counter_id: int = 0,
                      swa_src_block_ids_h2d: Optional[torch.Tensor] = None,
                      swa_dst_block_ids_h2d: Optional[torch.Tensor] = None,
                      swa_src_block_ids_disk2h: Optional[torch.Tensor] = None,
                      swa_dst_block_ids_disk2h: Optional[torch.Tensor] = None,
                      **kwargs: Any) -> None:
        assert src_block_ids_h2d.dtype == torch.int64
        assert dst_block_ids_h2d.dtype == torch.int64
        assert len(src_block_ids_h2d) == len(dst_block_ids_h2d)
        if src_block_ids_disk2h is not None:
            assert src_block_ids_disk2h.dtype == torch.int64
            assert dst_block_ids_disk2h.dtype == torch.int64
            assert len(src_block_ids_disk2h) == len(dst_block_ids_disk2h)

        # SWA validation — sizes / dtypes, and gate on self.has_swa.
        swa_has_h2d = swa_src_block_ids_h2d is not None and swa_src_block_ids_h2d.numel() > 0
        swa_has_disk2h = swa_src_block_ids_disk2h is not None and swa_src_block_ids_disk2h.numel() > 0
        if swa_has_h2d:
            assert self.has_swa, 'swa_src/dst_block_ids_h2d set but worker has no SWA pool registered'
            assert swa_src_block_ids_h2d.dtype == torch.int64
            assert swa_dst_block_ids_h2d.dtype == torch.int64
            assert len(swa_src_block_ids_h2d) == len(swa_dst_block_ids_h2d)
        if swa_has_disk2h:
            assert self.has_swa and self._swa_enable_ssd, \
                'swa_src/dst_block_ids_disk2h set but worker has no SWA SSD pool registered'
            assert swa_src_block_ids_disk2h.dtype == torch.int64
            assert swa_dst_block_ids_disk2h.dtype == torch.int64
            assert len(swa_src_block_ids_disk2h) == len(swa_dst_block_ids_disk2h)
        if swa_has_h2d or swa_has_disk2h:
            flexkv_logger.debug(
                f"[LayerwiseWorker] SWA ids: "
                f"swa_h2d={swa_src_block_ids_h2d.numel() if swa_has_h2d else 0}, "
                f"swa_disk2h={swa_src_block_ids_disk2h.numel() if swa_has_disk2h else 0}, "
                f"multi_group={self.has_multi_group}")

        swa_kwargs = self._swa_transfer_kwargs(
            swa_src_block_ids_h2d, swa_dst_block_ids_h2d,
            swa_src_block_ids_disk2h, swa_dst_block_ids_disk2h,
        )

        hsa = getattr(self, '_hsa_backend', None)
        if (hsa is not None and not any(t is not None and t.numel() for t in (
                src_block_ids_disk2h, dst_block_ids_disk2h,
                swa_src_block_ids_disk2h, swa_dst_block_ids_disk2h))
                and hsa.transfer(src_block_ids_h2d, dst_block_ids_h2d, counter_id,
                                 swa_src=swa_src_block_ids_h2d, swa_dst=swa_dst_block_ids_h2d)):
            return

        # Use unified layerwise transfer C++ interface
        ssd_block_ids = src_block_ids_disk2h if src_block_ids_disk2h is not None else torch.empty(0, dtype=torch.int64)
        cpu_block_ids_d2h = dst_block_ids_disk2h if dst_block_ids_disk2h is not None \
            else torch.empty(0, dtype=torch.int64)

        if self.has_multi_group:
            self.layerwise_transfer_group.layerwise_transfer_multi_group(
                ssd_block_ids=ssd_block_ids,
                cpu_block_ids_d2h=cpu_block_ids_d2h,
                num_blocks_per_file=self.num_blocks_per_file,
                round_robin=self.round_robin,
                num_threads_per_device=32,
                gpu_block_id_tensor=dst_block_ids_h2d,
                cpu_block_id_tensor=src_block_ids_h2d,
                transfer_cta_num=self.h2d_cta_num,
                use_ce_transfer=self.use_ce_transfer_h2d,
                kv_dim=self.kv_dim,
                num_kv_heads=self.num_kv_heads,
                kv_shared_across_ranks_mode=self.kv_shared_across_ranks_mode,
                counter_id=counter_id,
                notify_mode=self.layerwise_notify_mode,
                enable_trace=GLOBAL_CONFIG_FROM_ENV.enable_transfer_trace,
                **swa_kwargs,
            )
            return

        self.layerwise_transfer_group.layerwise_transfer(
            ssd_block_ids,
            cpu_block_ids_d2h,
            self.ssd_layer_stride_in_bytes,
            self.ssd_kv_stride_in_bytes,
            self.num_blocks_per_file,
            self.round_robin,
            32,  # num_threads_per_device
            dst_block_ids_h2d,
            src_block_ids_h2d,
            self.cpu_kv_stride_in_bytes,
            self.cpu_layer_stride_in_bytes,
            self.cpu_block_stride_in_bytes,
            self.cpu_chunk_size_in_bytes,
            self.h2d_cpu_kv_stride_in_bytes,
            self.h2d_cpu_layer_stride_in_bytes,
            self.cpu_tp_stride_in_bytes,
            self.h2d_cta_num,
            self.use_ce_transfer_h2d,
            self.num_layers,
            1,  # layer_granularity: LAYERWISE protocol fires one eventfd per layer
            self.kv_dim,
            self.num_kv_heads,
            counter_id,
            kv_shared_across_ranks_mode=self.kv_shared_across_ranks_mode,
            notify_mode=self.layerwise_notify_mode,
            enable_trace=GLOBAL_CONFIG_FROM_ENV.enable_transfer_trace,
            **swa_kwargs,
        )

    def shutdown(self) -> None:
        writer = getattr(self, "_layer_failure_writer", None)
        if writer is not None:
            writer.close()
        # HIP stream synchronization does not cover direct HSA submissions.
        # Explicitly drain HSA before base shutdown unregisters the host pool.
        hsa = getattr(self, '_hsa_backend', None)
        if hsa is not None:
            hsa.close()
        super().shutdown()

    def launch_transfer(self, transfer_op: WorkerLayerwiseTransferOp) -> bool:
        src_block_ids_h2d = torch.from_numpy(transfer_op.src_block_ids_h2d).to(dtype=torch.int64).pin_memory()
        dst_block_ids_h2d = torch.from_numpy(transfer_op.dst_block_ids_h2d).to(dtype=torch.int64).pin_memory()

        if transfer_op.src_block_ids_disk2h.size > 0:
            src_block_ids_disk2h = torch.from_numpy(transfer_op.src_block_ids_disk2h).to(dtype=torch.int64)
            dst_block_ids_disk2h = torch.from_numpy(transfer_op.dst_block_ids_disk2h).to(dtype=torch.int64)
        else:
            src_block_ids_disk2h = None
            dst_block_ids_disk2h = None

        # SWA ids: empty np arrays -> None (so _transfer_impl can short-circuit cleanly).
        if transfer_op.swa_src_block_ids_h2d.size > 0:
            swa_src_h2d = torch.from_numpy(transfer_op.swa_src_block_ids_h2d).to(dtype=torch.int64).pin_memory()
            swa_dst_h2d = torch.from_numpy(transfer_op.swa_dst_block_ids_h2d).to(dtype=torch.int64).pin_memory()
        else:
            swa_src_h2d = None
            swa_dst_h2d = None
        if transfer_op.swa_src_block_ids_disk2h.size > 0:
            swa_src_disk2h = torch.from_numpy(transfer_op.swa_src_block_ids_disk2h).to(dtype=torch.int64)
            swa_dst_disk2h = torch.from_numpy(transfer_op.swa_dst_block_ids_disk2h).to(dtype=torch.int64)
        else:
            swa_src_disk2h = None
            swa_dst_disk2h = None

        num_h2d_blocks = len(src_block_ids_h2d)

        start_time = time.time()
        self._transfer_impl(
            src_block_ids_h2d,
            dst_block_ids_h2d,
            src_block_ids_disk2h,
            dst_block_ids_disk2h,
            transfer_op.counter_id,
            swa_src_block_ids_h2d=swa_src_h2d,
            swa_dst_block_ids_h2d=swa_dst_h2d,
            swa_src_block_ids_disk2h=swa_src_disk2h,
            swa_dst_block_ids_disk2h=swa_dst_disk2h,
        )
        end_time = time.time()

        if self.has_multi_group:
            # Multi-group: full block byte size already accounts for tp_size and all groups
            transfer_size = self.group_cpu_block_stride * num_h2d_blocks
        else:
            transfer_size = self.cpu_chunk_size_in_bytes * self.num_layers * num_h2d_blocks * self.kv_dim
            if self.num_kv_heads == 1:
                transfer_size *= self.tp_group_size

        self._log_transfer_performance(
            transfer_op,
            transfer_size,
            start_time,
            end_time,
        )

        return True
