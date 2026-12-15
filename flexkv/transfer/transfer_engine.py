# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import queue
import threading
import time
import multiprocessing as mp
import pickle
import struct
import selectors
import os
from typing import Dict, List, Optional, Set, Tuple, Union

import contextlib
from flexkv.common.tracing import nvtx
import numpy as np
import torch

from flexkv.common.debug import flexkv_logger
from flexkv.transfer.cuda_sync import synchronize_cuda_devices
from flexkv.common.storage import StorageHandle, KVCacheLayoutType
from flexkv.common.pool import PoolId
from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType, CompletedOp, WorkerKey
from flexkv.common.transfer import get_nvtx_range_color
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer import trace
from flexkv.transfer.worker import (
    WorkerHandle,
    CPUSSDDiskTransferWorker,
    CPURemoteTransferWorker,
    GPUCPUTransferWorker,
    tpGPUCPUTransferWorker,
    GDSTransferWorker,
    tpGDSTransferWorker,
    NixlTransferWorker,
    PEER2CPUTransferWorker,
    MooncakeStoreTransferWorker,
    remote_failure_result,
)
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.transfer.compression import build_compressors
from flexkv.transfer.layerwise import (
    LayerwiseTransferWorker,
    build_layerwise_eventfd_socket_path,
)
from flexkv.transfer.worker_op import TransferWorkerError, WorkerTransferResult
from flexkv.common.config import (
    CacheConfig, LayerGroupSpec, ModelConfig, GLOBAL_CONFIG_FROM_ENV,
    remote_worker_init_timeout_s,
)
from flexkv.common.ring_buffer import SharedOpPool


class _RemoteCompletionReader:
    """Incrementally decode the frames written by multiprocessing.Connection."""

    def __init__(self, completions):
        self.queue = completions
        self.fd = completions._reader.fileno()
        os.set_blocking(self.fd, False)
        self.buffer = bytearray()
        self.offset = 0

    def get_nowait(self):
        while True:
            available = len(self.buffer) - self.offset
            if available >= 4:
                size, = struct.unpack_from("!i", self.buffer, self.offset)
                header = 4
                if size < -1:
                    raise OSError("Invalid Mooncake completion frame length")
                if size == -1 and available >= 12:
                    size, = struct.unpack_from("!Q", self.buffer, self.offset + 4)
                    header = 12
                if size >= 0 and available >= header + size:
                    start = self.offset + header
                    self.offset = start + size
                    # Match Queue.get(): return the capacity token once per frame.
                    self.queue._sem.release()
                    return pickle.loads(self.buffer[start:self.offset])
            if self.offset:
                del self.buffer[:self.offset]
                self.offset = 0
            try:
                chunk = os.read(self.fd, 65536)
            except BlockingIOError:
                raise queue.Empty from None
            if not chunk:
                raise EOFError
            self.buffer.extend(chunk)


def register_op_to_buffer(op: TransferOp, pin_buffer: SharedOpPool) -> None:
    """
    Register transfer operation to buffer with device type prefixes.

    Device type prefixes prevent hash collisions when different device types
    use the same block ID values (e.g., CPU block 0 vs SSD block 0).
    """
    if op.transfer_type == TransferType.LAYERWISE or (op.mamba_draft_pages is not None and not op.src_block_ids.size):
        return
    # Map TransferType to (src_device_type, dst_device_type) for hash prefix
    # This prevents hash collisions when different devices use the same block IDs
    transfer_type_to_devices = {
        TransferType.D2H: (1, 2),      # GPU -> CPU
        TransferType.H2D: (2, 1),      # CPU -> GPU
        TransferType.H2DISK: (2, 3),   # CPU -> SSD
        TransferType.DISK2H: (3, 2),   # SSD -> CPU
        TransferType.DISK2D: (3, 1),   # SSD -> GPU
        TransferType.D2DISK: (1, 3),   # GPU -> SSD
        TransferType.H2REMOTE: (2, 4), # CPU -> REMOTE
        TransferType.REMOTE2H: (4, 2), # REMOTE -> CPU
        TransferType.PEERH2H: (5, 2),  # PEER_CPU -> CPU
        TransferType.H2PEERH: (2, 5),  # CPU -> PEER_CPU
        TransferType.PEERSSD2H: (6, 2),# PEER_SSD -> CPU
        TransferType.H2PEERSSD: (2, 6),# CPU -> PEER_SSD
    }

    src_device, dst_device = transfer_type_to_devices.get(op.transfer_type, (0, 0))

    op.src_slot_id = pin_buffer.allocate_slot(op.src_block_ids, device_type_prefix=src_device)
    op.dst_slot_id = pin_buffer.allocate_slot(op.dst_block_ids, device_type_prefix=dst_device)

def free_op_from_buffer(op: TransferOp, pin_buffer: SharedOpPool) -> None:
    if op.src_slot_id != -1:
        pin_buffer.free_slot(op.src_slot_id)
    if op.dst_slot_id != -1:
        pin_buffer.free_slot(op.dst_slot_id)


def _te_bounded_cuda_sync(device_ids: List[int], timeout_s: float) -> bool:
    """Bound the drain of this process's contexts on the registered GPUs."""
    return synchronize_cuda_devices(device_ids, timeout_s, name="flexkv-te")


class TransferEngine:
    _fatal_error: Optional[TransferWorkerError] = None
    _degraded_remote_workers = frozenset()

    def check_health(self) -> None:
        if self._fatal_error is not None:
            raise TransferWorkerError(str(self._fatal_error))

    def __init__(self,
        gpu_handles: Dict[WorkerKey, List[StorageHandle]],
        model_config: ModelConfig,
        cache_config: CacheConfig,
        cpu_handle: Optional[StorageHandle] = None,
        ssd_handle: Optional[StorageHandle] = None,
        remote_handle: Optional[StorageHandle] = None,
        gpu_blocks_per_group: Optional[Dict[WorkerKey, List]] = None,
        gpu_layouts_per_group: Optional[Dict[WorkerKey, List]] = None,
        swa_gpu_handles: Optional[Dict[WorkerKey, List[StorageHandle]]] = None,
        swa_cpu_handle: Optional[StorageHandle] = None,
        swa_ssd_handle: Optional[StorageHandle] = None,
        swa_remote_handle: Optional[StorageHandle] = None,
        swa_layer_groups: Optional[List[LayerGroupSpec]] = None,
        swa_gpu_blocks_per_group: Optional[Dict[WorkerKey, List]] = None,
        swa_gpu_layouts_per_group: Optional[Dict[WorkerKey, List]] = None,
        mamba_cpu_handle: Optional[StorageHandle] = None,
        mamba_layer_groups: Optional[List[LayerGroupSpec]] = None,
        mamba_gpu_blocks_per_group: Optional[Dict[WorkerKey, List]] = None,
        mamba_gpu_layouts_per_group: Optional[Dict[WorkerKey, List]] = None,
        mamba_ssd_handle: Optional[StorageHandle] = None,
        mamba_remote_handle: Optional[StorageHandle] = None,
        ):
        """
        Initialize transfer engine

        Args:
            gpu_handles: Dict mapping WorkerKey(dp_rank, pp_rank) -> list of GPU handles for that TP group
            model_config: global ModelConfig (parallelism sizes; no per-rank index)
            cache_config: global CacheConfig
            cpu_handle: CPU handle
            ssd_handle: Optional SSD handle
            remote_handle: Optional remote handle
            gpu_blocks_per_group: Per-group GPU handles, keyed by WorkerKey
            gpu_layouts_per_group: Per-group GPU layouts, keyed by WorkerKey
        """
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = cache_config

        first_handles = next(iter(gpu_handles.values()))
        self._num_layers_for_local_pp_stage = first_handles[0].kv_layout.num_layer

        # Use spawn context for CUDA compatibility
        self.mp_ctx = mp.get_context('spawn')

        # Initialize scheduler
        self.scheduler = TransferScheduler()
        # Use mp.Queue instead of queue.Queue to enable selector monitoring
        self.task_queue = self.mp_ctx.Queue()
        # Use mp.Queue for completed_queue to enable daemon process to monitor it via selector
        self.completed_queue = self.mp_ctx.Queue()
        self.finished_ops_queue = self.mp_ctx.Queue()
        self.op_id_to_op: Dict[int, TransferOp] = {}

        # Create shutdown pipe for zero-latency selector
        self.shutdown_read_fd, self.shutdown_write_fd = os.pipe()
        os.set_blocking(self.shutdown_write_fd, False)
        self.gpu_handle_groups = gpu_handles  # WorkerKey -> list of GPU handles for that TP group
        self._cpu_handle = cpu_handle
        self._ssd_handle = ssd_handle
        self._remote_handle = remote_handle
        self._gpu_blocks_per_group = gpu_blocks_per_group
        self._gpu_layouts_per_group = gpu_layouts_per_group

        self._mamba_cpu_handle = mamba_cpu_handle
        self._mamba_ssd_handle = mamba_ssd_handle
        self._mamba_remote_handle = mamba_remote_handle
        self._mamba_layer_groups = mamba_layer_groups
        self._mamba_gpu_blocks_per_group = mamba_gpu_blocks_per_group
        self._mamba_gpu_layouts_per_group = mamba_gpu_layouts_per_group
        self._has_mamba = mamba_cpu_handle is not None
        if (getattr(cache_config, "enable_mamba_transfer", False) or mamba_layer_groups is not None
                or mamba_ssd_handle is not None or mamba_remote_handle is not None
                or mamba_gpu_blocks_per_group is not None
                or mamba_gpu_layouts_per_group is not None) and not self._has_mamba:
            raise ValueError("Mamba transfer requires its own registered CPU storage")
        if self._has_mamba:
            mamba_has_pp = (
                cache_config.mamba is not None
                and cache_config.mamba.has_pp_stage_layout
            )
            expected_mamba_worker_keys = (
                {
                    wk for wk in gpu_handles
                    if cache_config.mamba.pp_stage_layer_groups(wk.pp_rank)
                }
                if mamba_has_pp
                else set(gpu_handles)
            )
            if (not mamba_layer_groups or not mamba_gpu_blocks_per_group or not mamba_gpu_layouts_per_group
                    or set(mamba_gpu_blocks_per_group) != expected_mamba_worker_keys
                    or set(mamba_gpu_layouts_per_group) != expected_mamba_worker_keys
                    or swa_cpu_handle is not None or cache_config.enable_gds
                    or cache_config.enable_nixl or cache_config.enable_p2p_cpu
                    or cache_config.enable_p2p_ssd or cache_config.enable_3rd_remote):
                raise ValueError("Mamba requires complete registration without SWA/GDS/P2P")
            if (GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer
                    and cache_config.enable_remote
                    and not cache_config.use_mooncake_store_backend):
                raise ValueError("Mamba layerwise remote restore is not supported")
            if cache_config.enable_ssd and mamba_ssd_handle is None:
                raise ValueError("Mamba SSD tier requires its own storage handle")
            if (cache_config.enable_remote and not cache_config.use_mooncake_store_backend
                    and mamba_remote_handle is None):
                raise ValueError("Mamba PCFS tier requires its own storage handle")
            if cache_config.use_mooncake_store_backend and mamba_remote_handle is not None:
                raise ValueError("Mooncake Mamba must not allocate a remote slot/file handle")
            for handle in (mamba_cpu_handle, mamba_ssd_handle, mamba_remote_handle):
                if handle is not None and (
                        handle.dtype != torch.uint8
                        or handle.kv_layout.type != KVCacheLayoutType.BLOCKFIRST
                        or handle.kv_layout.get_block_stride() != mamba_cpu_handle.kv_layout.get_block_stride()):
                    raise ValueError("Mamba tiers require identical byte-packed BLOCKFIRST snapshots")

        # SWA handles and workers
        self._swa_gpu_handles = swa_gpu_handles
        self._swa_cpu_handle = swa_cpu_handle
        self._swa_ssd_handle = swa_ssd_handle
        self._swa_remote_handle = swa_remote_handle
        self._swa_layer_groups = (
            swa_cpu_handle.kv_layout.layer_groups
            if swa_cpu_handle is not None
            and swa_cpu_handle.kv_layout.layer_groups is not None
            else swa_layer_groups
        )
        self._swa_gpu_blocks_per_group = swa_gpu_blocks_per_group
        self._swa_gpu_layouts_per_group = swa_gpu_layouts_per_group
        if self._swa_layer_groups is not None and (
            self._swa_gpu_blocks_per_group is None
            or self._swa_gpu_layouts_per_group is None
        ):
            raise ValueError(
                "SWA multi-group layout is missing per-group GPU handles/layouts"
            )
        self._has_swa = (swa_gpu_handles is not None and len(swa_gpu_handles) > 0
                         and swa_cpu_handle is not None)
        self._cache_config = cache_config
        # TODO: is this correct?
        self._enable_pcfs_sharing = (
            GLOBAL_CONFIG_FROM_ENV.index_accel and cache_config.enable_kv_sharing
        )

        self.pin_buffer = SharedOpPool(2048, self.cache_config.num_cpu_blocks)

        self.op_id_to_nvtx_range: Dict[int, str] = {}

        self.num_gpu_groups = len(self.gpu_handle_groups)
        self._running = False
        self._gpu_mappings_suspended = False

        self._child_id_to_child: Dict[int, TransferOp] = {}
        self._child_to_parent_op_id: Dict[int, int] = {}
        # Graph ops retain the caller's non-negative IDs across spawn. Worker
        # replicas must not use this process's independent TransferOp counter:
        # their completions share a queue with directly submitted graph ops.
        # Reserve -1 for graph completion and never reuse replica IDs during
        # this engine's lifetime. Only the scheduler thread allocates them.
        self._next_replica_op_id = -2

        self._compressors = build_compressors(
            cpu_handle=self._cpu_handle,
            ssd_handle=self._ssd_handle,
            cache_config=self.cache_config,
            model_config=self.model_config,
            gpu_handle_groups=self.gpu_handle_groups,
            layerwise_enabled=GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer,
        )

        # Used for LAYERWISE PP fan-out: a parent op spawns one replica per PP
        # sibling worker; each replica's completion decrements the parent's
        # pending_count and the parent finalizes when count hits 0.
        self._child_id_to_child: Dict[int, TransferOp] = {}
        self._child_to_parent_op_id: Dict[int, int] = {}

        # Failure propagation state; see _handle_failed_op for the flow.
        # Graphs with a failed op, awaiting drain of their in-flight ops
        # before the graph-level failure message is emitted.
        self._failed_graph_ids: Set[int] = set()
        # Ops with at least one failed replica: must be discarded, not
        # finalized, when their pending_count drains to zero.
        self._failed_parent_op_ids: Set[int] = set()

    def _group_kwargs(self, worker_key, *, tp, mamba=False):
        """Bind local groups to this stage's slice of the all-stage host block."""
        config = self.cache_config.mamba if mamba else self.model_config
        groups = config.layer_groups
        blocks = self._mamba_gpu_blocks_per_group if mamba else self._gpu_blocks_per_group
        layouts = self._mamba_gpu_layouts_per_group if mamba else self._gpu_layouts_per_group
        if groups is None or not blocks or worker_key not in blocks:
            return {}
        devices = blocks[worker_key]
        device_layouts = layouts[worker_key]
        if devices[0] is None or device_layouts[0] is None:
            return {}
        kwargs = {}
        if getattr(config, "has_pp_stage_layout", False):
            stage_slice = config.pp_stage_group_slice(worker_key.pp_rank)
            handle = self._mamba_cpu_handle if mamba else self._cpu_handle
            host = handle.kv_layout
            kwargs["stage_host_offset"] = sum(
                host.group_span(g) for g in host.layer_groups[:stage_slice.start]
            )
            groups = groups[stage_slice]
        if any(len(x) != len(groups) for x in [*devices, *device_layouts]):
            raise ValueError(f"GPU group count differs from registration for {worker_key}")
        kwargs["layer_groups"] = groups
        kwargs["gpu_blocks_per_group"] = [list(g) for g in zip(*devices, strict=True)] if tp else devices[0]
        kwargs["gpu_layouts_per_group"] = (
            [list(g) for g in zip(*device_layouts, strict=True)] if tp else device_layouts[0]
        )
        return kwargs

    def _get_multi_group_kwargs_tp1(self, worker_key: WorkerKey) -> dict:
        return self._group_kwargs(worker_key, tp=False)

    def _get_multi_group_kwargs_tp(self, worker_key: WorkerKey) -> dict:
        return self._group_kwargs(worker_key, tp=True)

    def _get_swa_multi_group_kwargs_tp1(self, worker_key: WorkerKey) -> dict:
        """Return DSv4 SWA/state sidecar groups for a one-device worker."""
        if (
            self._swa_layer_groups is None
            or self._swa_gpu_blocks_per_group is None
            or self._swa_gpu_layouts_per_group is None
            or worker_key not in self._swa_gpu_blocks_per_group
        ):
            return {}
        per_device_blocks = self._swa_gpu_blocks_per_group[worker_key][0]
        per_device_layouts = self._swa_gpu_layouts_per_group[worker_key][0]
        if per_device_blocks is None or per_device_layouts is None:
            return {}
        return dict(
            layer_groups=self._swa_layer_groups,
            gpu_blocks_per_group=per_device_blocks,
            gpu_layouts_per_group=per_device_layouts,
        )

    def _get_swa_multi_group_kwargs_tp(self, worker_key: WorkerKey) -> dict:
        """Return SWA/state sidecar groups reshaped as [group][device]."""
        if (
            self._swa_layer_groups is None
            or self._swa_gpu_blocks_per_group is None
            or self._swa_gpu_layouts_per_group is None
            or worker_key not in self._swa_gpu_blocks_per_group
        ):
            return {}
        per_device_blocks = self._swa_gpu_blocks_per_group[worker_key]
        per_device_layouts = self._swa_gpu_layouts_per_group[worker_key]
        if per_device_blocks[0] is None or per_device_layouts[0] is None:
            return {}
        num_groups = len(self._swa_layer_groups)
        num_devices = len(per_device_blocks)
        return dict(
            layer_groups=self._swa_layer_groups,
            gpu_blocks_per_group=[
                [per_device_blocks[di][gi] for di in range(num_devices)]
                for gi in range(num_groups)
            ],
            gpu_layouts_per_group=[
                [per_device_layouts[di][gi] for di in range(num_devices)]
                for gi in range(num_groups)
            ],
        )

    def _get_swa_multi_group_kwargs_tp1(self, worker_key: WorkerKey) -> dict:
        """Return DSv4 SWA/state sidecar groups for a one-device worker."""
        if (
            self._swa_layer_groups is None
            or self._swa_gpu_blocks_per_group is None
            or self._swa_gpu_layouts_per_group is None
            or worker_key not in self._swa_gpu_blocks_per_group
        ):
            return {}
        per_device_blocks = self._swa_gpu_blocks_per_group[worker_key][0]
        per_device_layouts = self._swa_gpu_layouts_per_group[worker_key][0]
        if per_device_blocks is None or per_device_layouts is None:
            return {}
        return dict(
            layer_groups=self._swa_layer_groups,
            gpu_blocks_per_group=per_device_blocks,
            gpu_layouts_per_group=per_device_layouts,
        )

    def _get_swa_multi_group_kwargs_tp(self, worker_key: WorkerKey) -> dict:
        """Return SWA/state sidecar groups reshaped as [group][device]."""
        if (
            self._swa_layer_groups is None
            or self._swa_gpu_blocks_per_group is None
            or self._swa_gpu_layouts_per_group is None
            or worker_key not in self._swa_gpu_blocks_per_group
        ):
            return {}
        per_device_blocks = self._swa_gpu_blocks_per_group[worker_key]
        per_device_layouts = self._swa_gpu_layouts_per_group[worker_key]
        if per_device_blocks[0] is None or per_device_layouts[0] is None:
            return {}
        num_groups = len(self._swa_layer_groups)
        num_devices = len(per_device_blocks)
        return dict(
            layer_groups=self._swa_layer_groups,
            gpu_blocks_per_group=[
                [per_device_blocks[di][gi] for di in range(num_devices)]
                for gi in range(num_groups)
            ],
            gpu_layouts_per_group=[
                [per_device_layouts[di][gi] for di in range(num_devices)]
                for gi in range(num_groups)
            ],
        )

    def _layerwise_mamba_kwargs(self, wk):
        if not getattr(self, "_has_mamba", False) or wk not in self._mamba_gpu_blocks_per_group:
            return {}
        mg = self._group_kwargs(wk, tp=True, mamba=True)
        # Draft pages have independent GPU IDs. The graph restores them
        # before the native layerwise worker can signal the first layer.
        if any(g.tp_replicated for g in mg["layer_groups"]):
            state = [i for i, g in enumerate(mg["layer_groups"]) if not g.tp_replicated]
            if not state:
                return {}
            for name in ("layer_groups", "gpu_blocks_per_group", "gpu_layouts_per_group"):
                mg[name] = [mg[name][i] for i in state]
        ssd = self._mamba_ssd_handle
        return dict(rank_sharded_state=True, sidecar_host_offset=mg.get("stage_host_offset", 0),
                    swa_cpu_blocks=self._mamba_cpu_handle.get_worker_tensor(),
                    swa_cpu_kv_layout=self._mamba_cpu_handle.kv_layout,
                    swa_layer_groups=mg["layer_groups"],
                    swa_gpu_blocks_per_group=mg["gpu_blocks_per_group"],
                    swa_gpu_layouts_per_group=mg["gpu_layouts_per_group"],
                    swa_ssd_files=ssd.get_file_list() if ssd else None,
                    swa_ssd_kv_layout=ssd.kv_layout if ssd else None,
                    swa_num_blocks_per_file=ssd.num_blocks_per_file if ssd else 0,
                    swa_dtype=torch.uint8)

    def _start_mamba_workers(self):
        """Snapshots use independent storage and retain rank-private bytes on MLA models."""
        common = dict(mp_ctx=self.mp_ctx, finished_ops_queue=self.finished_ops_queue,
                      op_buffer_tensor=self.pin_buffer.get_buffer(),
                      cpu_blocks=self._mamba_cpu_handle.get_worker_tensor(),
                      cpu_kv_layout=self._mamba_cpu_handle.kv_layout, dtype=torch.uint8)
        gpu_workers = {}
        for wk in self._mamba_gpu_blocks_per_group:
            mg = self._group_kwargs(wk, tp=True, mamba=True)
            gpu_workers[wk] = tpGPUCPUTransferWorker.create_worker(
                **common, **mg, gpu_blocks=mg["gpu_blocks_per_group"][0],
                gpu_kv_layouts=mg["gpu_layouts_per_group"][0],
                tp_group_size=self.model_config.effective_tp_size_per_node,
                rank_sharded_state=True,
                use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h)
        workers = self._mamba_worker_map
        workers[TransferType.H2D] = workers[TransferType.D2H] = gpu_workers
        ssd = self._mamba_ssd_handle
        if ssd is not None:
            disk = CPUSSDDiskTransferWorker.create_worker(
                **common, ssd_files=ssd.get_file_list(), ssd_kv_layout=ssd.kv_layout,
                num_blocks_per_file=ssd.num_blocks_per_file,
                layer_groups=self._mamba_layer_groups, cache_config=self.cache_config)
            workers[TransferType.H2DISK] = workers[TransferType.DISK2H] = disk
        if self.cache_config.use_mooncake_store_backend:
            for direction in (TransferType.H2REMOTE, TransferType.REMOTE2H):
                workers[direction] = MooncakeStoreTransferWorker.create_worker(
                    **common, cache_config=self.cache_config, pool_kind=PoolKind.MAMBA,
                    override_global_segment_size=0, read_only=direction == TransferType.REMOTE2H)
        elif self._mamba_remote_handle is not None:
            remote = self._mamba_remote_handle
            handle = CPURemoteTransferWorker.create_worker(
                **common, remote_file=remote.get_file_list(), remote_kv_layout=remote.kv_layout,
                remote_config_custom=remote.remote_config_custom, enable_pcfs_sharing=False)
            workers[TransferType.H2REMOTE] = workers[TransferType.REMOTE2H] = handle

    def _op_workers(self, op):
        if getattr(op, "pool_id", None) == PoolId.MAMBA:
            return self._mamba_worker_map
        return self._swa_worker_map if getattr(op, "is_swa", False) else self._worker_map

    def _get_layerwise_swa_kwargs(self, worker_key: WorkerKey) -> dict:
        """SWA args for LayerwiseTransferWorker (uniform or multi-group).

        When SWA is enabled, layerwise GET always binds SWA (and any C4 state
        sidecars) into the LAYERWISE worker rather than a standalone H2D worker.
        """
        if not self._has_swa:
            return {}
        swa_ssd_files = (
            self._swa_ssd_handle.get_file_list()
            if self._swa_ssd_handle is not None else None)
        swa_ssd_kv_layout = (
            self._swa_ssd_handle.kv_layout
            if self._swa_ssd_handle is not None else None)
        swa_num_blocks_per_file = (
            self._swa_ssd_handle.num_blocks_per_file
            if self._swa_ssd_handle is not None else 0)

        if self._swa_layer_groups is not None:
            mg = self._get_swa_multi_group_kwargs_tp(worker_key)
            if not mg:
                return {}
            return dict(
                swa_cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                swa_cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                swa_ssd_files=swa_ssd_files,
                swa_ssd_kv_layout=swa_ssd_kv_layout,
                swa_num_blocks_per_file=swa_num_blocks_per_file,
                swa_layer_groups=mg["layer_groups"],
                swa_gpu_blocks_per_group=mg["gpu_blocks_per_group"],
                swa_gpu_layouts_per_group=mg["gpu_layouts_per_group"],
            )

        return dict(
            swa_gpu_blocks=[
                h.get_tensor_handle_list()
                for h in self._swa_gpu_handles[worker_key]
            ],
            swa_cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
            swa_gpu_kv_layouts=[
                h.kv_layout for h in self._swa_gpu_handles[worker_key]
            ],
            swa_cpu_kv_layout=self._swa_cpu_handle.kv_layout,
            swa_dtype=self._swa_gpu_handles[worker_key][0].dtype,
            swa_ssd_files=swa_ssd_files,
            swa_ssd_kv_layout=swa_ssd_kv_layout,
            swa_num_blocks_per_file=swa_num_blocks_per_file,
        )

    def _init_workers(self) -> None:
        if self._running:
            return
        self._init_remote_recovery()
        self._worker_map: Dict[TransferType, Union[WorkerHandle, Dict[WorkerKey, WorkerHandle]]] = {}

        assert self._cpu_handle is not None
        # With layerwise on, Full/SWA/KDA restore uses LAYERWISE. An exact
        # draft-only restore still needs whole-op completion.
        _enable_layerwise = GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer
        # Use num_gpu_groups to support multi-instance mode
        # Use gpu_device_id from StorageHandle for correct CUDA device selection

        # H2D worker
        if not _enable_layerwise:
            if self.model_config.effective_tp_size_per_node == 1:
                self.h2d_workers: Dict[WorkerKey, WorkerHandle] = {
                    worker_key: GPUCPUTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=gpu_handles[0].get_tensor_handle_list(),
                        cpu_blocks=self._cpu_handle.get_worker_tensor(),
                        gpu_kv_layout=gpu_handles[0].kv_layout,
                        cpu_kv_layout=self._cpu_handle.kv_layout,
                        dtype=gpu_handles[0].dtype,
                        gpu_device_id=gpu_handles[0].gpu_device_id,
                        use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                        use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                        transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                        transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                        compressor=self._compressors["gpu_cpu"],
                        **self._get_multi_group_kwargs_tp1(worker_key),
                    )
                    for worker_key, gpu_handles in self.gpu_handle_groups.items()
                }
            else:
                self.h2d_workers = {
                    worker_key: tpGPUCPUTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=[gpu_handle.get_tensor_handle_list() for gpu_handle in gpu_handles],
                        cpu_blocks=self._cpu_handle.get_worker_tensor(),
                        gpu_kv_layouts=[gpu_handle.kv_layout for gpu_handle in gpu_handles],
                        cpu_kv_layout=self._cpu_handle.kv_layout,
                        dtype=gpu_handles[0].dtype,
                        tp_group_size=self.model_config.effective_tp_size_per_node,
                        use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                        use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                        transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                        transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                        compressor=self._compressors["gpu_cpu_tp"],
                        **self._get_multi_group_kwargs_tp(worker_key),
                    )
                    for worker_key, gpu_handles in self.gpu_handle_groups.items()
                }
            self._worker_map[TransferType.H2D] = self.h2d_workers

        # D2H worker
        if self.model_config.effective_tp_size_per_node == 1:
            self.d2h_workers: Dict[WorkerKey, WorkerHandle] = {
                worker_key: GPUCPUTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    gpu_blocks=gpu_handles[0].get_tensor_handle_list(),
                    cpu_blocks=self._cpu_handle.get_worker_tensor(),
                    gpu_kv_layout=gpu_handles[0].kv_layout,
                    cpu_kv_layout=self._cpu_handle.kv_layout,
                    dtype=gpu_handles[0].dtype,
                    gpu_device_id=gpu_handles[0].gpu_device_id,
                    use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                    use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                    transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                    transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                    compressor=self._compressors["gpu_cpu"],
                    **self._get_multi_group_kwargs_tp1(worker_key),
                )
                for worker_key, gpu_handles in self.gpu_handle_groups.items()
            }
        else:
            self.d2h_workers = {
                worker_key: tpGPUCPUTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    gpu_blocks=[gpu_handle.get_tensor_handle_list() for gpu_handle in gpu_handles],
                    cpu_blocks=self._cpu_handle.get_worker_tensor(),
                    gpu_kv_layouts=[gpu_handle.kv_layout for gpu_handle in gpu_handles],
                    cpu_kv_layout=self._cpu_handle.kv_layout,
                    dtype=gpu_handles[0].dtype,
                    tp_group_size=self.model_config.effective_tp_size_per_node,
                    use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                    use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                    transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                    transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                    compressor=self._compressors["gpu_cpu_tp"],
                    **self._get_multi_group_kwargs_tp(worker_key),
                )
                for worker_key, gpu_handles in self.gpu_handle_groups.items()
            }
        self._worker_map[TransferType.D2H] = self.d2h_workers

        if self._ssd_handle is not None and self._cpu_handle is not None:
            ssd_layer_groups = self.model_config.layer_groups
            # DISK2H worker
            if not _enable_layerwise:
                self.cpussd_read_worker: WorkerHandle = CPUSSDDiskTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor = self.pin_buffer.get_buffer(),
                    cpu_blocks=self._cpu_handle.get_worker_tensor(),
                    ssd_files=self._ssd_handle.get_file_list(),
                    cpu_kv_layout=self._cpu_handle.kv_layout,
                    ssd_kv_layout=self._ssd_handle.kv_layout,
                    dtype=self._cpu_handle.dtype,
                    num_blocks_per_file=self._ssd_handle.num_blocks_per_file,
                    cache_config=self._cache_config,
                    compressor=self._compressors["cpu_ssd"],
                    layer_groups=ssd_layer_groups,
                )
                self._worker_map[TransferType.DISK2H] = self.cpussd_read_worker

            # H2DISK worker
            self.cpussd_write_worker: WorkerHandle = CPUSSDDiskTransferWorker.create_worker(
                mp_ctx=self.mp_ctx,
                finished_ops_queue=self.finished_ops_queue,
                op_buffer_tensor = self.pin_buffer.get_buffer(),
                cpu_blocks=self._cpu_handle.get_worker_tensor(),
                ssd_files=self._ssd_handle.get_file_list(),
                cpu_kv_layout=self._cpu_handle.kv_layout,
                ssd_kv_layout=self._ssd_handle.kv_layout,
                dtype=self._cpu_handle.dtype,
                num_blocks_per_file=self._ssd_handle.num_blocks_per_file,
                cache_config=self._cache_config,
                compressor=self._compressors["cpu_ssd"],
                layer_groups=ssd_layer_groups,
            )
            self._worker_map[TransferType.H2DISK] = self.cpussd_write_worker
        if self._remote_handle is not None and self._cpu_handle is not None:
            self.remotecpu_read_worker: WorkerHandle = CPURemoteTransferWorker.create_worker(
                mp_ctx=self.mp_ctx,
                finished_ops_queue=self.finished_ops_queue,
                op_buffer_tensor = self.pin_buffer.get_buffer(),
                cpu_blocks=self._cpu_handle.get_worker_tensor(),
                remote_file=self._remote_handle.get_file_list(),
                cpu_kv_layout=self._cpu_handle.kv_layout,
                remote_kv_layout=self._remote_handle.kv_layout,
                dtype=self._cpu_handle.dtype,
                remote_config_custom=self._remote_handle.remote_config_custom,
                enable_pcfs_sharing=self._enable_pcfs_sharing,
            )
            self.remotecpu_write_worker: WorkerHandle = CPURemoteTransferWorker.create_worker(
                mp_ctx=self.mp_ctx,
                finished_ops_queue=self.finished_ops_queue,
                op_buffer_tensor = self.pin_buffer.get_buffer(),
                cpu_blocks=self._cpu_handle.get_worker_tensor(),
                remote_file=self._remote_handle.get_file_list(),
                cpu_kv_layout=self._cpu_handle.kv_layout,
                remote_kv_layout=self._remote_handle.kv_layout,
                dtype=self._cpu_handle.dtype,
                remote_config_custom=self._remote_handle.remote_config_custom,
            )
            self._worker_map[TransferType.H2REMOTE] = self.remotecpu_write_worker
            self._worker_map[TransferType.REMOTE2H] = self.remotecpu_read_worker
        elif (getattr(self.cache_config, 'use_mooncake_store_backend', False)
              and self._cpu_handle is not None):
            isolate_rw = os.getenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", "1").strip().lower() not in {
                "0", "false", "no", "off"
            }
            self.mooncake_store_write_worker: WorkerHandle = MooncakeStoreTransferWorker.create_worker(
                mp_ctx=self.mp_ctx,
                finished_ops_queue=self.finished_ops_queue,
                op_buffer_tensor=self.pin_buffer.get_buffer(),
                cpu_blocks=self._cpu_handle.get_worker_tensor(),
                cpu_kv_layout=self._cpu_handle.kv_layout,
                dtype=self._cpu_handle.dtype,
                cache_config=self.cache_config,
                pool_kind=PoolKind.KV,
            )
            self.mooncake_store_worker = self.mooncake_store_write_worker
            self._worker_map[TransferType.H2REMOTE] = self.mooncake_store_write_worker
            if isolate_rw:
                # Pure-client reader (global_segment_size=0) registers CPU MRs
                # without duplicating this node's contributed store segment.
                self.mooncake_store_read_worker: WorkerHandle = MooncakeStoreTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    cpu_blocks=self._cpu_handle.get_worker_tensor(),
                    cpu_kv_layout=self._cpu_handle.kv_layout,
                    dtype=self._cpu_handle.dtype,
                    cache_config=self.cache_config,
                    pool_kind=PoolKind.KV,
                    override_global_segment_size=0,
                    read_only=True,
                )
            else:
                self.mooncake_store_read_worker = self.mooncake_store_write_worker
            self._worker_map[TransferType.REMOTE2H] = self.mooncake_store_read_worker
            flexkv_logger.info(
                "[TransferEngine] mooncake-store workers created for H2REMOTE/REMOTE2H "
                f"(isolated_rw={isolate_rw})")
        if self.cache_config.enable_gds:
            assert self._ssd_handle is not None
            if self.cache_config.enable_nixl:
                flexkv_logger.info(
                    "[transfer_engine] GDS path using NixlTransferWorker (NIXL GDS_MT)"
                )
                if self.model_config.effective_tp_size_per_node != 1:
                    raise RuntimeError(
                        "enable_nixl requires effective_tp_size_per_node==1 (validated in KVTaskManager)"
                    )
                self.gds_workers: Dict[WorkerKey, WorkerHandle] = {
                    worker_key: NixlTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        nixl_backend="GDS_MT",
                        ssd_files=self._ssd_handle.get_file_list(),
                        num_blocks_per_file=self._ssd_handle.num_blocks_per_file,
                        dtype=self._ssd_handle.dtype,
                        ssd_kv_layout=self._ssd_handle.kv_layout,
                        gpu_kv_layout=gpu_handles[0].kv_layout,
                        cpu_kv_layout=self._cpu_handle.kv_layout,
                        nixl_extra_config=self.cache_config.nixl_extra_config,
                        gpu_blocks=gpu_handles[0].get_tensor_handle_list(),
                        cpu_blocks=None,
                        gpu_device_id=gpu_handles[0].gpu_device_id,
                    )
                    for worker_key, gpu_handles in self.gpu_handle_groups.items()
                }
            elif self.model_config.effective_tp_size_per_node == 1:
                self.gds_workers: Dict[WorkerKey, WorkerHandle] = {
                    worker_key: GDSTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=gpu_handles[0].get_tensor_handle_list(),
                        ssd_files=self._ssd_handle.get_file_list(),
                        num_blocks_per_file=self._ssd_handle.num_blocks_per_file,
                        gpu_kv_layout=gpu_handles[0].kv_layout,
                        ssd_kv_layout=self._ssd_handle.kv_layout,
                        dtype=self._ssd_handle.dtype,
                        gpu_device_id=gpu_handles[0].gpu_device_id,
                        **self._get_multi_group_kwargs_tp1(worker_key),
                    )
                    for worker_key, gpu_handles in self.gpu_handle_groups.items()
                }
            else:
                self.gds_workers = {
                    worker_key: tpGDSTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=[gpu_handle.get_tensor_handle_list() for gpu_handle in gpu_handles],
                        ssd_files=self._ssd_handle.get_file_list(),
                        num_blocks_per_file=self._ssd_handle.num_blocks_per_file,
                        gpu_kv_layouts=[gpu_handle.kv_layout for gpu_handle in gpu_handles],
                        ssd_kv_layout=self._ssd_handle.kv_layout,
                        dtype=self._ssd_handle.dtype,
                        tp_group_size=self.model_config.effective_tp_size_per_node,
                        **self._get_multi_group_kwargs_tp(worker_key),
                    )
                    for worker_key, gpu_handles in self.gpu_handle_groups.items()
                }
            self._worker_map[TransferType.DISK2D] = self.gds_workers
            self._worker_map[TransferType.D2DISK] = self.gds_workers
        if GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
            ssd_files = {} if self._ssd_handle is None else self._ssd_handle.get_file_list()
            ssd_kv_layout = None if self._ssd_handle is None else self._ssd_handle.kv_layout
            num_blocks_per_file = 0 if self._ssd_handle is None else self._ssd_handle.num_blocks_per_file

            self.layerwise_workers: Dict[WorkerKey, WorkerHandle] = {}
            for worker_key, gpu_handles in self.gpu_handle_groups.items():
                _layerwise_eventfd_socket = build_layerwise_eventfd_socket_path(
                    dp_client_id=worker_key.dp_client_id,
                    pp_rank=worker_key.pp_rank,
                    model_config=self.model_config,
                )

                worker = LayerwiseTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    gpu_blocks=[handle.get_tensor_handle_list() for handle in gpu_handles],
                    cpu_blocks=self._cpu_handle.get_worker_tensor(),
                    ssd_files=ssd_files,
                    gpu_kv_layouts=[handle.kv_layout for handle in gpu_handles],
                    cpu_kv_layout=self._cpu_handle.kv_layout,
                    ssd_kv_layout=ssd_kv_layout,
                    dtype=gpu_handles[0].dtype,
                    tp_group_size=self.model_config.effective_tp_size_per_node,
                    layerwise_eventfd_socket=_layerwise_eventfd_socket,
                    num_blocks_per_file=num_blocks_per_file,
                    use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                    use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                    h2d_cta_num=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                    d2h_cta_num=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                    # Fuse main-KV + uniform/multi-group SWA into one LAYERWISE op.
                    **self._get_layerwise_swa_kwargs(worker_key),
                    **self._layerwise_mamba_kwargs(worker_key),
                    stage_num_layers=(self.model_config.pp_stage_num_layers_of(worker_key.pp_rank)
                                      if getattr(self.model_config, "has_pp_stage_layout", False) else None),
                    **self._get_multi_group_kwargs_tp(worker_key),
                )
                self.layerwise_workers[worker_key] = worker

                flexkv_logger.debug(
                    f"[TransferEngine] Created layerwise worker for {worker_key}: "
                    f"effective_tp_size_per_node={self.model_config.effective_tp_size_per_node}, "
                    f"layer_groups={'yes' if self.model_config.layer_groups else 'no'}, "
                    f"has_ssd={len(ssd_files) > 0}")

            self._worker_map[TransferType.LAYERWISE] = self.layerwise_workers

        if self.cache_config.enable_kv_sharing and self._cpu_handle is not None and (self.cache_config.enable_p2p_cpu \
            or (self._ssd_handle and self.cache_config.enable_p2p_ssd)):
            ## NOTE:if we have the cpu handle and enable p2p cpu transfer we need this worker
            ## (currently we inplement cpu and ssd distributed transfer in one worker)

            flexkv_logger.info("[transfer_engine] initializing the PEER2CPUTransferWorker!")
            self.cpu_remote_cpu_worker: WorkerHandle = PEER2CPUTransferWorker.create_worker(
                mp_ctx=self.mp_ctx,
                finished_ops_queue=self.finished_ops_queue,
                op_buffer_tensor = self.pin_buffer.get_buffer(),
                cpu_blocks=self._cpu_handle.get_worker_tensor(),
                cpu_kv_layout=self._cpu_handle.kv_layout,
                # TODO: get remote kv_layout, now we can assume that remote kv layout is same as current node
                remote_kv_layout=self._cpu_handle.kv_layout,
                dtype=self._cpu_handle.dtype,
                cache_config = self.cache_config,
                ssd_kv_layout = self._ssd_handle.kv_layout if self._ssd_handle else None,
                ssd_files = self._ssd_handle.get_file_list() if self._ssd_handle else None,
                num_blocks_per_file = self._ssd_handle.num_blocks_per_file if self._ssd_handle else 0,
                mooncake_config_path = (getattr(self.cache_config, 'mooncake_config_path', None)
                                        or os.environ.get("MOONCAKE_CONFIG_PATH")),
            )
            # NOTE: now peerH2H and peerSSD2H op use the same worker
            if self.cache_config.enable_p2p_cpu:
                self._worker_map[TransferType.PEERH2H] = self.cpu_remote_cpu_worker
            if self.cache_config.enable_p2p_ssd:
                self._worker_map[TransferType.PEERSSD2H] = self.cpu_remote_cpu_worker

        # ---- SWA dedicated worker map ----
        # Reuses GPUCPUTransferWorker / tpGPUCPUTransferWorker exactly like the
        # main-KV H2D/D2H workers, but bound to the dedicated SWA GPU/CPU pools
        # and submitting completion onto the shared finished_ops_queue.
        # Uniform SWA uses the legacy single-group worker. DSv4 state sidecars
        # reuse this channel with heterogeneous multi-group worker arguments.
        self._mamba_worker_map = {}
        if getattr(self, "_has_mamba", False):
            self._start_mamba_workers()
        self._swa_worker_map: Dict[TransferType, Dict[WorkerKey, WorkerHandle]] = {}
        if self._has_swa:
            # When layerwise is on, SWA H2D always runs inside LAYERWISE
            # (uniform via launch_swa_h2d_layer_, multi-group via
            # launch_swa_mg_h2d_layer_). Standalone SWA H2D workers are only
            # created when layerwise transfer is disabled.
            if not _enable_layerwise:
                if self.model_config.effective_tp_size_per_node == 1:
                    self._swa_h2d_workers: Dict[WorkerKey, WorkerHandle] = {
                        worker_key: GPUCPUTransferWorker.create_worker(
                            mp_ctx=self.mp_ctx,
                            finished_ops_queue=self.finished_ops_queue,
                            op_buffer_tensor=self.pin_buffer.get_buffer(),
                            gpu_blocks=swa_handles[0].get_tensor_handle_list(),
                            cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                            gpu_kv_layout=swa_handles[0].kv_layout,
                            cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                            dtype=swa_handles[0].dtype,
                            gpu_device_id=swa_handles[0].gpu_device_id,
                            use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                            use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                            transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                            transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                            **self._get_swa_multi_group_kwargs_tp1(worker_key),
                        )
                        for worker_key, swa_handles in self._swa_gpu_handles.items()
                    }
                else:
                    self._swa_h2d_workers = {
                        worker_key: tpGPUCPUTransferWorker.create_worker(
                            mp_ctx=self.mp_ctx,
                            finished_ops_queue=self.finished_ops_queue,
                            op_buffer_tensor=self.pin_buffer.get_buffer(),
                            gpu_blocks=[h.get_tensor_handle_list() for h in swa_handles],
                            cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                            gpu_kv_layouts=[h.kv_layout for h in swa_handles],
                            cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                            dtype=swa_handles[0].dtype,
                            tp_group_size=self.model_config.effective_tp_size_per_node,
                            use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                            use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                            transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                            transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                            **self._get_swa_multi_group_kwargs_tp(worker_key),
                        )
                        for worker_key, swa_handles in self._swa_gpu_handles.items()
                    }
                self._swa_worker_map[TransferType.H2D] = self._swa_h2d_workers
                flexkv_logger.info("TransferEngine: swa H2D workers initialized")
            # D2H swa worker
            if self.model_config.effective_tp_size_per_node == 1:
                self._swa_d2h_workers: Dict[WorkerKey, WorkerHandle] = {
                    worker_key: GPUCPUTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=swa_handles[0].get_tensor_handle_list(),
                        cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                        gpu_kv_layout=swa_handles[0].kv_layout,
                        cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                        dtype=swa_handles[0].dtype,
                        gpu_device_id=swa_handles[0].gpu_device_id,
                        use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                        use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                        transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                        transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                        **self._get_swa_multi_group_kwargs_tp1(worker_key),
                    )
                    for worker_key, swa_handles in self._swa_gpu_handles.items()
                }
            else:
                self._swa_d2h_workers = {
                    worker_key: tpGPUCPUTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        gpu_blocks=[h.get_tensor_handle_list() for h in swa_handles],
                        cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                        gpu_kv_layouts=[h.kv_layout for h in swa_handles],
                        cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                        dtype=swa_handles[0].dtype,
                        tp_group_size=self.model_config.effective_tp_size_per_node,
                        use_ce_transfer_h2d=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d,
                        use_ce_transfer_d2h=GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h,
                        transfer_num_cta_h2d=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_h2d,
                        transfer_num_cta_d2h=GLOBAL_CONFIG_FROM_ENV.transfer_num_cta_d2h,
                        **self._get_swa_multi_group_kwargs_tp(worker_key),
                        )
                    for worker_key, swa_handles in self._swa_gpu_handles.items()
                }

            self._swa_worker_map[TransferType.D2H] = self._swa_d2h_workers
            flexkv_logger.info("TransferEngine: swa D2H workers initialized")

            if self._swa_ssd_handle is not None and self._swa_cpu_handle is not None:
                self.swa_h2disk_worker: WorkerHandle = CPUSSDDiskTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                    ssd_files=self._swa_ssd_handle.get_file_list(),
                    cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                    ssd_kv_layout=self._swa_ssd_handle.kv_layout,
                    dtype=self._swa_cpu_handle.dtype,
                    num_blocks_per_file=self._swa_ssd_handle.num_blocks_per_file,
                    cache_config=self._cache_config,
                    layer_groups=self._swa_layer_groups,
                )
                self._swa_worker_map[TransferType.H2DISK] = self.swa_h2disk_worker

                self.swa_disk2h_worker: WorkerHandle = CPUSSDDiskTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                    ssd_files=self._swa_ssd_handle.get_file_list(),
                    cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                    ssd_kv_layout=self._swa_ssd_handle.kv_layout,
                    dtype=self._swa_cpu_handle.dtype,
                    num_blocks_per_file=self._swa_ssd_handle.num_blocks_per_file,
                    cache_config=self._cache_config,
                    layer_groups=self._swa_layer_groups,
                )
                self._swa_worker_map[TransferType.DISK2H] = self.swa_disk2h_worker
                flexkv_logger.info("TransferEngine: swa CPU<->SSD workers initialized")


            # ---- SWA CPU<->Remote workers -----------------------------------
            if (getattr(self.cache_config, 'use_mooncake_store_backend', False)
                    and self._swa_cpu_handle is not None):
                isolate_swa_rw = os.getenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", "1").strip().lower() not in {
                    "0", "false", "no", "off"
                }
                self.swa_mooncake_store_write_worker: WorkerHandle = (
                    MooncakeStoreTransferWorker.create_worker(
                        mp_ctx=self.mp_ctx,
                        finished_ops_queue=self.finished_ops_queue,
                        op_buffer_tensor=self.pin_buffer.get_buffer(),
                        cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                        cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                        dtype=self._swa_cpu_handle.dtype,
                        cache_config=self.cache_config,
                        pool_kind=PoolKind.SWA,
                        override_global_segment_size=0,
                    ))
                self.swa_mooncake_store_worker = self.swa_mooncake_store_write_worker
                self._swa_worker_map[TransferType.H2REMOTE] = self.swa_mooncake_store_write_worker
                if isolate_swa_rw:
                    self.swa_mooncake_store_read_worker: WorkerHandle = (
                        MooncakeStoreTransferWorker.create_worker(
                            mp_ctx=self.mp_ctx,
                            finished_ops_queue=self.finished_ops_queue,
                            op_buffer_tensor=self.pin_buffer.get_buffer(),
                            cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                            cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                            dtype=self._swa_cpu_handle.dtype,
                            cache_config=self.cache_config,
                            pool_kind=PoolKind.SWA,
                            override_global_segment_size=0,
                            read_only=True,
                        ))
                else:
                    self.swa_mooncake_store_read_worker = self.swa_mooncake_store_write_worker
                self._swa_worker_map[TransferType.REMOTE2H] = self.swa_mooncake_store_read_worker
                flexkv_logger.info(
                    "TransferEngine: swa mooncake-store workers initialized "
                    f"(isolated_rw={isolate_swa_rw})")
            elif self._swa_remote_handle is not None and self._swa_cpu_handle is not None:
                self.swa_remotecpu_read_worker: WorkerHandle = CPURemoteTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                    remote_file=self._swa_remote_handle.get_file_list(),
                    cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                    remote_kv_layout=self._swa_remote_handle.kv_layout,
                    dtype=self._swa_cpu_handle.dtype,
                    remote_config_custom=self._swa_remote_handle.remote_config_custom,
                    enable_pcfs_sharing=self._enable_pcfs_sharing,
                )
                self.swa_remotecpu_write_worker: WorkerHandle = CPURemoteTransferWorker.create_worker(
                    mp_ctx=self.mp_ctx,
                    finished_ops_queue=self.finished_ops_queue,
                    op_buffer_tensor=self.pin_buffer.get_buffer(),
                    cpu_blocks=self._swa_cpu_handle.get_worker_tensor(),
                    remote_file=self._swa_remote_handle.get_file_list(),
                    cpu_kv_layout=self._swa_cpu_handle.kv_layout,
                    remote_kv_layout=self._swa_remote_handle.kv_layout,
                    dtype=self._swa_cpu_handle.dtype,
                    remote_config_custom=self._swa_remote_handle.remote_config_custom,
                )
                self._swa_worker_map[TransferType.REMOTE2H] = self.swa_remotecpu_read_worker
                self._swa_worker_map[TransferType.H2REMOTE] = self.swa_remotecpu_write_worker
                flexkv_logger.info("TransferEngine: swa CPU<->Remote workers initialized")


            if self.cache_config.enable_gds and self._swa_ssd_handle is not None:
                if self.model_config.effective_tp_size_per_node == 1:
                    self._swa_gds_workers: Dict[WorkerKey, WorkerHandle] = {
                        worker_key: GDSTransferWorker.create_worker(
                            mp_ctx=self.mp_ctx,
                            finished_ops_queue=self.finished_ops_queue,
                            op_buffer_tensor=self.pin_buffer.get_buffer(),
                            gpu_blocks=swa_handles[0].get_tensor_handle_list(),
                            ssd_files=self._swa_ssd_handle.get_file_list(),
                            num_blocks_per_file=self._swa_ssd_handle.num_blocks_per_file,
                            gpu_kv_layout=swa_handles[0].kv_layout,
                            ssd_kv_layout=self._swa_ssd_handle.kv_layout,
                            dtype=swa_handles[0].dtype,
                            gpu_device_id=swa_handles[0].gpu_device_id,
                            **self._get_swa_multi_group_kwargs_tp1(worker_key),
                        )
                        for worker_key, swa_handles in self._swa_gpu_handles.items()
                    }
                else:
                    self._swa_gds_workers = {
                        worker_key: tpGDSTransferWorker.create_worker(
                            mp_ctx=self.mp_ctx,
                            finished_ops_queue=self.finished_ops_queue,
                            op_buffer_tensor=self.pin_buffer.get_buffer(),
                            gpu_blocks=[h.get_tensor_handle_list() for h in swa_handles],
                            ssd_files=self._swa_ssd_handle.get_file_list(),
                            num_blocks_per_file=self._swa_ssd_handle.num_blocks_per_file,
                            gpu_kv_layouts=[h.kv_layout for h in swa_handles],
                            ssd_kv_layout=self._swa_ssd_handle.kv_layout,
                            dtype=swa_handles[0].dtype,
                            tp_group_size=self.model_config.effective_tp_size_per_node,
                            **self._get_swa_multi_group_kwargs_tp(worker_key),
                        )
                        for worker_key, swa_handles in self._swa_gpu_handles.items()
                    }
                self._swa_worker_map[TransferType.DISK2D] = self._swa_gds_workers
                self._swa_worker_map[TransferType.D2DISK] = self._swa_gds_workers
                flexkv_logger.info("TransferEngine: swa GDS workers initialized")
            self._has_swa = True
            # Must mirror the create condition above.
            if not _enable_layerwise:
                flexkv_logger.info(
                    f"TransferEngine: swa workers initialized "
                    f"({len(self._swa_h2d_workers)} H2D + {len(self._swa_d2h_workers)} D2H)")
            else:
                flexkv_logger.info(
                    f"TransferEngine: swa inline workers initialized "
                    f"(H2D fused into layerwise, {len(self._swa_d2h_workers)} D2H)")

        if len(self._worker_map) == 0:
            raise ValueError("No workers initialized, please check the config")

        def _wait_worker_ready(
            worker: WorkerHandle,
            transfer_type: TransferType,
            worker_key: Optional[WorkerKey] = None,
        ) -> None:
            """Wait for readiness and degrade recoverable Mooncake routes on failure."""
            label = (
                f"{transfer_type.name} worker {worker.worker_id}"
                + (f" key={worker_key}" if worker_key is not None else "")
            )
            if getattr(worker, "private_completions", False):
                if worker in self._degraded_remote_workers:
                    return
                # All Mooncake workers initialize in parallel. Bound each wait
                # from its spawn time, including when two routes share a worker.
                remaining = worker.init_started_at + self._remote_init_timeout - time.monotonic()
                try:
                    if worker.ready_event.wait(timeout=max(0.0, remaining)):
                        flexkv_logger.debug(f"{label} is ready")
                        return
                except EOFError as exc:
                    error = RuntimeError(f"{label}: {exc}")
                else:
                    exitcode = worker.process.exitcode
                    if exitcode is not None:
                        error = RuntimeError(f"{label} died during init (exitcode={exitcode})")
                    else:
                        error = TimeoutError(
                            f"{label} exceeded its {self._remote_init_timeout:.2f}s init deadline"
                        )
                self._terminate_uninstalled_remote(worker)
                if worker.respawn is None:
                    raise error
                self._degraded_remote_workers.add(worker)
                flexkv_logger.warning("%s; degrading its routes", error)
                return
            while not worker.ready_event.wait(timeout=5.0):
                if not worker.process.is_alive():
                    raise RuntimeError(
                        f"{label} died during init "
                        f"(exitcode={worker.process.exitcode}); "
                        f"see worker traceback above (often CUDA OOM from "
                        f"wrong-device context on GPU0)"
                    )
                flexkv_logger.debug(f"still waiting for {label} to ready")
            flexkv_logger.debug(f"{label} is ready")

        # Wait for all main KV workers to ready
        for transfer_type, worker in self._worker_map.items():
            if isinstance(worker, dict):
                for wk, w in worker.items():
                    _wait_worker_ready(w, transfer_type, wk)
            else:
                _wait_worker_ready(worker, transfer_type)

        # Wait for all SWA dedicated workers to be ready
        for sidecar in (self._swa_worker_map, self._mamba_worker_map):
            for transfer_type, worker in sidecar.items():
                if isinstance(worker, dict):
                    for wk, w in worker.items():
                        _wait_worker_ready(w, transfer_type, wk)
                else:
                    _wait_worker_ready(worker, transfer_type)

        if _enable_layerwise and getattr(self, "_has_mamba", False):
            self._worker_map[TransferType.H2D] = self.d2h_workers
            if self._ssd_handle is not None:
                self._worker_map[TransferType.DISK2H] = self.cpussd_write_worker

        # Startup assertions: verify layerwise mode worker map consistency
        if _enable_layerwise and not getattr(self, "_has_mamba", False):
            assert TransferType.H2D not in self._worker_map, \
                "H2D worker should not exist in layerwise mode (fused into layerwise worker)"
            assert TransferType.DISK2H not in self._worker_map, \
                "DISK2H worker should not exist in layerwise mode (fused into layerwise worker)"
            assert TransferType.LAYERWISE in self._worker_map, \
                "LAYERWISE worker must exist when layerwise transfer is enabled"

        # Start scheduler thread
        degraded_at_startup = tuple(self._degraded_remote_workers)
        self._running = True
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop)
        self._scheduler_thread.start()
        for handle in degraded_at_startup:
            self._start_respawn(handle)

    def _collect_worker_handles(self) -> List[WorkerHandle]:
        handles: List[WorkerHandle] = []
        for worker in getattr(self, "_worker_map", {}).values():
            if isinstance(worker, dict):
                handles.extend(worker.values())
            else:
                handles.append(worker)
        sidecar_workers = [*getattr(self, "_swa_worker_map", {}).values(),
                           *getattr(self, "_mamba_worker_map", {}).values()]
        for worker in sidecar_workers:
            if isinstance(worker, dict):
                handles.extend(worker.values())
            else:
                handles.append(worker)
        # Read/write directions can share the same Mooncake or GDS worker.
        # Each process/pipe has one shutdown owner; concurrent joins on the
        # same Process can race to consume its exit status.
        unique = {}
        for handle in handles:
            identity = id(getattr(handle, "process", handle))
            unique.setdefault(identity, handle)
        return list(unique.values())

    def _shutdown_worker_handles(self, handles: List[WorkerHandle]) -> None:
        """Stop worker processes in parallel (send sentinel + join/unregister)."""
        if not handles:
            return
        flexkv_logger.info(
            f"TransferEngine: stopping {len(handles)} worker(s) in parallel"
        )

        def _shutdown_one(handle: WorkerHandle) -> None:
            try:
                handle.shutdown()
            except Exception as e:
                flexkv_logger.error(
                    f"Error shutting down worker {handle.worker_id}: {e}"
                )

        threads = []
        for handle in handles:
            try:
                thread = threading.Thread(target=_shutdown_one, args=(handle,),
                                          name=f"flexkv-worker-shutdown-{handle.worker_id}")
                thread.start()
                threads.append(thread)
            except Exception:
                flexkv_logger.exception("Could not start shutdown thread for worker %s", handle.worker_id)
                _shutdown_one(handle)
        for thread in threads:
            try:
                thread.join()
            except Exception:
                flexkv_logger.exception("Error joining %s", thread.name)

    def _rollback_init_workers(self, err: BaseException) -> None:
        """Best-effort cleanup when spawn/ready fails before engine is running."""
        handles = self._collect_worker_handles()
        if not handles:
            return
        flexkv_logger.error(
            f"TransferEngine init failed ({err}); "
            f"rolling back {len(handles)} already-created worker(s)"
        )
        self._shutdown_worker_handles(handles)
        self._worker_map = {}
        self._mamba_worker_map = {}
        if hasattr(self, "_swa_worker_map"):
            self._swa_worker_map = {}

    def start(self) -> None:
        try:
            self._init_workers()
        except Exception as e:
            # Covers: mid-spawn exception, ready timeout/death, startup asserts.
            # Child-side __init__ failure also unpins inside the worker process;
            # this rolls back sibling workers that already became ready.
            if not self._running:
                self._rollback_init_workers(e)
            raise

    def _init_remote_recovery(self) -> None:
        self._stop_event = threading.Event()
        self._respawn_lock = threading.Lock()
        self._respawn_stop_pipe = None
        self._remote_init_timeout = remote_worker_init_timeout_s()
        self._degraded_remote_workers = set()
        self._respawn_threads = set()
        self._ready_replacements = queue.SimpleQueue()
        self._respawn_base_s = min(30.0, max(0.0, float(os.getenv(
            "FLEXKV_REMOTE_WORKER_RESPAWN_BASE_S", "2.0"))))

    @staticmethod
    def _register_worker(sel, handle):
        sel.register(handle.process.sentinel, selectors.EVENT_READ, data=handle)
        if getattr(handle, "private_completions", False):
            try:
                sel.register(handle.finished_ops_queue._reader, selectors.EVENT_READ,
                             data=_RemoteCompletionReader(handle.finished_ops_queue))
            except Exception:
                sel.unregister(handle.process.sentinel)
                raise

    @staticmethod
    def _terminate_uninstalled_remote(handle):
        # No graph can have reached this generation. Native init may be
        # wedged, so force exit and confirm it before closing its pipes.
        if handle.process.is_alive():
            handle.process.kill()
        handle.process.join(timeout=5)
        if handle.process.exitcode is None:
            raise TimeoutError(f"Mooncake worker {handle.worker_id} did not exit after SIGKILL")
        handle.close_exited_worker()

    @staticmethod
    def _stop_replacement(handle):
        try:
            TransferEngine._terminate_uninstalled_remote(handle)
        except Exception:
            flexkv_logger.exception("Error cleaning up Mooncake replacement %s", handle.worker_id)

    def _start_respawn(self, dead, rejected=None):
        with self._respawn_lock:
            if self._stop_event.is_set():
                return False
            if self._respawn_stop_pipe is None:
                # Closing the write end at shutdown wakes every waiting attempt.
                self._respawn_stop_pipe = mp.Pipe(duplex=False)
            self._respawn_threads = {t for t in self._respawn_threads if t.is_alive()}
            thread = threading.Thread(target=self._respawn_remote_worker, args=(dead, rejected),
                                      name=f"flexkv-respawn-{dead.worker_id}", daemon=True)
            thread.start()
            self._respawn_threads.add(thread)
            return True

    def _respawn_remote_worker(self, dead, rejected):
        if rejected is None:
            try:
                dead.close_exited_worker()
            except Exception:
                flexkv_logger.exception("Error closing exited Mooncake worker %s", dead.worker_id)
        else:
            self._stop_replacement(rejected)
        delay = self._respawn_base_s
        if time.monotonic() < getattr(dead, "_backoff_reset_at", 0):
            delay = dead._next_respawn_delay
        while not self._stop_event.wait(delay):
            candidate = None
            try:
                deadline = time.monotonic() + self._remote_init_timeout
                candidate = dead.respawn()
                if self._stop_event.is_set():
                    return
                remaining = deadline - time.monotonic()
                if remaining > 0 and candidate.ready_event.wait(remaining, self._respawn_stop_pipe[0]):
                    with self._respawn_lock:
                        if self._stop_event.is_set():
                            return
                        candidate._backoff_reset_at = time.monotonic() + 30.0
                        candidate._next_respawn_delay = min(30.0, max(0.01, delay * 2))
                        self._ready_replacements.put((dead, candidate))
                        candidate = None  # Owned by the scheduler or shutdown.
                        with contextlib.suppress(BlockingIOError):  # Already readable.
                            os.write(self.shutdown_write_fd, b"r")
                    return
                if not self._stop_event.is_set():
                    flexkv_logger.warning("Mooncake replacement %s exited or exceeded its %.2fs init deadline",
                                          candidate.worker_id, self._remote_init_timeout)
            except Exception:
                flexkv_logger.exception("Failed to respawn Mooncake worker %s", dead.worker_id)
            finally:
                if candidate is not None:
                    self._stop_replacement(candidate)
            delay = min(30.0, max(0.01, delay * 2))

    def _install_replacements(self, sel):
        while True:
            try:
                dead, worker = self._ready_replacements.get_nowait()
            except queue.Empty:
                return
            try:
                self._register_worker(sel, worker)
            except Exception:
                flexkv_logger.exception("Could not register Mooncake replacement %s", worker.worker_id)
                if not self._start_respawn(dead, rejected=worker):
                    self._stop_replacement(worker)
                continue
            for mapping in (self._worker_map, self._swa_worker_map, getattr(self, "_mamba_worker_map", {})):
                for direction, handle in mapping.items():
                    if handle is dead:
                        mapping[direction] = worker
            # Keep the named KV/SWA handles consistent with the routing maps,
            # including the legacy shared read/write aliases.
            for name in (
                "mooncake_store_worker", "mooncake_store_read_worker", "mooncake_store_write_worker",
                "swa_mooncake_store_worker", "swa_mooncake_store_read_worker", "swa_mooncake_store_write_worker",
            ):
                if getattr(self, name, None) is dead:
                    setattr(self, name, worker)
            self._degraded_remote_workers.remove(dead)
            flexkv_logger.info("Mooncake worker %s replaced by %s", dead.worker_id, worker.worker_id)

    def _reject_degraded_op(self, op):
        mapping = self._op_workers(op)
        worker = mapping.get(op.transfer_type)
        if isinstance(worker, dict) or worker not in self._degraded_remote_workers:
            return False
        # This submission bypasses SharedOpPool registration entirely.
        op.src_slot_id = op.dst_slot_id = -1
        op.pending_count += 1
        self._report_unavailable_op(op)
        return True

    def _report_unavailable_op(self, op):
        self.finished_ops_queue.put(remote_failure_result(
            op.op_id, op.transfer_type, op.mooncake_store_swa_block_hashes if op.is_swa else None,
            len(op.src_block_ids)))

    def _remote_worker_exited(self, sel, handle):
        # A readable pipe (including EOF) alone is not a DMA fence.
        if handle.process.exitcode is None:
            return
        handle.process.join()
        handle.retire_exited_worker_metrics()
        self._degraded_remote_workers.add(handle)
        sel.unregister(handle.process.sentinel)
        with contextlib.suppress(KeyError):
            sel.unregister(handle.finished_ops_queue._reader)
        flexkv_logger.error("Mooncake worker %s exited (code=%s); degrading its routes",
                            handle.worker_id, handle.process.exitcode)
        # The scheduler is the sole owner of both maps. Resolve leases only
        # on failure to avoid a second per-operation tracking structure.
        for op in self.op_id_to_op.values():
            mapping = self._op_workers(op)
            if mapping.get(op.transfer_type) is handle:
                self._report_unavailable_op(op)
        self._start_respawn(handle)

    def _scheduler_loop(self) -> None:
        """Event-driven scheduler loop using selectors (ZERO LATENCY with shutdown pipe)"""
        from flexkv.common.debug import flexkv_logger

        # Setup selector to monitor both queues simultaneously
        sel = selectors.DefaultSelector()

        # Register both queues for monitoring
        sel.register(self.task_queue._reader, selectors.EVENT_READ, data="new_graph")
        sel.register(self.finished_ops_queue._reader, selectors.EVENT_READ, data="finished_op")

        # Register shutdown pipe for zero-latency shutdown
        sel.register(self.shutdown_read_fd, selectors.EVENT_READ, data="shutdown")
        for handle in self._collect_worker_handles():
            process = getattr(handle, "process", None)
            if process is not None and not (self._degraded_remote_workers and handle in self._degraded_remote_workers):
                self._register_worker(sel, handle)

        flexkv_logger.info("TransferEngine scheduler loop started with ZERO-LATENCY selector (timeout=None)")

        while self._running:
            try:
                # Complete blocking with NO TIMEOUT for zero latency!
                # Shutdown via pipe signal instead of timeout
                events = sel.select(timeout=None)
                if not self._running:
                    break
                for key, _ in events:
                    if isinstance(key.data, WorkerHandle):
                        handle = key.data
                        if handle.respawn is not None:
                            if not self._stop_event.is_set():
                                self._remote_worker_exited(sel, handle)
                            continue
                        raise TransferWorkerError(
                            f"worker {handle.worker_id} exited unexpectedly "
                            f"(pid={handle.process.pid}, code={handle.process.exitcode})"
                        )

                new_graphs_num = 0
                finished_ops: List[TransferOp] = []
                should_shutdown = False

                # Process events from selector
                for key, mask in events:
                    if key.data == "shutdown":
                        signals = os.read(self.shutdown_read_fd, 4096)
                        if signals and not signals.strip(b"r"):
                            self._install_replacements(sel)
                            continue
                        flexkv_logger.info("Scheduler loop received shutdown signal via pipe")
                        should_shutdown = True
                        break

                    elif key.data == "new_graph":
                        # Process new transfer graphs (batch get all available)
                        nvtx_r1 = nvtx.start_range(message="transfer scheduler. get new graphs", color="orange")
                        # Get all available graphs in one go to reduce system calls
                        while True:
                            try:
                                transfer_graph = self.task_queue.get_nowait()
                                # Handle batch submission (list of graphs)
                                graphs = transfer_graph if isinstance(transfer_graph, list) else [transfer_graph]
                                for graph in graphs:
                                    self.scheduler.add_transfer_graph(graph)
                                new_graphs_num += len(graphs)
                            except queue.Empty:
                                break
                        nvtx.end_range(nvtx_r1)

                    elif not isinstance(key.data, WorkerHandle):
                        completion_queue = (self.finished_ops_queue if key.data == "finished_op"
                                            else key.data)
                        # A sentinel in this select batch may have retired the pipe.
                        if completion_queue is not self.finished_ops_queue:
                            try:
                                if sel.get_key(key.fd).data is not completion_queue:
                                    continue
                            except KeyError:
                                continue
                        nvtx_r2 = nvtx.start_range(message="transfer scheduler. collect finished ops", color="orange")
                        # Get all available ops in one go to reduce system calls
                        while True:
                            try:
                                try:
                                    payload = completion_queue.get_nowait()
                                except (EOFError, OSError):
                                    if completion_queue is self.finished_ops_queue:
                                        raise
                                    # Truncated final frame: only the process sentinel
                                    # may synthesize completions for this generation.
                                    sel.unregister(key.fd)
                                    break
                                if isinstance(payload, TransferWorkerError):
                                    raise payload
                                # Payload forms:
                                #   WorkerTransferResult (partial block outcomes)
                                #   int (legacy success)
                                #   (op_id|WorkerTransferResult, ok)
                                #   (op_id|WorkerTransferResult, ok, metrics)
                                op_succeeded = True
                                metrics = None
                                block_results = None
                                native_bw_bps = 0.0
                                clean_cache_miss = False
                                if isinstance(payload, WorkerTransferResult):
                                    op_id = payload.transfer_op_id
                                    block_results = payload.block_results
                                    native_bw_bps = payload.native_bw_bps
                                    clean_cache_miss = payload.clean_cache_miss
                                elif isinstance(payload, tuple):
                                    if len(payload) >= 3:
                                        first, op_succeeded, metrics = (
                                            payload[0], payload[1], payload[2])
                                    else:
                                        first, op_succeeded = payload[0], payload[1]
                                    if isinstance(first, WorkerTransferResult):
                                        op_id = first.transfer_op_id
                                        block_results = first.block_results
                                        native_bw_bps = first.native_bw_bps
                                        clean_cache_miss = first.clean_cache_miss
                                    else:
                                        op_id = first
                                else:
                                    op_id = payload
                                # A local rejection (including a failure bitmap) can
                                # race the exit accounting of the same generation.
                                if op_id not in self.op_id_to_op and op_id not in self._child_to_parent_op_id:
                                    continue
                                if not op_succeeded:
                                    # Keep trace state consistent even on failure.
                                    if trace._TRACE_ON and trace.consume_submit_ns(op_id):
                                        trace.dec_inflight()
                                    self._handle_failed_op(op_id)
                                    continue
                                if op_id in self._child_to_parent_op_id:
                                    # Replica op (LAYERWISE PP fan-out): decrement parent's
                                    # pending_count and finalize parent when all replicas done.
                                    parent_op_id = self._child_to_parent_op_id.pop(op_id)
                                    child_op = self._child_id_to_child.pop(op_id)
                                    self._merge_block_results(child_op, block_results, clean_cache_miss)
                                    free_op_from_buffer(child_op, self.pin_buffer)
                                    if op_id in self.op_id_to_nvtx_range:
                                        nvtx.end_range(self.op_id_to_nvtx_range.pop(op_id))
                                    self._emit_xfer_trace(op_id, metrics)
                                    parent_op = self.op_id_to_op[parent_op_id]
                                    parent_op.native_bw_bps = max(parent_op.native_bw_bps, native_bw_bps)
                                    self._merge_block_results(
                                        parent_op, child_op.block_results, child_op.clean_cache_miss)
                                    parent_op.pending_count -= 1
                                    if parent_op.pending_count == 0:
                                        self._finalize_or_discard(parent_op, finished_ops)
                                    flexkv_logger.debug(
                                        f"[TransferEngine] child op {op_id} completed, "
                                        f"parent op {parent_op_id} pending_count={parent_op.pending_count}")
                                else:
                                    op = self.op_id_to_op[op_id]
                                    op.native_bw_bps += native_bw_bps
                                    self._merge_block_results(op, block_results, clean_cache_miss)
                                    op.pending_count -= 1
                                    self._emit_xfer_trace(op_id, metrics)
                                    if op.pending_count == 0:
                                        self._finalize_or_discard(op, finished_ops)
                            except queue.Empty:
                                break
                        nvtx.end_range(nvtx_r2)

                # Exit loop if shutdown requested
                if should_shutdown:
                    break

                # End NVTX ranges for finished ops
                for op in finished_ops:
                    nvtx_range = self.op_id_to_nvtx_range.pop(op.op_id, None)
                    if nvtx_range is not None:
                        nvtx.end_range(nvtx_range)

                # Schedule next operations
                nvtx_r3 = nvtx.start_range(message="transfer scheduler. schedule next ops", color="orange")
                if finished_ops or new_graphs_num > 0:
                    completed_graph_ids, next_ops = self.scheduler.schedule(finished_ops)
                    # Distribute new ops to workers
                    for op in next_ops:
                        if op.transfer_type == TransferType.VIRTUAL:
                            self.completed_queue.put(CompletedOp(graph_id=op.graph_id, op_id=op.op_id))
                        else:
                            self.op_id_to_op[op.op_id] = op
                            # Unified rule for both main-KV and SWA paths:
                            # only register here when the resolved worker_map
                            # entry is a single worker (no PP fan-out). For
                            # dict-keyed entries (H2D/D2H), each replica is
                            # registered inside _assign_op_to_worker /
                            # _assign_swa_op_to_worker per PP sibling.
                            try:
                                if self._degraded_remote_workers and self._reject_degraded_op(op):
                                    continue
                                if self._op_buffer_registered_here(op):
                                    register_op_to_buffer(op, self.pin_buffer)
                                self._assign_op_to_worker(op)
                            except TransferWorkerError:
                                raise
                            except Exception:
                                flexkv_logger.exception("Failed to dispatch transfer op %s", op.op_id)
                                # pending_count counts accepted sends only. Account
                                # for this unsent failure without retiring live replicas.
                                if trace._TRACE_ON and trace.consume_submit_ns(op.op_id):
                                    trace.dec_inflight()
                                op.pending_count += 1
                                self._handle_failed_op(op.op_id)
                    # Handle completed graphs
                    for graph_id in completed_graph_ids:
                        self.completed_queue.put(CompletedOp.completed_graph(graph_id))
                nvtx.end_range(nvtx_r3)

                # Outside the dispatch block: a tick may consist solely of a
                # failure report, with no finished op and no new graph.
                if self._failed_graph_ids:
                    self._emit_drained_graph_failures()

            except TransferWorkerError as exc:
                # No synthetic graph/operation ACK: DMA and sibling workers may
                # still own the source and destination pages. Shutdown drains them.
                self._fatal_error = exc
                self.completed_queue.put(exc)
                flexkv_logger.error(f"Stopping transfer scheduler: {exc}")
                break
            except Exception as e:
                flexkv_logger.error(
                    f"Error in scheduler loop: {type(e).__name__}: {e!r} "
                    f"| op_id_to_op keys={list(self.op_id_to_op.keys())[:16]} "
                    f"(total={len(self.op_id_to_op)}) "
                    f"| child->parent keys={list(self._child_to_parent_op_id.keys())[:16]} "
                    f"(total={len(self._child_to_parent_op_id)}) "
                    f"| nvtx_range keys={list(self.op_id_to_nvtx_range.keys())[:16]} "
                    f"(total={len(self.op_id_to_nvtx_range)})",
                    exc_info=True,
                )
                time.sleep(0.001)  # Fallback on error

        # Cleanup
        sel.close()
        flexkv_logger.info("TransferEngine scheduler loop stopped")

    def _op_buffer_registered_here(self, op: TransferOp) -> bool:
        """The 'unified rule' shared by dispatch, _finalize_op and
        _discard_failed_op: a parent op's pin buffer is registered (and thus
        freed) at this level only when its worker_map entry resolves to a
        single worker. Dict-keyed entries (PP fan-out) register and free each
        replica individually."""
        resolved_worker = TransferEngine._op_workers(self, op).get(op.transfer_type)
        return resolved_worker is not None and not isinstance(resolved_worker, dict)

    def _finalize_or_discard(self, op: TransferOp, finished_ops: List[TransferOp]) -> None:
        """Route a fully-drained op: discard if any replica of it failed,
        finalize (completion message + successor scheduling) otherwise."""
        if op.op_id in self._failed_parent_op_ids:
            self._discard_failed_op(op)
        else:
            self._finalize_op(op, finished_ops)

    def _emit_xfer_trace(self, op_id: int, metrics) -> None:
        """Print one ``[XFER]`` line for a completed op (transfer tracing).

        Combines the worker-computed timing metrics with the scheduler-side
        e2e (submit -> detect) and current backlog. All trace.* calls no-op
        when ``FLEXKV_TRANSFER_TRACE`` is unset, so this is safe to call
        unconditionally on every finished op.
        """
        e2e_ms = trace.consume_submit_ns(op_id)
        trace.dec_inflight()
        trace.record_xfer(op_id, metrics, e2e_ms)

    def _handle_failed_op(self, op_id: int) -> None:
        """A worker reported a failed transfer for ``op_id``.

        Bookkeeping mirrors the completion path (replica maps, pending
        counts, pin buffer, nvtx) so nothing leaks, but the op never reaches
        finished_ops (its successors must not run) and its graph is marked
        failed: the scheduler stops dispatching the graph's remaining ops,
        and once every already-dispatched op of the graph has drained the
        loop emits a graph-level failure to the task layer.
        """
        graph_id = None
        if op_id in self._child_to_parent_op_id:
            parent_op_id = self._child_to_parent_op_id.pop(op_id)
            child_op = self._child_id_to_child.pop(op_id)
            free_op_from_buffer(child_op, self.pin_buffer)
            if op_id in self.op_id_to_nvtx_range:
                nvtx.end_range(self.op_id_to_nvtx_range.pop(op_id))
            parent_op = self.op_id_to_op.get(parent_op_id)
            if parent_op is not None:
                graph_id = parent_op.graph_id
                parent_op.pending_count -= 1
                self._failed_parent_op_ids.add(parent_op_id)
                if parent_op.pending_count == 0:
                    self._discard_failed_op(parent_op)
        else:
            op = self.op_id_to_op.get(op_id)
            if op is not None:
                graph_id = op.graph_id
                op.pending_count -= 1
                self._failed_parent_op_ids.add(op_id)
                if op.pending_count == 0:
                    self._discard_failed_op(op)
        if graph_id is not None:
            flexkv_logger.error(
                f"[TransferEngine] transfer op {op_id} of graph {graph_id} "
                f"failed; failing the graph and draining its in-flight ops")
            self._failed_graph_ids.add(graph_id)
            self.scheduler.fail_graph(graph_id)

    def _discard_failed_op(self, op: TransferOp) -> None:
        """Release a fully-drained op that must not complete (it failed, or a
        replica of it did): same pin-buffer rule and cleanup as _finalize_op,
        minus the completion message and successor scheduling."""
        if self._op_buffer_registered_here(op):
            free_op_from_buffer(op, self.pin_buffer)
        if op.op_id in self.op_id_to_nvtx_range:
            nvtx.end_range(self.op_id_to_nvtx_range.pop(op.op_id))
        self.op_id_to_op.pop(op.op_id, None)
        self._failed_parent_op_ids.discard(op.op_id)

    def _emit_drained_graph_failures(self) -> None:
        """Report each failed graph to the task layer once its dispatched ops
        have all drained, so the task's rollback never races an in-flight op's
        completion callback."""
        for graph_id in list(self._failed_graph_ids):
            if any(op.graph_id == graph_id for op in self.op_id_to_op.values()):
                continue
            self.completed_queue.put(CompletedOp.failed_graph(graph_id))
            self._failed_graph_ids.discard(graph_id)

    def _finalize_op(self, op: TransferOp, finished_ops: List[TransferOp]) -> None:
        """Finalize a completed op: release pin buffer, notify upper layer, and clean up.

        Called only when op.pending_count reaches 0, i.e., all PP-sibling replica
        workers have completed this op. This ensures atomic eviction semantics.
        """
        # Unified rule: free the parent op buffer here only if the parent itself
        # was registered upstream (single-worker path). For dict-keyed (PP fan-out)
        # entries the parent was never registered; each replica was registered and
        # freed individually in the scheduler's child completion path.
        if self._op_buffer_registered_here(op):
            free_op_from_buffer(op, self.pin_buffer)
        # Compute transfer metrics for this completed op.
        # Use layer_groups-aware token size so overlapping main/indexer groups
        # report their combined byte count.
        num_blocks = len(op.src_block_ids) if op.src_block_ids is not None else 0
        total_token_bytes = self.model_config.token_size_in_bytes
        total_layers = self.model_config.num_layers
        avg_bytes_per_layer = total_token_bytes // max(1, total_layers)
        token_size_in_bytes_per_pp_stage = self._num_layers_for_local_pp_stage * avg_bytes_per_layer
        num_bytes = num_blocks * self.cache_config.tokens_per_block * token_size_in_bytes_per_pp_stage
        transfer_type_str = op.transfer_type.value if op.transfer_type != TransferType.VIRTUAL else None
        self.completed_queue.put(CompletedOp(
            graph_id=op.graph_id,
            op_id=op.op_id,
            transfer_type=transfer_type_str,
            num_blocks=num_blocks,
            num_bytes=num_bytes,
            block_results=op.block_results,
            native_bw_bps=op.native_bw_bps,
            clean_cache_miss=op.clean_cache_miss,
        ))
        finished_ops.append(op)
        del self.op_id_to_op[op.op_id]

    @staticmethod
    def _merge_block_results(
        op: TransferOp,
        block_results: Optional[Tuple[bool, ...]],
        clean_cache_miss: bool = False,
    ) -> None:
        """Accumulate per-worker outcomes; every participating worker must win."""
        if block_results is None:
            return
        normalized = tuple(bool(result) for result in block_results)
        if len(normalized) != len(op.src_block_ids):
            flexkv_logger.error(
                f"Completion result length mismatch for op {op.op_id}: "
                f"results={len(normalized)}, blocks={len(op.src_block_ids)}")
            normalized = (False,) * len(op.src_block_ids)
            clean_cache_miss = False
        if op.block_results is None:
            op.block_results = normalized
            op.clean_cache_miss = clean_cache_miss and not all(normalized)
        else:
            if not all(normalized):
                # Every unsuccessful bitmap must report a clean miss. A
                # successful bitmap leaves earlier miss/failure status alone.
                op.clean_cache_miss = clean_cache_miss and (op.clean_cache_miss or all(op.block_results))
            op.block_results = tuple(
                old and new for old, new in zip(op.block_results, normalized))

    @staticmethod
    def _match_pp_siblings(
        worker_map: Dict[WorkerKey, WorkerHandle],
        dp_client_id: int,
    ) -> List[WorkerKey]:
        """Return every WorkerKey whose flat DP slice equals ``dp_client_id``.

        After flattening, a single int fully identifies the DP slice —
        PP siblings are the worker_keys that share it across pp_rank.
        """
        return [wk for wk in worker_map if wk.dp_client_id == dp_client_id]

    def _mamba_draft_pages_for_worker(self, op: TransferOp, worker_key: WorkerKey) -> Optional[np.ndarray]:
        pages = op.mamba_draft_pages
        if pages is None or worker_key.pp_rank != self.model_config.pp_size - 1:
            return None
        if not getattr(getattr(self.cache_config, "mamba", None), "draft_tail_pages", 0):
            raise ValueError("Mamba draft pages require a registered joint slot")
        return pages

    def _assign_layerwise_op_to_workers(self, op: TransferOp) -> None:
        """Fan-out a LAYERWISE op symmetrically to every local PP-stage
        sibling worker matching ``op.dp_client_id``."""
        from flexkv.common.transfer import LayerwiseTransferOp
        assert isinstance(op, LayerwiseTransferOp)

        worker_map = self._worker_map[TransferType.LAYERWISE]
        assert isinstance(worker_map, dict), \
            "LAYERWISE worker map must be a Dict[WorkerKey, WorkerHandle]"

        sibling_keys = self._match_pp_siblings(worker_map, op.dp_client_id)
        if op.target_pp_rank is not None:
            sibling_keys = [wk for wk in sibling_keys if wk.pp_rank == op.target_pp_rank]
        if op.mamba_src_block_ids_h2d.size and len(sibling_keys) > 1:
            raise ValueError("Mamba layerwise restores require a stage-specific mapping")
        if not sibling_keys:
            raise ValueError(
                f"No LAYERWISE worker found matching "
                f"dp_client_id={op.dp_client_id}; "
                f"available worker keys={list(worker_map.keys())}"
            )

        for wk in sibling_keys:
            replica = LayerwiseTransferOp(
                graph_id=op.graph_id,
                src_block_ids_h2d=op.src_block_ids_h2d.copy(),
                dst_block_ids_h2d=op.dst_block_ids_h2d.copy(),
                src_block_ids_disk2h=op.src_block_ids_disk2h.copy(),
                dst_block_ids_disk2h=op.dst_block_ids_disk2h.copy(),
                # SWA ids must be carried through PP fan-out replicas, otherwise
                # each PP sibling's worker would only see main-KV ids and the SWA
                # layer-fused branch in cpp would be silently skipped.
                swa_src_block_ids_h2d=op.swa_src_block_ids_h2d.copy(),
                swa_dst_block_ids_h2d=op.swa_dst_block_ids_h2d.copy(),
                swa_src_block_ids_disk2h=op.swa_src_block_ids_disk2h.copy(),
                swa_dst_block_ids_disk2h=op.swa_dst_block_ids_disk2h.copy(),
                dp_client_id=op.dp_client_id,
                counter_id=op.counter_id,
                mamba_src_block_ids_h2d=op.mamba_src_block_ids_h2d.copy(),
                mamba_dst_block_ids_h2d=op.mamba_dst_block_ids_h2d.copy(),
                target_pp_rank=op.target_pp_rank,
            )
            self._submit_replica(replica, op, worker_map[wk], wk)
            flexkv_logger.debug(
                f"[TransferEngine] LAYERWISE fan-out: "
                f"parent_op_id={op.op_id}, replica_op_id={replica.op_id}, "
                f"worker_key={wk}, pending_count={op.pending_count}")

    def _assign_swa_op_to_worker(self, op: TransferOp) -> None:
        """Route a graph-built ``is_swa=True`` op to the SWA worker map.

        Structurally identical to the main-KV dispatch path:
          * dict worker_entry (H2D/D2H, keyed by WorkerKey for PP siblings)
            -> PP fan-out: derive one replica per sibling, register each,
               track in _child_to_parent_op_id, pending_count++ per replica.
            This is needed because each PP stage holds its own slice of SWA
            layers, exactly like the main-KV path: a single submit to one
            sibling would silently drop the other stages\' SWA data.
          * single-instance worker_entry (CPU<->SSD / CPU<->Remote)
            -> no fan-out; pending_count++ and submit op directly.
            register_op_to_buffer + op_id_to_op are done by the scheduler
            upstream for this branch, exactly like main-KV single-worker.
        """
        if op.transfer_type not in self._swa_worker_map:
            raise ValueError(f"Unsupported SWA transfer type: {op.transfer_type}")
        worker_entry = self._swa_worker_map[op.transfer_type]

        if isinstance(worker_entry, dict):
            sibling_keys = self._match_pp_siblings(worker_entry, op.dp_client_id)
            if not sibling_keys:
                raise ValueError(
                    f"No SWA_{op.transfer_type.name} worker found matching "
                    f"dp_client_id={op.dp_client_id}; "
                    f"available worker keys={list(worker_entry.keys())}"
                )
            for wk in sibling_keys:
                replica = TransferOp(
                    graph_id=op.graph_id,
                    transfer_type=op.transfer_type,
                    src_block_ids=op.src_block_ids.copy(),
                    dst_block_ids=op.dst_block_ids.copy(),
                    dp_client_id=op.dp_client_id,
                    is_swa=True,
                    mooncake_store_swa_block_hashes=(
                        list(op.mooncake_store_swa_block_hashes)
                        if op.mooncake_store_swa_block_hashes is not None else None),
                )
                self._submit_replica(replica, op, worker_entry[wk], wk, "SWA_")
                flexkv_logger.debug(
                    f"[TransferEngine] SWA_{op.transfer_type.name} fan-out: "
                    f"parent_op_id={op.op_id}, replica_op_id={replica.op_id}, "
                    f"worker_key={wk}, pending_count={op.pending_count}"
                )
        else:
            self.op_id_to_nvtx_range[op.op_id] = nvtx.start_range(
                f"schedule SWA_{op.transfer_type.name} op_id: {op.op_id}, "
                f"graph_id: {op.graph_id}, successors: {op.successors}",
                color=get_nvtx_range_color(op.graph_id),
            )
            worker_entry.submit_transfer(op)
            op.pending_count += 1
            flexkv_logger.debug(
                f"[TransferEngine] Submitted SWA op {op.op_id}: "
                f"type={op.transfer_type.name}, single-worker, "
                f"blocks={op.src_block_ids.size}, pending_count={op.pending_count}"
            )

    def _submit_replica(self, replica, parent, worker, worker_key, prefix=""):
        try:
            self._register_replica_op(replica, parent)
            self.op_id_to_nvtx_range[replica.op_id] = nvtx.start_range(
                f"schedule {prefix}{replica.transfer_type.name}_REPLICA op_id: {replica.op_id}, "
                f"graph_id: {replica.graph_id}, worker_key={worker_key}",
                color=get_nvtx_range_color(replica.graph_id))
            worker.submit_transfer(replica)
        except Exception:
            if trace._TRACE_ON and trace.consume_submit_ns(replica.op_id):
                trace.dec_inflight()
            self._child_id_to_child.pop(replica.op_id, None)
            self._child_to_parent_op_id.pop(replica.op_id, None)
            if replica.op_id in self.op_id_to_nvtx_range:
                nvtx.end_range(self.op_id_to_nvtx_range.pop(replica.op_id))
            free_op_from_buffer(replica, self.pin_buffer)
            raise
        parent.pending_count += 1

    def _register_replica_op(self, replica: TransferOp, parent: TransferOp) -> None:
        """Give every fan-out replica an ID disjoint from all graph op IDs.

        Raising the local TransferOp counter to the largest received parent ID
        would still collide with future graph ops created by the caller. The
        negative namespace also keeps main-KV, SWA and LAYERWISE replicas
        distinct without changing worker completion payloads or graph IDs.
        """
        replica.op_id = self._next_replica_op_id
        self._next_replica_op_id -= 1
        register_op_to_buffer(replica, self.pin_buffer)
        self._child_id_to_child[replica.op_id] = replica
        self._child_to_parent_op_id[replica.op_id] = parent.op_id

    def _assign_op_to_worker(self, op: TransferOp) -> None:
        """Assign operation to appropriate worker."""
        if op.transfer_type == TransferType.VIRTUAL:
            return

        if op.is_swa:
            # SWA ops are built directly in the transfer graph (is_swa=True)
            # and routed to _swa_worker_map; they are NOT derived from main-KV
            # ops at dispatch time.
            self._assign_swa_op_to_worker(op)
            return

        worker_map = self._op_workers(op)
        if op.transfer_type not in worker_map:
            raise ValueError(f"Unsupported transfer type: {op.transfer_type}")

        if op.transfer_type == TransferType.LAYERWISE:
            self._assign_layerwise_op_to_workers(op)
            return

        worker = worker_map[op.transfer_type]
        if isinstance(worker, dict):
            sibling_keys = self._match_pp_siblings(worker, op.dp_client_id)
            if op.target_pp_rank is not None:
                sibling_keys = [wk for wk in sibling_keys if wk.pp_rank == op.target_pp_rank]
            if op.pp_gpu_block_ids is not None and any(w.pp_rank not in op.pp_gpu_block_ids for w in sibling_keys):
                raise ValueError("Incomplete per-stage GPU mapping")
            if not sibling_keys:
                raise ValueError(
                    f"No MAIN_KV_{op.transfer_type.name} worker found matching "
                    f"dp_client_id={op.dp_client_id}; "
                    f"available worker keys={list(worker.keys())}"
                )
            for wk in sibling_keys:
                replica = TransferOp(
                    graph_id=op.graph_id,
                    transfer_type=op.transfer_type,
                    pool_id=op.pool_id,
                    mamba_draft_pages=self._mamba_draft_pages_for_worker(op, wk),
                    src_block_ids=(op.pp_gpu_block_ids[wk.pp_rank] if op.pp_gpu_block_ids is not None
                                   and op.transfer_type in (TransferType.D2H, TransferType.D2DISK)
                                   else op.src_block_ids).copy(),
                    dst_block_ids=(op.pp_gpu_block_ids[wk.pp_rank] if op.pp_gpu_block_ids is not None
                                   and op.transfer_type in (TransferType.H2D, TransferType.DISK2D)
                                   else op.dst_block_ids).copy(),
                    dp_client_id=op.dp_client_id,
                    mooncake_store_block_hashes=(
                        op.mooncake_store_block_hashes.copy()
                        if op.mooncake_store_block_hashes is not None else None),
                )
                self._submit_replica(replica, op, worker[wk], wk)
                flexkv_logger.debug(
                    f"[TransferEngine] MAIN_KV_{op.transfer_type.name} fan-out: "
                    f"parent_op_id={op.op_id}, replica_op_id={replica.op_id}, "
                    f"worker_key={wk}, pending_count={op.pending_count}")
        else:
            self.op_id_to_nvtx_range[op.op_id] = nvtx.start_range(
                f"schedule {op.transfer_type.name} "
                f"op_id: {op.op_id}, graph_id: {op.graph_id}, "
                f"successors: {op.successors}",
                color=get_nvtx_range_color(op.graph_id),
            )
            worker.submit_transfer(op)
            op.pending_count += 1

    def submit_transfer_graph(self, transfer_graph: Union[TransferOpGraph, List[TransferOpGraph]]) -> None:
        """Submit a transfer graph for execution"""
        self.check_health()
        nvtx_range = nvtx.start_range(message="TransferEngine.submit_transfer_graph", color="green")
        if not isinstance(transfer_graph, List):
            transfer_graph = [transfer_graph]
        self.task_queue.put(transfer_graph)
        nvtx.end_range(nvtx_range)

    def get_completed_graphs_and_ops(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        """Drain completed ops, blocking up to ``timeout`` for the first one.

        The old early-return-on-empty ignored ``timeout`` and busy-spun the
        result thread at 100% CPU, starving the scheduler loop under high QPS.
        """
        completed_ops: List[CompletedOp] = []
        self.check_health()

        try:
            if timeout is None or timeout <= 0:
                # Non-blocking drain.
                if self.completed_queue.empty():
                    return completed_ops
                first_op = self.completed_queue.get_nowait()
            else:
                first_op = self.completed_queue.get(timeout=timeout)
            completed_ops.append(first_op)
        except queue.Empty:
            return completed_ops

        # Drain whatever else is immediately available.
        while not self.completed_queue.empty():
            try:
                completed_ops.append(self.completed_queue.get_nowait())
            except queue.Empty:
                break

        self.check_health()
        return completed_ops

    def suspend_gpu_mappings(self) -> int:
        """Drain worker pipes and release imported vLLM VMM mappings."""
        if self._gpu_mappings_suspended:
            return 0
        if GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer:
            raise NotImplementedError(
                "GPU hot remap does not support layerwise transfer"
            )
        if self.model_config.layer_groups is not None:
            raise NotImplementedError(
                "GPU hot remap does not support multi-group KV layouts"
            )
        if self._has_swa:
            raise NotImplementedError(
                "GPU hot remap does not support SWA KV pools"
            )
        if self.op_id_to_op or not self.task_queue.empty():
            raise RuntimeError(
                "Cannot suspend GPU mappings with transfers in flight"
            )
        released = 0
        for workers in (self.h2d_workers, self.d2h_workers):
            for worker in workers.values():
                released += int(worker.control("suspend_gpu"))
        self._gpu_mappings_suspended = True
        return released

    def resume_gpu_mappings(
        self, gpu_handle_groups: Dict[WorkerKey, List[StorageHandle]]
    ) -> int:
        """Import fresh post-wake VMM handles into existing workers."""
        if not self._gpu_mappings_suspended:
            raise RuntimeError("GPU mappings are not suspended")
        if set(gpu_handle_groups) != set(self.gpu_handle_groups):
            raise ValueError(
                "GPU worker groups changed across sleep: "
                f"old={set(self.gpu_handle_groups)}, "
                f"new={set(gpu_handle_groups)}"
            )
        imported = 0
        for worker_key, handles in gpu_handle_groups.items():
            payload = (
                handles[0].get_tensor_handle_list()
                if self.model_config.effective_tp_size_per_node == 1
                else [handle.get_tensor_handle_list() for handle in handles]
            )
            imported += int(
                self.h2d_workers[worker_key].control("resume_gpu", payload)
            )
            imported += int(
                self.d2h_workers[worker_key].control("resume_gpu", payload)
            )
        self.gpu_handle_groups = gpu_handle_groups
        self._gpu_mappings_suspended = False
        return imported

    def shutdown(self) -> None:
        """Shutdown the transfer engine"""
        if not self._running:
            return
        owns_shutdown = False
        try:
            with self._respawn_lock:
                if self._stop_event.is_set():
                    return
                self._stop_event.set()
                owns_shutdown = True
                self._running = False
                threads = list(self._respawn_threads)
                if self._respawn_stop_pipe is not None:
                    with contextlib.suppress(OSError):
                        self._respawn_stop_pipe[1].close()

            # Send shutdown signal via pipe to wake up selector immediately
            try:
                os.write(self.shutdown_write_fd, b'1')
            except (OSError, BrokenPipeError) as e:
                # Pipe already closed, that's ok
                flexkv_logger.debug(f"Shutdown pipe already closed during write: {e}")

            for thread in [self._scheduler_thread, *threads]:
                try:
                    thread.join(timeout=10)
                    if thread.is_alive():
                        flexkv_logger.error("Thread %s did not stop during shutdown", thread.name)
                except Exception:
                    flexkv_logger.exception("Error joining thread %r", thread)
            while not self._ready_replacements.empty():
                _, candidate = self._ready_replacements.get_nowait()
                self._stop_replacement(candidate)
            self._respawn_threads.clear()
            if self._respawn_stop_pipe is not None:
                with contextlib.suppress(OSError):
                    self._respawn_stop_pipe[0].close()
                self._respawn_stop_pipe = None

            for fd in (self.shutdown_read_fd, self.shutdown_write_fd):
                with contextlib.suppress(OSError):
                    os.close(fd)
        except Exception:
            flexkv_logger.exception("Error stopping transfer scheduler or respawn threads")
        finally:
            if owns_shutdown:
                self._shutdown_worker_handles(self._collect_worker_handles())
            with contextlib.suppress(Exception):
                while not self.finished_ops_queue.empty():
                    self.finished_ops_queue.get_nowait()

            torch.cuda.empty_cache()
            # Worker processes drain their own contexts. Drain this process's
            # contexts separately, using registered GPU IDs rather than the
            # default device of a fresh daemon thread.
            device_ids = sorted({
                handle.gpu_device_id
                for groups in (self.gpu_handle_groups, self._swa_gpu_handles or {})
                for handles in groups.values()
                for handle in handles
                if handle.gpu_device_id is not None
            })
            _te_bounded_cuda_sync(device_ids, timeout_s=15.0)
