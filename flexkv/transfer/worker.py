import contextlib
import logging
import math
import os
import copy
import signal

import torch.multiprocessing as mp
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from torch.multiprocessing import Queue as MPQueue, Pipe as MPPipe
from multiprocessing.connection import Connection, wait as wait_connections
from threading import Thread
from typing import List, Any, Dict, Union, Optional, Tuple, Set

import numpy as np
from flexkv.common.tracing import nvtx
import torch
import zmq
import json

from flexkv import c_ext

from flexkv.c_ext import transfer_kv_blocks, transfer_kv_blocks_ssd, TPTransferThreadGroup

# GDS imports are optional (only available when compiled with FLEXKV_ENABLE_GDS=1)
try:
    from flexkv.c_ext import transfer_kv_blocks_gds, TPGDSTransferThreadGroup
except ImportError:
    transfer_kv_blocks_gds = None
    TPGDSTransferThreadGroup = None

from flexkv.common import numa
from flexkv.common.debug import flexkv_logger
from flexkv.metrics.l3_fault_observability import remove_exited_worker_metrics
from flexkv.transfer.cuda_sync import synchronize_cuda_devices
from flexkv.transfer.worker_sender import OrderedPipeSender, SenderClosed, SenderFull
from flexkv.common.memory_handle import TensorSharedHandle, release_vmm_tensor
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferOp, TransferType, PartitionBlockType
from flexkv.common.transfer import get_nvtx_range_color, LayerwiseTransferOp
from flexkv.common.config import (
    CacheConfig, GLOBAL_CONFIG_FROM_ENV, MooncakeTransferEngineConfig, LayerGroupSpec,
    isolate_remote_worker_faults,
)
from flexkv.storage.allocator import HugePageTensorHandle, materialize_worker_tensor
from flexkv.transfer.host_buffer import (
    allocate_host_buffer,
    cudaHostRegister,
    host_register_align_bytes,
    safe_cuda_host_unregister,
)


def ensure_cuda_device(
    device: Union[int, torch.device, None], *, cuda_device_ids: Optional[Set[int]] = None
) -> None:
    """Bind this thread's CUDA context before IPC import / host register / Stream.

    Workers must call this *before* any CUDA API. Otherwise the default device
    (usually GPU 0) gets a context from every worker, which under DP exhausts
    GPU0 and makes ``torch.cuda.Stream()`` OOM while ``ready_event.wait()`` hangs.
    """
    if device is None:
        return
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return
        idx = 0 if device.index is None else int(device.index)
    else:
        idx = int(device)
        if idx < 0:
            return
    torch.cuda.set_device(idx)
    if cuda_device_ids is not None:
        cuda_device_ids.add(idx)


def import_tensor_handles(
    handles: List["TensorSharedHandle"], *, cuda_device_ids: Optional[Set[int]] = None
) -> List[torch.Tensor]:
    """Import CUDA IPC tensors after switching to their owning device."""
    if handles:
        ensure_cuda_device(handles[0].device, cuda_device_ids=cuda_device_ids)
    return [h.get_tensor() for h in handles]


def _split_mooncake_registration_regions(
    base_ptr: int,
    logical_size: int,
    mapped_size: int,
    block_size: int,
    max_mr_size: int,
    size_alignment: int,
    pointer_alignment: int,
    mr_split_policy: str = "strict",
) -> List[Tuple[int, int]]:
    """Split a mapped KV pool according to an explicit MR policy.

    ``strict`` keeps every region aligned to the KV block, external mapping,
    and HugePage. ``block_boundary`` keeps every KV block inside one MR while
    allowing derived MR pointers/sizes to be externally unaligned.
    """
    values = {
        "base_ptr": base_ptr,
        "logical_size": logical_size,
        "mapped_size": mapped_size,
        "block_size": block_size,
        "max_mr_size": max_mr_size,
        "size_alignment": size_alignment,
        "pointer_alignment": pointer_alignment,
    }
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if mapped_size < logical_size:
        raise ValueError(
            "HugePage mapped length is smaller than the logical CPU pool: "
            f"mapped={mapped_size}, logical={logical_size}"
        )
    if mr_split_policy not in {"strict", "block_boundary"}:
        raise ValueError(
            "mr_split_policy must be one of {'strict', 'block_boundary'}, got "
            f"{mr_split_policy!r}"
        )
    if logical_size % block_size != 0:
        raise ValueError(
            "Logical CPU pool must contain whole KV blocks: "
            f"logical_size={logical_size}, block_size={block_size}"
        )
    if base_ptr % pointer_alignment != 0:
        raise ValueError(
            "Mooncake MR base pointer is not HugePage aligned: "
            f"ptr=0x{base_ptr:x}, alignment={pointer_alignment}"
        )
    if mapped_size % size_alignment != 0:
        raise ValueError(
            "Mooncake mapped size is not externally aligned: "
            f"mapped_size={mapped_size}, alignment={size_alignment}"
        )
    if mapped_size <= max_mr_size:
        return [(base_ptr, mapped_size)]

    regions: List[Tuple[int, int]] = []
    if mr_split_policy == "block_boundary":
        mapped_padding = mapped_size - logical_size
        regular_region_size = (max_mr_size // block_size) * block_size
        final_logical_capacity = (
            (max_mr_size - mapped_padding) // block_size
        ) * block_size
        if regular_region_size <= 0 or final_logical_capacity <= 0:
            raise ValueError(
                "Mooncake max MR size cannot hold one KV block plus mapping tail: "
                f"max_mr_size={max_mr_size}, block_size={block_size}, "
                f"mapped_padding={mapped_padding}"
            )
        offset = 0
        while logical_size - offset > final_logical_capacity:
            required = logical_size - offset - final_logical_capacity
            size = min(
                regular_region_size,
                ((required + block_size - 1) // block_size) * block_size,
            )
            regions.append((base_ptr + offset, size))
            offset += size
        regions.append((base_ptr + offset, mapped_size - offset))
    else:
        region_unit = math.lcm(block_size, size_alignment, pointer_alignment)
        aligned_region_size = (max_mr_size // region_unit) * region_unit
        if aligned_region_size <= 0:
            raise ValueError(
                "Mooncake max MR size cannot hold one aligned KV region: "
                f"max_mr_size={max_mr_size}, region_unit={region_unit}"
            )
        offset = 0
        while offset < mapped_size:
            remaining = mapped_size - offset
            size = (
                remaining
                if remaining <= max_mr_size
                else aligned_region_size
            )
            regions.append((base_ptr + offset, size))
            offset += size

    for index, (ptr, size) in enumerate(regions):
        is_last = index == len(regions) - 1
        if (
            mr_split_policy == "strict"
            and not is_last
            and size % block_size != 0
        ):
            raise ValueError(
                "Non-final Mooncake MR is not KV-block aligned: "
                f"index={index}, size={size}, block_size={block_size}"
            )
        if mr_split_policy == "strict" and ptr % pointer_alignment != 0:
            raise ValueError(
                "Mooncake MR pointer is not HugePage aligned: "
                f"ptr=0x{ptr:x}, alignment={pointer_alignment}"
            )
        if mr_split_policy == "strict" and size % size_alignment != 0:
            raise ValueError(
                "Mooncake MR size is not externally aligned: "
                f"size={size}, alignment={size_alignment}"
            )
        if size > max_mr_size:
            raise ValueError(
                "Mooncake MR exceeds configured maximum: "
                f"size={size}, max_mr_size={max_mr_size}"
            )

    # Use len()-based indexing (not regions[-1]): Cython lowers list[-1] to
    # PyList_GET_ITEM(..., -1), which does not support negative indices and
    # SIGSEGVs when the multi-MR split path runs (pool > max_mr_size).
    last_ptr, last_size = regions[len(regions) - 1]
    if last_ptr + last_size != base_ptr + mapped_size:
        raise ValueError("Mooncake MR split does not cover mapped extent")
    if base_ptr + logical_size > last_ptr + last_size:
        raise ValueError("Mooncake MR split does not cover logical KV pool")
    return regions


def _register_mooncake_regions(
    client: Any, regions: List[Tuple[int, int]], registered: List[Tuple[int, int]],
) -> None:
    """Record successful registrations even if a later rollback fails."""
    try:
        for ptr, size in regions:
            client.register_buffer(ptr, size)
            registered.append((ptr, size))
    except Exception:
        _unregister_mooncake_regions(client, registered)
        raise


def _unregister_mooncake_regions(
    client: Any, regions: List[Tuple[int, int]]
) -> None:
    """Unregister in reverse order and keep regions without confirmed cleanup."""
    failed = []
    for ptr, size in reversed(regions):
        try:
            client.unregister_buffer(ptr)
        except Exception as error:
            failed.append((ptr, size))
            flexkv_logger.error(
                "Mooncake MR unregister failed for "
                f"ptr=0x{ptr:x} size={size}: {error}"
            )
    regions[:] = reversed(failed)


def bind_draft_pages(pages, groups, host, cpu_destinations=None):
    """Validate the page table before DMA and clear unused tails on store.

    Each ordinal has adjacent K and V groups in a byte-packed checkpoint.
    Never use KDA slot IDs to address the draft GPU ring.
    """
    if (not groups or len(groups) % 2 or not isinstance(pages, np.ndarray)
            or pages.dtype != np.int64 or pages.ndim != 2 or pages.shape[1] != 3):
        raise ValueError("Draft requires paired K/V groups and an int64 [N,3] mapping")
    stride = groups[0]["cpu_block_stride"]
    if (np.any(pages < 0) or np.any(pages[:, 0] >= host.numel() // stride)
            or np.any(pages[:, 1] >= len(groups) // 2)
            or np.any(pages[:, 2] >= min(g["draft_capacity"] for g in groups))):
        raise ValueError("Draft slot, ordinal or GPU page outside registered storage")
    if cpu_destinations is not None:
        used = {slot: set() for slot in cpu_destinations.tolist()}
        for slot, ordinal, _ in pages.tolist():
            if slot not in used or ordinal in used[slot]:
                raise ValueError("Unexpected or duplicate draft destination")
            used[slot].add(ordinal)
        rows = host.view(-1, stride)
        if any(slot < 0 or slot >= len(rows) for slot in used):
            raise ValueError("Invalid draft CPU destination")
        for slot, live in used.items():
            for i, group in enumerate(groups):
                if i // 2 not in live:
                    start = group["cpu_offset_bytes"]
                    rows[slot, start:start + group["chunk_size"] * group["num_layers"]].zero_()
    return {int(i): pages[pages[:, 1] == i] for i in np.unique(pages[:, 1])}


def validate_state_buffers(buffers, group, layout):
    """Verify the byte-addressed snapshot ABI before exposing pointers to native workers."""
    if len(buffers) != group.num_layers or any(
        tensor.dtype != group.dtype or not tensor.is_contiguous()
        or tensor.ndim < 2 or tensor.shape[0] != layout.num_block
        or tensor[0].numel() != group.num_kv_heads * group.head_size
        or tensor.data_ptr() % 8 or (tensor[0].numel() * tensor.element_size()) % 8
        for tensor in buffers
    ):
        raise ValueError("Mamba buffers disagree with registered state geometry")


def _validate_multi_group_chunk_layout(
    group_chunk_size: int,
    layout_chunk_size: int,
    group_index: int,
    group_tpb: int,
    layout_tpb: int,
    head_size: int,
    compress_ratio: int,
) -> None:
    """Reject a transfer descriptor that disagrees with GPU storage."""
    if group_chunk_size != layout_chunk_size:
        raise ValueError(
            "Multi-group chunk/layout mismatch for group "
            f"{group_index}: group_chunk={group_chunk_size} B, "
            f"layout_chunk={layout_chunk_size} B, "
            f"group_tpb={group_tpb}, layout_tpb={layout_tpb}, "
            f"head_size={head_size}, compress_ratio={compress_ratio}"
        )


from flexkv.transfer.compression.common.strategy import (
    CompressionStrategy,
    NullCompressionStrategy,
)
from flexkv.transfer.worker_op import (
    TransferWorkerError,
    WorkerLayerwiseTransferOp,
    WorkerTransferOp,
    WorkerTransferResult,
)
from flexkv.transfer import trace
trace.configure(GLOBAL_CONFIG_FROM_ENV.enable_transfer_trace)

from flexkv.mooncakeEngineWrapper import MoonCakeTransferEngineWrapper
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.external.mooncake_fault_inject import inject_mooncake_fault, is_mooncake_fault_inject_enabled
from flexkv.transfer.zmqHelper import NotifyMsg, NotifyStatus, SSDZMQServer, SSDZMQClient
from flexkv.cache.redis_meta import RedisMeta
from flexkv.transfer.utils import (
    group_blocks_by_node_and_segment,
    group_blocks_by_node,
    split_contiguous_blocks,
    RemoteSSD2HMetaInfo,
    NodeMetaInfo,
    RDMATaskInfo,
)
from flexkv.transfer.nixlutil import (
    NIXL_CPU_FILE_BACKENDS,
    NIXL_GPU_FILE_BACKENDS,
    NixlAgentSession,
    normalize_nixl_file_plugin_name,
    file_path_for_ssd_block,
    gpu_chunk_u8_view,
    kv_chunk_byte_offset_in_block,
    ssd_chunk_byte_offset_in_file,
)
try:
    from flexkv.c_ext import (
        transfer_kv_blocks_remote,
        shared_transfer_kv_blocks_remote_read,
    )
except ImportError:
    transfer_kv_blocks_remote = None
    shared_transfer_kv_blocks_remote_read = None


# Failed drains must not release registered backing storage during object GC.
# These references live until this worker process exits.
_undrained_host_regions: List[List[Tuple[torch.Tensor, str]]] = []
_retained_mooncake_workers: Set["MooncakeStoreTransferWorker"] = set()


class _RemoteWorkerReady:
    """One child writes a ready byte and closes its end before MR teardown."""

    def __init__(self, conn, process):
        self.conn = conn
        self.process = process
        self.ready = False

    def wait(self, timeout, stop_fd=None):
        if self.ready:
            return True
        handles = [self.conn, self.process.sentinel]
        if stop_fd is not None:
            handles.append(stop_fd)
        readable = wait_connections(handles, timeout)
        if self.process.sentinel in readable or stop_fd in readable:
            return False
        if self.conn in readable:
            if os.read(self.conn.fileno(), 1) != b"R":
                raise EOFError("Mooncake worker closed its ready pipe during initialization")
            self.ready = True
        return self.ready

    def wait_for_cleanup(self, timeout):
        # During startup rollback the ready byte may still be in the pipe.
        deadline = time.monotonic() + timeout
        while True:
            readable = wait_connections([self.conn, self.process.sentinel],
                                        max(0.0, deadline - time.monotonic()))
            if self.process.sentinel in readable:
                return True
            if self.conn not in readable:
                return False
            if not os.read(self.conn.fileno(), 1):
                return True


def remote_failure_result(op_id, transfer_type, swa_hashes, block_count):
    """Called only for an unsent op or after its worker's process exit."""
    # A failed PUT can still publish the local D2H result. A keyed SWA GET
    # reports explicit misses so the cache can discard the SWA destination.
    if transfer_type == TransferType.H2REMOTE or swa_hashes is not None:
        return WorkerTransferResult(op_id, (False,) * block_count)
    return (op_id, False, None)


class TransferWorkerBase(ABC):
    _worker_id_counter = 0
    _worker_id_lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any):
        # Allocate first so ``_worker_process`` can always hold a reference and
        # call shutdown() even when ``__init__`` fails mid-way after some pins.
        obj = super().__new__(cls)
        obj._host_registered = []
        obj._cuda_device_ids = set()
        obj._shutdown_done = False
        obj._op_buffer_pinned = False
        return obj

    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,  # receive end of pipe
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor):
        self.worker_id = worker_id
        self.transfer_conn = transfer_conn  # receive end of pipe
        self.finished_ops_queue: MPQueue = finished_ops_queue

        self.op_buffer_tensor = op_buffer_tensor
        self._op_buffer_numpy = None
        self._op_buffer_pinned = False
        # (tensor, label) pairs registered via _register_host_tensor / _pin_op_buffer.
        self._host_registered: List[Tuple[torch.Tensor, str]] = []
        self._shutdown_done = False

    def _ensure_cuda_device(self, device: Union[int, torch.device, None]) -> None:
        ensure_cuda_device(device, cuda_device_ids=self._cuda_device_ids)

    def _import_tensor_handles(self, handles: List[TensorSharedHandle]) -> List[torch.Tensor]:
        # Record each owning device before IPC import, including partial init.
        return import_tensor_handles(handles, cuda_device_ids=self._cuda_device_ids)

    def _register_host_tensor(
        self,
        tensor: torch.Tensor,
        label: str = "",
        align_bytes: int = 0,
    ) -> None:
        """cudaHostRegister and track for paired unregister in shutdown()."""
        size_gb = tensor.numel() * tensor.element_size() / (1024 ** 3)
        flexkv_logger.info(
            f"[worker {self.worker_id}] cudaHostRegister {label or 'host'}: "
            f"ptr=0x{tensor.data_ptr():x} size={size_gb:.3f} GiB"
        )
        cudaHostRegister(tensor, align_bytes=align_bytes)
        self._host_registered.append((tensor, label or "host"))
        # CPU-only workers can initialize CUDA through host registration too.
        self._cuda_device_ids.add(torch.cuda.current_device())

    def _pin_op_buffer(self) -> None:
        """Pin the shared op buffer after the worker has bound its CUDA device.

        Must not run before ``ensure_cuda_device`` / ``import_tensor_handles``,
        or every worker creates a default CUDA context on GPU0.
        """
        if not self._op_buffer_pinned:
            # Block-id arguments are views into one row of this buffer, and the
            # classic path maps each view at its own address, which only resolves
            # inside a single register chunk. Align chunks to the row pitch so a
            # row can never straddle a boundary.
            row_bytes = (
                self.op_buffer_tensor.stride(0) * self.op_buffer_tensor.element_size()
                if self.op_buffer_tensor.dim() >= 2
                else 0
            )
            self._register_host_tensor(
                self.op_buffer_tensor,
                "op_buffer",
                align_bytes=row_bytes,
            )
            self._op_buffer_pinned = True

    def shutdown(self) -> None:
        """Unregister all host tensors pinned by this worker. Idempotent.

        Safe to call after a partially-failed ``__init__`` (only unregisters
        whatever was tracked in ``_host_registered``).
        """
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        registered = getattr(self, "_host_registered", None) or []
        worker_id = getattr(self, "worker_id", "-1")
        msg = (
            f"[worker {worker_id}] shutdown: unregistering "
            f"{len(registered)} host region(s)"
        )
        flexkv_logger.info(msg)
        # A timeout does not prove that DMA has stopped. Keep registered
        # buffers alive until process exit if any owning device fails to drain.
        if not self._drain_cuda_bounded(worker_id, timeout_s=30.0):
            _undrained_host_regions.append(registered)
            flexkv_logger.warning(
                "[worker %s] CUDA drain incomplete; retaining %d host regions until process exit",
                worker_id, len(registered),
            )
            return
        # Unregister in reverse order of registration.
        while registered:
            tensor, label = registered.pop()
            safe_cuda_host_unregister(tensor, label=f"worker={worker_id} {label}")
        self._op_buffer_pinned = False
        self._host_registered = registered

    def _drain_cuda_bounded(self, worker_id: Any, timeout_s: float) -> bool:
        """Drain all devices used by this worker, including TP and partial init."""
        return synchronize_cuda_devices(
            self._cuda_device_ids, timeout_s, name=f"flexkv-worker-{worker_id}"
        )

    @classmethod
    def _get_worker_id(cls) -> int:
        with cls._worker_id_lock:
            worker_id = cls._worker_id_counter
            cls._worker_id_counter += 1
            return worker_id

    def _get_layer_ptrs(
        self, layer_blocks: Union[List[torch.Tensor], torch.Tensor], *, pinned: bool = True
    ) -> torch.Tensor:
        if isinstance(layer_blocks, torch.Tensor):
            layer_blocks = [layer_blocks]
        layer_ptrs = torch.zeros(
            len(layer_blocks),
            dtype=torch.int64,
            device="cpu",
            pin_memory=pinned,
        )
        for lay_id in range(len(layer_blocks)):
            layer_ptrs[lay_id] = layer_blocks[lay_id][0].data_ptr()
        return layer_ptrs

    @staticmethod
    def _get_gpu_strides_from_tensor(
        tensor: torch.Tensor,
        tokens_per_block: int,
        dtype_size: int,
        kv_dim: int,
    ) -> tuple:
        """Compute (kv_stride, block_stride, layer_stride) in bytes from a GPU
        KV cache tensor's actual memory layout.

        Different attention backends use different dim orders for the 5D tensor:
          flash_attn:        [2, num_blocks, block_size, num_kv_heads, head_size]
          triton/flashinfer: [num_blocks, 2, block_size, num_kv_heads, head_size]

        Returns (gpu_kv_stride_bytes, gpu_block_stride_bytes, gpu_layer_stride_bytes).
        """
        if kv_dim == 1 or tensor.ndim != 5:
            return None  # caller should fall back to layout-based strides

        # Last 2 dims are always (num_kv_heads, head_size).
        # First 3 dims are a permutation of (num_blocks, kv_dim=2, block_size).
        dim_sizes = [tensor.shape[i] for i in range(3)]
        kv_dim_idx = None
        block_size_idx = None
        block_dim_idx = None

        # Identify kv_dim (size 2) and block_size (size tokens_per_block)
        for i in range(3):
            if dim_sizes[i] == 2 and kv_dim_idx is None:
                kv_dim_idx = i
        for i in range(3):
            if i != kv_dim_idx and dim_sizes[i] == tokens_per_block and block_size_idx is None:
                block_size_idx = i
        # Remaining dim is num_blocks
        for i in range(3):
            if i != kv_dim_idx and i != block_size_idx:
                block_dim_idx = i
                break

        if kv_dim_idx is None or block_dim_idx is None:
            return None  # ambiguous, fall back

        kv_stride = tensor.stride(kv_dim_idx) * dtype_size
        block_stride = tensor.stride(block_dim_idx) * dtype_size
        layer_stride = tensor.numel() * dtype_size
        return (kv_stride, block_stride, layer_stride)

    @classmethod
    def create_worker(cls,
                      mp_ctx: Any,
                      finished_ops_queue: MPQueue,
                      op_buffer_tensor: torch.Tensor,
                      *args: Any, **kwargs: Any) -> 'WorkerHandle':
        """Generic worker creation template method."""

        parent_conn, child_conn = mp_ctx.Pipe()  # create pipe
        private = kwargs.get("_private_completions", False)
        if private:
            ready_conn, ready_signal = mp_ctx.Pipe(duplex=False)
        else:
            ready_signal = mp_ctx.Event()
        worker_id = cls._get_worker_id()

        process = mp_ctx.Process(
            target=cls._worker_process,
            args=(worker_id, child_conn, finished_ops_queue, op_buffer_tensor, ready_signal, *args),
            kwargs=kwargs,
            daemon=True
        )
        try:
            process.start()
        except BaseException:
            parent_conn.close()
            if private:
                ready_conn.close()
            raise
        finally:
            child_conn.close()
            if private:
                ready_signal.close()

        try:
            return WorkerHandle(
                worker_id,
                parent_conn,
                process,
                _RemoteWorkerReady(ready_conn, process) if private else ready_signal,
                finished_ops_queue,
                isolate_remote=bool(getattr(cls, "_is_remote_worker", False)),
            )
        except BaseException:
            parent_conn.close()
            if private:
                ready_conn.close()
            process.kill()
            process.join()
            process.close()
            raise

    @classmethod
    def _worker_process(cls, worker_id: int, transfer_conn: Connection, finished_ops_queue: MPQueue,
                        op_buffer_tensor: torch.Tensor, ready_event: Any, *args: Any, **kwargs: Any) -> None:
        # Note: MPI initialization prevention is handled by create_safe_process
        # Environment variables are set before this function is called.
        #
        # Use ``__new__`` + ``__init__`` (not ``cls(...)``) so we keep a live
        # reference if ``__init__`` raises after partial cudaHostRegister; the
        # ``finally`` block can still unpin. ``run()`` only exits the loop —
        # this finally owns shutdown().
        worker: Optional[TransferWorkerBase] = None
        private = kwargs.pop("_private_completions", False)
        if private:
            # Shutdown may stop consuming while the feeder still has results.
            finished_ops_queue.cancel_join_thread()
        put_overdue = kwargs.pop("_put_overdue", None)
        recoverable = kwargs.pop("_recoverable", False)

        def _on_sigterm(signum: int, frame: Any) -> None:
            # Raise SystemExit so the ``finally`` below still runs shutdown().
            flexkv_logger.warning(
                f"[worker {worker_id}] received signal {signum}; exiting for graceful cleanup"
            )
            raise SystemExit(0)

        try:
            # Ignore Ctrl+C (SIGINT): the foreground process group receives it
            # together with sglang/tee. Workers must only unpin when the parent
            # sends a shutdown sentinel / SIGTERM, otherwise they race and get
            # SIGKILL mid-unregister, leaking pinned CPU buffers.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, _on_sigterm)
        except Exception as e:
            flexkv_logger.warning(
                f"[worker {worker_id}] failed to install shutdown signal handlers: {e}"
            )

        try:
            worker = cls.__new__(cls)
            worker._in_worker_process = True
            worker._put_overdue = put_overdue
            worker._recoverable = recoverable
            worker.__init__(
                worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor, *args, **kwargs
            )
            if private:
                os.write(ready_event.fileno(), b"R")
            else:
                ready_event.set()
            worker.run()
        except Exception as e:
            # Init / run failure: log then re-raise so process exitcode != 0.
            # SIGTERM → SystemExit is BaseException and bypasses this handler,
            # still hitting ``finally`` for unpin.
            flexkv_logger.error(
                f"[worker {worker_id}] exited with error during init/run: {e}"
            )
            raise
        finally:
            if private:
                ready_event.close()
            if worker is not None:
                try:
                    worker.shutdown()
                except Exception as e:
                    flexkv_logger.error(f"[worker {worker_id}] final shutdown error: {e}")

    @abstractmethod
    def _transfer_impl(self, *args: Any, **kwargs: Any) -> Any:
        """Backend-specific transfer. Callers use the shared launch_transfer interface."""
        pass

    def get_transfer_block_ids(self,
                               transfer_op: WorkerTransferOp,
                               pinned: bool = True,
                               stage_ids: bool = False) ->tuple[torch.Tensor, torch.Tensor]:
        """
        Get transfer block ids from op buffer tensor or directly from op
        Args:
            transfer_op: WorkerTransferOp
            pinned: whether to pin the block ids tensor
            stage_ids: copy both ID lists into owned pinned storage. Classic
                ROCm workers use this instead of registering SharedOpPool.
        Returns:
            tuple[torch.Tensor, torch.Tensor]: src_block_ids and dst_block_ids
        """
        src_slot_id = transfer_op.src_slot_id
        dst_slot_id = transfer_op.dst_slot_id
        valid_block_num = transfer_op.valid_block_num

        if stage_ids and src_slot_id >= 0 and dst_slot_id >= 0:
            if not pinned:
                raise ValueError("ID staging requires pinned storage")
            # SharedOpPool is CPU int64. Cache only its CPU view; it is never
            # registered here. NumPy copies avoid creating source Tensor views
            # and invoking PyTorch dispatch twice for these tiny ID lists.
            if self._op_buffer_numpy is None:
                self._op_buffer_numpy = self.op_buffer_tensor.numpy()
            src = self._op_buffer_numpy[src_slot_id, :valid_block_num]
            dst = self._op_buffer_numpy[dst_slot_id, :valid_block_num]
            staged = torch.empty((2, len(src)), dtype=torch.int64,
                                 device="cpu", pin_memory=True)
            staged_numpy = staged.numpy()
            np.copyto(staged_numpy[0], src)
            np.copyto(staged_numpy[1], dst)
            # Each op still owns a separate allocation. Returned views keep it
            # alive through all synchronous native calls and TP futures.
            return staged.unbind(0)

        if src_slot_id == -1:
            src_block_ids = torch.from_numpy(transfer_op.src_block_ids).to(dtype=torch.int64)
            if pinned and not stage_ids:
                src_block_ids = src_block_ids.pin_memory()
        else:
            src_block_ids = self.op_buffer_tensor[src_slot_id, :valid_block_num]

        if dst_slot_id == -1:
            dst_block_ids = torch.from_numpy(transfer_op.dst_block_ids).to(dtype=torch.int64)
            if pinned and not stage_ids:
                dst_block_ids = dst_block_ids.pin_memory()
        else:
            dst_block_ids = self.op_buffer_tensor[dst_slot_id, :valid_block_num]

        if stage_ids:
            if not pinned:
                raise ValueError("ID staging requires pinned storage")
            if src_block_ids.numel() != dst_block_ids.numel():
                raise ValueError("Source and destination ID counts must match")
            # One allocation per op; views keep the storage alive until the
            # synchronous classic native call (including all TP futures) ends.
            # Do not use pin_memory() on the source view: it may return an alias
            # when that storage was already registered elsewhere in this process.
            staged = torch.empty((2, src_block_ids.numel()), dtype=torch.int64,
                                 device="cpu", pin_memory=True)
            staged[0].copy_(src_block_ids)
            staged[1].copy_(dst_block_ids)
            return staged[0], staged[1]
        return src_block_ids, dst_block_ids

    def _log_transfer_performance(self,
                                  transfer_op: WorkerTransferOp,
                                  transfer_size: int,
                                  start_time: float,
                                  end_time: float,
                                  uncompressed_size: Optional[int] = None) -> None:
        """Emit one terminal record per transfer op."""
        if not flexkv_logger.is_enabled_for(logging.INFO):
            return
        duration_s = max(end_time - start_time, 1e-9)
        is_layerwise = transfer_op.transfer_type == TransferType.LAYERWISE
        direction = "H2D" if is_layerwise else transfer_op.transfer_type.value
        blocks = (
            len(transfer_op.src_block_ids_h2d)
            if is_layerwise
            else transfer_op.valid_block_num
        )
        transfer_mode = "layerwise" if is_layerwise else "no-layerwise"
        bandwidth = transfer_size / duration_s / 1e9

        if (
            uncompressed_size is not None
            and transfer_size > 0
            and uncompressed_size != transfer_size
        ):
            flexkv_logger.info(
                "[FlexKV-IO] operation=transfer act=complete status=success "
                "direction=%s blocks=%d op_id=%d graph_id=%d mode=%s "
                "compressed_size=%.6gGB original_size=%.6gGB "
                "compression_ratio=%.2fx transfer_time=%.4fs "
                "bandwidth=%.2fGB/s",
                direction,
                blocks,
                transfer_op.transfer_op_id,
                transfer_op.transfer_graph_id,
                transfer_mode,
                transfer_size / (1024**3),
                uncompressed_size / (1024**3),
                uncompressed_size / transfer_size,
                duration_s,
                bandwidth,
            )
        else:
            flexkv_logger.info(
                "[FlexKV-IO] operation=transfer act=complete status=success "
                "direction=%s blocks=%d op_id=%d graph_id=%d mode=%s "
                "data_size=%.6gGB transfer_time=%.4fs bandwidth=%.2fGB/s",
                direction,
                blocks,
                transfer_op.transfer_op_id,
                transfer_op.transfer_graph_id,
                transfer_mode,
                transfer_size / (1024**3),
                duration_s,
                bandwidth,
            )

    @abstractmethod
    def launch_transfer(
        self, transfer_op: WorkerTransferOp
    ) -> Union[bool, WorkerTransferResult]:
        pass

    def _handle_control(self, command: str, payload: Any) -> Any:
        handler = getattr(self, f"_control_{command}", None)
        if handler is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support control {command}"
            )
        return handler(payload)

    def _reply_control(self, op: Dict[str, Any]) -> None:
        request_id = op["request_id"]
        try:
            reply = {
                "type": "control_ack",
                "request_id": request_id,
                "result": self._handle_control(
                    op["command"], op.get("payload")
                ),
            }
        except Exception as exc:
            flexkv_logger.exception(
                f"Worker control {op.get('command')} failed"
            )
            reply = {
                "type": "control_ack",
                "request_id": request_id,
                "error": str(exc),
            }
        self.transfer_conn.send(reply)

    def _stop_with_unknown_dma(self, reason: str) -> None:
        # Wake the owner even if native cleanup blocks before the process exits.
        try:
            self.finished_ops_queue.put(
                TransferWorkerError(f"worker {self.worker_id}: {reason}")
            )
        finally:
            raise SystemExit(reason)

    def _iter_transfer_items(self, batch_ops):
        """Yield one op at a time. Mooncake KV overrides this to merge reads."""
        for op in batch_ops:
            yield op

    def _emit_transfer_result(self, op, transfer_status, transfer_start_ns) -> None:
        launched_ns = time.perf_counter_ns()
        is_h2d = (op.transfer_type == TransferType.H2D
                  or op.transfer_type == TransferType.LAYERWISE)
        metrics = trace.build_worker_metrics(
            op,
            getattr(op, "prof_submitted_ns", 0),
            getattr(op, "_received_ns", launched_ns),
            transfer_start_ns,
            launched_ns,
            self.worker_id,
            getattr(self, "_bytes_per_block", 0),
            getattr(self, "kv_dim", 2),
            is_h2d,
        )
        if isinstance(transfer_status, WorkerTransferResult):
            self.finished_ops_queue.put((transfer_status, True, metrics))
        elif transfer_status:
            self.finished_ops_queue.put((op.transfer_op_id, True, metrics))
        else:
            self.finished_ops_queue.put((op.transfer_op_id, False, None))

    def _run_merged_mooncake_kv(self, ops) -> None:
        """Mooncake KV workers override this to share one batch_get."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot merge Mooncake KV transfers"
        )

    def _execute_single_transfer_op(self, op) -> None:
        transfer_status = False
        transfer_start_ns = time.perf_counter_ns()
        nvtx_pushed = False
        try:
            nvtx.push_range(
                f"launch {op.transfer_type.name} op_id: {op.transfer_op_id}, "
                f"graph_id: {op.transfer_graph_id}",
                color=get_nvtx_range_color(op.transfer_graph_id),
            )
            nvtx_pushed = True
            transfer_status = self.launch_transfer(op)
        except Exception as e:
            is_layerwise = op.transfer_type == TransferType.LAYERWISE
            direction = "H2D" if is_layerwise else op.transfer_type.value
            blocks = (
                len(op.src_block_ids_h2d)
                if is_layerwise
                else op.valid_block_num
            )
            flexkv_logger.error(
                "[FlexKV-IO] operation=transfer act=complete "
                "status=failed direction=%s blocks=%d op_id=%d "
                "graph_id=%d mode=%s transfer_time=%.4fs "
                "error=%r",
                direction,
                blocks,
                op.transfer_op_id,
                op.transfer_graph_id,
                "layerwise" if is_layerwise else "no-layerwise",
                (time.perf_counter_ns() - transfer_start_ns) / 1e9,
                str(e),
                exc_info=True,
            )
            if is_layerwise:
                failure_writer = getattr(self, "_layer_failure_writer", None)
                if failure_writer is not None:
                    failure_writer.close()
                self._stop_with_unknown_dma(f"layerwise transfer failed: {e}")
        finally:
            if nvtx_pushed:
                nvtx.pop_range()
        launched_ns = time.perf_counter_ns()
        is_h2d = (
            op.transfer_type == TransferType.H2D
            or op.transfer_type == TransferType.LAYERWISE
        )
        metrics = trace.build_worker_metrics(
            op,
            getattr(op, "prof_submitted_ns", 0),
            getattr(op, "_received_ns", launched_ns),
            transfer_start_ns,
            launched_ns,
            self.worker_id,
            getattr(self, "_bytes_per_block", 0),
            getattr(self, "kv_dim", 2),
            is_h2d,
        )
        if isinstance(transfer_status, WorkerTransferResult):
            self.finished_ops_queue.put((transfer_status, True, metrics))
        elif transfer_status:
            self.finished_ops_queue.put((op.transfer_op_id, True, metrics))
        else:
            self.finished_ops_queue.put((op.transfer_op_id, False, None))

    def _dispatch_transfer_item(self, item) -> None:
        if isinstance(item, list):
            self._run_merged_mooncake_kv(item)
            return
        if isinstance(item, dict) and item.get("type") == "control":
            self._reply_control(item)
            return
        self._execute_single_transfer_op(item)

    def run(self) -> None:
        """Main loop for the worker process.

        Exit paths (``None`` sentinel, pipe EOF, or return) do not unregister
        themselves — ``_worker_process`` owns a single ``shutdown()`` in its
        ``finally`` block so cleanup is not duplicated.
        """
        while True:
            try:
                if not self.transfer_conn.poll(timeout=0.0001):
                    continue

                op = self.transfer_conn.recv()
                if op is None:
                    return
                if not isinstance(op, dict):
                    op._received_ns = time.perf_counter_ns()

                # Drain any already-queued ops into one batch, then process.
                # The for-loop MUST sit outside the drain while: a single-op
                # submit leaves poll() False immediately, and a while-else
                # continue would otherwise drop the first op forever (which
                # stalls D2H → H2REMOTE and leaves mooncake PutStart=0).
                batch_ops = [op]
                stop_after_batch = False
                while self.transfer_conn.poll(timeout=0):
                    try:
                        op = self.transfer_conn.recv()
                    except EOFError:
                        # A closed pipe is readable. Preserve the batch already
                        # received, then exit after reporting its completions.
                        stop_after_batch = True
                        break
                    if op is None:
                        stop_after_batch = True
                        break
                    if not isinstance(op, dict):
                        op._received_ns = time.perf_counter_ns()
                    batch_ops.append(op)
                for item in self._iter_transfer_items(batch_ops):
                    self._dispatch_transfer_item(item)
                if stop_after_batch:
                    # _worker_process owns the single shutdown() call in its
                    # finally block. Calling subclass shutdown here can repeat
                    # external unregister work before super()'s idempotence
                    # guard is reached.
                    return
            except EOFError:
                flexkv_logger.warning(
                    f"[worker {self.worker_id}] transfer pipe EOF; exiting run loop"
                )
                return
            except Exception as e:
                flexkv_logger.error(f"Error in worker run loop: {e}")

class WorkerHandle:
    """handle for worker process"""
    def __init__(
        self,
        worker_id: int,
        transfer_conn: Connection,
        process: mp.Process,
        ready_event: Any,
        finished_ops_queue: Any = None,
        isolate_remote: bool = False,
    ):
        self.worker_id = worker_id
        self.transfer_conn = transfer_conn
        self.process = process
        self.ready_event = ready_event
        self.private_completions = isinstance(ready_event, _RemoteWorkerReady)
        self.finished_ops_queue = finished_ops_queue
        self._unsent_ops_queue = finished_ops_queue
        self._closed = False
        self._metrics_retired = False
        self.respawn = None
        self._remote_sender = None
        self._put_overdue = None
        if isolate_remote:
            if finished_ops_queue is None:
                raise RuntimeError("Remote sender requires the original completion queue")
            # Thread creation is deferred until the first command, after worker
            # initialization. All commands share this one FIFO writer.
            self._remote_sender = OrderedPipeSender(
                self.transfer_conn,
                self._fail_unsent,
                capacity=2048,
                name=f"flexkv-remote-pipe-{self.worker_id}",
            )

    def _fail_unsent(self, payload: Any, error: Exception) -> None:
        if self.private_completions and not isinstance(error, (SenderClosed, SenderFull)):
            # A transport error is ambiguous. Fence this generation and let
            # its sentinel account for every outstanding lease after exit.
            if not getattr(self, "_pipe_failed", False):
                self._pipe_failed = True
                self.process.kill()
            return
        op_id = getattr(payload, "transfer_op_id", None)
        flexkv_logger.error(
            "[WorkerHandle] remote pipe send failed worker_id=%s op_id=%s error=%r",
            self.worker_id,
            op_id,
            error,
        )
        if op_id is not None:
            self._unsent_ops_queue.put(remote_failure_result(
                op_id, payload.transfer_type, payload.mooncake_store_swa_block_hashes,
                payload.valid_block_num))

    def _send_remote(self, payload: Any) -> None:
        assert self._remote_sender is not None
        if self._put_overdue is not None and self._put_overdue.value:
            # The previous PUT still owns its source. This op never enters the pipe.
            self._unsent_ops_queue.put(remote_failure_result(
                payload.transfer_op_id, payload.transfer_type,
                payload.mooncake_store_swa_block_hashes, payload.valid_block_num))
            return
        try:
            self._remote_sender.submit(payload)
        except (SenderClosed, SenderFull) as exc:
            self._fail_unsent(payload, exc)

    def submit_transfer(self, op: Union[TransferOp, LayerwiseTransferOp]) -> None:
        if isinstance(op, LayerwiseTransferOp):
            worker_op = WorkerLayerwiseTransferOp(op)
        else:
            worker_op = WorkerTransferOp(op)
        if trace._TRACE_ON:
            submitted_ns = time.perf_counter_ns()
            worker_op.prof_submitted_ns = submitted_ns
            trace.set_submit_ns(op.op_id, submitted_ns)
            trace.inc_inflight()
        if self._remote_sender is not None:
            self._send_remote(worker_op)
        else:
            # GPU/HSA dispatch and its normal compute overlap stay unchanged.
            self.transfer_conn.send(worker_op)

    def control(
        self, command: str, payload: Any = None, timeout: float = 120.0
    ) -> Any:
        request_id = f"{self.worker_id}:{time.monotonic_ns()}"
        command_payload = {
            "type": "control",
            "command": command,
            "payload": payload,
            "request_id": request_id,
        }
        if self._remote_sender is None:
            self.transfer_conn.send(command_payload)
        else:
            # Preserve FIFO against prior remote operations and avoid writers
            # interleaving a control packet with a blocked data packet.
            self._remote_sender.submit(command_payload)
        if not self.transfer_conn.poll(timeout):
            raise TimeoutError(
                f"Worker {self.worker_id} timed out handling {command}"
            )
        reply = self.transfer_conn.recv()
        if reply.get("request_id") != request_id:
            raise RuntimeError(f"Unexpected worker control reply: {reply}")
        if "error" in reply:
            raise RuntimeError(
                f"Worker {self.worker_id} {command} failed: {reply['error']}"
            )
        return reply.get("result")

    def shutdown(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(BrokenPipeError, OSError, EOFError, SenderClosed, SenderFull):
            if self._remote_sender is None:
                self.transfer_conn.send(None)
            else:
                self._remote_sender.close()

        timeout = float(GLOBAL_CONFIG_FROM_ENV.worker_shutdown_timeout_s)
        if self.private_completions and not self.ready_event.wait_for_cleanup(min(timeout, 4.0)):
            # No acknowledgement of teardown: the SDK may still own the main
            # worker thread. Once acknowledged, allow the full unregister budget.
            timeout = 0.0
        self.process.join(timeout=timeout)
        if self.process.is_alive():
            flexkv_logger.warning(
                f"[WorkerHandle] worker {self.worker_id} still alive after "
                f"{timeout:.0f}s graceful shutdown; force terminate"
            )
            if self._remote_sender is None:
                self.process.terminate()
                self.process.join(timeout=30)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=5)
                if self.process.is_alive():
                    raise TimeoutError(f"Worker {self.worker_id} did not exit after SIGKILL")

        self.close_exited_worker()

    def retire_exited_worker_metrics(self) -> None:
        if not self._metrics_retired:
            remove_exited_worker_metrics(self.process.pid)
            self._metrics_retired = True

    def close_exited_worker(self) -> None:
        """Called by the owner after the child has exited."""
        if self._closed:
            return
        self.retire_exited_worker_metrics()
        if self._remote_sender is not None:
            with contextlib.suppress(SenderClosed):
                self._remote_sender.close()
            if not self._remote_sender.join(timeout=2):
                raise TimeoutError(f"Sender for exited worker {self.worker_id} did not stop")
            # Break handle -> sender -> bound failure callback -> handle.
            # Release this generation's multiprocessing semaphores promptly.
            self._remote_sender.on_failed = None
        self.transfer_conn.close()
        if self.private_completions:
            self.ready_event.conn.close()
            self.finished_ops_queue._reader.close()
            self.finished_ops_queue.close()
            self.process.close()
        self._closed = True

    def __del__(self) -> None:
        try:
            if getattr(self, "process", None) is not None and self.process.is_alive():
                self.shutdown()
        except Exception:
            pass

class GPUCPUTransferWorker(TransferWorkerBase):  # this worker only supports non-tp and non-dp case
    _stage_shared_block_ids = bool(getattr(torch.version, "hip", None))

    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 gpu_blocks: List[TensorSharedHandle],
                 cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
                 gpu_kv_layout: KVCacheLayout,
                 cpu_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 gpu_device_id: int,
                 use_ce_transfer_h2d: bool = False,
                 use_ce_transfer_d2h: bool = False,
                 transfer_num_cta_h2d: int = 4,
                 transfer_num_cta_d2h: int = 4,
                 compressor: Optional[CompressionStrategy] = None,
                 layer_groups: Optional[List[LayerGroupSpec]] = None,
                 gpu_blocks_per_group: Optional[List[List[TensorSharedHandle]]] = None,
                 gpu_layouts_per_group: Optional[List[KVCacheLayout]] = None,
                 stage_host_offset: int = 0) -> None:
        self._stage_host_offset = stage_host_offset
        # initialize worker in a new process
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)

        # Bind CUDA device BEFORE host-register / IPC import / Stream creation.
        self._ensure_cuda_device(gpu_device_id)

        if not self._stage_shared_block_ids:
            self._pin_op_buffer()
        # Register CPU tensors with CUDA
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        flexkv_logger.info(f"Pinning CPU Memory: {cpu_blocks.numel() * cpu_blocks.element_size() / (1024 ** 3):.2f} GB")
        self._register_host_tensor(
            cpu_blocks,
            "cpu_kv_pool",
            align_bytes=host_register_align_bytes(cpu_kv_layout, dtype),
        )

        self.gpu_device_id = gpu_device_id
        self._gpu_block_count = len(gpu_blocks)
        self.gpu_blocks = self._import_tensor_handles(gpu_blocks)
        # Get pointers first
        self.gpu_blocks_ptrs = self._get_layer_ptrs(self.gpu_blocks)
        self.gpu_tensor_ptrs = self.gpu_blocks_ptrs

        self.cpu_tensor = cpu_blocks

        self.dtype = dtype
        self.kv_dim = gpu_kv_layout.kv_dim
        self.num_kv_heads = gpu_kv_layout.num_kv_heads
        self.cpu_is_blockfirst = (
            cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST
        )

        self.num_layers = gpu_kv_layout.num_layer
        self.layer_groups = layer_groups

        if layer_groups is not None and gpu_blocks_per_group is not None and gpu_layouts_per_group is not None:
            # Multi-group mode: compute per-group strides
            self._init_multi_group(
                gpu_blocks_per_group, gpu_layouts_per_group,
                cpu_kv_layout, layer_groups,
            )
        else:
            # Uniform mode: existing code path
            self.group_transfer_params = None

            # a chunk can be located by layer_id * layer_stride + kv_id * kv_stride + block_id * block_stride
            self.chunk_size_in_bytes = gpu_kv_layout.get_chunk_size() * self.dtype.itemsize
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim

            # Compute GPU strides from actual tensor to handle different attention
            # backend layouts (flash_attn: [2,N,B,H,D], triton: [N,2,B,H,D]).
            gpu_strides = self._get_gpu_strides_from_tensor(
                self.gpu_blocks[0], gpu_kv_layout.tokens_per_block,
                self.dtype.itemsize, self.kv_dim,
            ) if len(self.gpu_blocks) > 1 else None
            if gpu_strides is not None:
                self.gpu_kv_stride_in_bytes = gpu_strides[0]
                self.gpu_block_stride_in_bytes = gpu_strides[1]
                self.gpu_layer_stride_in_bytes = gpu_strides[2]
            else:
                self.gpu_kv_stride_in_bytes = gpu_kv_layout.get_kv_stride() * self.dtype.itemsize
                self.gpu_block_stride_in_bytes = gpu_kv_layout.get_block_stride() * self.dtype.itemsize
                self.gpu_layer_stride_in_bytes = gpu_kv_layout.get_layer_stride() * self.dtype.itemsize

            self.cpu_layer_stride_in_bytes = cpu_kv_layout.get_layer_stride() * self.dtype.itemsize
            self.cpu_kv_stride_in_bytes = cpu_kv_layout.get_kv_stride() * self.dtype.itemsize
            self.cpu_block_stride_in_bytes = cpu_kv_layout.get_block_stride() * self.dtype.itemsize

        # gpu_block_type_ is a framework-level tag (0=VLLM, 1=TRTLLM, 2=SGLANG).
        # In multi-group mode all groups share the same per-layer GPU layout, so
        # judge from any one group; the flat self.gpu_blocks would over-count.
        if self.group_transfer_params is None:
            ref_blocks_len = len(self.gpu_blocks)
            ref_num_layers = self.num_layers
        else:
            ref_blocks_len = len(gpu_blocks_per_group[0])
            ref_num_layers = layer_groups[0].num_layers

        if ref_blocks_len == 1:
            self.gpu_block_type_ = 1
        elif ref_blocks_len == ref_num_layers:
            self.gpu_block_type_ = 0
        elif ref_blocks_len == ref_num_layers * 2:
            self.gpu_block_type_ = 2
        else:
            raise ValueError(
                f"Invalid GPU block type: ref_blocks_len={ref_blocks_len}, "
                f"ref_num_layers={ref_num_layers}"
            )

        self.transfer_stream = torch.cuda.Stream()
        self.transfer_num_cta_h2d = transfer_num_cta_h2d
        self.transfer_num_cta_d2h = transfer_num_cta_d2h
        self.use_ce_transfer_h2d = use_ce_transfer_h2d
        self.use_ce_transfer_d2h = use_ce_transfer_d2h

        self.ce_path_opt = GLOBAL_CONFIG_FROM_ENV.ce_path_opt
        self.ce_segment_threshold = GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold
        self.ce_enable_memcpy2d = GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d

        self._compressor = compressor or NullCompressionStrategy()
        self._compressor.attach(self)

    def _init_multi_group(
        self,
        gpu_blocks_per_group: List[List[TensorSharedHandle]],
        gpu_layouts_per_group: List[KVCacheLayout],
        cpu_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
    ) -> None:
        """Initialize per-group transfer parameters for models with mixed KV shapes."""
        kv_dim = self.kv_dim
        tpb = cpu_kv_layout.tokens_per_block
        cpu_layout_type = cpu_kv_layout.type
        num_cpu_blocks = cpu_kv_layout.num_block

        # CPU buffer is sized in BYTES per block (see KVCacheLayout._compute_kv_shape).
        # cpu_kv_layout.get_block_stride() returns bytes_per_block directly for
        # multi-group BLOCKFIRST.  For LAYERFIRST, num_cpu_blocks is the contiguous
        # dim count and we keep elements-based per-group accumulation below.
        total_block_bytes = (
            cpu_kv_layout.get_block_stride()
            if cpu_layout_type == KVCacheLayoutType.BLOCKFIRST else None
        )

        self.group_transfer_params: list = []
        # Keep the imported CUDA-IPC tensors alive for the worker's lifetime.
        # _get_layer_ptrs() below records only their raw data_ptr()s; if the
        # tensors themselves were allowed to go out of scope, PyTorch would
        # release the underlying CUDA IPC mapping and the stored pointers would
        # dangle, so the per-group transfer would read/write freed device
        # memory (observed as the indexer group silently restoring zeros).
        self._multi_group_gpu_blocks_keepalive: list = []
        cpu_offset_bytes = getattr(self, "_stage_host_offset", 0)  # stage offset within one TP rank

        for gi, (g, gpu_layout) in enumerate(zip(layer_groups, gpu_layouts_per_group)):
            # Per-group dtype: indexer uses uint8 even when main KV is bf16/fp16.
            dtype_size_g = g.dtype.itemsize

            # Resolve GPU tensors for this group
            group_gpu_blocks = self._import_tensor_handles(gpu_blocks_per_group[gi])
            self._multi_group_gpu_blocks_keepalive.append(group_gpu_blocks)
            group_gpu_ptrs = self._get_layer_ptrs(group_gpu_blocks)

            # Compressed groups: GPU tensor's tokens dim equals tpb_g, not tpb.
            tpb_g = tpb // g.compress_ratio
            chunk_elements = tpb_g * g.num_kv_heads * g.head_size

            # GPU strides: compute from actual tensor to handle different
            # attention backend layouts (flash_attn vs triton/flashinfer).
            gpu_chunk_size = chunk_elements * dtype_size_g
            # Fail closed before submitting a native transfer if the
            # declarative LayerGroupSpec disagrees with the actual tensor
            # layout. This catches page-packed GLM DSA indexer buffers
            # (tpb=1, one 8448-byte row) being described as tpb=64.
            layout_chunk_size = gpu_layout.get_chunk_size() * dtype_size_g
            _validate_multi_group_chunk_layout(
                gpu_chunk_size,
                layout_chunk_size,
                gi,
                tpb_g,
                gpu_layout.tokens_per_block,
                g.head_size,
                g.compress_ratio,
            )
            t0 = group_gpu_blocks[0]
            gpu_strides = self._get_gpu_strides_from_tensor(t0, tpb_g, dtype_size_g, self.kv_dim)
            if gpu_strides is not None:
                gpu_kv_stride, gpu_block_stride, gpu_layer_stride = gpu_strides
            else:
                gpu_kv_stride = gpu_layout.get_kv_stride() * dtype_size_g
                gpu_block_stride = gpu_layout.get_block_stride() * dtype_size_g
                gpu_layer_stride = gpu_layout.get_layer_stride() * dtype_size_g

            # CPU strides: depend on layout type.  All values are in bytes; the
            # CPU buffer underlying self.cpu_tensor is uint8 for multi-group.
            if cpu_layout_type == KVCacheLayoutType.BLOCKFIRST:
                # BLOCKFIRST: [num_block, bytes_per_block]; within a block,
                # data is laid out group-by-group (each group's region holds
                # its own layer0_k, layer0_v, layer1_k, ... bytes).
                cpu_layer_stride = kv_dim * chunk_elements * dtype_size_g
                cpu_block_stride = total_block_bytes
                cpu_kv_stride = chunk_elements * dtype_size_g
            else:
                # LAYERFIRST: [all_layers, kv_dim, num_block, tpb, heads, head_dim]
                cpu_layer_stride = kv_dim * num_cpu_blocks * chunk_elements * dtype_size_g
                cpu_block_stride = chunk_elements * dtype_size_g
                cpu_kv_stride = num_cpu_blocks * chunk_elements * dtype_size_g

            self.group_transfer_params.append({
                'gpu_ptrs': group_gpu_ptrs,
                'chunk_size': gpu_chunk_size,
                'gpu_kv_stride': gpu_kv_stride,
                'gpu_block_stride': gpu_block_stride,
                'gpu_layer_stride': gpu_layer_stride,
                'cpu_layer_stride': cpu_layer_stride,
                'cpu_block_stride': cpu_block_stride,
                'cpu_kv_stride': cpu_kv_stride,
                'cpu_offset_bytes': cpu_offset_bytes,
                'num_layers': g.num_layers,
                'kv_dim': gpu_layout.kv_dim,
                'num_kv_heads': g.num_kv_heads,
            })

            # Advance CPU byte offset for next group.
            if cpu_layout_type == KVCacheLayoutType.BLOCKFIRST:
                cpu_offset_bytes += g.num_layers * kv_dim * chunk_elements * dtype_size_g
            else:
                cpu_offset_bytes += (
                    g.num_layers * kv_dim * num_cpu_blocks * chunk_elements * dtype_size_g
                )

        flexkv_logger.info(
            f"Multi-group transfer initialized: {len(layer_groups)} groups, "
            f"total_block_bytes={total_block_bytes}"
        )

    def _control_suspend_gpu(self, payload: Any) -> int:
        if self.group_transfer_params is not None:
            raise NotImplementedError(
                "GPU hot remap does not support multi-group KV layouts"
            )
        if not self.gpu_blocks:
            return 0
        with torch.cuda.device(self.gpu_device_id):
            torch.cuda.synchronize()
        old_blocks = self.gpu_blocks
        self.gpu_blocks = []
        self.gpu_blocks_ptrs.zero_()
        self.gpu_tensor_ptrs = self.gpu_blocks_ptrs
        released = sum(release_vmm_tensor(tensor) for tensor in old_blocks)
        if released != len(old_blocks):
            raise RuntimeError(
                f"Expected {len(old_blocks)} VMM mappings, released {released}"
            )
        return released

    def _control_resume_gpu(
        self, gpu_blocks: List[TensorSharedHandle]
    ) -> int:
        if self.gpu_blocks:
            raise RuntimeError("GPU blocks are already registered")
        if len(gpu_blocks) != self._gpu_block_count:
            raise ValueError(
                f"Expected {self._gpu_block_count} GPU blocks, "
                f"got {len(gpu_blocks)}"
            )
        self.gpu_blocks = self._import_tensor_handles(gpu_blocks)
        self.gpu_blocks_ptrs = self._get_layer_ptrs(self.gpu_blocks)
        self.gpu_tensor_ptrs = self.gpu_blocks_ptrs
        return len(self.gpu_blocks)

    def _transfer_impl(
        self,
        src_block_ids: torch.Tensor,
        dst_block_ids: torch.Tensor,
        transfer_type: TransferType,
        **kwargs: Any,
    ) -> None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        if transfer_type == TransferType.H2D:
            gpu_block_id_list = dst_block_ids
            cpu_block_id_list = src_block_ids
            use_ce_transfer = self.use_ce_transfer_h2d
            transfer_num_cta = self.transfer_num_cta_h2d
        elif transfer_type == TransferType.D2H:
            gpu_block_id_list = src_block_ids
            cpu_block_id_list = dst_block_ids
            use_ce_transfer = self.use_ce_transfer_d2h
            transfer_num_cta = self.transfer_num_cta_d2h
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for GPUCPUTransferWorker")

        assert len(gpu_block_id_list) == len(cpu_block_id_list)

        if len(gpu_block_id_list) == 0:
            return

        if self.group_transfer_params is not None:
            # Multi-group transfer: one call per group
            for gp in self.group_transfer_params:
                gpu_ptrs = gp['gpu_ptrs'].contiguous().pin_memory()
                # Offset the CPU tensor to this group's region.  cpu_tensor is
                # uint8 in multi-group mode, so this slice is byte-addressed.
                cpu_tensor_for_group = self.cpu_tensor.view(-1)[
                    gp['cpu_offset_bytes']:
                ]

                transfer_kv_blocks(
                    gpu_block_id_list,
                    gpu_ptrs,
                    gp['gpu_kv_stride'],
                    gp['gpu_block_stride'],
                    gp['gpu_layer_stride'],
                    cpu_block_id_list,
                    cpu_tensor_for_group,
                    gp['cpu_kv_stride'],
                    gp['cpu_layer_stride'],
                    gp['cpu_block_stride'],
                    gp['chunk_size'],
                    0,                   # start_layer_id (always 0 within group)
                    gp['num_layers'],    # all layers in this group
                    transfer_num_cta,
                    transfer_type == TransferType.H2D,
                    use_ce_transfer,
                    gp['kv_dim'],
                    gp['num_kv_heads'],
                    self.gpu_block_type_,
                    True,  # sync
                    self.ce_path_opt,
                    self.ce_segment_threshold,
                    -1,  # ce_force_path
                    self.ce_enable_memcpy2d,
                    self.cpu_is_blockfirst,
                    enable_transfer_trace=GLOBAL_CONFIG_FROM_ENV.enable_transfer_trace,
                )
        else:
            # Uniform transfer: single call (whole-model)
            transfer_kv_blocks(
                gpu_block_id_list,
                self.gpu_blocks_ptrs,
                self.gpu_kv_stride_in_bytes,
                self.gpu_block_stride_in_bytes,
                self.gpu_layer_stride_in_bytes,
                cpu_block_id_list,
                self.cpu_tensor,
                self.cpu_kv_stride_in_bytes,
                self.cpu_layer_stride_in_bytes,
                self.cpu_block_stride_in_bytes,
                self.chunk_size_in_bytes,
                0,                  # start_layer_id (whole-model)
                self.num_layers,    # layer_granularity = all layers
                transfer_num_cta,
                transfer_type == TransferType.H2D,
                use_ce_transfer,
                self.kv_dim,
                self.num_kv_heads,
                self.gpu_block_type_,
                True,  # sync
                self.ce_path_opt,
                self.ce_segment_threshold,
                -1,  # ce_force_path
                self.ce_enable_memcpy2d,
                self.cpu_is_blockfirst,
                enable_transfer_trace=GLOBAL_CONFIG_FROM_ENV.enable_transfer_trace,
            )

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        nvtx_range = nvtx.start_range(
            message=f"GPUCPUWorker.launch_transfer[{transfer_op.transfer_op_id}]",
            color="purple")

        src_block_ids, dst_block_ids = self.get_transfer_block_ids(
            transfer_op, stage_ids=self._stage_shared_block_ids)

        try:
            with torch.cuda.stream(self.transfer_stream):
                if self.group_transfer_params is not None:
                    # Multi-group (heterogeneous KV) path — compression is not
                    # supported here; issue the per-group transfers inline.
                    start_time = time.time()
                    self._transfer_impl(
                        src_block_ids,
                        dst_block_ids,
                        transfer_op.transfer_type,
                    )
                    end_time = time.time()
                    transfer_size = 0
                    for gp in self.group_transfer_params:
                        transfer_size += (
                            gp['chunk_size']
                            * gp['num_layers']
                            * transfer_op.valid_block_num
                            * gp['kv_dim']
                        )
                    self._log_transfer_performance(
                        transfer_op,
                        transfer_size,
                        start_time,
                        end_time,
                    )
                else:
                    # Uniform path — supports (optional) nvcomp compression.
                    self._compressor.run(
                        self, src_block_ids=src_block_ids,
                        dst_block_ids=dst_block_ids, op=transfer_op)
        finally:
            nvtx.end_range(nvtx_range)

        return True

class tpGPUCPUTransferWorker(TransferWorkerBase):
    _stage_shared_block_ids = bool(getattr(torch.version, "hip", None))

    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 gpu_blocks: List[List[TensorSharedHandle]],
                 cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
                 gpu_kv_layouts: List[KVCacheLayout],
                 cpu_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 tp_group_size: int,
                 use_ce_transfer_h2d: bool = False,
                 use_ce_transfer_d2h: bool = False,
                 transfer_num_cta_h2d: int = 4,
                 transfer_num_cta_d2h: int = 4,
                 compressor: Optional[CompressionStrategy] = None,
                 layer_groups: Optional[List[LayerGroupSpec]] = None,
                 gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
                 gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
                 stage_host_offset: int = 0,
                 rank_sharded_state: bool = False):

        self._stage_host_offset = stage_host_offset
        self._rank_sharded_state = rank_sharded_state
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        assert len(gpu_blocks) == tp_group_size
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        # Bind primary GPU before pinned staging allocation / CUDA IPC import.
        if gpu_blocks and gpu_blocks[0]:
            self._ensure_cuda_device(gpu_blocks[0][0].device)
        if not self._stage_shared_block_ids:
            self._pin_op_buffer()
        # Handle tensor import for multi-process case — set_device per GPU first.
        imported_gpu_blocks = []
        for handles_in_one_gpu in gpu_blocks:
            imported_gpu_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
        self._gpu_block_counts = [len(handles) for handles in gpu_blocks]
        self.gpu_blocks = imported_gpu_blocks
        self.dtype = dtype # note this should be quantized data type
        self.kv_dim = gpu_kv_layouts[0].kv_dim
        self.num_kv_heads = gpu_kv_layouts[0].num_kv_heads

        self.num_gpus = len(self.gpu_blocks)
        self.tp_group_size = tp_group_size
        self.layer_groups = layer_groups
        self.cpu_tensor = cpu_blocks

        flexkv_logger.info(f"Pinning CPU Memory: {cpu_blocks.numel() * cpu_blocks.element_size() / (1024 ** 3):.2f} GB")
        self._register_host_tensor(
            cpu_blocks,
            "tp_cpu_kv_pool",
            align_bytes=host_register_align_bytes(cpu_kv_layout, dtype),
        )

        self.num_layers = gpu_kv_layouts[0].num_layer

        self.transfer_num_cta_h2d = transfer_num_cta_h2d
        self.transfer_num_cta_d2h = transfer_num_cta_d2h
        self.use_ce_transfer_h2d = use_ce_transfer_h2d
        self.use_ce_transfer_d2h = use_ce_transfer_d2h

        # Read KV shared across ranks D2H mode from global config
        self.kv_shared_across_ranks_mode = GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode
        flexkv_logger.debug(f"[tpGPUCPUTransferWorker] kv_shared_across_ranks_mode={self.kv_shared_across_ranks_mode}")

        if layer_groups is not None and gpu_blocks_per_group is not None and gpu_layouts_per_group is not None:
            self._init_tp_multi_group(
                gpu_blocks_per_group, gpu_layouts_per_group,
                cpu_kv_layout, layer_groups,
            )
        else:
            self.tp_group_transfer_groups = None

            # Compute GPU strides from actual tensor to handle different attention
            # backend layouts (flash_attn: [2,N,B,H,D], triton: [N,2,B,H,D]).
            # Each GPU may have different strides, so compute per-GPU.
            dtype_sz = self.dtype.itemsize
            tpb = gpu_kv_layouts[0].tokens_per_block
            self.gpu_chunk_sizes_in_bytes = []
            self.gpu_kv_strides_in_bytes = []
            self.gpu_block_strides_in_bytes = []
            self.gpu_layer_strides_in_bytes = []
            for i, gpu_kv_layout in enumerate(gpu_kv_layouts):
                gpu_strides = self._get_gpu_strides_from_tensor(
                    self.gpu_blocks[i][0], tpb, dtype_sz, self.kv_dim,
                ) if len(self.gpu_blocks[i]) > 1 else None
                if gpu_strides is not None:
                    kv_s, blk_s, layer_s = gpu_strides
                else:
                    kv_s = gpu_kv_layout.get_kv_stride() * dtype_sz
                    blk_s = gpu_kv_layout.get_block_stride() * dtype_sz
                    layer_s = gpu_kv_layout.get_layer_stride() * dtype_sz
                self.gpu_chunk_sizes_in_bytes.append(gpu_kv_layout.get_chunk_size() * dtype_sz)
                self.gpu_kv_strides_in_bytes.append(kv_s)
                self.gpu_block_strides_in_bytes.append(blk_s)
                self.gpu_layer_strides_in_bytes.append(layer_s)

            self.cpu_is_blockfirst = (
                cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST
            )
            self.cpu_block_stride_in_bytes = cpu_kv_layout.get_block_stride() * self.dtype.itemsize
            self.cpu_chunk_size_in_bytes = cpu_kv_layout.get_chunk_size() * self.dtype.itemsize
            self.chunk_size_in_bytes = self.cpu_chunk_size_in_bytes
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim
            # tp has effect on the layout of the cpu tensor
            # the tp dim should always be right after the block dim
            # on both blockfirst layout and layerfirst layout
            if cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST and self.num_kv_heads > 1:
                cpu_kv_layout = cpu_kv_layout.div_head(self.tp_group_size)

            self.cpu_layer_stride_in_bytes = cpu_kv_layout.get_layer_stride() * self.dtype.itemsize
            self.cpu_kv_stride_in_bytes = cpu_kv_layout.get_kv_stride() * self.dtype.itemsize
            self.cpu_tp_stride_in_bytes = self.cpu_block_stride_in_bytes // self.tp_group_size

            # Resolve pointers in Python (where storage is valid); pass them to C++ so we avoid
            # "Tensor that doesn't have storage" when C++ calls .data_ptr() on tensors passed
            # across the pybind11 boundary from a spawn'd subprocess (shared memory / CUDA IPC).
            gpu_block_ptrs_flat = [
                self.gpu_blocks[i][j].data_ptr()
                for i in range(self.num_gpus)
                for j in range(len(self.gpu_blocks[i]))
            ]
            cpu_blocks_ptr = cpu_blocks.data_ptr()
            gpu_device_ids = [self.gpu_blocks[i][0].device.index for i in range(self.num_gpus)]
            num_tensors_per_gpu = len(self.gpu_blocks[0])

            self.tp_transfer_thread_group = TPTransferThreadGroup(
                self.num_gpus,
                gpu_block_ptrs_flat,
                num_tensors_per_gpu,
                cpu_blocks_ptr,
                self.num_layers,
                self.gpu_kv_strides_in_bytes,
                self.gpu_block_strides_in_bytes,
                self.gpu_layer_strides_in_bytes,
                self.gpu_chunk_sizes_in_bytes,
                gpu_device_ids,
                ce_segment_threshold=GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
                ce_path_opt=GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
                ce_enable_memcpy2d=GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
                is_blockfirst=self.cpu_is_blockfirst,
                num_kv_heads=self.num_kv_heads,
                ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
                ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
            )

        self._compressor = compressor or NullCompressionStrategy()
        self._compressor.attach(self)

    def _init_tp_multi_group(
        self,
        gpu_blocks_per_group: List[List[List[TensorSharedHandle]]],
        gpu_layouts_per_group: List[List[KVCacheLayout]],
        cpu_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
    ) -> None:
        """Initialize per-group TPTransferThreadGroup instances.

        CPU buffer is byte-flat (uint8) in multi-group mode: each block has
        size kv_shape[1] = bytes_per_block (see KVCacheLayout._compute_kv_shape).
        Per-group strides use g.dtype.itemsize so groups with different element
        sizes (e.g. bf16 main + uint8 indexer) interleave correctly within a
        block.
        """
        kv_dim = self.kv_dim
        tpb = cpu_kv_layout.tokens_per_block
        cpu_layout_type = cpu_kv_layout.type
        num_cpu_blocks = cpu_kv_layout.num_block

        # For BLOCKFIRST multi-group, get_block_stride() returns bytes_per_block
        # directly (already accounts for tp_size and per-group dtype sizes).
        total_block_bytes = (
            cpu_kv_layout.get_block_stride()
            if cpu_layout_type == KVCacheLayoutType.BLOCKFIRST else None
        )

        self.tp_group_transfer_groups: list = []
        compact = any(g.tp_replicated for g in (cpu_kv_layout.layer_groups or ()))
        draft_count = 0
        # Keep imported CUDA-IPC tensors alive for the worker's lifetime:
        # TPTransferThreadGroup below stores only their raw data_ptr()s, so if
        # the tensors were dropped PyTorch would release the IPC mapping and the
        # pointers would dangle (mirrors GPUCPUTransferWorker._init_multi_group
        # and LayerwiseWorker._init_multi_group).
        self._multi_group_gpu_blocks_keepalive: list = []
        cpu_offset_bytes = getattr(self, "_stage_host_offset", 0)

        for gi, g in enumerate(layer_groups):
            # Per-group dtype: indexer uses uint8 even when main KV is bf16/fp16.
            dtype_size_g = g.dtype.itemsize

            # gpu_blocks_per_group[gi] = list of per-GPU handle lists for this group
            # gpu_blocks_per_group[gi][gpu_idx] = handles for this group on GPU gpu_idx
            group_gpu_blocks_per_gpu = gpu_blocks_per_group[gi]

            # Import tensors from handles (bind CUDA device per GPU first)
            imported_group_blocks = []
            for handles_in_one_gpu in group_gpu_blocks_per_gpu:
                imported_group_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
            if getattr(self, "_rank_sharded_state", False):
                for buffers, layout in zip(imported_group_blocks, gpu_layouts_per_group[gi], strict=True):
                    validate_state_buffers(buffers, g, layout)
            self._multi_group_gpu_blocks_keepalive.append(imported_group_blocks)

            # Build flat pointer list for this group
            gpu_block_ptrs_flat = [
                imported_group_blocks[i][j].data_ptr()
                for i in range(self.num_gpus)
                for j in range(len(imported_group_blocks[i]))
            ]
            gpu_device_ids = [imported_group_blocks[i][0].device.index for i in range(self.num_gpus)]
            num_tensors_per_gpu = len(imported_group_blocks[0])

            # Compressed groups: GPU tensor's tokens dim equals tpb_g.
            tpb_g = tpb // g.compress_ratio

            # Per-group GPU strides: compute from actual tensor to handle different
            # attention backend layouts (flash_attn vs triton/flashinfer).
            group_gpu_layouts = gpu_layouts_per_group[gi]  # one layout per GPU
            gpu_kv_strides = []
            gpu_block_strides = []
            gpu_layer_strides = []
            gpu_chunk_sizes = []
            for i, layout in enumerate(group_gpu_layouts):
                gpu_strides = self._get_gpu_strides_from_tensor(
                    imported_group_blocks[i][0], tpb_g, dtype_size_g, self.kv_dim,
                ) if len(imported_group_blocks[i]) > 1 else None
                if gpu_strides is not None:
                    kv_s, blk_s, layer_s = gpu_strides
                else:
                    kv_s = layout.get_kv_stride() * dtype_size_g
                    blk_s = layout.get_block_stride() * dtype_size_g
                    layer_s = layout.get_layer_stride() * dtype_size_g
                gpu_kv_strides.append(kv_s)
                gpu_block_strides.append(blk_s)
                gpu_layer_strides.append(layer_s)
                gpu_chunk_sizes.append(layout.get_chunk_size() * dtype_size_g)

            chunk_elements = tpb_g * g.num_kv_heads * g.head_size

            # CPU strides for this group (all in bytes)
            if cpu_layout_type == KVCacheLayoutType.BLOCKFIRST:
                cpu_block_stride = total_block_bytes
                cpu_layer_stride = kv_dim * chunk_elements * dtype_size_g
                cpu_kv_stride = chunk_elements * dtype_size_g
                cpu_tp_stride = cpu_block_stride // self.tp_group_size
            else:
                cpu_block_stride = chunk_elements * dtype_size_g
                cpu_layer_stride = kv_dim * num_cpu_blocks * chunk_elements * dtype_size_g
                cpu_kv_stride = num_cpu_blocks * chunk_elements * dtype_size_g
                cpu_tp_stride = cpu_block_stride // self.tp_group_size

            if compact:
                cpu_tp_stride, group_span = cpu_kv_layout.group_region(g)
            draft_ordinal = None
            if g.tp_replicated:
                if (self.kv_shared_across_ranks_mode != "sharded"
                        or self.num_gpus != cpu_kv_layout.tp_size
                        or any(size != cpu_kv_stride for size in gpu_chunk_sizes)
                        or cpu_kv_stride % (8 * self.num_gpus)
                        or any(layout.num_kv_heads != 1 for layout in group_gpu_layouts)):
                    raise ValueError("Compact replicas require aligned shared rows across all ranks")
                if self._rank_sharded_state:
                    draft_ordinal = draft_count // 2
                    draft_count += 1

            # CPU tensor offset for this group (cpu_tensor is uint8 in multi-group)
            cpu_blocks_ptr = self.cpu_tensor.view(-1)[cpu_offset_bytes:].data_ptr()

            # Native TP kernels use num_kv_heads==1 to select replicated MLA.
            # Recurrent state is rank-private even when a group advertises one head.
            addressing_heads = (max(2, self.num_kv_heads) if getattr(self, "_rank_sharded_state", False)
                                else g.num_kv_heads)
            if g.tp_replicated:
                addressing_heads = 1
            elif compact or any(layout.num_kv_heads > 1 for layout in group_gpu_layouts):
                addressing_heads = max(2, addressing_heads)
            tp_thread_group = TPTransferThreadGroup(
                self.num_gpus,
                gpu_block_ptrs_flat,
                num_tensors_per_gpu,
                cpu_blocks_ptr,
                g.num_layers,
                gpu_kv_strides,
                gpu_block_strides,
                gpu_layer_strides,
                gpu_chunk_sizes,
                gpu_device_ids,
                ce_segment_threshold=GLOBAL_CONFIG_FROM_ENV.ce_segment_threshold,
                ce_path_opt=GLOBAL_CONFIG_FROM_ENV.ce_path_opt,
                ce_enable_memcpy2d=GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d,
                is_blockfirst=(cpu_layout_type == KVCacheLayoutType.BLOCKFIRST),
                num_kv_heads=addressing_heads,
                ce_gather_threads=GLOBAL_CONFIG_FROM_ENV.ce_gather_threads,
                ce_gather_nt=GLOBAL_CONFIG_FROM_ENV.ce_gather_nt,
            )

            self.tp_group_transfer_groups.append({
                'tp_thread_group': tp_thread_group,
                'draft_ordinal': draft_ordinal,
                'draft_capacity': min(layout.num_block for layout in group_gpu_layouts),
                'layer_sharded': getattr(g, 'layer_shard_size', 1) > 1,
                'cpu_kv_stride': cpu_kv_stride,
                'cpu_layer_stride': cpu_layer_stride,
                'cpu_block_stride': cpu_block_stride,
                'cpu_tp_stride': cpu_tp_stride,
                'cpu_offset_bytes': cpu_offset_bytes,
                'num_layers': g.num_layers,
                'chunk_size': chunk_elements * dtype_size_g,
                'kv_dim': kv_dim,
                'num_kv_heads': addressing_heads,
            })

            # Advance CPU byte offset for next group
            if compact:
                cpu_offset_bytes += group_span
            elif cpu_layout_type == KVCacheLayoutType.BLOCKFIRST:
                cpu_offset_bytes += g.num_layers * kv_dim * chunk_elements * dtype_size_g
            else:
                cpu_offset_bytes += (
                    g.num_layers * kv_dim * num_cpu_blocks * chunk_elements * dtype_size_g
                )

        flexkv_logger.info(
            f"TP multi-group transfer initialized: {len(layer_groups)} groups, "
            f"total_block_bytes={total_block_bytes}"
        )


    def _control_suspend_gpu(self, payload: Any) -> int:
        if self.tp_group_transfer_groups is not None:
            raise NotImplementedError(
                "GPU hot remap does not support multi-group KV layouts"
            )
        if not self.gpu_blocks:
            return 0
        zero_ptrs = [0] * sum(self._gpu_block_counts)
        self.tp_transfer_thread_group.update_gpu_block_ptrs(zero_ptrs)
        old_blocks = self.gpu_blocks
        self.gpu_blocks = []
        released = sum(
            release_vmm_tensor(tensor)
            for blocks_in_one_gpu in old_blocks
            for tensor in blocks_in_one_gpu
        )
        expected = sum(self._gpu_block_counts)
        if released != expected:
            raise RuntimeError(
                f"Expected {expected} VMM mappings, released {released}"
            )
        return released

    def _control_resume_gpu(
        self, gpu_blocks: List[List[TensorSharedHandle]]
    ) -> int:
        if self.gpu_blocks:
            raise RuntimeError("GPU blocks are already registered")
        counts = [len(handles) for handles in gpu_blocks]
        if counts != self._gpu_block_counts:
            raise ValueError(
                f"Expected GPU block counts {self._gpu_block_counts}, got {counts}"
            )
        imported_gpu_blocks = [
            self._import_tensor_handles(handles) for handles in gpu_blocks
        ]
        gpu_block_ptrs_flat = [
            tensor.data_ptr()
            for blocks_in_one_gpu in imported_gpu_blocks
            for tensor in blocks_in_one_gpu
        ]
        self.tp_transfer_thread_group.update_gpu_block_ptrs(
            gpu_block_ptrs_flat
        )
        self.gpu_blocks = imported_gpu_blocks
        return len(gpu_block_ptrs_flat)

    def _transfer_impl(self,
                       src_block_ids: torch.Tensor,
                       dst_block_ids: torch.Tensor,
                       transfer_type: TransferType,
                       **kwargs: Any,
                       )->None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        if transfer_type == TransferType.H2D:
            gpu_block_id_list = dst_block_ids
            cpu_block_id_list = src_block_ids
            use_ce_transfer = self.use_ce_transfer_h2d
            transfer_num_cta = self.transfer_num_cta_h2d
        elif transfer_type == TransferType.D2H:
            gpu_block_id_list = src_block_ids
            cpu_block_id_list = dst_block_ids
            use_ce_transfer = self.use_ce_transfer_d2h
            transfer_num_cta = self.transfer_num_cta_d2h
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for tpGPUCPUTransferWorker")


        assert len(gpu_block_id_list) == len(cpu_block_id_list)

        draft_pages = kwargs.get("mamba_draft_pages")
        if len(gpu_block_id_list) == 0 and draft_pages is None:
            return

        if self.tp_group_transfer_groups is not None:
            drafts = [gp for gp in self.tp_group_transfer_groups if gp.get("draft_ordinal") is not None]
            by_ordinal = {}
            if draft_pages is not None:
                validated = bind_draft_pages(
                    draft_pages, drafts, self.cpu_tensor,
                    cpu_block_id_list if transfer_type == TransferType.D2H else None)
                for ordinal, rows in validated.items():
                    by_ordinal[ordinal] = (
                        torch.from_numpy(rows[:, 2].copy()).pin_memory(),
                        torch.from_numpy(rows[:, 0].copy()).pin_memory(),
                    )
            elif drafts and transfer_type == TransferType.D2H:
                raise ValueError("Joint checkpoint store requires draft GPU pages")
            for gp in self.tp_group_transfer_groups:
                ordinal = gp.get("draft_ordinal")
                if ordinal is not None:
                    if ordinal not in by_ordinal:
                        continue
                    g_gpu, g_cpu = by_ordinal[ordinal]
                elif len(gpu_block_id_list):
                    g_gpu = gpu_block_id_list
                    g_cpu = cpu_block_id_list
                else:
                    continue

                gp['tp_thread_group'].tp_group_transfer(
                    g_gpu,
                    g_cpu,
                    gp['cpu_kv_stride'],
                    gp['cpu_layer_stride'],
                    gp['cpu_block_stride'],
                    gp['cpu_tp_stride'],
                    transfer_num_cta,
                    transfer_type == TransferType.H2D,
                    use_ce_transfer,
                    0,                 # start_layer_id (always 0 within group)
                    gp['num_layers'],  # all layers in this group
                    gp['kv_dim'],
                    gp['num_kv_heads'],
                    "layer_sharded" if gp.get('layer_sharded', False) else self.kv_shared_across_ranks_mode,
                )
        else:
            self.tp_transfer_thread_group.tp_group_transfer(
                gpu_block_id_list,
                cpu_block_id_list,
                self.cpu_kv_stride_in_bytes,
                self.cpu_layer_stride_in_bytes,
                self.cpu_block_stride_in_bytes,
                self.cpu_tp_stride_in_bytes,
                transfer_num_cta,
                transfer_type == TransferType.H2D,
                use_ce_transfer,
                0,                  # start_layer_id (whole-model)
                self.num_layers,    # layer_granularity = all layers
                self.kv_dim,
                self.num_kv_heads,
                self.kv_shared_across_ranks_mode,
            )


    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(
            transfer_op, stage_ids=self._stage_shared_block_ids)
        if self.tp_group_transfer_groups is not None:
            # Multi-group (heterogeneous KV) path — compression not supported here.
            start_time = time.time()
            self._transfer_impl(
                src_block_ids,
                dst_block_ids,
                transfer_op.transfer_type,
                mamba_draft_pages=getattr(transfer_op, "mamba_draft_pages", None),
            )
            end_time = time.time()

            transfer_size = 0
            for gp in self.tp_group_transfer_groups:
                count = transfer_op.valid_block_num
                if gp.get("draft_ordinal") is not None:
                    pages = transfer_op.mamba_draft_pages
                    count = 0 if pages is None else np.count_nonzero(pages[:, 1] == gp["draft_ordinal"])
                transfer_size += gp['chunk_size'] * gp['num_layers'] * count * self.kv_dim

            self._log_transfer_performance(
                transfer_op,
                transfer_size,
                start_time,
                end_time,
            )
        else:
            # Uniform path — supports (optional) nvcomp compression.
            self._compressor.run(
                self, src_block_ids=src_block_ids,
                dst_block_ids=dst_block_ids, op=transfer_op)
        return True

class CPUSSDDiskTransferWorker(TransferWorkerBase):
    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
                 ssd_files: Dict[int, List[str]],  # ssd_device_id -> file_paths
                 cpu_kv_layout: KVCacheLayout,
                 ssd_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 num_blocks_per_file: int,
                 cache_config: CacheConfig,
                 compressor: Optional[CompressionStrategy] = None,
                 layer_groups: Optional[List[LayerGroupSpec]] = None):
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        self._pin_op_buffer()
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        self.ssd_files = ssd_files
        self.num_blocks_per_file = num_blocks_per_file
        self.num_files = sum(len(file_list) for file_list in ssd_files.values())

        self.num_layers = cpu_kv_layout.num_layer
        self.num_cpu_blocks = cpu_kv_layout.num_block
        self.round_robin = 1

        self.dtype = dtype

        self.cpu_blocks = cpu_blocks
        self.cpu_layer_ptrs = self._get_layer_ptrs(cpu_blocks)

        self.kv_dim = cpu_kv_layout.kv_dim
        self.num_kv_heads = cpu_kv_layout.num_kv_heads
        self.cpu_layout_type = cpu_kv_layout.type
        self.has_multi_group = layer_groups is not None

        if cpu_kv_layout.type != ssd_kv_layout.type:
            raise ValueError("no support for different CPU and SSD KV cache layout type")

        if self.has_multi_group:
            self._init_multi_group_ssd(cpu_kv_layout, ssd_kv_layout, layer_groups)
        else:
            ssd_kv_layout_per_file = ssd_kv_layout.div_block(self.num_files, padding=True)

            self.chunk_size_in_bytes = cpu_kv_layout.get_chunk_size() * self.dtype.itemsize
            self.block_stride_in_bytes = cpu_kv_layout.get_block_stride() * self.dtype.itemsize
            self.cpu_kv_stride_in_bytes = cpu_kv_layout.get_kv_stride() * self.dtype.itemsize
            self.cpu_layer_stride_in_bytes = cpu_kv_layout.get_layer_stride() * self.dtype.itemsize
            self.ssd_kv_stride_in_bytes = ssd_kv_layout_per_file.get_kv_stride() * self.dtype.itemsize
            self.ssd_layer_stride_in_bytes = ssd_kv_layout_per_file.get_layer_stride() * self.dtype.itemsize
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim

        try:
            self.ioctx = c_ext.SSDIOCTX(ssd_files, len(ssd_files), GLOBAL_CONFIG_FROM_ENV.iouring_entries,
                GLOBAL_CONFIG_FROM_ENV.iouring_flags)
        except Exception as e:
            flexkv_logger.error(f"Error setting ssd ioctx: {e}\n")
            raise RuntimeError("SSD Worker init failed") from e

        self._compressor = compressor or NullCompressionStrategy()
        self._compressor.attach(self)

    def _init_multi_group_ssd(
        self,
        cpu_kv_layout: KVCacheLayout,
        ssd_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
    ) -> None:
        """Initialize CPU<->SSD multi-group parameters.

        CPU and SSD share an identical per-block byte layout (BLOCKFIRST),
        so multi-group SSD transfers move whole blocks as opaque blobs —
        no per-group / per-tp_rank slicing needed at the IO layer.
        """
        # Multi-group BLOCKFIRST: get_block_stride() returns bytes_per_block
        # directly (already accounts for tp_size and per-group dtype sizes).
        self.block_stride_in_bytes = cpu_kv_layout.get_block_stride()

        flexkv_logger.info(
            f"CPUSSDDiskTransferWorker multi-group initialized: {len(layer_groups)} groups, "
            f"block_stride={self.block_stride_in_bytes} bytes"
        )

    def _transfer_impl(
        self,
        src_block_ids: torch.Tensor,
        dst_block_ids: torch.Tensor,
        transfer_type: TransferType,
        **kwargs: Any,
    ) -> None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        if transfer_type == TransferType.H2DISK:
            ssd_block_id_list = dst_block_ids
            cpu_block_id_list = src_block_ids
        elif transfer_type == TransferType.DISK2H:
            ssd_block_id_list = src_block_ids
            cpu_block_id_list = dst_block_ids
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for CPUSSDDiskTransferWorker")

        is_read = (transfer_type == TransferType.DISK2H)
        cpu_base_ptr = self.cpu_layer_ptrs[0].item()

        if self.has_multi_group:
            # CPU and SSD share an identical per-block byte layout in multi-group
            # mode, so each block can be transferred as one opaque blob — no
            # per-group / per-tp_rank loop needed. num_layers=1,
            # layer_stride=chunk_size=block_stride, one KV region makes
            # the kernel issue exactly one pread/pwrite of block_stride bytes
            # per block, sidestepping the sub-4KiB chunk hazard for highly
            # compressed groups (e.g. DSv4 indexer at compress_ratio=128).
            one_layer_id = torch.tensor([0], dtype=torch.int32)
            transfer_kv_blocks_ssd(
                self.ioctx,
                one_layer_id,
                cpu_base_ptr,
                ssd_block_id_list,
                cpu_block_id_list,
                self.block_stride_in_bytes,
                0,
                self.block_stride_in_bytes,
                0,
                self.block_stride_in_bytes,
                self.block_stride_in_bytes,
                is_read,
                self.num_blocks_per_file,
                self.round_robin,
                32,
                True,
                ssd_io_opt=GLOBAL_CONFIG_FROM_ENV.ssd_io_opt,
            )
        else:
            layer_id_list = torch.arange(0, self.num_layers, dtype=torch.int32)

            transfer_kv_blocks_ssd(
                self.ioctx,
                layer_id_list,
                cpu_base_ptr,
                ssd_block_id_list,
                cpu_block_id_list,
                self.cpu_layer_stride_in_bytes,
                self.cpu_kv_stride_in_bytes,
                self.ssd_layer_stride_in_bytes,
                self.ssd_kv_stride_in_bytes,
                self.chunk_size_in_bytes,
                self.block_stride_in_bytes,
                is_read,
                self.num_blocks_per_file,
                self.round_robin,
                32,
                self.kv_dim,
                ssd_io_opt=GLOBAL_CONFIG_FROM_ENV.ssd_io_opt,
            )

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op)
        if self.has_multi_group:
            # Multi-group (heterogeneous KV) path — compression not supported here.
            start_time = time.time()
            self._transfer_impl(
                src_block_ids,
                dst_block_ids,
                transfer_op.transfer_type,
            )
            end_time = time.time()
            # Total transfer size across all groups
            transfer_size = self.block_stride_in_bytes * transfer_op.valid_block_num
            self._log_transfer_performance(
                transfer_op,
                transfer_size,
                start_time,
                end_time,
            )
        else:
            # Uniform path — supports (optional) nvcomp compression.
            self._compressor.run(
                self, src_block_ids=src_block_ids,
                dst_block_ids=dst_block_ids, op=transfer_op)
        return True

class CPURemoteTransferWorker(TransferWorkerBase):
    def __init__(self,
                 worker_id: int,
                 transfer_conn: Connection,
                 finished_ops_queue: MPQueue,
                 op_buffer_tensor: torch.Tensor,
                 cpu_blocks: Union[List[torch.Tensor], torch.Tensor, HugePageTensorHandle],
                 remote_file: List[str],
                 cpu_kv_layout: KVCacheLayout,
                 remote_kv_layout: KVCacheLayout,
                 dtype: torch.dtype,
                 remote_config_custom: Dict[str, Any],
                 enable_pcfs_sharing: bool = False):
        if transfer_kv_blocks_remote is None:
            raise RuntimeError("transfer_kv_blocks_remote not available, please build with FLEXKV_ENABLE_CFS=1")
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)

        cpu_blocks = materialize_worker_tensor(cpu_blocks)

        self.remote_files = remote_file
        self.num_remote_files = len(remote_file)

        self.num_layers = cpu_kv_layout.num_layer
        self.num_cpu_blocks = cpu_kv_layout.num_block
        self.num_remote_blocks = remote_kv_layout.num_block
        self.round_robin = 1
        self.enable_pcfs_sharing = enable_pcfs_sharing

        if self.num_remote_blocks % self.num_remote_files != 0:
            raise ValueError(f"num_remote_blocks {self.num_remote_blocks} "
                             f"is not divisible by num_remote_files {self.num_remote_blocks}")
        self.num_remote_blocks_per_file = self.num_remote_blocks // self.num_remote_files
        if self.num_remote_blocks_per_file % self.round_robin != 0:
            raise ValueError(f"num_remote_blocks_per_file {self.num_remote_blocks_per_file} "
                             f"is not divisible by round_robin {self.round_robin}")

        self.has_multi_group = (
            getattr(cpu_kv_layout, "layer_groups", None) is not None
        )
        if self.has_multi_group:
            if (
                cpu_kv_layout.type != KVCacheLayoutType.BLOCKFIRST
                or remote_kv_layout.type != KVCacheLayoutType.BLOCKFIRST
            ):
                raise ValueError(
                    "Multi-group CPU/remote transfer requires BLOCKFIRST layouts"
                )
            # A heterogeneous BLOCKFIRST block is already one byte-flat blob.
            # Present it to the existing remote kernel as one MLA layer.
            self.block_size = cpu_kv_layout.get_block_stride()
            self.num_layers = 1
        else:
            self.block_size = cpu_kv_layout.get_chunk_size()
        self.dtype = dtype

        self.kv_dim = 1 if self.has_multi_group else cpu_kv_layout.kv_dim
        self.num_kv_heads = cpu_kv_layout.num_kv_heads

        self.cpu_blocks = cpu_blocks

        # PCFS consumes host pointers. Pinning this table can initialize the GPU runtime.
        self.cpu_layer_ptrs = self._get_layer_ptrs(cpu_blocks, pinned=False)

        self.cpu_layer_stride_in_bytes = (
            self.num_cpu_blocks * self.block_size * self.dtype.itemsize * self.kv_dim
        )
        self.remote_layer_stride_in_bytes = (
            self.num_remote_blocks * self.block_size * self.dtype.itemsize * self.kv_dim
        )
        self.remote_layer_stride_in_bytes_per_file = self.remote_layer_stride_in_bytes // self.num_remote_files
        self.cpu_kv_stride_in_bytes = (
            self.num_cpu_blocks * self.block_size * self.dtype.itemsize
        )
        self.remote_kv_stride_in_bytes = (
            self.num_remote_blocks * self.block_size * self.dtype.itemsize
        )
        self.remote_kv_stride_in_bytes_per_file = self.remote_kv_stride_in_bytes // self.num_remote_files
        self.remote_block_stride_in_bytes = self.block_size * self.dtype.itemsize
        self.cpu_block_stride_in_bytes = self.block_size * self.dtype.itemsize

        self.chunk_size_in_bytes = self.block_size * self.dtype.itemsize
        # Bytes per KV block (all layers); used by transfer tracing for bw.
        self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim
        # 144115188075855883 only use int not c_types.u_int64
        if not remote_config_custom:
            raise RuntimeError("remote_config_custom is not provided")
        pcfs_fsid = remote_config_custom.get("pcfs_fsid")
        pcfs_port = remote_config_custom.get("pcfs_port")
        pcfs_ip = remote_config_custom.get("pcfs_ip")
        pcfs_parent_nodeid = remote_config_custom.get("pcfs_parent_nodeid")
        if None in (pcfs_fsid, pcfs_port, pcfs_ip, pcfs_parent_nodeid):
            raise RuntimeError("Some required PCFS config fields are missing")
        self.pcfs = c_ext.Pcfs(pcfs_fsid, pcfs_port, pcfs_ip, False, pcfs_parent_nodeid)
        if not self.pcfs.init():
            raise RuntimeError(f"PCFS init failed: fsid={pcfs_fsid}, ip={pcfs_ip}")
        self.file_nodeid_list = []
        need_create = False
        for remote_file_single in remote_file:
            nodeid = self.pcfs.lookup_or_create_file(
            remote_file_single,
            (self.remote_layer_stride_in_bytes_per_file * self.num_layers), need_create)
            if nodeid == 0:
                raise RuntimeError(f"lookup or create file failed for file: {remote_file_single}")
            self.file_nodeid_list.append(nodeid)

        c_ext.set_pcfs_instance(self.pcfs)

    def _transfer_impl(
        self,
        src_block_ids: torch.Tensor,
        dst_block_ids: torch.Tensor,
        transfer_type: TransferType,
        **kwargs: Any
    ) -> None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        # this means partial read hit cpu and other hit remote
        # or partial write hit remote and none hit cpu

        if transfer_type == TransferType.H2REMOTE:
            remote_block_id_list = dst_block_ids
            cpu_block_id_list = src_block_ids
        elif transfer_type == TransferType.REMOTE2H:
            remote_block_id_list = src_block_ids
            cpu_block_id_list = dst_block_ids
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for CPUSSDDiskTransferWorker")

        layer_id_list = torch.arange(0, self.num_layers, dtype=torch.int32)
                # Use PCFS shared transfer for read operations when PCFS sharing is enabled
        if self.enable_pcfs_sharing and transfer_type == TransferType.REMOTE2H:
            # For PCFS sharing, we need to construct cfs_blocks_partition and cpu_blocks_partition
            # based on the file_nodeids from the transfer operation
            # Optional: per-source-block node ids for remote routing (numpy.ndarray)
            src_block_node_ids = kwargs.get("src_block_node_ids")
            if src_block_node_ids is not None and not isinstance(src_block_node_ids, np.ndarray):
                raise TypeError("src_block_node_ids must be a numpy.ndarray if provided")

            assert len(src_block_node_ids) == len(remote_block_id_list)

            # Construct cfs_blocks_partition and cpu_blocks_partition
            # This is a simplified implementation - in practice, you might need more sophisticated logic

            # Group blocks by file_nodeid (simplified grouping logic)
            files_set = set(src_block_node_ids)
            file_nodeids_list = list(files_set)

            # Initialize partitions with proper size
            cfs_blocks_partition = [[] for _ in range(len(file_nodeids_list))]
            cpu_blocks_partition = [[] for _ in range(len(file_nodeids_list))]

            # Create mapping from file_nodeid to partition index
            file2fid_dict = {file_nodeid: fid for fid, file_nodeid in enumerate(file_nodeids_list)}
            #因为每个flexkv的文件数量是相同的，所以total_file_num是相同的，后面用全局block_id计算block_id_in_file时，需要除以total_file_num
            total_file_num = len(self.file_nodeid_list)
            for i in range(len(remote_block_id_list)):
                file_nodeid = src_block_node_ids[i]
                fid = file2fid_dict[file_nodeid]

                # Calculate block_id_in_file using the same logic as C++
                # This should match the C++ implementation in pcfs.cpp
                block_id_in_file = int(
                    ((remote_block_id_list[i] / self.round_robin) / total_file_num)
                    * self.round_robin
                    + (remote_block_id_list[i] % self.round_robin)
                )

                cfs_blocks_partition[fid].append(block_id_in_file)
                cpu_blocks_partition[fid].append(cpu_block_id_list[i].item())

            # Use the new shared transfer function
            shared_transfer_kv_blocks_remote_read(
                file_nodeids_list,
                cfs_blocks_partition,
                cpu_blocks_partition,
                layer_id_list,
                self.cpu_layer_ptrs[0].item(),
                self.cpu_layer_stride_in_bytes,
                self.cpu_kv_stride_in_bytes,
                self.remote_layer_stride_in_bytes_per_file,
                self.remote_block_stride_in_bytes,
                self.remote_kv_stride_in_bytes_per_file,
                self.chunk_size_in_bytes,
                self.num_layers,
                self.kv_dim,
                num_threads_per_file=32,
            )
        else:
            transfer_kv_blocks_remote(
                self.file_nodeid_list,
                layer_id_list,
                self.cpu_layer_ptrs[0].item(),
                remote_block_id_list,
                cpu_block_id_list,
                self.cpu_layer_stride_in_bytes,
                self.cpu_kv_stride_in_bytes,
                self.remote_layer_stride_in_bytes_per_file,
                self.remote_block_stride_in_bytes,
                self.remote_kv_stride_in_bytes_per_file,
                self.chunk_size_in_bytes,
                self.num_layers,
                (transfer_type == TransferType.REMOTE2H),
                PartitionBlockType.SEQUENTIAL.value,
                self.round_robin,
                self.num_remote_blocks_per_file,
                False,
                32,
                self.kv_dim,
            )

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op, pinned=False)

        start_time = time.time()
        self._transfer_impl(
            src_block_ids,
            dst_block_ids,
            transfer_op.transfer_type,
            src_block_node_ids=transfer_op.src_block_node_ids,
        )
        end_time = time.time()
        transfer_size = self.chunk_size_in_bytes * self.num_layers * transfer_op.valid_block_num * self.kv_dim

        self._log_transfer_performance(
            transfer_op,
            transfer_size,
            start_time,
            end_time,
        )

class GDSTransferWorker(TransferWorkerBase):
    def __init__(
        self,
        worker_id: int,
        transfer_conn: Connection,
        finished_ops_queue: MPQueue,
        op_buffer_tensor: torch.Tensor,
        gpu_blocks: List[TensorSharedHandle],
        ssd_files: Dict[int, List[str]],
        num_blocks_per_file: int,
        gpu_kv_layout: KVCacheLayout,
        ssd_kv_layout: KVCacheLayout,
        dtype: torch.dtype,
        gpu_device_id: int = 0,
        layer_groups: Optional[List[LayerGroupSpec]] = None,
        gpu_blocks_per_group: Optional[List[List[TensorSharedHandle]]] = None,
        gpu_layouts_per_group: Optional[List[KVCacheLayout]] = None,
    ) -> None:
        """
        Initialize GDS Transfer Worker
        """
        # Initialize base class first
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)

        self._ensure_cuda_device(gpu_device_id)
        self._pin_op_buffer()
        self.gpu_blocks = self._import_tensor_handles(gpu_blocks)
        self.gpu_blocks_ptrs = self._get_layer_ptrs(self.gpu_blocks)
        self.gpu_layer_ptrs = self.gpu_blocks_ptrs
        self.num_blocks_per_file = num_blocks_per_file
        self.num_files = sum(len(file_list) for file_list in ssd_files.values())

        # Use same round_robin as SSD transfer to ensure consistent block mapping
        self.round_robin = 1
        # Create GDSManager from file paths in this worker process
        self.gds_manager = c_ext.GDSManager(
            ssd_files,
            len(ssd_files),
            self.round_robin
        )

        if not self.gds_manager.is_ready():
            raise RuntimeError(f"Failed to initialize GDS Manager in worker {worker_id}: "
                               f"{self.gds_manager.get_last_error()}")

        self.dtype = dtype
        self.kv_dim = gpu_kv_layout.kv_dim
        self.num_kv_heads = gpu_kv_layout.num_kv_heads
        self.has_multi_group = layer_groups is not None

        # Layout information
        self.num_layers = gpu_kv_layout.num_layer

        if self.has_multi_group:
            self._init_multi_group_gds(
                gpu_kv_layout, ssd_kv_layout, layer_groups,
                gpu_blocks_per_group, gpu_layouts_per_group)
        else:
            gpu_kv_layout_per_layer = gpu_kv_layout.div_layer(self.num_layers)
            ssd_kv_layout_per_file = ssd_kv_layout.div_block(self.num_files, padding=True)

            # GPU layout calculations — compute strides from actual tensor to handle
            # different attention backend layouts (flash_attn vs triton/flashinfer).
            self.chunk_size_in_bytes = gpu_kv_layout_per_layer.get_chunk_size() * self.dtype.itemsize
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim
            gpu_strides = self._get_gpu_strides_from_tensor(
                self.gpu_blocks[0], gpu_kv_layout.tokens_per_block,
                self.dtype.itemsize, self.kv_dim,
            ) if len(self.gpu_blocks) > 1 else None
            if gpu_strides is not None:
                self.gpu_kv_stride_in_bytes = gpu_strides[0]
                self.gpu_block_stride_in_bytes = gpu_strides[1]
                self.gpu_layer_stride_in_bytes = gpu_strides[2]
            else:
                self.gpu_kv_stride_in_bytes = gpu_kv_layout.get_kv_stride() * self.dtype.itemsize
                self.gpu_block_stride_in_bytes = gpu_kv_layout.get_block_stride() * self.dtype.itemsize
                self.gpu_layer_stride_in_bytes = gpu_kv_layout.get_layer_stride() * self.dtype.itemsize

            # SSD layout calculations
            self.ssd_layer_stride_in_bytes = ssd_kv_layout_per_file.get_layer_stride() * self.dtype.itemsize
            self.ssd_kv_stride_in_bytes = ssd_kv_layout_per_file.get_kv_stride() * self.dtype.itemsize
            self.ssd_block_stride_in_bytes = ssd_kv_layout_per_file.get_block_stride() * self.dtype.itemsize

        if len(self.gpu_blocks) == 1:
            self.gpu_block_type_ = 1  # TRTLLM
        elif len(self.gpu_blocks) == self.num_layers:
            self.gpu_block_type_ = 0  # VLLM
        elif len(self.gpu_blocks) == self.num_layers * 2:
            self.gpu_block_type_ = 2  # SGLANG
        else:
            raise ValueError(f"Invalid GPU block type: {len(self.gpu_blocks)}")

        # Set GPU device and create stream
        self.gpu_device_id = gpu_device_id
        self.transfer_stream = torch.cuda.Stream()

    def _init_multi_group_gds(
        self,
        gpu_kv_layout: KVCacheLayout,
        ssd_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
        gpu_blocks_per_group: Optional[List[List[TensorSharedHandle]]],
        gpu_layouts_per_group: Optional[List[KVCacheLayout]],
    ) -> None:
        """Initialize per-group GDS transfer parameters.

        SSD buffer is byte-flat (uint8) in multi-group mode; per-group strides
        use g.dtype.itemsize so groups with different element sizes (e.g.
        bf16 main + uint8 indexer) interleave correctly within a block.
        """
        kv_dim = self.kv_dim
        tpb = ssd_kv_layout.tokens_per_block

        # Multi-group BLOCKFIRST: get_block_stride() returns bytes_per_block
        # directly (already accounts for tp_size and per-group dtype sizes).
        self.ssd_block_stride_in_bytes = ssd_kv_layout.get_block_stride()

        self.group_gds_params: list = []
        # Keep imported CUDA-IPC tensors alive: _get_layer_ptrs() records only
        # raw data_ptr()s below, so dropping the tensors would free the IPC
        # mapping and dangle the stored pointers.
        self._multi_group_gpu_blocks_keepalive: list = []
        ssd_offset_bytes = 0

        for gi, g in enumerate(layer_groups):
            # Per-group dtype: indexer uses uint8 even when main KV is bf16/fp16.
            dtype_size_g = g.dtype.itemsize
            # Compressed groups: tpb_g = tpb // compress_ratio.
            tpb_g = tpb // g.compress_ratio
            chunk_elements = tpb_g * g.num_kv_heads * g.head_size
            ssd_layer_stride = kv_dim * chunk_elements * dtype_size_g
            ssd_kv_stride = chunk_elements * dtype_size_g

            # GPU strides from per-group layout — compute from actual tensor to
            # handle different attention backend layouts (flash_attn vs triton).
            if gpu_layouts_per_group is not None:
                gpu_layout = gpu_layouts_per_group[gi]
                group_gpu_blocks = self._import_tensor_handles(gpu_blocks_per_group[gi])
                gpu_strides = self._get_gpu_strides_from_tensor(
                    group_gpu_blocks[0], tpb_g, dtype_size_g, self.kv_dim,
                ) if len(group_gpu_blocks) > 1 else None
                if gpu_strides is not None:
                    gpu_kv_stride, gpu_block_stride, gpu_layer_stride = gpu_strides
                else:
                    gpu_kv_stride = gpu_layout.get_kv_stride() * dtype_size_g
                    gpu_block_stride = gpu_layout.get_block_stride() * dtype_size_g
                    gpu_layer_stride = gpu_layout.get_layer_stride() * dtype_size_g
                gpu_chunk_size = chunk_elements * dtype_size_g
            else:
                gpu_kv_stride = self.gpu_kv_stride_in_bytes
                gpu_block_stride = self.gpu_block_stride_in_bytes
                gpu_layer_stride = self.gpu_layer_stride_in_bytes
                gpu_chunk_size = chunk_elements * dtype_size_g

            # GPU pointers for this group
            if gpu_blocks_per_group is not None:
                group_gpu_blocks = self._import_tensor_handles(gpu_blocks_per_group[gi])
                self._multi_group_gpu_blocks_keepalive.append(group_gpu_blocks)
                group_gpu_ptrs = self._get_layer_ptrs(group_gpu_blocks)
            else:
                group_gpu_ptrs = self.gpu_layer_ptrs

            self.group_gds_params.append({
                'num_layers': g.num_layers,
                'gpu_ptrs': group_gpu_ptrs,
                'gpu_kv_stride': gpu_kv_stride,
                'gpu_block_stride': gpu_block_stride,
                'gpu_layer_stride': gpu_layer_stride,
                'chunk_size': gpu_chunk_size,
                'ssd_layer_stride': ssd_layer_stride,
                'ssd_kv_stride': ssd_kv_stride,
                'ssd_copy_offset': ssd_offset_bytes,
            })

            ssd_offset_bytes += g.num_layers * kv_dim * chunk_elements * dtype_size_g

        flexkv_logger.info(
            f"GDSTransferWorker multi-group initialized: {len(layer_groups)} groups, "
            f"ssd_block_stride={self.ssd_block_stride_in_bytes} bytes"
        )

    def _transfer_impl(
        self,
        src_block_ids: torch.Tensor,
        dst_block_ids: torch.Tensor,
        transfer_type: TransferType,
        **kwargs: Any,
    ) -> None:
        """Implement actual transfer between GPU and SSD"""
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        # SSD uses DISK2D/D2DISK transfer types (same as traditional SSD I/O)
        if transfer_type == TransferType.DISK2D:
            ssd_block_id_list = src_block_ids
            gpu_block_id_list = dst_block_ids
        elif transfer_type == TransferType.D2DISK:
            gpu_block_id_list = src_block_ids
            ssd_block_id_list = dst_block_ids
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for GDSTransferWorker. "
                             f"Expected DISK2D or D2DISK.")

        if len(ssd_block_id_list) == 0:
            return

        is_read = (transfer_type == TransferType.DISK2D)

        try:
            if self.has_multi_group:
                for gp in self.group_gds_params:
                    g_gpu = gpu_block_id_list
                    g_ssd = ssd_block_id_list

                    layer_id_list = torch.arange(0, gp['num_layers'], dtype=torch.int32)
                    transfer_kv_blocks_gds(
                        self.gds_manager,
                        layer_id_list,
                        gp['gpu_ptrs'],
                        g_ssd,
                        g_gpu,
                        gp['gpu_kv_stride'],
                        gp['gpu_block_stride'],
                        gp['gpu_layer_stride'],
                        gp['ssd_layer_stride'],
                        self.ssd_block_stride_in_bytes,
                        gp['ssd_kv_stride'],
                        gp['chunk_size'],
                        gp['ssd_copy_offset'],
                        self.num_blocks_per_file,
                        gp['num_layers'],
                        is_read,
                        False,
                        self.kv_dim,
                        self.gpu_block_type_,
                        self.gpu_device_id,
                    )
            else:
                # Uniform: whole-model transfer
                layer_id_list = torch.arange(0, self.num_layers, dtype=torch.int32)
                transfer_kv_blocks_gds(
                    self.gds_manager,
                    layer_id_list,
                    self.gpu_layer_ptrs,
                    ssd_block_id_list,
                    gpu_block_id_list,
                    self.gpu_kv_stride_in_bytes,
                    self.gpu_block_stride_in_bytes,
                    self.gpu_layer_stride_in_bytes,
                    self.ssd_layer_stride_in_bytes,
                    self.ssd_block_stride_in_bytes,
                    self.ssd_kv_stride_in_bytes,
                    self.chunk_size_in_bytes,
                    0,
                    self.num_blocks_per_file,
                    self.num_layers,
                    is_read,
                    False,
                    self.kv_dim,
                    self.gpu_block_type_,
                    self.gpu_device_id,
                )

        except Exception as e:
            flexkv_logger.error(f"GDS transfer failed: {e}")
            raise RuntimeError(f"Failed to transfer KV blocks: {e}") from e

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        """Launch a GDS transfer operation"""
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op)

        with torch.cuda.stream(self.transfer_stream):
            start_time = time.time()
            self._transfer_impl(
                src_block_ids,
                dst_block_ids,
                transfer_op.transfer_type,
            )
            end_time = time.time()

            if self.has_multi_group:
                transfer_size = 0
                for gp in self.group_gds_params:
                    transfer_size += gp['chunk_size'] * gp['num_layers'] * transfer_op.valid_block_num * self.kv_dim
            else:
                transfer_size = self.chunk_size_in_bytes * self.num_layers * transfer_op.valid_block_num * self.kv_dim

            self._log_transfer_performance(
                transfer_op,
                transfer_size,
                start_time,
                end_time,
            )
        return True


class tpGDSTransferWorker(TransferWorkerBase):
    def __init__(
        self,
        worker_id: int,
        transfer_conn: Connection,
        finished_ops_queue: MPQueue,
        op_buffer_tensor: torch.Tensor,
        gpu_blocks: List[List[TensorSharedHandle]],
        ssd_files: Dict[int, List[str]],
        num_blocks_per_file: int,
        gpu_kv_layouts: List[KVCacheLayout],
        ssd_kv_layout: KVCacheLayout,
        dtype: torch.dtype,
        tp_group_size: int,
        layer_groups: Optional[List[LayerGroupSpec]] = None,
        gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]] = None,
        gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]] = None,
    ) -> None:
        """
        Initialize TP GDS Transfer Worker

        Args:
            worker_id: Worker ID
            transfer_queue: Queue for incoming transfer operations
            finished_ops_queue: Queue for completed operations
            gpu_blocks: List of GPU memory block handles for each GPU in TP group
            ssd_files: Dict of SSD file paths
            num_blocks_per_file: Number of blocks per file
            gpu_kv_layouts: Layout of GPU KV cache
            ssd_kv_layout: Layout of SSD KV cache
            dtype: Data type
            tp_group_size: Effective tp-group size on this node
                (``effective_tp_size_per_node`` =
                ``tp_size_per_node × cp_size_per_node``).
            layer_groups: Optional per-group KV layouts for heterogeneous models
                (including DSA/NSA indexer-as-group).
        """
        # Initialize base class first
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)

        assert len(gpu_blocks) == tp_group_size
        if gpu_blocks and gpu_blocks[0]:
            self._ensure_cuda_device(gpu_blocks[0][0].device)
        self._pin_op_buffer()
        # Handle tensor import for multi-process case — set_device per GPU first.
        imported_gpu_blocks = []
        for handles_in_one_gpu in gpu_blocks:
            imported_gpu_blocks.append(self._import_tensor_handles(handles_in_one_gpu))
        self.gpu_blocks = imported_gpu_blocks
        self.num_blocks_per_file = num_blocks_per_file
        self.num_files = sum(len(file_list) for file_list in ssd_files.values())

        self.dtype = dtype
        self.kv_dim = gpu_kv_layouts[0].kv_dim
        self.num_kv_heads = gpu_kv_layouts[0].num_kv_heads
        self.num_gpus = len(self.gpu_blocks)
        self.tp_group_size = tp_group_size
        self.has_multi_group = layer_groups is not None

        # Layout information
        self.num_layers = gpu_kv_layouts[0].num_layer

        if self.has_multi_group:
            self._init_tp_multi_group_gds(
                gpu_kv_layouts, ssd_kv_layout, layer_groups,
                gpu_blocks_per_group, gpu_layouts_per_group,
                ssd_files)
        else:
            ssd_kv_layout_per_file = ssd_kv_layout.div_block(self.num_files, padding=True)
            self.ssd_chunk_size_in_bytes = ssd_kv_layout_per_file.get_chunk_size() * self.dtype.itemsize
            self.chunk_size_in_bytes = self.ssd_chunk_size_in_bytes
            self.ssd_block_stride_in_bytes = ssd_kv_layout_per_file.get_block_stride() * self.dtype.itemsize
            # Bytes per KV block (all layers); used by transfer tracing for bw.
            self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim
            if self.num_kv_heads > 1:
                ssd_kv_layout_per_file = ssd_kv_layout_per_file.div_head(self.tp_group_size)

            # GPU layout calculations — compute strides from actual tensor to handle
            # different attention backend layouts (flash_attn vs triton/flashinfer).
            dtype_sz = self.dtype.itemsize
            tpb = gpu_kv_layouts[0].tokens_per_block
            self.gpu_chunk_sizes_in_bytes = []
            self.gpu_kv_strides_in_bytes = []
            self.gpu_block_strides_in_bytes = []
            self.gpu_layer_strides_in_bytes = []
            for i, gpu_kv_layout in enumerate(gpu_kv_layouts):
                gpu_strides = self._get_gpu_strides_from_tensor(
                    self.gpu_blocks[i][0], tpb, dtype_sz, self.kv_dim,
                ) if len(self.gpu_blocks[i]) > 1 else None
                if gpu_strides is not None:
                    kv_s, blk_s, layer_s = gpu_strides
                else:
                    kv_s = gpu_kv_layout.get_kv_stride() * dtype_sz
                    blk_s = gpu_kv_layout.get_block_stride() * dtype_sz
                    layer_s = gpu_kv_layout.get_layer_stride() * dtype_sz
                self.gpu_chunk_sizes_in_bytes.append(gpu_kv_layout.get_chunk_size() * dtype_sz)
                self.gpu_kv_strides_in_bytes.append(kv_s)
                self.gpu_block_strides_in_bytes.append(blk_s)
                self.gpu_layer_strides_in_bytes.append(layer_s)

            # SSD layout calculations
            self.ssd_layer_stride_in_bytes = ssd_kv_layout_per_file.get_layer_stride() * self.dtype.itemsize
            self.ssd_kv_stride_in_bytes = ssd_kv_layout_per_file.get_kv_stride() * self.dtype.itemsize
            self.ssd_tp_stride_in_bytes = (self.ssd_block_stride_in_bytes // self.tp_group_size
                                           if self.num_kv_heads > 1 else self.ssd_block_stride_in_bytes)

            # Resolve pointers in Python
            gpu_block_ptrs_flat = [
                self.gpu_blocks[i][j].data_ptr()
                for i in range(self.num_gpus)
                for j in range(len(self.gpu_blocks[i]))
            ]
            gpu_device_ids = [self.gpu_blocks[i][0].device.index for i in range(self.num_gpus)]
            num_tensors_per_gpu = len(self.gpu_blocks[0])

            # Create TP GDS Transfer Thread Group
            self.tp_gds_transfer_thread_group = TPGDSTransferThreadGroup(
                self.num_gpus,
                gpu_block_ptrs_flat,
                num_tensors_per_gpu,
                ssd_files,
                self.num_layers,
                self.gpu_kv_strides_in_bytes,
                self.gpu_block_strides_in_bytes,
                self.gpu_layer_strides_in_bytes,
                self.gpu_chunk_sizes_in_bytes,
                gpu_device_ids,
            )

    def _init_tp_multi_group_gds(
        self,
        gpu_kv_layouts: List[KVCacheLayout],
        ssd_kv_layout: KVCacheLayout,
        layer_groups: List[LayerGroupSpec],
        gpu_blocks_per_group: Optional[List[List[List[TensorSharedHandle]]]],
        gpu_layouts_per_group: Optional[List[List[KVCacheLayout]]],
        ssd_files: Dict[int, List[str]],
    ) -> None:
        """Initialize per-group TPGDSTransferThreadGroup instances.

        SSD buffer is byte-flat (uint8) in multi-group mode; per-group strides
        use g.dtype.itemsize so groups with different element sizes (e.g.
        bf16 main + uint8 indexer) interleave correctly within a block.
        """
        kv_dim = self.kv_dim
        tpb = ssd_kv_layout.tokens_per_block

        # Multi-group BLOCKFIRST: get_block_stride() returns bytes_per_block
        # directly (already accounts for tp_size and per-group dtype sizes).
        self.ssd_block_stride_in_bytes = ssd_kv_layout.get_block_stride()

        self.group_tp_gds_params: list = []
        # Keep imported CUDA-IPC tensors alive: only data_ptr()s are recorded
        # below, so dropping the tensors would free the IPC mapping and dangle
        # the stored pointers.
        self._multi_group_gpu_blocks_keepalive: list = []
        ssd_offset_bytes = 0

        gpu_device_ids = [self.gpu_blocks[i][0].device.index for i in range(self.num_gpus)]

        for gi, g in enumerate(layer_groups):
            # Per-group dtype: indexer uses uint8 even when main KV is bf16/fp16.
            dtype_size_g = g.dtype.itemsize
            # Compressed groups: tpb_g = tpb // compress_ratio.
            tpb_g = tpb // g.compress_ratio
            chunk_elements = tpb_g * g.num_kv_heads * g.head_size
            ssd_layer_stride = kv_dim * chunk_elements * dtype_size_g
            ssd_kv_stride = chunk_elements * dtype_size_g
            # TP stride for SSD: partition the block across TP ranks
            ssd_tp_stride = self.ssd_block_stride_in_bytes // self.tp_group_size if self.num_kv_heads > 1 \
                else self.ssd_block_stride_in_bytes

            # Per-group GPU strides and pointers
            if gpu_blocks_per_group is not None and gpu_layouts_per_group is not None:
                gpu_kv_strides = []
                gpu_block_strides = []
                gpu_layer_strides = []
                gpu_chunk_sizes = []
                gpu_ptrs_flat = []
                num_tensors = None

                for gpu_idx in range(self.num_gpus):
                    grp_layout = gpu_layouts_per_group[gi][gpu_idx]
                    grp_handles = gpu_blocks_per_group[gi][gpu_idx]
                    grp_tensors = [h.get_tensor() for h in grp_handles]
                    self._multi_group_gpu_blocks_keepalive.append(grp_tensors)

                    gpu_strides = self._get_gpu_strides_from_tensor(
                        grp_tensors[0], tpb_g, dtype_size_g, self.kv_dim,
                    ) if len(grp_tensors) > 1 else None
                    if gpu_strides is not None:
                        kv_s, blk_s, layer_s = gpu_strides
                    else:
                        kv_s = grp_layout.get_kv_stride() * dtype_size_g
                        blk_s = grp_layout.get_block_stride() * dtype_size_g
                        layer_s = grp_layout.get_layer_stride() * dtype_size_g
                    gpu_kv_strides.append(kv_s)
                    gpu_block_strides.append(blk_s)
                    gpu_layer_strides.append(layer_s)
                    gpu_chunk_sizes.append(chunk_elements * dtype_size_g)

                    for t in grp_tensors:
                        gpu_ptrs_flat.append(t.data_ptr())
                    if num_tensors is None:
                        num_tensors = len(grp_tensors)
            else:
                gpu_kv_strides = []
                gpu_block_strides = []
                gpu_layer_strides = []
                for i, layout in enumerate(gpu_kv_layouts):
                    gpu_strides = self._get_gpu_strides_from_tensor(
                        self.gpu_blocks[i][0], tpb_g, dtype_size_g, self.kv_dim,
                    ) if len(self.gpu_blocks[i]) > 1 else None
                    if gpu_strides is not None:
                        kv_s, blk_s, layer_s = gpu_strides
                    else:
                        kv_s = layout.get_kv_stride() * dtype_size_g
                        blk_s = layout.get_block_stride() * dtype_size_g
                        layer_s = layout.get_layer_stride() * dtype_size_g
                    gpu_kv_strides.append(kv_s)
                    gpu_block_strides.append(blk_s)
                    gpu_layer_strides.append(layer_s)
                gpu_chunk_sizes = [chunk_elements * dtype_size_g] * self.num_gpus
                gpu_ptrs_flat = [
                    self.gpu_blocks[i][j].data_ptr()
                    for i in range(self.num_gpus)
                    for j in range(len(self.gpu_blocks[i]))
                ]
                num_tensors = len(self.gpu_blocks[0])

            tp_gds_group = TPGDSTransferThreadGroup(
                self.num_gpus,
                gpu_ptrs_flat,
                num_tensors,
                ssd_files,
                g.num_layers,
                gpu_kv_strides,
                gpu_block_strides,
                gpu_layer_strides,
                gpu_chunk_sizes,
                gpu_device_ids,
            )

            self.group_tp_gds_params.append({
                'num_layers': g.num_layers,
                'tp_gds_group': tp_gds_group,
                'ssd_layer_stride': ssd_layer_stride,
                'ssd_kv_stride': ssd_kv_stride,
                'ssd_tp_stride': ssd_tp_stride,
                'ssd_copy_offset': ssd_offset_bytes,
            })

            ssd_offset_bytes += g.num_layers * kv_dim * chunk_elements * dtype_size_g

        flexkv_logger.info(
            f"tpGDSTransferWorker multi-group initialized: {len(layer_groups)} groups, "
            f"ssd_block_stride={self.ssd_block_stride_in_bytes} bytes"
        )

    def _transfer_impl(self,
                       src_block_ids: torch.Tensor,
                       dst_block_ids: torch.Tensor,
                       transfer_type: TransferType,
                       **kwargs: Any,
                       ) -> None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        # GDS uses DISK2D/D2DISK transfer types
        if transfer_type == TransferType.D2DISK:
            gpu_block_ids = src_block_ids
            ssd_block_ids = dst_block_ids
            is_read = False
        elif transfer_type == TransferType.DISK2D:
            gpu_block_ids = dst_block_ids
            ssd_block_ids = src_block_ids
            is_read = True
        else:
            raise ValueError(f"Invalid transfer type: {transfer_type} for tpGDSTransferWorker. "
                             f"Expected DISK2D or D2DISK.")

        gpu_block_id_list = gpu_block_ids
        ssd_block_id_list = ssd_block_ids

        assert len(gpu_block_id_list) == len(ssd_block_id_list)

        if len(gpu_block_id_list) == 0:
            return

        if self.has_multi_group:
            for gp in self.group_tp_gds_params:
                gp['tp_gds_group'].tp_group_transfer(
                    gpu_block_id_list,
                    ssd_block_id_list,
                    gp['ssd_layer_stride'],
                    gp['ssd_kv_stride'],
                    self.ssd_block_stride_in_bytes,
                    gp['ssd_tp_stride'],
                    self.num_blocks_per_file,
                    is_read,
                    0,  # layer_id always 0 for per-group
                    gp['num_layers'],
                    self.kv_dim,
                    self.num_kv_heads,
                )
        else:
            self.tp_gds_transfer_thread_group.tp_group_transfer(
                gpu_block_id_list,
                ssd_block_id_list,
                self.ssd_layer_stride_in_bytes,
                self.ssd_kv_stride_in_bytes,
                self.ssd_block_stride_in_bytes,
                self.ssd_tp_stride_in_bytes,
                self.num_blocks_per_file,
                is_read,
                0,
                self.num_layers,
                self.kv_dim,
                self.num_kv_heads,
            )

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        """Launch a TP GDS transfer operation"""
        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op)

        start_time = time.time()
        self._transfer_impl(
            src_block_ids,
            dst_block_ids,
            transfer_op.transfer_type,
        )
        end_time = time.time()

        if self.has_multi_group:
            transfer_size = 0
            for gp in self.group_tp_gds_params:
                transfer_size += gp['ssd_kv_stride'] * gp['num_layers'] * transfer_op.valid_block_num * self.kv_dim
        else:
            transfer_size = self.ssd_chunk_size_in_bytes * self.num_layers * transfer_op.valid_block_num * self.kv_dim

        self._log_transfer_performance(
            transfer_op,
            transfer_size,
            start_time,
            end_time,
        )

        return True


class NixlTransferWorker(TransferWorkerBase):
    """KV cache transfer via NIXL FILE backends: GDS_MT (GPU↔file) or POSIX / 3FS (CPU↔file).

    Both ``gpu_kv_layout`` and ``cpu_kv_layout`` are required so GPU, CPU, and SSD (per-file)
    byte strides are always defined; only the tensors needed for the chosen backend must be
    provided (``gpu_blocks`` for GDS_MT, ``cpu_blocks`` for POSIX/3FS).
    """

    def __init__(
        self,
        worker_id: int,
        transfer_conn: Connection,
        finished_ops_queue: MPQueue,
        op_buffer_tensor: torch.Tensor,
        nixl_backend: str,
        ssd_files: Dict[int, List[str]],
        num_blocks_per_file: int,
        dtype: torch.dtype,
        ssd_kv_layout: KVCacheLayout,
        gpu_kv_layout: KVCacheLayout,
        cpu_kv_layout: KVCacheLayout,
        nixl_extra_config: Optional[Dict[str, Any]] = None,
        gpu_blocks: Optional[List[TensorSharedHandle]] = None,
        cpu_blocks: Optional[torch.Tensor] = None,
        gpu_device_id: int = 0,
    ) -> None:
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)

        be = normalize_nixl_file_plugin_name(str(nixl_backend).upper())
        if be not in NIXL_GPU_FILE_BACKENDS and be not in NIXL_CPU_FILE_BACKENDS:
            raise ValueError(
                f"nixl_backend must be one of "
                f"{sorted(NIXL_GPU_FILE_BACKENDS | NIXL_CPU_FILE_BACKENDS)}, got {nixl_backend}"
            )
        if be in NIXL_GPU_FILE_BACKENDS and gpu_blocks is None:
            raise ValueError("GDS_MT requires gpu_blocks")
        if be in NIXL_CPU_FILE_BACKENDS and cpu_blocks is None:
            raise ValueError("POSIX/3FS require cpu_blocks")

        # Pin after optional GPU bind so GPU backends do not create a GPU0 context.
        if be in NIXL_GPU_FILE_BACKENDS:
            self._ensure_cuda_device(gpu_device_id)
        self._pin_op_buffer()
        if (
            gpu_kv_layout.num_layer != cpu_kv_layout.num_layer
            or gpu_kv_layout.kv_dim != cpu_kv_layout.kv_dim
            or gpu_kv_layout.num_kv_heads != cpu_kv_layout.num_kv_heads
        ):
            raise ValueError(
                "gpu_kv_layout and cpu_kv_layout must match on num_layer, "
                "kv_dim and num_kv_heads"
            )

        self.nixl_backend = be
        self.ssd_files = ssd_files
        self.num_blocks_per_file = num_blocks_per_file
        self.num_files = sum(len(fl) for fl in ssd_files.values())
        self.num_devices = len(ssd_files)
        self.num_files_per_device = len(ssd_files[0])
        self.round_robin = 1
        self.dtype = dtype

        self.num_layers = gpu_kv_layout.num_layer
        self.kv_dim = gpu_kv_layout.kv_dim
        self.num_kv_heads = gpu_kv_layout.num_kv_heads

        # SSD / file-side layout (same for every NIXL FILE backend).
        ssd_pf = ssd_kv_layout.div_block(self.num_files, padding=True)
        self.ssd_layer_stride_in_bytes = (
            ssd_pf.get_layer_stride() * self.dtype.itemsize
        )
        self.ssd_kv_stride_in_bytes = ssd_pf.get_kv_stride() * self.dtype.itemsize
        self.ssd_block_stride_in_bytes = (
            ssd_pf.get_block_stride() * self.dtype.itemsize
        )

        # GPU pool strides (per tensor layout).
        gpu_pl = gpu_kv_layout.div_layer(self.num_layers)
        self.gpu_chunk_size_in_bytes = gpu_pl.get_chunk_size() * self.dtype.itemsize
        self.gpu_kv_stride_in_bytes = (
            gpu_kv_layout.get_kv_stride() * self.dtype.itemsize
        )
        self.gpu_block_stride_in_bytes = (
            gpu_kv_layout.get_block_stride() * self.dtype.itemsize
        )
        self.gpu_layer_stride_in_bytes = (
            gpu_kv_layout.get_layer_stride() * self.dtype.itemsize
        )

        # CPU pool strides (DRAM side for POSIX / 3FS).
        self.cpu_chunk_size_in_bytes = (
            cpu_kv_layout.get_chunk_size() * self.dtype.itemsize
        )
        self.mem_block_stride_in_bytes = (
            cpu_kv_layout.get_block_stride() * self.dtype.itemsize
        )
        self.mem_kv_stride_in_bytes = (
            cpu_kv_layout.get_kv_stride() * self.dtype.itemsize
        )
        self.mem_layer_stride_in_bytes = (
            cpu_kv_layout.get_layer_stride() * self.dtype.itemsize
        )

        self._session = NixlAgentSession(be, nixl_extra_config or {})

        if be in NIXL_GPU_FILE_BACKENDS:
            self.gpu_blocks = self._import_tensor_handles(gpu_blocks)  # type: ignore[arg-type]
            if len(self.gpu_blocks) == 1:
                self.gpu_block_type_ = 1
            elif len(self.gpu_blocks) == self.num_layers:
                self.gpu_block_type_ = 0
            elif len(self.gpu_blocks) == self.num_layers * 2:
                self.gpu_block_type_ = 2
            else:
                raise ValueError(
                    f"Invalid GPU block count for NIXL: {len(self.gpu_blocks)}"
                )
            self.chunk_size_in_bytes = self.gpu_chunk_size_in_bytes
            self.gpu_device_id = gpu_device_id
            self.transfer_stream = torch.cuda.Stream()
            if not self._session.prepare_all_ssd_files(self.ssd_files):
                raise RuntimeError("NIXL: prepare_all_ssd_files failed")
            if not self._session.prepare_vram_gpu(self.gpu_blocks):
                raise RuntimeError("NIXL: prepare_vram_gpu failed")
        else:
            self.cpu_blocks = cpu_blocks  # type: ignore[assignment]
            flexkv_logger.info(
                f"NixlTransferWorker ({be}): pinning CPU pool "
                f"{cpu_blocks.numel() * cpu_blocks.element_size() / (1024 ** 3):.2f} GiB"
            )
            self._register_host_tensor(
                cpu_blocks,  # type: ignore[arg-type]
                "nixl_cpu_pool",
                align_bytes=host_register_align_bytes(cpu_kv_layout, dtype),
            )
            if cpu_kv_layout.type != ssd_kv_layout.type:
                raise ValueError(
                    "CPU and SSD KV layout types must match for NIXL FILE transfer"
                )
            self.chunk_size_in_bytes = self.cpu_chunk_size_in_bytes
            if not self._session.prepare_all_ssd_files(self.ssd_files):
                raise RuntimeError("NIXL: prepare_all_ssd_files failed")
            if not self._session.prepare_dram_cpu(self.cpu_blocks):
                raise RuntimeError("NIXL: prepare_dram_cpu failed")

        # Bytes per KV block (all layers); used by transfer tracing for bw.
        self._bytes_per_block = self.chunk_size_in_bytes * self.num_layers * self.kv_dim

    def _transfer_impl(
        self,
        src_block_ids: torch.Tensor,
        dst_block_ids: torch.Tensor,
        transfer_type: TransferType,
        layer_id: int,
        layer_granularity: int,
        **kwargs: Any,
    ) -> None:
        assert src_block_ids.dtype == torch.int64
        assert dst_block_ids.dtype == torch.int64
        assert len(src_block_ids) == len(dst_block_ids)

        if layer_id == -1:
            layer_id = 0
        if layer_granularity == -1:
            layer_granularity = self.num_layers

        if self.nixl_backend in NIXL_GPU_FILE_BACKENDS:
            if transfer_type == TransferType.DISK2D:
                ssd_block_ids, mem_block_ids = src_block_ids, dst_block_ids
                direction = "READ"
            elif transfer_type == TransferType.D2DISK:
                mem_block_ids, ssd_block_ids = src_block_ids, dst_block_ids
                direction = "WRITE"
            else:
                raise ValueError(
                    f"GDS_MT NixlTransferWorker expects DISK2D or D2DISK, got {transfer_type}"
                )
        else:
            if transfer_type == TransferType.DISK2H:
                ssd_block_ids, mem_block_ids = src_block_ids, dst_block_ids
                direction = "READ"
            elif transfer_type == TransferType.H2DISK:
                mem_block_ids, ssd_block_ids = src_block_ids, dst_block_ids
                direction = "WRITE"
            else:
                raise ValueError(
                    f"POSIX/3FS NixlTransferWorker expects DISK2H or H2DISK, got {transfer_type}"
                )

        n = ssd_block_ids.numel()
        if n == 0:
            return

        kv_dim = self.kv_dim
        layer_end = layer_id + layer_granularity

        file_paths: List[str] = []
        region_offsets: List[int] = []
        region_lens: List[int] = []

        if self.nixl_backend in NIXL_GPU_FILE_BACKENDS:
            gpu_tensors: List[torch.Tensor] = []
            for i in range(n):
                ssd_b = int(ssd_block_ids[i].item())
                mem_b = int(mem_block_ids[i].item())
                path, block_in_file = file_path_for_ssd_block(
                    self.ssd_files,
                    ssd_b,
                    self.num_devices,
                    self.num_files_per_device,
                    self.round_robin,
                )
                for lid in range(layer_id, layer_end):
                    for kv in range(kv_dim):
                        sob = ssd_chunk_byte_offset_in_file(
                            lid,
                            kv,
                            block_in_file,
                            self.ssd_layer_stride_in_bytes,
                            self.ssd_kv_stride_in_bytes,
                            self.ssd_block_stride_in_bytes,
                            self.kv_dim,
                        )
                        gview = gpu_chunk_u8_view(
                            self.gpu_blocks,
                            self.gpu_block_type_,
                            self.num_layers,
                            mem_b,
                            lid,
                            kv,
                            self.gpu_kv_stride_in_bytes,
                            self.gpu_block_stride_in_bytes,
                            self.gpu_layer_stride_in_bytes,
                            self.chunk_size_in_bytes,
                            self.kv_dim,
                        )
                        gpu_tensors.append(gview)
                        file_paths.append(path)
                        region_offsets.append(sob)
                        region_lens.append(self.chunk_size_in_bytes)

            ok = self._session.xfer_vram_file(
                direction, gpu_tensors, file_paths, region_lens, region_offsets
            )
            if not ok:
                raise RuntimeError("NIXL GDS_MT transfer failed")
            torch.cuda.synchronize()
        else:
            base = self.cpu_blocks.data_ptr()
            dram_ptr_len: List[Tuple[int, int]] = []
            for i in range(n):
                ssd_b = int(ssd_block_ids[i].item())
                mem_b = int(mem_block_ids[i].item())
                path, block_in_file = file_path_for_ssd_block(
                    self.ssd_files,
                    ssd_b,
                    self.num_devices,
                    self.num_files_per_device,
                    self.round_robin,
                )
                for lid in range(layer_id, layer_end):
                    for kv in range(kv_dim):
                        cob = kv_chunk_byte_offset_in_block(
                            lid,
                            kv,
                            mem_b,
                            self.mem_layer_stride_in_bytes,
                            self.mem_kv_stride_in_bytes,
                            self.mem_block_stride_in_bytes,
                            self.kv_dim,
                        )
                        sob = ssd_chunk_byte_offset_in_file(
                            lid,
                            kv,
                            block_in_file,
                            self.ssd_layer_stride_in_bytes,
                            self.ssd_kv_stride_in_bytes,
                            self.ssd_block_stride_in_bytes,
                            self.kv_dim,
                        )
                        dram_ptr_len.append((base + cob, self.chunk_size_in_bytes))
                        file_paths.append(path)
                        region_offsets.append(sob)
                        region_lens.append(self.chunk_size_in_bytes)

            ok = self._session.xfer_dram_file(
                direction, dram_ptr_len, file_paths, region_lens, region_offsets
            )
            if not ok:
                raise RuntimeError(f"NIXL {self.nixl_backend} CPU↔file transfer failed")

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        lid = transfer_op.layer_id
        lg = transfer_op.layer_granularity
        if lid == -1:
            lid = 0
        if lg == -1:
            lg = self.num_layers

        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op)

        # GDS_MT runs NIXL VRAM xfers on a dedicated stream; POSIX/3FS are CPU-only.
        stream_ctx = (
            torch.cuda.stream(self.transfer_stream)
            if self.nixl_backend in NIXL_GPU_FILE_BACKENDS
            else contextlib.nullcontext()
        )
        with stream_ctx:
            start_time = time.time()
            self._transfer_impl(
                src_block_ids,
                dst_block_ids,
                transfer_op.transfer_type,
                lid,
                lg,
            )
            end_time = time.time()
            kv_dim = self.kv_dim
            transfer_size = (
                self.chunk_size_in_bytes * lg * transfer_op.valid_block_num * kv_dim
            )
            self._log_transfer_performance(
                transfer_op, transfer_size, start_time, end_time
            )
        return True


class PEER2CPUTransferWorker(TransferWorkerBase):
    def __init__(self,
        worker_id: int,
        transfer_conn: Connection,
        finished_ops_queue: MPQueue,
        op_buffer_tensor: torch.Tensor,
        cpu_blocks: Union[torch.Tensor, HugePageTensorHandle],
        cpu_kv_layout: KVCacheLayout,
        remote_kv_layout: KVCacheLayout,
        dtype: torch.dtype,
        cache_config: CacheConfig,
        ssd_kv_layout: KVCacheLayout = None,
        ssd_files: Dict[int, List[str]] = None,  # ssd_device_id -> file_paths
        num_blocks_per_file: int = 0,
        mooncake_config_path: str = None,
    ):
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        self._pin_op_buffer()
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        self.cpu_layer_ptrs = self._get_layer_ptrs(cpu_blocks)
        self.num_layers = cpu_kv_layout.num_layer
        self.num_cpu_blocks = cpu_kv_layout.num_block
        # For multi-group layouts, get_chunk_size() is invalid;
        # use get_block_stride() which works for both single and multi-group BLOCKFIRST.
        if getattr(cpu_kv_layout, "layer_groups", None) is not None:
            self.block_size = cpu_kv_layout.get_block_stride()
        else:
            self.block_size = cpu_kv_layout.get_chunk_size()
        self.dtype = dtype
        self.cpu_kv_layout = cpu_kv_layout
        self.remote_kv_layout = remote_kv_layout

        self.kv_dim = cpu_kv_layout.kv_dim
        self.num_kv_heads = cpu_kv_layout.num_kv_heads
        # Bytes per KV block (all layers); used by transfer tracing for bw.
        self._bytes_per_block = self.block_size * self.dtype.itemsize * self.num_layers * self.kv_dim

        self.cpu_blocks = cpu_blocks  ## shared memory
        self.cache_config = cache_config
        self.dst_buffer_ptr = self.cpu_blocks.data_ptr()

        self.mooncake_transfer_engine = None
        # self.zmq_listen_addr = ""

        self.zmq_listen_addr = (
            f"tcp://{cache_config.local_zmq_ip}:{cache_config.local_zmq_port}"
        )

        ## initialize distributed environment
        if self.cache_config.enable_kv_sharing:
            # step1: initialize the redis meta client for node info
            self.redis_meta_client = RedisMeta(
                self.cache_config.redis_host,
                self.cache_config.redis_port,
                self.cache_config.redis_password,
                self.cache_config.local_ip,
                node_ttl_seconds=getattr(self.cache_config, 'node_ttl_seconds', 0),
            )
            self.redis_meta_client.set_node_id(self.cache_config.distributed_node_id)

            # Connect nodeinfo so the listener/heartbeat threads start and
            # current_node_id_set is populated — required for is_node_active()
            # checks during P2P transfers.
            if not self.redis_meta_client.nodeinfo.connect():
                flexkv_logger.warning(
                    "PEER2CPUTransferWorker: failed to connect RedisNodeInfo listener"
                )
            else:
                self.redis_meta_client.nodeinfo.scan_active_nodes()

            # Persistent NodeMetaInfo Pool for skip redis operation when getting
            # NodeMetaInfo according to node_id
            # assuming that every flexkv progress has unique node id
            self.node_metas: Dict[int, NodeMetaInfo] = {}
            assert self.redis_meta_client is not None


            # step2: initialize mooncake transfer engine for the whole flexkv
            # NOTE: prefer explicit parameter > cache_config > env variable
            # (spawn subprocesses may lose env vars, but cache_config is pickle-serialized)
            if mooncake_config_path is None:
                mooncake_config_path = getattr(self.cache_config, 'mooncake_config_path', None)
            if mooncake_config_path is None:
                mooncake_config_path = os.environ.get("MOONCAKE_CONFIG_PATH")
            if mooncake_config_path is None:
                raise RuntimeError(
                    "MOONCAKE_CONFIG_PATH is not set. Please either pass mooncake_config_path "
                    "parameter, set cache_config.mooncake_config_path, or set the "
                    "MOONCAKE_CONFIG_PATH environment variable."
                )
            self.mooncake_config = MooncakeTransferEngineConfig.from_file(
                mooncake_config_path
            )
            self.mooncake_transfer_engine = MoonCakeTransferEngineWrapper(
                self.mooncake_config
            )
            assert (
                self.mooncake_transfer_engine is not None
            ), "PEER2CPUTransferWorker: initilaize mooncake transfer engine failed"

            # step3: register local cpu buffer to mooncake transfer engine
            total_cpu_blocks_size = (
                self.cpu_blocks.numel() * self.cpu_blocks.element_size()
            )
            regist_buffer_status = self.mooncake_transfer_engine.regist_buffer(
                self.cpu_blocks.data_ptr(), total_cpu_blocks_size
            )
            assert (
                regist_buffer_status == 0
            ), "PEER2CPUTransferWorker: regist cpu buffer to mooncake transfer engine"

        ## when enable p2p ssd, we need start a zmq server to recive the meta info from remote node,
        # and allocate a cpu buffer for ssd to cpu copy
        if self.cache_config.enable_p2p_ssd:
            assert ssd_kv_layout is not None, "Invalid ssd kv layout!"
            ## init the cpu buffer for ssd to cpu copy
            # NOTE: now we allocate 500 blocks for test
            self.tmp_cpu_buffer_layout = KVCacheLayout(
                type=self.cpu_kv_layout.type,
                num_layer=self.cpu_kv_layout.num_layer,
                num_block=self.cache_config.num_tmp_cpu_blocks,
                tokens_per_block=self.cpu_kv_layout.tokens_per_block,
                num_head=self.cpu_kv_layout.num_head,
                head_size=self.cpu_kv_layout.head_size,
                kv_dim=self.cpu_kv_layout.kv_dim,
                num_kv_heads=self.cpu_kv_layout.num_kv_heads,
                _kv_shape=self.cpu_kv_layout.kv_shape,
            )
            # Allocate the temporary SSD->CPU staging buffer.
            #
            # Two backends are supported:
            #  (a) HugePage-backed mmap (when ``cache_config.use_hugepage_tmp_buffer``
            #      is True and the kernel has huge pages reserved). We still need
            #      to pin it for CUDA via ``cudaHostRegister`` because the region
            #      is not allocated through PyTorch's pinned-memory allocator.
            #  (b) Pinned ``torch.empty`` (the original behavior, default).
            tmp_num_elements = self.tmp_cpu_buffer_layout.get_total_elements()
            self._tmp_cpu_buffer_handle = allocate_host_buffer(
                num_elements=tmp_num_elements,
                dtype=self.dtype,
                use_hugepage=self.cache_config.use_hugepage_tmp_buffer,
                hugepage_size_bytes=self.cache_config.hugepage_size_bytes,
            )
            self.tmp_cpu_buffer = self._tmp_cpu_buffer_handle.tensor

            self.mooncake_transfer_engine.regist_buffer(
                self.tmp_cpu_buffer.data_ptr(),
                self.tmp_cpu_buffer.numel() * self.tmp_cpu_buffer.element_size(),
            )

            ## start the zmq server and client
            self.zmq_server = SSDZMQServer(cache_config.local_zmq_ip, cache_config.local_zmq_port, self.ssd_handle_loop)
            self.zmq_client = SSDZMQClient(cache_config.local_zmq_ip, cache_config.local_zmq_port+1)

            ## ssd copy to temp cpu buffer related
            self.ssd_files = ssd_files
            self.num_blocks_per_file = num_blocks_per_file
            self.num_files = sum(len(file_list) for file_list in ssd_files.values())

            ssd_kv_layout_per_file = ssd_kv_layout.div_block(self.num_files, padding=True)

            self.chunk_size_in_bytes = (
                self.tmp_cpu_buffer_layout.get_chunk_size() * self.dtype.itemsize
            )
            self.block_stride_in_bytes = (
                self.tmp_cpu_buffer_layout.get_block_stride() * self.dtype.itemsize
            )
            self.cpu_kv_stride_in_bytes = (
                self.tmp_cpu_buffer_layout.get_kv_stride() * self.dtype.itemsize
            )
            self.cpu_layer_stride_in_bytes = (
                self.tmp_cpu_buffer_layout.get_layer_stride() * self.dtype.itemsize
            )
            self.ssd_kv_stride_in_bytes = (
                ssd_kv_layout_per_file.get_kv_stride() * self.dtype.itemsize
            )
            self.ssd_layer_stride_in_bytes = (
                ssd_kv_layout_per_file.get_layer_stride() * self.dtype.itemsize
            )


            self.round_robin = 1
            # initialize ssd ioctx
            try:
                self.ioctx = c_ext.SSDIOCTX(
                    ssd_files,
                    len(ssd_files),
                    GLOBAL_CONFIG_FROM_ENV.iouring_entries,
                    GLOBAL_CONFIG_FROM_ENV.iouring_flags,
                )
            except Exception as e:
                flexkv_logger.error(f"Error setting ssd ioctx: {e}\n")
                raise RuntimeError("SSD Worker init failed") from e

        ## step4: regist node info into redis server
        ## Must be done after P2P SSD init so we can register the correct
        ## ssd_buffer_base_ptr (tmp_cpu_buffer) when P2P SSD is enabled.
        if self.cache_config.enable_kv_sharing:
            ssd_buffer_ptr = (
                self.tmp_cpu_buffer.data_ptr()
                if self.cache_config.enable_p2p_ssd
                else 0
            )
            self.regist_node_meta(
                self.cpu_blocks.data_ptr(),
                ssd_buffer_ptr,
                self.zmq_listen_addr,
            )

        ## unique task id counter for remote ssd to cpu transfer task
        self.remote_ssd_task_id_counter = 0
        self.task_id_lock = threading.Lock()

    #============================ common part ========================
    def gen_task_id(self) -> int:
        """
        generate a unique task id for remote ssd to cpu transfer task
        Returns:
            int: task id
        """
        with self.task_id_lock:
            old_value = self.remote_ssd_task_id_counter
            self.remote_ssd_task_id_counter += 1
            return old_value

    def shutdown(self):
        """Best-effort cleanup; tolerant of partially-failed ``__init__``."""
        try:
            zmq_server = getattr(self, "zmq_server", None)
            if zmq_server is not None:
                zmq_server.shutdown()
            zmq_client = getattr(self, "zmq_client", None)
            if zmq_client is not None:
                zmq_client.shutdown()
            engine = getattr(self, "mooncake_transfer_engine", None)
            cpu_blocks = getattr(self, "cpu_blocks", None)
            if engine is not None and cpu_blocks is not None:
                try:
                    engine.unregist_buffer(cpu_blocks.data_ptr())
                except Exception as e:
                    flexkv_logger.warning(
                        f"PEER2CPUTransferWorker unregist cpu buffer failed: {e}"
                    )
                cache_config = getattr(self, "cache_config", None)
                if cache_config is not None and getattr(cache_config, "enable_p2p_ssd", False):
                    tmp_buf = getattr(self, "tmp_cpu_buffer", None)
                    if tmp_buf is not None:
                        try:
                            engine.unregist_buffer(tmp_buf.data_ptr())
                        except Exception as e:
                            flexkv_logger.warning(
                                f"PEER2CPUTransferWorker unregist tmp buffer failed: {e}"
                            )
                    tmp_handle = getattr(self, "_tmp_cpu_buffer_handle", None)
                    if tmp_handle is not None:
                        try:
                            tmp_handle.release()
                        except Exception as e:
                            flexkv_logger.warning(
                                f"PEER2CPUTransferWorker release tmp handle failed: {e}"
                            )
            if getattr(self, "redis_meta_client", None) is not None:
                try:
                    self.unregist_node_meta()
                except Exception as e:
                    flexkv_logger.warning(
                        f"PEER2CPUTransferWorker unregist_node_meta failed: {e}"
                    )
        except Exception as e:
            flexkv_logger.error(f"PEER2CPUTransferWorker shutdown error: {e}")
        finally:
            super().shutdown()

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> bool:
        task_info_list = self.op_parser(transfer_op)

        start_time = time.time()
        transfered_size = 0
        transfer_finished = True

        for task_info in task_info_list:
            # NOTE: here one task_info represent data transfer from one node
            ret = self._batch_transfer_impl(
                task_info,
                transfer_op.transfer_type,
            )
            if not ret:
                transfer_finished = False
                break
            transfered_size += task_info.data_size

        end_time = time.time()

        self._log_transfer_performance(
            transfer_op,
            transfered_size,
            start_time,
            end_time,
        )
        return transfer_finished

    # Timeout for a single RDMA batch transfer (seconds).
    # Prevents indefinite blocking when a remote node becomes unreachable
    # but its node:<id> TTL hasn't expired yet.
    RDMA_TRANSFER_TIMEOUT_SECONDS = 30

    def _batch_transfer_impl(self,
        task_info: RDMATaskInfo,
        transfer_type: TransferType,
        **kwargs,):
        if transfer_type == TransferType.PEERH2H:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    self.mooncake_transfer_engine.batch_transfer_sync_read,
                    task_info.peer_engine_addr, task_info.src_ptrs, task_info.dst_ptrs, task_info.data_lens
                )
                try:
                    ret = future.result(timeout=self.RDMA_TRANSFER_TIMEOUT_SECONDS)
                except concurrent.futures.TimeoutError:
                    flexkv_logger.error(
                        f"RDMA batch transfer to {task_info.peer_engine_addr} timed out "
                        f"after {self.RDMA_TRANSFER_TIMEOUT_SECONDS}s"
                    )
                    return False
            if ret != 0:
                flexkv_logger.error(f"RDMA transfer failed with error code: {ret}")
                return False
        elif transfer_type == TransferType.PEERSSD2H:
          # remote ssd to local cpu transfer by two side zmq and one side rdma write
            # step1: construct the meta info
            remote_ssd_to_cpu_meta = RemoteSSD2HMetaInfo(
                task_id=task_info.task_id,
                cpu_block_ids=task_info.dst_block_ids,
                ssd_block_ids=task_info.src_block_ids,
                peer_engine_addr=task_info.local_engine_addr,
                peer_cpu_base_ptr=self.dst_buffer_ptr,
                peer_zmq_status_addr=self.zmq_client.get_addr(),
                data_size=task_info.data_size,
            )
            #flexkv_logger.info(
            #    f"[PEERSSD2H] Sending meta: task_id={task_info.task_id}, "
            #    f"ssd_block_ids={task_info.src_block_ids}, cpu_block_ids={task_info.dst_block_ids}, "
            #    f"peer_engine_addr={task_info.local_engine_addr}, peer_zmq_addr={task_info.peer_zmq_addr}"
            #)
            ## step2: send the meta info to remote node
            if not self.zmq_client.send_meta_info(remote_ssd_to_cpu_meta, task_info.peer_zmq_addr):
                flexkv_logger.error(
                    f"Send remote ssd to cpu meta info to {task_info.peer_zmq_addr} failed"
                )
                return False

            ## step3: wait for remote node to send data transfer complete notify
            ret = self.zmq_client.wait_transfer_notify(
                task_info.peer_engine_addr, task_info.task_id
            )
            if not ret:
                flexkv_logger.error(
                    f"Wait remote ssd to cpu transfer task {task_info.task_id} "
                    f"notify from {task_info.peer_engine_addr} failed with error code: {ret}"
                )
                return False
        else:
            raise ValueError(
                f"Invalid transfer type: {transfer_type} for PEER2CPUTransferWorker"
            )
        return True

    def _transfer_impl(
        self,
        task_info: RDMATaskInfo,
        transfer_type: TransferType,
        **kwargs,
    ):
        if transfer_type == TransferType.PEERH2H:
            # remote cpu to local cpu transfer by one-side rdma read
            for i in range(len(task_info.src_ptrs)):
                ret = self.mooncake_transfer_engine.transfer_sync_read(
                    task_info.peer_engine_addr,
                    task_info.src_ptrs[i],
                    task_info.dst_ptrs[i],
                    task_info.data_lens[i],
                )
                if ret != 0:
                    flexkv_logger.error(f"transfer_sync_write failed with error code: {ret}")
                    return False
        elif transfer_type == TransferType.PEERSSD2H:
            # remote ssd to local cpu transfer by two side zmq and one side rdma write
            # step1: construct the meta info
            remote_ssd_to_cpu_meta = RemoteSSD2HMetaInfo(
                task_id=task_info.task_id,
                cpu_block_ids=task_info.dst_block_ids,
                ssd_block_ids=task_info.src_block_ids,
                peer_engine_addr=task_info.local_engine_addr,
                peer_cpu_base_ptr=self.dst_buffer_ptr,
                peer_zmq_status_addr=self.zmq_client.get_addr(),
                data_size=task_info.data_size,
            )
            flexkv_logger.info(
                f"[_transfer_impl] Sending task_id={task_info.task_id}, "
                f"ssd_block_ids={task_info.src_block_ids}, "
                f"cpu_block_ids={task_info.dst_block_ids} to {task_info.peer_zmq_addr}"
            )
            ## step2: send the meta info to remote node
            if not self.zmq_client.send_meta_info(remote_ssd_to_cpu_meta, task_info.peer_zmq_addr):
                flexkv_logger.error(
                    f"Send remote ssd to cpu meta info to {task_info.peer_zmq_addr} failed"
                )
                return False

            ## step3: wait for remote node to send data transfer complete notify
            ret = self.zmq_client.wait_transfer_notify(
                task_info.peer_engine_addr, task_info.task_id
            )
            if not ret:
                flexkv_logger.error(
                    f"Wait remote ssd to cpu transfer task {task_info.task_id} "
                    f"notify from {task_info.peer_engine_addr} failed with error code: {ret}"
                )
                return False

        else:
            raise ValueError(
                f"Invalid transfer type: {transfer_type} for PEER2CPUTransferWorker"
            )

        return True

    def op_parser(
        self, transfer_op: WorkerTransferOp
    ) -> List[RDMATaskInfo]:
        """
        parse the transfer op to a list of RDMATaskInfo
        1. group the blocks by remote node id, each segment is a list of
           continuous blocks (segment is the smallest transmission unit)
        2. using corresponding distributed op parser to parse the op and create RDMATaskInfo for each segment
        5. return the list of RDMATaskInfo
        Parameters:
            transfer_op (WorkerTransferOp): the transfer op to be parsed
        Returns:
            List[RDMATaskInfo]: the list of RDMATaskInfo
        """
        assert (
            transfer_op.transfer_type == TransferType.PEERH2H
            or transfer_op.transfer_type == TransferType.PEERSSD2H
        ), f"PEER2CPUTransferWorker only support PEERH2H or PEERSSD2H, but get {transfer_op.transfer_type}"

        src_block_ids, dst_block_ids = self.get_transfer_block_ids(transfer_op, False)

        assert len(src_block_ids) == len(dst_block_ids)

        src_block_node_ids = transfer_op.src_block_node_ids
        # Convert to plain list — the compiled utils.so (pybind11) requires list,
        # not numpy.ndarray.
        if hasattr(src_block_node_ids, 'tolist'):
            src_block_node_ids = src_block_node_ids.tolist()

        # step1: group the blocks by remote node id and remote block source type,
        # each segment is a list of continuous blocks
        #flexkv_logger.info(
        #    f"[PEER2CPUTransferWorker] src_block_ids: {src_block_ids} \n \
        #                        dst_block_ids: {dst_block_ids} \n \
        #                        src_block_node_ids: {src_block_node_ids} \n"
        #)
        task_info_list = []

        if transfer_op.transfer_type == TransferType.PEERH2H:
            groups = group_blocks_by_node_and_segment(
                src_block_ids, dst_block_ids, src_block_node_ids
            )
            task_info_list = self._dist_cpu_op_parser(groups)
        elif transfer_op.transfer_type == TransferType.PEERSSD2H:
            groups = group_blocks_by_node(
                src_block_ids, dst_block_ids, src_block_node_ids
            )
            task_info_list = self._dist_ssd_op_parser(groups)
        else:
            raise RuntimeError(
                f"Unsurpported transfer_type {transfer_op.transfer_type} in PEER2CPUTransferWorker"
            )

        return task_info_list

    #========================== distrbuted ssd related ==========================
    #========================== local behaviors
    def _dist_ssd_op_parser(self, groups: Dict[int, Dict[str, List[int]]]):
        """
        Distributed ssd op parser
        1. for each segment, get the remote ssd blocks and local cpu blocks
        2. create RDMATaskInfo for each segment
        Args:
            groups (Dict[int, Dict[str, List[int]]]): the grouped blocks

        Returns:
            task_info_list: the list of RDMATaskInfo, each task refers to one data transfer operation
        """
        ## parse ssd
        # TODO: now we only support blockwise layout, need support layerwise layout

        task_info_list = []

        for node_id, segment in groups.items():
            ##NOTE: for ssd scenario, each node will only have one set of src and dst block ids
            peer_node_info = self.get_node_meta(node_id)
            if peer_node_info is None:
                return []
            peer_zmq_addr = peer_node_info.zmq_addr
            peer_engine_addr = peer_node_info.engine_addr
            assert (
                peer_zmq_addr != ""
            ), f"Node {node_id} zmq addr not found in redis server"

            src_blocks = segment["src"]
            dst_blocks = segment["dst"]
            assert len(src_blocks) == len(dst_blocks)

            data_size = self.cpu_kv_layout.get_block_stride() * self.dtype.itemsize * len(src_blocks)
            ssd_task_id = self.gen_task_id()
            task_info_list.append(
                RDMATaskInfo(
                    ssd_task_id,
                    self.mooncake_transfer_engine.get_engine_addr(),
                    # for ssd transfer, peer engine addr refers to local mooncake engine
                    peer_engine_addr,
                    peer_zmq_addr,
                    None,
                    None,
                    src_blocks,
                    dst_blocks,
                    [], # not used in ssd transfer
                    data_size=data_size
                )
            )
        return task_info_list


    #=============================remote behaviors

    def meta_info_parser(self, recv_msg: str):
        recv_dict = json.loads(recv_msg)
        return RemoteSSD2HMetaInfo.from_dict(recv_dict)

    def ssd_handle_loop(self):
        flexkv_logger.info(
            f"Node {self.cache_config.distributed_node_id} Listening on {self.zmq_listen_addr}"
        )
        while not self.zmq_server.shutdown_event.is_set():
            recv_meta = None
            failure_msg = None
            try:
                ## step1: recv and parse the message into meta info
                try:
                    message = self.zmq_server.listen_socket.recv().decode("utf-8")
                except zmq.Again:
                    time.sleep(0.001)
                    continue
                if not message:
                    self.zmq_server.listen_socket.send(b"ERROR")
                    continue

                recv_meta = self.meta_info_parser(message)
                if not recv_meta:
                    self.zmq_server.listen_socket.send(b"ERROR")
                    flexkv_logger.warning("Can not parse RemoteSSD2HMetaInfo using recieved message")
                    continue

                flexkv_logger.info(
                    f"[ssd_handle_loop] Received task_id={recv_meta.task_id}, "
                    f"ssd_block_ids={recv_meta.ssd_block_ids}, "
                    f"cpu_block_ids={recv_meta.cpu_block_ids}"
                )

                self.zmq_server.listen_socket.send(b"OK")

                failure_msg = NotifyMsg(
                    mooncake_engine_addr=self.mooncake_transfer_engine.get_engine_addr(),
                    task_id=recv_meta.task_id,
                    status=NotifyStatus.FAIL,
                )
                success_msg = NotifyMsg(
                    mooncake_engine_addr=self.mooncake_transfer_engine.get_engine_addr(),
                    task_id=recv_meta.task_id,
                    status=NotifyStatus.SUCCESS,
                )

                # step2: ckeck the recieved info, early return if check error
                nvtx_range = nvtx.start_range(message="ssd_handle_loop. check and load_data", color="orange")
                if len(recv_meta.ssd_block_ids) == 0 or len(recv_meta.cpu_block_ids) == 0 \
                    or len(recv_meta.cpu_block_ids)!=len(recv_meta.ssd_block_ids):
                        flexkv_logger.warning(
                            "Invalid cpu_block_ids or ssd_block_ids, skipping this transfer..."
                        )
                        self.zmq_server.send_transfer_status(recv_meta.peer_zmq_status_addr, failure_msg)
                        continue

                # TODO: we need to support dynamic temp buffer or split the ssd
                # transfer request if number of ssd blocks is larger than
                # num_tmp_cpu_blocks. Now we just refuse this transfer by
                # returning a failure status.
                if len(recv_meta.ssd_block_ids)>self.cache_config.num_tmp_cpu_blocks:
                    flexkv_logger.warning(
                            f"The number of ssd_block_ids is larger than "
                            f"{self.cache_config.num_tmp_cpu_blocks}, can not do transfer now"
                        )
                    self.zmq_server.send_transfer_status(recv_meta.peer_zmq_status_addr, failure_msg)
                    continue

                ## step3: do copy data from ssd to cpu
                # NOTE: this block ids is a corresponding relationship with
                # self.tmp_cpu_buffer, for every transfer req we reuse the local cpu buffer
                local_cpu_buffer_block_ids = torch.arange(0, len(recv_meta.ssd_block_ids), dtype = torch.int64)
                local_cpu_start_idx = 0

                # seperate the blocks to get the longest continuous blocks
                groups = split_contiguous_blocks(recv_meta.ssd_block_ids, recv_meta.cpu_block_ids)

                all_copy_complete = True
                src_ptr_list = []
                dst_ptr_list = []
                data_size_list = []

                for item in groups:
                    # in this loop we do two things:
                    # 1. copy ssd data to cpu for each segment
                    # 2. calculate the start ptr of local cpu blocks and dst cpu blocks for each segment and record them
                    ssd_block_ids_per_seg = torch.tensor(item["src"], dtype=torch.int64)
                    dst_cpu_block_ids_per_seg = torch.tensor(item["dst"], dtype=torch.int64)

                    if len(ssd_block_ids_per_seg) == 0:
                        all_copy_complete = False
                        break
                    # get corresponding temp cpu block ids
                    local_cpu_buffer_block_ids_per_seg = local_cpu_buffer_block_ids[
                        local_cpu_start_idx: local_cpu_start_idx + len(ssd_block_ids_per_seg)
                    ]
                    local_cpu_start_idx += len(ssd_block_ids_per_seg)

                    layer_id_list = torch.arange(
                        0, self.num_layers, dtype=torch.int32
                    )
                    if not self.copy_ssd_data_to_dram(
                        layer_id_list, ssd_block_ids_per_seg, local_cpu_buffer_block_ids_per_seg
                    ):
                        flexkv_logger.error("Copy ssd data to dram failed!")
                        all_copy_complete = False
                        break

                    src_ptrs, src_block_size = self.get_cpu_buffer_block_start_ptr(
                        local_cpu_buffer_block_ids_per_seg,
                        self.tmp_cpu_buffer.data_ptr(),
                    )

                    dst_ptrs, dst_block_size = self.get_cpu_buffer_block_start_ptr(
                        dst_cpu_block_ids_per_seg,
                        recv_meta.peer_cpu_base_ptr,
                    )
                    assert src_block_size == dst_block_size, "Block size mismatch between src and dst"

                    for _ in range(len(src_ptrs)):
                        data_size_list.append(src_block_size * len(local_cpu_buffer_block_ids_per_seg))
                    src_ptr_list.extend(src_ptrs)
                    dst_ptr_list.extend(dst_ptrs)
                    assert len(src_ptr_list) == len(data_size_list) and len(dst_ptr_list) == len(data_size_list)

                nvtx.end_range(nvtx_range)
                nvtx_range = nvtx.start_range(message="ssd_handle_loop. write_data_back_to_peer", color="orange")
                ## step4: do rdma transfer and send notify
                if not all_copy_complete:
                    self.zmq_server.send_transfer_status(recv_meta.peer_zmq_status_addr, failure_msg)
                    continue

                if not self.write_data_back_to_peer(
                    recv_meta.peer_engine_addr, src_ptr_list, dst_ptr_list, data_size_list
                ):
                    self.zmq_server.send_transfer_status(recv_meta.peer_zmq_status_addr, failure_msg)
                    flexkv_logger.error("Failed to write data back to peer")
                    continue

                self.zmq_server.send_transfer_status(recv_meta.peer_zmq_status_addr, success_msg)
                nvtx.end_range(nvtx_range)
            except Exception as e:
                flexkv_logger.error(f"Unexpected error in ssd_handle_loop: {e}")
                # Send failure notify so the peer doesn't block waiting forever
                try:
                    if recv_meta is not None:
                        self.zmq_server.send_transfer_status(
                            recv_meta.peer_zmq_status_addr, failure_msg
                        )
                except Exception:
                    pass
                time.sleep(0.001)

    def copy_ssd_data_to_dram(
        self, layer_id_list: torch.Tensor, ssd_block_id_list: torch.Tensor, cpu_block_id_list: torch.Tensor
    ):
        assert len(ssd_block_id_list) == len(cpu_block_id_list)
        flexkv_logger.info(f"copy ssd blocks:{ssd_block_id_list} to cpu blocks: {cpu_block_id_list}" )
        try:
            transfer_kv_blocks_ssd(
                self.ioctx,
                layer_id_list,
                self.tmp_cpu_buffer.data_ptr(),  ## copy ssd data to tmp cpu buffer
                ssd_block_id_list,
                cpu_block_id_list,
                self.cpu_layer_stride_in_bytes,
                self.cpu_kv_stride_in_bytes,
                self.ssd_layer_stride_in_bytes,
                self.ssd_kv_stride_in_bytes,
                self.chunk_size_in_bytes,
                self.block_stride_in_bytes,
                True,
                self.num_blocks_per_file,
                self.round_robin,
                32,
                self.kv_dim,
                ssd_io_opt=GLOBAL_CONFIG_FROM_ENV.ssd_io_opt,
            )
        except Exception as e:
            flexkv_logger.error(f"Copy data from ssd to cpu failed: {e}")
            return False
        return True

    def write_data_back_to_peer(
        self,
        peer_address: str,
        src_ptr_list: List[int],
        dst_ptr_list: List[int],
        data_size_list: List[int]
    ):
        flexkv_logger.info(
            f"Write data back to peer from src: {src_ptr_list} to {dst_ptr_list}"
        )
        ret = self.mooncake_transfer_engine.batch_transfer_sync_write(
            peer_address, src_ptr_list, dst_ptr_list, data_size_list
        )
        return ret == 0


    #============================== distrbuted cpu related ==========================

    def _dist_cpu_op_parser(
        self,
        groups: Dict[int, List[Dict[str, List[int]]]],
    ):
        """
        Distributed cpu op parser
        1. for each segment, get the remote cpu ptrs and local cpu ptrs
        2. create RDMATaskInfo for each segment

        Inputs:
            groups (Dict[int, List[Dict[str, List[int]]]]): the grouped blocks

        Returns:
            task_info_list: the list of RDMATaskInfo, each task refers to the data transfer of one node
        """

        task_info_list = []

        for node_id, segments in groups.items():
            # step1: get the remote meta info
            src_meta = self.get_node_meta(node_id)
            if src_meta is None:
                # Skip this node's blocks instead of aborting all nodes.
                # In multi-node P2P, one dead node should not prevent fetching
                # blocks from other healthy nodes.
                flexkv_logger.warning(
                    f"[PEER2CPUTransferWorker] Skipping node {node_id}: "
                    f"meta unavailable, will skip {len(segments)} segment(s)"
                )
                continue
            peer_engine_addr = src_meta.engine_addr
            src_ptr_list = []
            dst_ptr_list = []
            data_size_list = []
            for seg in segments:
                src_blocks = seg["src"]
                dst_blocks = seg["dst"]

                # step2: calculate the src and dst block start ptrs
                src_block_start_ptrs, src_data_size_per_block = (
                    self.get_cpu_buffer_block_start_ptr(
                        src_blocks,
                        src_meta.cpu_bufer_base_ptr,  # the cpu buffer ptr on remote machine
                    )
                )


                dst_block_start_ptrs, dst_data_size_per_block = (
                    self.get_cpu_buffer_block_start_ptr(
                        dst_blocks,
                        self.dst_buffer_ptr,  # the cpu buffer ptr on local machine
                    )
                )

                assert (
                    src_data_size_per_block == dst_data_size_per_block
                ), "src and dst blocks have different layout"


                for _ in range(len(src_block_start_ptrs)):
                    data_size = src_data_size_per_block * len(src_blocks)
                    data_size_list.append(data_size)
                src_ptr_list.extend(src_block_start_ptrs)
                dst_ptr_list.extend(dst_block_start_ptrs)
                assert len(data_size_list) == len(src_ptr_list) and len(data_size_list) == len(dst_ptr_list)

            flexkv_logger.info(
                f"[PEER2CPUTransferWorker]: remote cpu op parser "
                f"src_ptr_list: {src_ptr_list}, dst_ptr_list: {dst_ptr_list} "
            )
            # step3: create RDMATaskInfo for each segment
            # NOTE: block wise layout: only one start ptr for each segment
            #       layer wise layout: multiple start ptrs for each segment,
            #       the number of start ptrs equals num_layers * kv_dim
            task_info_list.append(
                  RDMATaskInfo(
                    0,
                    "",
                    peer_engine_addr,
                    "",
                    src_ptr_list,
                    dst_ptr_list,
                    [],    # src_block_ids unused for PEERH2H (uses ptrs)
                    [],    # dst_block_ids unused for PEERH2H (uses ptrs)
                    data_size_list,
                    data_size = sum(data_size_list)
                )
            )

        return task_info_list

    #================================== utils =================================
    def get_cpu_buffer_block_start_ptr(
        self,
        cpu_blocks: List[int],
        cpu_base_ptr: int,
    ) -> Tuple[List[int], int]:
        """
        Get the cpu buffer block start ptrs for the given cpu blocks.
        We have two layout types in flexkv, layerwise and blockwise.
        1) For layerwise layout, although the cpu blocks are continuous, we need to
        calculate the start ptrs for each layer and each kv dim. So
        the number of start ptrs equals self.num_layers * kv_dim.
        2) For blockwise layout, the cpu blocks are continuous, so we only need to
        calculate the start ptr for the first block. So
        the number of start ptrs is 1.
        3) For other layout types, raise error.

        Parameters:
            cpu_blocks (List[int]): the list of cpu block ids, continuous
            cpu_base_ptr (int): the base ptr of the cpu buffer
        Returns:
            Tuple(List[int], int): the list of cpu buffer block start ptrs and
                data size per block (used for calculate total data size)
        """

        # assuming that remote cpu buffer layout is the same as local cpu buffer layout
        assert self.cpu_kv_layout.type == self.remote_kv_layout.type
        src_block_ptrs = []

        # Get the first block ID and handle different input types
        if isinstance(cpu_blocks, torch.Tensor):
            block_id_int = int(cpu_blocks[0].item())
        elif isinstance(cpu_blocks, list):
            first_elem = cpu_blocks[0]
            if isinstance(first_elem, torch.Tensor):
                block_id_int = int(first_elem.item())
            else:
                block_id_int = int(first_elem)
        else:
            raise ValueError(f"Invalid cpu_blocks type: {type(cpu_blocks)}")

        if self.cpu_kv_layout.type == KVCacheLayoutType.LAYERFIRST:
            for layer_id in range(0, self.num_layers):
                for kv_id in range(self.kv_dim):
                    element_offset = (
                        (
                            ((layer_id * self.kv_dim) + kv_id)
                            * self.cpu_kv_layout.num_block
                            + block_id_int
                        )
                        * self.cpu_kv_layout.get_block_stride()
                        * self.dtype.itemsize
                    )
                    src_block_ptrs.append(cpu_base_ptr + element_offset)

        elif self.cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST:
            block_volume = self.cpu_kv_layout.get_block_stride()
            element_offset = block_id_int * block_volume * self.dtype.itemsize
            src_block_ptrs.append(cpu_base_ptr + element_offset)
        else:
            raise ValueError(f"Invalid KVCacheLayoutType: {self.cpu_kv_layout.type}")
        data_size_per_block = self.cpu_kv_layout.get_block_stride() * self.dtype.itemsize

        return  src_block_ptrs, data_size_per_block

    ### redis client helper functions
    def regist_node_meta(
        self, cpu_buffer_base_ptr: int, ssd_buffer_base_ptr: int, zmq_addr: str
    ):
        self.redis_meta_client.regist_node_meta(
            self.redis_meta_client.get_node_id(),
            self.mooncake_transfer_engine.get_engine_addr(),
                                                zmq_addr, cpu_buffer_base_ptr, ssd_buffer_base_ptr)
        #NOTE: maybe useless
        node_meta_info = NodeMetaInfo(
            self.redis_meta_client.get_node_id(),
            self.mooncake_transfer_engine.get_engine_addr(),
            zmq_addr,
            cpu_buffer_base_ptr,
            ssd_buffer_base_ptr
        )
        self.node_metas[self.redis_meta_client.get_node_id()] = node_meta_info
        flexkv_logger.info(f"Registered node {self.redis_meta_client.get_node_id()} to Redis.")

    def unregist_node_meta(self, node_id: int = None) -> None:
        self.redis_meta_client.unregist_node_meta(self.redis_meta_client.get_node_id())
        flexkv_logger.info(f"Unregistered node {self.redis_meta_client.get_node_id()} from Redis.")

    def get_node_meta(self, node_id: int) -> Optional[NodeMetaInfo]:
        """Get the node meta info by node id.

        Before returning cached or freshly-fetched meta, we verify that the
        node is still active (its node:<id> key exists in Redis and has not
        expired).  This prevents RDMA transfers to stale addresses after a
        remote node has crashed.
        """
        # ===== Active-node validation (Scheme 4) =====
        if not self.redis_meta_client.is_node_active(node_id):
            # Node is no longer active – purge cached meta if any
            if node_id in self.node_metas:
                del self.node_metas[node_id]
                flexkv_logger.warning(
                    f"Node {node_id} is no longer active, removed cached meta."
                )
            else:
                flexkv_logger.warning(
                    f"Node {node_id} is not active, skipping meta fetch."
                )
            return None

        if node_id not in self.node_metas:
            ## fetch from redis
            node_redis_data = self.redis_meta_client.get_node_meta(node_id)
            if not node_redis_data:
                flexkv_logger.error(f"Node {node_id} meta not found in Redis.")
                return None

            node_meta = NodeMetaInfo.from_dict(node_redis_data)

            self.node_metas[node_id] = node_meta
            flexkv_logger.info(f"Fetched node {node_id} meta from Redis.")

        return self.node_metas[node_id]

def _mooncake_kv_merge_key(op, merge_kv: bool):
    """Return the transfer direction for mergeable KV ops."""
    if not merge_kv or isinstance(op, dict):
        return None
    if getattr(op, "mooncake_store_swa_block_hashes", None):
        return None
    if getattr(op, "mooncake_store_block_hashes", None) is None:
        return None
    if op.transfer_type not in (TransferType.REMOTE2H, TransferType.H2REMOTE):
        return None
    return op.transfer_type


def _append_mooncake_kv_segment(items, segment, mixed):
    if not mixed:
        items.append(segment[0] if len(segment) == 1 else segment)
        return

    def _hash_key_iter(arr):
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            return map(tuple, arr.tolist())
        return arr

    reads, writes = [], []
    write_hashes, write_sources = set(), set()
    for op in segment:
        if op.transfer_type == TransferType.REMOTE2H:
            reads.append(op)
        else:
            writes.append(op)
            write_hashes.update(_hash_key_iter(op.mooncake_store_block_hashes))
            source = getattr(op, "src_block_ids", None)
            if source is not None:
                write_sources.update(source)
    for op in reads:
        destination = getattr(op, "dst_block_ids", None)
        if (not write_hashes.isdisjoint(_hash_key_iter(op.mooncake_store_block_hashes))
                or (destination is not None and not write_sources.isdisjoint(destination))):
            begin = 0
            for end in range(1, len(segment)):
                if segment[end].transfer_type != segment[begin].transfer_type:
                    items.append(segment[begin] if end == begin + 1 else segment[begin:end])
                    begin = end
            items.append(segment[begin] if begin == len(segment) - 1 else segment[begin:])
            return
    items.append(reads[0] if len(reads) == 1 else reads)
    items.append(writes[0] if len(writes) == 1 else writes)


def iter_mooncake_transfer_items(batch_ops, merge_kv: bool = False):
    """Coalesce independent KV reads ahead of writes within each fenced segment."""
    if not merge_kv:
        return list(batch_ops)
    items = []
    segment = []
    mixed = False
    for op in batch_ops:
        key = _mooncake_kv_merge_key(op, True)
        if key is None:
            if segment:
                _append_mooncake_kv_segment(items, segment, mixed)
                segment = []
                mixed = False
            items.append(op)
        else:
            if not mixed and segment and key != segment[0].transfer_type:
                mixed = True
            segment.append(op)
    if segment:
        _append_mooncake_kv_segment(items, segment, mixed)
    return items


class MooncakeStoreTransferWorker(TransferWorkerBase):
    """Mooncake-store remote KV I/O worker (main KV and SWA pools)."""

    _is_remote_worker = True

    _put_started_at = 0.0
    _read_lane_executor = None
    _watchdog_stop = None
    _control_drain_timeout = 5.0
    _read_admission_timed_out = False

    @classmethod
    def create_worker(cls, mp_ctx, finished_ops_queue, op_buffer_tensor, *args, **kwargs):
        recoverable = isolate_remote_worker_faults()
        # Even fail-stop workers may die mid-frame. Each generation is the
        # sole writer of its channel and never holds a local worker's lock.
        completions = mp_ctx.Queue()
        put_overdue = mp_ctx.RawValue("b", False)
        init_started_at = time.monotonic()
        try:
            handle = super().create_worker(mp_ctx, completions, op_buffer_tensor, *args,
                                           _private_completions=True, _put_overdue=put_overdue,
                                           _recoverable=recoverable, **kwargs)
        except BaseException:
            completions._reader.close()
            completions.close()
            raise
        finally:
            completions._writer.close()
        handle._put_overdue = put_overdue
        handle.init_started_at = init_started_at
        handle._unsent_ops_queue = finished_ops_queue
        if recoverable:
            handle.respawn = partial(cls.create_worker, mp_ctx, finished_ops_queue,
                                     op_buffer_tensor, *args, **kwargs)
        return handle

    def _stop_with_unknown_dma(self, reason: str) -> None:
        # SystemExit on a pool thread would only stop that thread. The
        # process sentinel is the fence for *all* lanes on this worker.
        if not getattr(self, "_in_worker_process", False):
            super()._stop_with_unknown_dma(reason)
        flexkv_logger.error("Mooncake worker exiting with unknown DMA: %s", reason)
        os._exit(1)

    def _iter_transfer_items(self, batch_ops):
        merge_kv = self.pool_kind == PoolKind.KV
        if merge_kv:
            client = getattr(self, "mooncake_client", None)
            if client is not None and getattr(client, "has_peer_fault_state", lambda: False)():
                merge_kv = False
        return iter_mooncake_transfer_items(batch_ops, merge_kv=merge_kv)

    def _emit_immediate_fallback(self, item) -> None:
        transfer_start_ns = time.perf_counter_ns()
        ops = item if isinstance(item, list) else [item]
        for op in ops:
            result = remote_failure_result(
                op.transfer_op_id, op.transfer_type, op.mooncake_store_swa_block_hashes,
                op.valid_block_num,
            )
            if isinstance(result, WorkerTransferResult):
                self._emit_transfer_result(op, result, transfer_start_ns)
            else:
                self.finished_ops_queue.put(result)

    def _run_read_item_on_lane(self, item) -> None:
        try:
            if isinstance(item, list):
                self._run_merged_mooncake_kv(item)
            else:
                self._execute_single_transfer_op(item)
        except BaseException as exc:
            self._stop_with_unknown_dma(f"Mooncake read lane crashed: {exc}")
        finally:
            cond = getattr(self, "_read_lane_cond", None)
            if cond is not None:
                with cond:
                    self._inflight_read_items = max(0, self._inflight_read_items - 1)
                    self._read_admission_timed_out = False
                    cond.notify_all()
            else:
                lock = getattr(self, "_read_lane_lock", None)
                if lock is not None:
                    with lock:
                        self._inflight_read_items = max(0, self._inflight_read_items - 1)

    def _dispatch_transfer_item(self, item) -> None:
        if isinstance(item, dict) and item.get("type") == "control":
            if not self._drain_lanes(self._control_drain_timeout):
                self.transfer_conn.send(dict(type="control_ack", request_id=item["request_id"],
                                             error="Timed out draining Mooncake transfers"))
                return
            self._reply_control(item)
            return
        executor = getattr(self, "_read_lane_executor", None)
        if executor is not None:
            cond = getattr(self, "_read_lane_cond", None)
            if cond is None:
                lock = getattr(self, "_read_lane_lock", None) or threading.Lock()
                self._read_lane_lock = lock
                cond = self._read_lane_cond = threading.Condition(lock)
            max_lanes = int(getattr(self, "_read_lanes", 4) or 4)
            is_read = (
                isinstance(item, list)
                and bool(item)
                and item[0].transfer_type == TransferType.REMOTE2H
            ) or (
                not isinstance(item, (list, dict))
                and getattr(item, "transfer_type", None) == TransferType.REMOTE2H
            )
            if is_read:
                client = getattr(self, "mooncake_client", None)
                shed_now = False
                with cond:
                    deadline = None
                    while self._inflight_read_items >= max_lanes:
                        # A queued read ahead of a control/sentinel must not
                        # wait forever for a lane stuck outside the peer detector.
                        if deadline is None:
                            deadline = time.monotonic() + self._control_drain_timeout
                        remaining = deadline - time.monotonic()
                        if self._read_admission_timed_out or remaining <= 0:
                            self._read_admission_timed_out = True
                            shed_now = True
                            break
                        if client is not None and getattr(
                            client, "all_read_lanes_wedged", lambda _n: False
                        )(max_lanes):
                            shed_now = True
                            break
                        cond.wait(timeout=min(0.01, remaining))
                    if not shed_now:
                        self._inflight_read_items += 1
                if shed_now:
                    self._emit_immediate_fallback(item)
                    return
                try:
                    executor.submit(self._run_read_item_on_lane, item)
                except BaseException as exc:
                    self._stop_with_unknown_dma(f"Mooncake read lane submit failed: {exc}")
                return
        super()._dispatch_transfer_item(item)

    def _run_merged_mooncake_kv(self, ops) -> None:
        """One batch_get for several KV ops so their RDMA is not serialized."""
        transfer_start_ns = time.perf_counter_ns()
        is_read = ops[0].transfer_type == TransferType.REMOTE2H
        native_bw_bps = 0.0
        prepared = []
        pointers: List[int] = []
        sizes: List[int] = []
        keys: List[str] = []
        results: List[bool] = []
        read_errors: List[bool] = []
        try:
            for op in ops:
                cpu_ptrs, block_sizes, op_keys = self._preprocess_kv(op)
                if len(op_keys) != len(op.src_block_ids):
                    raise ValueError(
                        "Mooncake key count does not match transfer block count: "
                        f"keys={len(op_keys)}, blocks={len(op.src_block_ids)}")
                prepared.append((op, len(op_keys)))
                pointers.extend(cpu_ptrs)
                sizes.extend(block_sizes)
                keys.extend(op_keys)
            native_start_ns = time.perf_counter_ns() if is_read else 0
            raw, read_errors = self._transfer_impl(
                pointers, sizes, keys, ops[0].transfer_type)
            native_elapsed_ns = max(1, time.perf_counter_ns() - native_start_ns) if is_read else 1
            if len(raw) != len(keys):
                raise ValueError(
                    "Mooncake result count does not match transfer block count: "
                    f"results={len(raw)}, blocks={len(keys)}")
            results = [bool(item) for item in raw]
            if is_read and all(results):
                native_bw_bps = sum(sizes) * 1e9 / native_elapsed_ns
        except Exception:
            flexkv_logger.error(
                "Merged Mooncake transfer failed; reporting all blocks unsuccessful "
                f"for op_ids={[op.transfer_op_id for op in ops]}",
                exc_info=True,
            )
            results = []
            read_errors = [True] * len(keys)
        reported = set()
        total_bytes = sum(sizes)
        offset = 0
        for op, count in prepared:
            if offset + count <= len(results):
                block_results = tuple(results[offset:offset + count])
            else:
                block_results = (False,) * count
            offset += count
            self._emit_transfer_result(
                op,
                WorkerTransferResult(
                    transfer_op_id=op.transfer_op_id,
                    block_results=block_results,
                    clean_cache_miss=(
                        is_read and not all(block_results)
                        and not any(read_errors[offset - count:offset])
                    ),
                    native_bw_bps=(
                        native_bw_bps * sum(sizes[offset - count:offset]) / total_bytes
                        if total_bytes else 0.0
                    ),
                ),
                transfer_start_ns,
            )
            reported.add(id(op))
        for op in ops:
            if id(op) in reported:
                continue
            src_ids = getattr(op, "src_block_ids", None)
            block_count = (
                len(src_ids)
                if src_ids is not None
                else int(getattr(op, "valid_block_num", 0) or 0)
            )
            self._emit_transfer_result(
                op,
                WorkerTransferResult(
                    transfer_op_id=op.transfer_op_id,
                    block_results=(False,) * block_count,
                ),
                transfer_start_ns,
            )

    def __init__(
        self,
        worker_id: int,
        transfer_conn: Connection,
        finished_ops_queue: MPQueue,
        op_buffer_tensor: torch.Tensor,
        cpu_blocks: Union[List[torch.Tensor], torch.Tensor, HugePageTensorHandle],
        cpu_kv_layout: "KVCacheLayout",
        dtype: torch.dtype,
        cache_config: "CacheConfig",
        pool_kind: PoolKind = PoolKind.KV,
        override_global_segment_size: Optional[int] = None,
        read_only: bool = False,
    ) -> None:
        super().__init__(worker_id, transfer_conn, finished_ops_queue, op_buffer_tensor)
        self.pp_rank = int(getattr(cache_config, 'mooncake_store_pp_rank', 0) or 0)
        self.pp_size = int(getattr(cache_config, 'mooncake_store_pp_size', 1) or 1)
        self.node_layer_start = int(getattr(cache_config, 'mooncake_store_node_layer_start', 0) or 0)
        self.node_layer_end = int(getattr(cache_config, 'mooncake_store_node_layer_end', 0) or 0)
        self.layout_version = getattr(cache_config, "mooncake_store_layout_version", "")
        self.total_layers = int(getattr(cache_config, 'mooncake_store_total_layers', 0) or 0)
        self.pool_kind = pool_kind

        mapped_size = (
            int(cpu_blocks.aligned)
            if isinstance(cpu_blocks, HugePageTensorHandle)
            else None
        )
        cpu_blocks = materialize_worker_tensor(cpu_blocks)
        # Mooncake owns the RDMA registration and this worker only uses host
        # pointers. A second HIP registration of the same shared pool is
        # redundant and can exhaust the host mapping budget for large caches.
        flexkv_logger.info(
            "[MooncakeStoreTransferWorker] skip HIP host registration for "
            "the CPU KV pool; Mooncake owns the external MR"
        )
        self.num_layers: int = cpu_kv_layout.num_layer
        self.num_cpu_blocks: int = cpu_kv_layout.num_block
        self.dtype = dtype
        self.cpu_kv_layout = cpu_kv_layout
        assert self.cpu_kv_layout.type == KVCacheLayoutType.BLOCKFIRST
        self.kv_dim = cpu_kv_layout.kv_dim
        self.num_kv_heads = cpu_kv_layout.num_kv_heads
        self.cpu_blocks = cpu_blocks
        self.cache_config = cache_config
        self._cpu_buffer = cpu_blocks[0] if isinstance(cpu_blocks, (list, tuple)) else cpu_blocks
        # Opaque whole-block I/O: multi-group CPU layout is byte-flat
        # ([num_block, bytes_per_block]); get_chunk_size() is invalid there.
        self.block_size_bytes = self._block_size_bytes(cpu_kv_layout, dtype)
        # Bytes per KV block (all layers); used by transfer tracing for bw.
        self._bytes_per_block = self.block_size_bytes

        from concurrent.futures import ThreadPoolExecutor
        from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
        store_config = MooncakeStoreConfig.from_file(
            self.cache_config,
            override_global_segment_size=override_global_segment_size,
        )
        self.mooncake_client = (
            MooncakeStoreClient(store_config, read_only=True)
            if read_only else MooncakeStoreClient(store_config)
        )
        cfg_lanes = int(os.getenv("FLEXKV_MOONCAKE_READ_LANES", "4"))
        if cfg_lanes < 1:
            raise ValueError("FLEXKV_MOONCAKE_READ_LANES must be >= 1")
        # Only dedicated readers can overlap GETs on multiple lanes.
        read_lanes = cfg_lanes if read_only else 1
        self._read_lanes = read_lanes
        self._read_lane_lock = threading.Lock()
        self._read_lane_cond = threading.Condition(self._read_lane_lock)
        self._inflight_read_items = 0
        self._read_lane_executor = (
            ThreadPoolExecutor(
                max_workers=read_lanes, thread_name_prefix="flexkv-mc-read-lane"
            )
            if read_lanes > 1
            else None
        )
        self._control_drain_timeout = max(0.0, float(os.getenv(
            "FLEXKV_MOONCAKE_CONTROL_DRAIN_TIMEOUT_S", "5.0")))
        self._mooncake_registered_regions: List[Tuple[int, int]] = []
        regions = self._registration_regions(mapped_size)
        try:
            _register_mooncake_regions(
                self.mooncake_client, regions, self._mooncake_registered_regions,
            )
        except Exception:
            # A failed native register may also have failed its own rollback.
            # No unregister API can certify a pointer the SDK never recorded.
            self._uncertain_mooncake_registration = True
            if getattr(self, "_in_worker_process", False):
                self._stop_with_unknown_dma("Mooncake MR registration failed")
            _retained_mooncake_workers.add(self)
            raise

        if getattr(self, "_in_worker_process", False):
            self._put_timeout = 0.0 if read_only else float(os.getenv(
                "FLEXKV_MOONCAKE_PUT_TIMEOUT_S", "15.0"))
            self._put_exit_grace = max(0.0, float(os.getenv(
                "FLEXKV_MOONCAKE_PUT_WEDGED_EXIT_S", str(self._put_timeout))))
            self._get_exit = max(0.0, float(os.getenv("FLEXKV_MOONCAKE_GET_WEDGED_EXIT_S", "60.0")))
            if self._put_timeout > 0 or (self._recoverable and self._get_exit > 0):
                self._watchdog_stop = threading.Event()
                self._watchdog = Thread(target=self._watch_transfers, name="flexkv-mc-watchdog", daemon=True)
                self._watchdog.start()

    def _watch_transfers(self):
        # PUT never hands work to another thread or wakes this monitor. Read
        # the clock before sampling the lane, so a newly started call cannot
        # inherit its predecessor's elapsed time.
        interval = min([0.5] + [t / 4 for t in (self._put_timeout, self._get_exit) if t > 0])
        oldest_get_age = self.mooncake_client.oldest_active_get_age
        while not self._watchdog_stop.wait(max(0.005, interval)):
            now = time.monotonic()
            put = self._put_started_at
            if put and self._put_timeout > 0 and now - put >= self._put_timeout:
                self._put_overdue.value = True
                if self._put_started_at != put:
                    self._put_overdue.value = False
                elif self._recoverable and now - put >= self._put_timeout + self._put_exit_grace:
                    self._stop_with_unknown_dma("Mooncake PUT exceeded its exit deadline")
            if self._recoverable and self._get_exit > 0:
                oldest = oldest_get_age()
                if oldest is not None and oldest[1] >= self._get_exit:
                    # Exit the whole process to stop admission and fence SDK DMA.
                    self._stop_with_unknown_dma(
                        f"Mooncake SDK GET {oldest[0]} exceeded its exit deadline "
                        f"(active for {oldest[1]:.3f}s)")

    def _registration_regions(self, mapped_size: Optional[int]) -> List[Tuple[int, int]]:
        base_ptr = self._cpu_buffer.data_ptr()
        logical_size = self._cpu_buffer.numel() * self._cpu_buffer.element_size()
        page_align = numa.PAGE_SIZE
        if mapped_size is not None:
            hugepage_size = int(self.cache_config.hugepage_size_bytes)
            size_alignment = int(os.getenv(
                "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES", str(hugepage_size)))
            page_align = math.lcm(hugepage_size, size_alignment)

        numa_regions = numa.plan_cpu_pool_numa_regions(
            logical_size, self.block_size_bytes, page_align)
        planned = numa_regions or [(0, logical_size, -1)]
        total_mapped = logical_size if mapped_size is None else mapped_size
        regions: List[Tuple[int, int]] = []
        for i, (off, length, _) in enumerate(planned):
            region_mapped = total_mapped - off if i == len(planned) - 1 else length
            if mapped_size is None:
                regions.append((base_ptr + off, region_mapped))
            else:
                regions.extend(_split_mooncake_registration_regions(
                    base_ptr=base_ptr + off,
                    logical_size=length,
                    mapped_size=region_mapped,
                    block_size=self.block_size_bytes,
                    max_mr_size=int(self.cache_config.mooncake_max_mr_size_bytes),
                    size_alignment=size_alignment,
                    pointer_alignment=hugepage_size,
                    mr_split_policy=self.cache_config.mooncake_mr_split_policy,
                ))

        if numa_regions:
            # Mooncake picks each MR's NICs based on the first page. Read it
            # into this process's page table without modifying the shared pool.
            starts = [ptr for ptr, _ in regions]
            numa.touch_pages(starts)
            try:
                locations = numa.query_page_nodes(starts)
                flexkv_logger.info(
                    f"[MooncakeStoreTransferWorker] planned NUMA regions={numa_regions}, "
                    f"MR first-page NUMA nodes={locations}"
                )
            except OSError as e:
                flexkv_logger.warning(
                    f"[MooncakeStoreTransferWorker] cannot query MR NUMA nodes: {e}"
                )
        flexkv_logger.info(
            "[MooncakeStoreTransferWorker] registering external MRs: "
            f"logical_size={logical_size} mapped_size={total_mapped} "
            f"mr_split_policy={self.cache_config.mooncake_mr_split_policy} "
            f"regions={regions}"
        )
        return regions

    def _drain_lanes(self, timeout: float) -> bool:
        cond = getattr(self, "_read_lane_cond", None)
        if cond is None:
            return True
        with cond:
            return cond.wait_for(lambda: self._inflight_read_items == 0, timeout)

    def shutdown(self) -> None:
        """Unregister MRs only after all users have returned from the SDK."""
        if getattr(self, "_shutdown_done", False):
            return
        timeout = min(2.0, self._control_drain_timeout)
        deadline = time.monotonic() + timeout
        if self._watchdog_stop is not None:
            self._watchdog_stop.set()
            self._watchdog.join()
        drained = self._drain_lanes(timeout)
        read_executor = getattr(self, "_read_lane_executor", None)
        if read_executor is not None:
            read_executor.shutdown(wait=False)
        client = getattr(self, "mooncake_client", None)
        if drained and client is not None:
            # The client has its own SDK executor. Its drain also has to finish
            # inside the shutdown budget before we can unregister the pool.
            if getattr(self, "_sdk_drain_thread", None) is None:
                self._sdk_drained = False

                def drain_sdk():
                    try:
                        client.shutdown_get_workers()
                        self._sdk_drained = True
                    except Exception:
                        flexkv_logger.exception("Mooncake SDK shutdown failed")

                self._sdk_drain_thread = Thread(target=drain_sdk, name="flexkv-mc-drain", daemon=True)
                self._sdk_drain_thread.start()
            self._sdk_drain_thread.join(max(0.0, deadline - time.monotonic()))
            drained = self._sdk_drained
            if drained:
                self._sdk_drain_thread = None
        if not drained:
            flexkv_logger.warning("Retaining active Mooncake MRs until process exit")
            if getattr(self, "_in_worker_process", False):
                # Pool threads (including the SDK's) may be joined by Python
                # during interpreter shutdown, even after shutdown(wait=False).
                os._exit(1)
            _retained_mooncake_workers.add(self)
            return
        regions = getattr(self, "_mooncake_registered_regions", [])
        if client is not None:
            _unregister_mooncake_regions(client, regions)
        if regions or getattr(self, "_uncertain_mooncake_registration", False):
            if getattr(self, "_in_worker_process", False):
                self._stop_with_unknown_dma("Mooncake MR unregistration failed")
            _retained_mooncake_workers.add(self)
            return
        _retained_mooncake_workers.discard(self)
        super().shutdown()

    @staticmethod
    def _block_size_bytes(cpu_kv_layout: "KVCacheLayout", dtype: torch.dtype) -> int:
        """Bytes per CPU block for mooncake put/get addressing.

        Multi-group BLOCKFIRST stores ``bytes_per_block`` directly in
        ``kv_shape[1]`` (via ``get_block_stride()``) — do not multiply by
        ``dtype.itemsize``. Single-group layouts still use element count ×
        itemsize.
        """
        if cpu_kv_layout.layer_groups is not None:
            return int(cpu_kv_layout.get_block_stride())
        return int(cpu_kv_layout.get_elements_per_block() * dtype.itemsize)

    def _transfer_impl(self, cpu_ptrs, block_sizes, keys,
                       transfer_type: TransferType) -> Tuple[List[bool], List[bool]]:
        if transfer_type == TransferType.H2REMOTE:
            self._put_started_at = time.monotonic()
            try:
                put_results = self.mooncake_client.batch_put(keys, cpu_ptrs, block_sizes)
            finally:
                self._put_started_at = 0.0
                if self._watchdog_stop is not None and self._put_overdue.value:
                    self._put_overdue.value = False
            if not all(put_results):
                flexkv_logger.warning(f"Mooncake-store batch put partially failed: {put_results}")
            return put_results, [False] * len(put_results)
        elif transfer_type == TransferType.REMOTE2H:
            if hasattr(type(self.mooncake_client), "batch_get_with_status"):
                from flexkv.external.mooncake_store_utils import _is_mooncake_get_transport_error

                codes = self.mooncake_client.batch_get_with_status(keys, cpu_ptrs, block_sizes)
                get_results = [code == size for code, size in zip(codes, block_sizes, strict=True)]
                read_errors = [
                    _is_mooncake_get_transport_error(code, size)
                    for code, size in zip(codes, block_sizes, strict=True)
                ]
            elif hasattr(type(self.mooncake_client), "batch_get_with_errors"):
                get_results, transport_error = self.mooncake_client.batch_get_with_errors(
                    keys, cpu_ptrs, block_sizes)
                read_errors = [transport_error and not ok for ok in get_results]
            else:
                get_results = self.mooncake_client.batch_get(keys, cpu_ptrs, block_sizes)
                # The legacy client cannot attest that a failed block was a miss.
                read_errors = [not ok for ok in get_results]

            if is_mooncake_fault_inject_enabled():
                injected_results = inject_mooncake_fault(get_results, transfer_type)
                read_errors = [
                    error or injected != ok
                    for error, injected, ok in zip(read_errors, injected_results, get_results, strict=True)
                ]
                get_results = injected_results
                flexkv_logger.info(f"Mooncake-store batch get results after fault injection: {get_results}")

            if not all(get_results):
                flexkv_logger.warning(
                    f"Mooncake-store batch get partially failed: {get_results}")
            return get_results, read_errors
        else:
            raise ValueError(
                f"MooncakeStoreTransferWorker only supports H2REMOTE/REMOTE2H, got {transfer_type}")

    def launch_transfer(self, transfer_op: WorkerTransferOp) -> WorkerTransferResult:
        expected_blocks = len(transfer_op.src_block_ids)
        is_read = transfer_op.transfer_type == TransferType.REMOTE2H
        block_sizes: List[int] = []
        native_bw_bps = 0.0
        read_completed_cleanly = False
        start_time = time.time()
        try:
            if self.pool_kind == PoolKind.SWA:
                cpu_ptrs, block_sizes, keys = self._preprocess_swa(transfer_op)
            else:
                cpu_ptrs, block_sizes, keys = self._preprocess_kv(transfer_op)
            if len(keys) != expected_blocks:
                raise ValueError(
                    "Mooncake key count does not match transfer block count: "
                    f"keys={len(keys)}, blocks={expected_blocks}")
            native_start_ns = time.perf_counter_ns() if is_read else 0
            block_results, read_errors = self._transfer_impl(
                cpu_ptrs, block_sizes, keys, transfer_op.transfer_type)
            read_completed_cleanly = is_read and not any(read_errors)
            native_elapsed_ns = max(1, time.perf_counter_ns() - native_start_ns) if is_read else 1
            if len(block_results) != expected_blocks:
                raise ValueError(
                    "Mooncake result count does not match transfer block count: "
                    f"results={len(block_results)}, blocks={expected_blocks}")
            normalized_results = tuple(bool(result) for result in block_results)
            if is_read and all(normalized_results):
                native_bw_bps = sum(block_sizes) * 1e9 / native_elapsed_ns
        except Exception:
            # A completed failure must still reach the scheduler. Otherwise the
            # graph never completes and its reserved cache blocks remain leaked.
            flexkv_logger.error(
                "Mooncake transfer failed; reporting all blocks unsuccessful "
                f"for op_id={transfer_op.transfer_op_id}",
                exc_info=True,
            )
            normalized_results = (False,) * expected_blocks
            read_completed_cleanly = False
        end_time = time.time()
        try:
            transfer_size = sum(block_sizes)
            if all(normalized_results):
                self._log_transfer_performance(
                    transfer_op, transfer_size, start_time, end_time)
            else:
                flexkv_logger.warning(
                    "[FlexKV-IO] operation=transfer act=complete status=failed "
                    "direction=%s op_id=%d graph_id=%d successful_blocks=%d "
                    "requested_blocks=%d attempted_bytes=%d transfer_time=%.4fs",
                    transfer_op.transfer_type.value, transfer_op.transfer_op_id,
                    transfer_op.transfer_graph_id, sum(normalized_results),
                    expected_blocks, transfer_size, end_time - start_time)
        except Exception:
            flexkv_logger.error(
                "Mooncake transfer performance logging failed; reporting the "
                f"operation unsuccessful for op_id={transfer_op.transfer_op_id}",
                exc_info=True,
            )
            native_bw_bps = 0.0
            normalized_results = (False,) * expected_blocks
            read_completed_cleanly = False
        if not all(normalized_results):
            flexkv_logger.warning(
                "Mooncake transfer partially failed: "
                f"op_id={transfer_op.transfer_op_id}, "
                f"successful={sum(normalized_results)}/{len(normalized_results)}")
        return WorkerTransferResult(
            transfer_op_id=transfer_op.transfer_op_id,
            block_results=normalized_results,
            native_bw_bps=native_bw_bps,
            clean_cache_miss=read_completed_cleanly and not all(normalized_results),
        )

    def _preprocess_kv(self, transfer_op: WorkerTransferOp):
        cpu_block_ids = (
            transfer_op.dst_block_ids
            if transfer_op.transfer_type == TransferType.REMOTE2H
            else transfer_op.src_block_ids
        )
        assert transfer_op.mooncake_store_block_hashes is not None
        block_size_bytes = self.block_size_bytes
        base_ptr = self._cpu_buffer.data_ptr()
        cpu_ptrs, block_sizes, keys = [], [], []
        for i, blk_id in enumerate(cpu_block_ids):
            key = build_key(
                transfer_op.mooncake_store_block_hashes[i],
                getattr(self, "pool_kind", PoolKind.KV),
                pp_rank=self.pp_rank,
                pp_size=self.pp_size,
                node_layer_start=self.node_layer_start,
                node_layer_end=self.node_layer_end,
                total_layers=self.total_layers,
                layout_version=getattr(self, "layout_version", ""),
            )
            cpu_ptrs.append(base_ptr + int(blk_id) * block_size_bytes)
            block_sizes.append(block_size_bytes)
            keys.append(key)
        return cpu_ptrs, block_sizes, keys

    def _preprocess_swa(self, transfer_op: WorkerTransferOp):
        """Build (cpu_ptrs, sizes, keys) for the SWA mooncake lane.

        Each request contributes one (CPU slot id, tail_hash) pair; after batch
        merging, ``cpu_block_ids`` and ``mooncake_store_swa_block_hashes`` both
        hold N entries in the same order (one key per slot).
        """
        tail_hashes = transfer_op.mooncake_store_swa_block_hashes
        if tail_hashes is None:
            raise ValueError(
                "SWA mooncake transfer requires mooncake_store_swa_block_hashes")
        cpu_block_ids = (
            transfer_op.dst_block_ids
            if transfer_op.transfer_type == TransferType.REMOTE2H
            else transfer_op.src_block_ids
        )
        if len(tail_hashes) != len(cpu_block_ids):
            raise ValueError(
                "SWA mooncake transfer requires len(swa_block_hashes) == "
                f"len(cpu_block_ids): got {len(tail_hashes)} vs {len(cpu_block_ids)}")
        block_size_bytes = self.block_size_bytes
        base_ptr = self._cpu_buffer.data_ptr()
        cpu_ptrs: List[int] = []
        block_sizes: List[int] = []
        keys: List[str] = []
        for i, blk_id in enumerate(cpu_block_ids):
            cpu_ptrs.append(base_ptr + int(blk_id) * block_size_bytes)
            block_sizes.append(block_size_bytes)
            keys.append(build_key(
                str(tail_hashes[i]),
                PoolKind.SWA,
                pp_rank=self.pp_rank,
                pp_size=self.pp_size,
                node_layer_start=self.node_layer_start,
                node_layer_end=self.node_layer_end,
                total_layers=self.total_layers,
                layout_version=getattr(self, "layout_version", ""),
            ))
        return cpu_ptrs, block_sizes, keys

    def _postprocess(self, transfer_op: WorkerTransferOp) -> None:
        pass
