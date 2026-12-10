import os
from contextlib import suppress
from dataclasses import dataclass
from math import ceil
from uuid import uuid4

try:
    from flexkv.c_ext import poll_two_fds_idle as _poll_two_fds_idle
except ImportError:
    try:
        from flexkv._control_wait import poll_two_fds_idle as _poll_two_fds_idle
    except ImportError:
        _poll_two_fds_idle = None
import multiprocessing as mp
import signal
import time
import queue
import selectors
from collections import OrderedDict
from queue import Queue
from typing import Dict, Optional, List, Tuple, Any, Union
from abc import ABC, abstractmethod
from multiprocessing import Process, Pipe, Event
from sympy.assumptions.assume import true
import torch
import zmq
from flexkv.common.tracing import nvtx
import tempfile
import threading
import numpy as np
import textwrap
import subprocess
import pickle
import sys

from flexkv.common.transfer import TransferOpGraph, CompletedOp, RemoteGpuBindings, WorkerKey
from flexkv.common.config import (
    CacheConfig, LayerGroupSpec, ModelConfig,
    recompute_cache_block_counts, configure_mamba_pool, GLOBAL_CONFIG_FROM_ENV,
)
from flexkv.common.debug import flexkv_logger
from flexkv.common.numa import numa_spread_enabled, reset_inherited_numa_binding
from flexkv.common.pool import PoolId
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.transfer import DeviceType
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.storage.storage_engine import StorageEngine
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.worker_op import TransferWorkerError
from flexkv.server.utils import get_zmq_socket
from flexkv.server.request import RegistrationKey, RegisterTPClientRequest, Response


class _TransferManagerShutdownTimeout(TimeoutError):
    """A live thread still owns resources needed for shutdown."""


def _send_until_stopped(socket, message, stop_event, timeout_ms, timeout_message) -> bool:
    deadline = None
    while not stop_event.is_set():
        try:
            socket.send_pyobj(message, flags=zmq.DONTWAIT)
            return True
        except zmq.Again as exc:
            now = time.monotonic()
            if deadline is None:
                deadline = now + timeout_ms / 1000
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError(timeout_message) from exc
            stop_event.wait(min(0.01, remaining))
    return False


class TransferManager:
    GPU_CONTROL_SHUTDOWN_TIMEOUT_S = 1.0
    _gpu_control_thread_lock = threading.Lock()

    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: str):
        self.model_config = model_config
        self.cache_config = cache_config
        self.gpu_register_port = gpu_register_port
        self.instance_num = self.model_config.instance_num
        # Calculate total expected GPUs on this node across all instances
        self.expected_gpus = self.instance_num * self.model_config.gpus_per_node

        self.all_gpu_layouts: Dict[RegistrationKey, KVCacheLayout] = {}
        self.all_gpu_blocks: Dict[RegistrationKey, List[TensorSharedHandle]] = {}
        self.gpu_worker_key_mapping: Dict[RegistrationKey, WorkerKey] = {}
        self.gpu_device_id_mapping: Dict[RegistrationKey, int] = {}

        # Multi-group storage for heterogeneous KV shapes, including DSA/NSA
        # indexer-as-group. None for uniform single-shape registrations.
        self.all_gpu_layouts_per_group: Dict[
            RegistrationKey, Optional[List[KVCacheLayout]]
        ] = {}
        self.all_gpu_blocks_per_group: Dict[
            RegistrationKey, Optional[List[List[TensorSharedHandle]]]
        ] = {}

        # SWA dedicated GPU pool (channel B): independent of the main-KV pool.
        # Logical registration key -> SWA handles / layout. Populated only when
        # the client provides swa_handles (DSv4 sliding-window-attention pool).
        self.all_swa_gpu_blocks: Dict[RegistrationKey, List[TensorSharedHandle]] = {}
        self.all_swa_gpu_layouts: Dict[RegistrationKey, KVCacheLayout] = {}
        self.all_swa_gpu_layouts_per_group: Dict[
            RegistrationKey, Optional[List[KVCacheLayout]]
        ] = {}
        self.all_swa_gpu_blocks_per_group: Dict[
            RegistrationKey, Optional[List[List[TensorSharedHandle]]]
        ] = {}
        self.swa_layer_groups: Optional[List[LayerGroupSpec]] = None
        self.mamba_layer_groups: Optional[List[LayerGroupSpec]] = None
        self.all_mamba_gpu_blocks_per_group: Dict[RegistrationKey, List[List[TensorSharedHandle]]] = {}
        self.all_mamba_gpu_layouts_per_group: Dict[RegistrationKey, List[KVCacheLayout]] = {}

        self.context = zmq.Context(2)
        self.gpu_control_port = f"{gpu_register_port}_control"
        try:
            self.recv_from_client = get_zmq_socket(
                self.context, zmq.SocketType.PULL, gpu_register_port, True)
            self.gpu_control_socket = get_zmq_socket(
                self.context, zmq.SocketType.REP, self.gpu_control_port, True
            )
        except BaseException:
            self.context.destroy(linger=0)
            raise
        self._gpu_suspended = False
        self._pending_resume_registrations: Dict[
            RegistrationKey, RegisterTPClientRequest
        ] = {}
        # The REP socket above is bound unconditionally, so *every* deployment
        # mode has to service it -- an unserved REP endpoint turns a
        # suspend/resume call into a silent 120s RCVTIMEO stall on the client.
        # The subprocess and remote modes drive the socket from their I/O
        # loops. The thread mode uses a dedicated socket listener.
        self._gpu_control_shutdown = threading.Event()
        self._gpu_control_thread: Optional[threading.Thread] = None

        self.transfer_engine: Optional[TransferEngine] = None
        self.storage_engine: Optional[StorageEngine] = None
        flexkv_logger.info(f"Initialized TransferManager with config successfully, "
                           f"instance_num={self.instance_num}, expected_gpus={self.expected_gpus}")

    def _handle_gpu_blocks_registration(self, req: RegisterTPClientRequest) -> None:
        registration_key = req.registration_key

        if registration_key in self.all_gpu_blocks:
            # A duplicate (dp_client_id, intra_client_id) means the framework
            # adapter handed us the same logical identity for two different
            # workers -- typically because it never passes intra_client_id and
            # every TP rank collapses onto ...0. Registration can then never
            # reach expected_gpus, so _register_gpu_blocks_via_socket spins
            # forever printing "Still waiting for GPU registrations: k/N".
            # Say so explicitly instead of leaving an unexplained hang.
            flexkv_logger.error(
                f"GPU worker {registration_key} has already registered. "
                f"A duplicate registration key from a different worker means "
                f"registration can never complete and init will hang. Check "
                f"that the framework adapter passes a per-worker-unique "
                f"intra_client_id (registered so far: "
                f"{sorted(self.all_gpu_blocks)}).")
        else:
            expected_groups = (
                self.model_config.pp_stage_layer_groups(req.pp_rank)
                if getattr(self.model_config, "has_pp_stage_layout", False)
                else self.model_config.layer_groups
            )
            if (
                req.layer_groups is not None
                and expected_groups is not None
                and expected_groups != req.layer_groups
            ):
                # Validate before mutating any registration maps.  Compact
                # indexer groups must be identical on every TP/ordinary-CP
                # rank; a CP layer-split rank-local group is not supported.
                raise ValueError(
                    "layer groups differ across GPU registrations: "
                    f"worker={registration_key}"
                )
            mamba_cfg = getattr(getattr(self, "cache_config", None), "mamba", None)
            mamba_has_pp = mamba_cfg is not None and mamba_cfg.has_pp_stage_layout
            mamba_fields = (req.mamba_layer_groups, req.mamba_gpu_layouts, req.mamba_handles_per_group)
            if any(v is not None for v in mamba_fields):
                if not all(v is not None for v in mamba_fields):
                    raise ValueError("Mamba registration requires groups, layouts and handles together")
                if not req.mamba_layer_groups and not mamba_has_pp:
                    raise ValueError("Mamba registration requires groups, layouts and handles together")
                if not len(req.mamba_layer_groups) == len(req.mamba_gpu_layouts) == len(req.mamba_handles_per_group):
                    raise ValueError("Mamba registration group counts differ")
                if mamba_has_pp:
                    expected_mamba_groups = mamba_cfg.pp_stage_layer_groups(req.pp_rank)
                    if expected_mamba_groups != req.mamba_layer_groups:
                        raise ValueError(
                            f"Mamba layer groups differ from PP stage {req.pp_rank} layout: "
                            f"worker={registration_key}"
                        )
                elif (getattr(self, "mamba_layer_groups", None) is not None
                      and self.mamba_layer_groups != req.mamba_layer_groups):
                    raise ValueError("Mamba layer groups differ across GPU registrations")
                for group, layout, handles in zip(*mamba_fields, strict=True):
                    if (layout.tokens_per_block != 1 or layout.kv_dim != 1
                            or layout.num_layer != group.num_layers or layout.num_head != group.num_kv_heads
                            or layout.head_size != group.head_size or len(handles) != group.num_layers):
                        raise ValueError("Mamba registration must describe one physical slot per row")
            try:
                self.all_gpu_blocks[registration_key] = req.handles
                if req.mamba_layer_groups is not None:
                    self.mamba_layer_groups = (
                        list(mamba_cfg.layer_groups) if mamba_has_pp else req.mamba_layer_groups
                    )
                    if req.mamba_layer_groups:
                        self.all_mamba_gpu_blocks_per_group[registration_key] = req.mamba_handles_per_group
                        self.all_mamba_gpu_layouts_per_group[registration_key] = req.mamba_gpu_layouts
                self.all_gpu_layouts[registration_key] = req.gpu_layout
                self.gpu_device_id_mapping[registration_key] = req.device_id
                self.gpu_worker_key_mapping[registration_key] = WorkerKey(
                    dp_client_id=req.dp_client_id,
                    pp_rank=req.pp_rank,
                )
                # Store multi-group info (None when uniform single-shape registration).
                # This covers heterogeneous shapes and DSA/NSA indexer-as-group.
                self.all_gpu_layouts_per_group[registration_key] = req.gpu_layouts
                self.all_gpu_blocks_per_group[registration_key] = req.handles_per_group
                # Store SWA GPU data if present.
                if getattr(req, "swa_handles", None) is not None and req.swa_layout is not None:
                    self.all_swa_gpu_blocks[registration_key] = req.swa_handles
                    self.all_swa_gpu_layouts[registration_key] = req.swa_layout
                    self.all_swa_gpu_layouts_per_group[registration_key] = (
                        req.swa_gpu_layouts
                    )
                    self.all_swa_gpu_blocks_per_group[registration_key] = (
                        req.swa_handles_per_group
                    )
                    if req.swa_layer_groups is not None:
                        if (
                            self.cache_config.swa is not None
                            and getattr(self.cache_config.swa, "has_pp_stage_layout", False)
                        ):
                            expected_swa = self.cache_config.swa.pp_stage_layer_groups(
                                req.pp_rank
                            )
                            if expected_swa != req.swa_layer_groups:
                                raise ValueError(
                                    f"SWA layer groups differ for pp_rank={req.pp_rank}: "
                                    f"worker={registration_key}"
                                )
                            self.swa_layer_groups = self.cache_config.swa.layer_groups
                        elif self.swa_layer_groups is None:
                            self.swa_layer_groups = req.swa_layer_groups
                        elif self.swa_layer_groups != req.swa_layer_groups:
                            raise ValueError(
                                "SWA layer groups differ across GPU registrations"
                            )
                    flexkv_logger.info(
                        f"GPU worker {registration_key}: registered SWA handles "
                        f"({len(req.swa_handles)} tensors, "
                        f"groups={len(req.swa_layer_groups or [])})"
                    )
                # Propagate layer_groups to model_config (first registration wins).
                # token_size_in_bytes / num_cpu_blocks recompute downstream depends on this.
                if req.layer_groups is not None:
                    if self.model_config.layer_groups is None:
                        self.model_config.layer_groups = req.layer_groups
                        flexkv_logger.info(
                            f"Set model_config.layer_groups from GPU worker "
                            f"{registration_key}: "
                            f"{[(g.num_layers, g.num_kv_heads, g.head_size) for g in req.layer_groups]}"
                        )
            except Exception as e:
                flexkv_logger.error(
                    f"Failed to register GPU worker {registration_key}: {e}")

    def handle_gpu_control(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle synchronous sleep/wake mapping lifecycle requests."""
        if self.transfer_engine is None or self.storage_engine is None:
            raise RuntimeError("Transfer engine is not initialized")

        request_type = request.get("type")
        if request_type == "suspend_gpu":
            if not self._gpu_suspended:
                released = self.transfer_engine.suspend_gpu_mappings()
                self._gpu_suspended = True
                self._pending_resume_registrations.clear()
                flexkv_logger.info(
                    f"Suspended FlexKV GPU mappings: released={released}"
                )
            else:
                released = 0
            return {"ok": True, "released_mappings": released}

        if request_type != "resume_gpu":
            raise ValueError(f"Unknown GPU control request: {request_type}")
        if not self._gpu_suspended:
            raise RuntimeError("GPU mappings are not suspended")

        registration = request.get("registration")
        if not isinstance(registration, RegisterTPClientRequest):
            raise TypeError("resume_gpu requires RegisterTPClientRequest")
        if registration.registration_key not in self.all_gpu_blocks:
            raise KeyError(
                f"Unknown registration key {registration.registration_key}"
            )
        if (
            registration.layer_groups is not None
            or registration.handles_per_group is not None
            or registration.mamba_handles_per_group is not None
            or registration.swa_handles is not None
        ):
            raise NotImplementedError(
                "GPU hot remap currently supports uniform main KV only"
            )
        self._pending_resume_registrations[
            registration.registration_key
        ] = registration

        ready = (
            len(self._pending_resume_registrations) == self.expected_gpus
        )
        imported = 0
        if ready:
            grouped_gpu_handles = {}
            for registration_key in sorted(
                self._pending_resume_registrations
            ):
                fresh = self._pending_resume_registrations[registration_key]
                self.all_gpu_blocks[registration_key] = fresh.handles
                self.all_gpu_layouts[registration_key] = fresh.gpu_layout
                handle = self.storage_engine.get_storage_handle(
                    DeviceType.GPU, fresh.device_id
                )
                handle.data = fresh.handles
                handle.kv_layout = fresh.gpu_layout
                worker_key = self.gpu_worker_key_mapping[registration_key]
                grouped_gpu_handles.setdefault(worker_key, []).append(handle)
            imported = self.transfer_engine.resume_gpu_mappings(
                grouped_gpu_handles
            )
            self._pending_resume_registrations.clear()
            self._gpu_suspended = False
            flexkv_logger.info(
                f"Resumed FlexKV GPU mappings: imported={imported}"
            )

        return {
            "ok": True,
            "ready": ready,
            "registered": (
                self.expected_gpus if ready
                else len(self._pending_resume_registrations)
            ),
            "imported_mappings": imported,
        }

    def _gpu_control_response(self, request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self.handle_gpu_control(request)
        except Exception as exc:
            flexkv_logger.exception("GPU mapping lifecycle request failed")
            return {"ok": False, "error": str(exc)}

    def drain_gpu_control_requests(self) -> int:
        """Drain all requests after a ZeroMQ FD edge notification."""
        processed = 0
        while not self._gpu_control_shutdown.is_set():
            try:
                request = self.gpu_control_socket.recv_pyobj(zmq.NOBLOCK)
            except zmq.Again:
                break
            stopping = self._gpu_control_shutdown.is_set()
            if not stopping:
                response = self._gpu_control_response(request)
            if stopping or self._gpu_control_shutdown.is_set():
                with suppress(zmq.ZMQError):
                    self.gpu_control_socket.send_pyobj(
                        {"ok": False, "error": "GPU control listener is shutting down"}, flags=zmq.DONTWAIT,
                    )
                break
            if not _send_until_stopped(
                self.gpu_control_socket, response, self._gpu_control_shutdown, 1000,
                f"GPU control reply timed out at {self.gpu_control_port}",
            ):
                break
            processed += 1
        return processed

    def start_gpu_control_listener(self) -> None:
        """Serve the GPU control REP socket from a dedicated thread.

        Process and remote modes drain this socket in their existing loops.
        """
        with self._gpu_control_thread_lock:
            if self._gpu_control_shutdown.is_set() or self._gpu_control_thread is not None:
                return
            thread = threading.Thread(
                target=self._gpu_control_listener,
                name="flexkv-gpu-control",
                daemon=True,
            )
            thread.start()
            self._gpu_control_thread = thread

    def _gpu_control_listener(self) -> None:
        poller = zmq.Poller()
        poller.register(self.gpu_control_socket, zmq.POLLIN)
        try:
            while not self._gpu_control_shutdown.is_set():
                try:
                    # Milliseconds -- zmq.Poller, unlike socket RCVTIMEO, does
                    # not take seconds.
                    if not poller.poll(timeout=100):
                        continue
                    self.drain_gpu_control_requests()
                except (zmq.ZMQError, TimeoutError):
                    if not self._gpu_control_shutdown.is_set():
                        flexkv_logger.exception("GPU control listener stopped")
                    break
                except Exception:
                    if not self._gpu_control_shutdown.is_set():
                        flexkv_logger.exception(
                            "GPU control listener failed; retrying"
                        )
                        self._gpu_control_shutdown.wait(0.01)
        finally:
            poller.unregister(self.gpu_control_socket)

    def stop_gpu_control_listener(self) -> None:
        with self._gpu_control_thread_lock:
            self._gpu_control_shutdown.set()
            thread = self._gpu_control_thread
        if thread is None:
            return
        # An active engine control call may still be using its worker pipes.
        thread.join(timeout=self.GPU_CONTROL_SHUTDOWN_TIMEOUT_S)
        if thread.is_alive():
            message = (
                f"GPU control listener at {self.gpu_control_port} did not stop within "
                f"{self.GPU_CONTROL_SHUTDOWN_TIMEOUT_S:g}s; engine and sockets are retained"
            )
            flexkv_logger.error(message)
            raise _TransferManagerShutdownTimeout(message)
        self._gpu_control_thread = None

    def _register_gpu_blocks_via_socket(self) -> None:
        try:
            flexkv_logger.info(f"GPU tensor registration server started on port {self.gpu_register_port}, "
                               f"expected {self.expected_gpus} GPUs to register "
                               f"(instance_num={self.instance_num}, gpus_per_node={self.model_config.gpus_per_node}, "
                               f"total_gpus={self.model_config.total_gpus}, nnodes={self.model_config.nnodes})")
            timeout_s = float(os.getenv("FLEXKV_GPU_REGISTER_TIMEOUT_S", "120.0"))
            deadline = time.monotonic() + timeout_s
            next_log_time = time.monotonic() + 5.0
            poller = zmq.Poller()
            poller.register(self.recv_from_client, zmq.POLLIN)
            while len(self.all_gpu_blocks) < self.expected_gpus:
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(
                        f"GPU registration timed out after {timeout_s:g}s at {self.gpu_register_port}: "
                        f"{len(self.all_gpu_blocks)}/{self.expected_gpus} registered "
                        f"(registered_keys={sorted(self.all_gpu_blocks)})"
                    )
                wait_ms = max(1, ceil(1000 * (min(deadline, next_log_time) - now)))
                if not poller.poll(wait_ms):
                    now = time.monotonic()
                    if now >= next_log_time:
                        registered_keys = sorted(self.all_gpu_blocks.keys())
                        flexkv_logger.info(
                            f"Still waiting for GPU registrations: "
                            f"{len(self.all_gpu_blocks)}/{self.expected_gpus} registered "
                            f"(registered_keys={registered_keys}, "
                            f"port={self.gpu_register_port})")
                        next_log_time = now + 5.0
                    continue

                try:
                    # Recv from: flexkv.server.client.KVTPClient.register_to_server
                    req = self.recv_from_client.recv_pyobj(zmq.NOBLOCK)
                except zmq.Again:
                    continue

                if isinstance(req, RegisterTPClientRequest):
                    flexkv_logger.info(f"Received GPU blocks registration request: {type(req)}, "
                                       f"registration_key={req.registration_key}, "
                                       f"device_id={req.device_id}, "
                                       f"dp_client_id={req.dp_client_id}, pp_rank={req.pp_rank}")
                    self._handle_gpu_blocks_registration(req)
                    flexkv_logger.info(f"GPU worker {req.registration_key} registered successfully, "
                                       f"waiting for {self.expected_gpus - len(self.all_gpu_blocks)} GPUs to register")
                else:
                    flexkv_logger.error(f"Unrecognized RequestType in SchedulerServer: {type(req)}")

            flexkv_logger.info(f"All {self.expected_gpus} GPUs registered successfully")

        except Exception as e:
            flexkv_logger.error(f"Error in GPU registration server: {e}")
            raise

    def initialize_transfer_engine(self) -> None:
        flexkv_logger.info("Initializing TransferEngine...")
        self._register_gpu_blocks_via_socket()

        assert len(self.all_gpu_layouts) == self.expected_gpus, \
            f"Expected {self.expected_gpus} GPU layouts, got {len(self.all_gpu_layouts)}"
        assert len(self.all_gpu_blocks) == self.expected_gpus, \
            f"Expected {self.expected_gpus} GPU blocks, got {len(self.all_gpu_blocks)}"
        num_layers_per_pp_stage = next(iter(self.all_gpu_layouts.values())).num_layer

        # GPU registration can supply layer groups for frameworks that have
        # yet to size their pools. SGLang can supply finalized counts, which
        # already include the SWA split and the cross-rank minimum.
        if not self.cache_config._block_counts_finalized:
            recompute_cache_block_counts(self.model_config, self.cache_config)

        if getattr(self, "mamba_layer_groups", None) is not None:
            mamba_cfg = getattr(getattr(self, "cache_config", None), "mamba", None)
            if mamba_cfg is not None and mamba_cfg.has_pp_stage_layout:
                expected_mamba_keys = {
                    k for k, wk in self.gpu_worker_key_mapping.items()
                    if mamba_cfg.pp_stage_layer_groups(wk.pp_rank)
                }
                if set(self.all_mamba_gpu_blocks_per_group) != expected_mamba_keys:
                    raise ValueError("Every TP rank on Mamba-owning PP stages must register Mamba state")
                configure_mamba_pool(
                    self.model_config,
                    self.cache_config,
                    self.mamba_layer_groups,
                    pp_stage_group_counts=mamba_cfg.pp_stage_group_counts,
                )
            else:
                if set(self.all_mamba_gpu_blocks_per_group) != set(self.all_gpu_blocks):
                    raise ValueError("Every TP rank must register Mamba state")
                configure_mamba_pool(self.model_config, self.cache_config, self.mamba_layer_groups)
        elif getattr(self.cache_config, "enable_mamba_transfer", False):
            raise ValueError("Mamba transfer enabled but no state registered")

        self.storage_engine = StorageEngine(
            self.model_config,
            self.cache_config,
            num_layers_per_pp_stage,
            swa_layer_groups=self.swa_layer_groups,
            mamba_layer_groups=self.mamba_layer_groups,
        )

        # Logical registration identity is separate from the CUDA device ID.
        for registration_key, gpu_blocks_wrapper in self.all_gpu_blocks.items():
            device_id = self.gpu_device_id_mapping[registration_key]
            self.storage_engine.register_gpu_blocks(
                gpu_blocks_wrapper,
                self.all_gpu_layouts[registration_key],
                device_id,
                dtype=self.model_config.dtype,
            )

        # Register SWA dedicated GPU pool.
        for registration_key, swa_blocks in self.all_swa_gpu_blocks.items():
            device_id = self.gpu_device_id_mapping[registration_key]
            self.storage_engine.register_swa_gpu_blocks(
                swa_blocks,
                self.all_swa_gpu_layouts[registration_key],
                device_id,
                dtype=torch.uint8,
            )
            flexkv_logger.info(
                f"StorageEngine registered SWA GPU pool for device {device_id}"
            )

        # Group GPU handles by WorkerKey
        grouped_gpu_handles: Dict[WorkerKey, List] = {}
        # Per-group data, also keyed by WorkerKey, for multi-group support
        # (heterogeneous KV / indexer-as-group)
        grouped_gpu_blocks_per_group: Optional[Dict[WorkerKey, List]] = None
        grouped_gpu_layouts_per_group: Optional[Dict[WorkerKey, List]] = None
        has_multi_group = self.model_config.layer_groups is not None
        if has_multi_group:
            grouped_gpu_blocks_per_group = {}
            grouped_gpu_layouts_per_group = {}

        for registration_key in sorted(self.all_gpu_blocks.keys()):
            worker_key = self.gpu_worker_key_mapping[registration_key]
            device_id = self.gpu_device_id_mapping[registration_key]
            if worker_key not in grouped_gpu_handles:
                grouped_gpu_handles[worker_key] = []
            grouped_gpu_handles[worker_key].append(
                self.storage_engine.get_storage_handle(DeviceType.GPU, device_id))

            if has_multi_group:
                if worker_key not in grouped_gpu_blocks_per_group:
                    grouped_gpu_blocks_per_group[worker_key] = []
                    grouped_gpu_layouts_per_group[worker_key] = []
                grouped_gpu_blocks_per_group[worker_key].append(
                    self.all_gpu_blocks_per_group[registration_key])
                grouped_gpu_layouts_per_group[worker_key].append(
                    self.all_gpu_layouts_per_group[registration_key])

        cpu_handle = self.storage_engine.get_storage_handle(DeviceType.CPU) \
            if self.cache_config.enable_cpu else None
        ssd_handle = self.storage_engine.get_storage_handle(DeviceType.SSD) \
            if self.cache_config.enable_ssd else None
        use_mooncake_store = self.cache_config.use_mooncake_store_backend
        remote_handle = (
            self.storage_engine.get_storage_handle(DeviceType.REMOTE) \
            if self.cache_config.enable_remote and not use_mooncake_store \
            else None
        )
        # Group SWA GPU handles by WorkerKey, mirroring the main-KV grouping,
        # so the dedicated SWA worker map can be built per TP group.
        swa_gpu_handles: Optional[Dict[WorkerKey, List]] = None
        swa_grouped_gpu_blocks_per_group: Optional[Dict[WorkerKey, List]] = None
        swa_grouped_gpu_layouts_per_group: Optional[Dict[WorkerKey, List]] = None
        if self.swa_layer_groups is not None:
            swa_grouped_gpu_blocks_per_group = {}
            swa_grouped_gpu_layouts_per_group = {}
        if self.storage_engine.has_storage_handle(DeviceType.CPU, is_swa=True):
            swa_gpu_handles = {}
            for registration_key in sorted(self.all_swa_gpu_blocks.keys()):
                device_id = self.gpu_device_id_mapping[registration_key]
                if self.storage_engine.get_storage_handle(DeviceType.GPU, device_id, is_swa=True):
                    worker_key = self.gpu_worker_key_mapping[registration_key]
                    if worker_key not in swa_gpu_handles:
                        swa_gpu_handles[worker_key] = []
                    swa_gpu_handles[worker_key].append(
                        self.storage_engine.get_storage_handle(DeviceType.GPU, device_id, is_swa=True))
                    if self.swa_layer_groups is not None:
                        swa_grouped_gpu_blocks_per_group.setdefault(
                            worker_key, []
                        ).append(self.all_swa_gpu_blocks_per_group[registration_key])
                        swa_grouped_gpu_layouts_per_group.setdefault(
                            worker_key, []
                        ).append(self.all_swa_gpu_layouts_per_group[registration_key])

        swa_cpu_handle =(
         self.storage_engine.get_storage_handle(DeviceType.CPU, is_swa=True)
         if self.storage_engine.has_storage_handle(DeviceType.CPU, is_swa=True)
         else None
         )
        swa_ssd_handle = (
         self.storage_engine.get_storage_handle(DeviceType.SSD, is_swa=True)
         if self.storage_engine.has_storage_handle(DeviceType.SSD, is_swa=True)
         else None
         )
        swa_remote_handle = (
         self.storage_engine.get_storage_handle(DeviceType.REMOTE, is_swa=True)
         if self.storage_engine.has_storage_handle(DeviceType.REMOTE, is_swa=True)
         else None
         )

        mamba_blocks, mamba_layouts = {}, {}
        for registration_key in sorted(self.all_mamba_gpu_blocks_per_group):
            worker_key = self.gpu_worker_key_mapping[registration_key]
            mamba_blocks.setdefault(worker_key, []).append(self.all_mamba_gpu_blocks_per_group[registration_key])
            mamba_layouts.setdefault(worker_key, []).append(self.all_mamba_gpu_layouts_per_group[registration_key])
        mamba_cpu_handle = (self.storage_engine.get_storage_handle(DeviceType.CPU, pool_id=PoolId.MAMBA)
                            if self.mamba_layer_groups is not None else None)
        mamba_ssd_handle = (
            self.storage_engine.get_storage_handle(DeviceType.SSD, pool_id=PoolId.MAMBA)
            if self.storage_engine.has_storage_handle(DeviceType.SSD, pool_id=PoolId.MAMBA) else None)
        mamba_remote_handle = (
            self.storage_engine.get_storage_handle(DeviceType.REMOTE, pool_id=PoolId.MAMBA)
            if self.storage_engine.has_storage_handle(DeviceType.REMOTE, pool_id=PoolId.MAMBA) else None)

        self.transfer_engine = TransferEngine(
            gpu_handles=grouped_gpu_handles,
            model_config=self.model_config,
            cache_config=self.cache_config,
            cpu_handle=cpu_handle,
            ssd_handle=ssd_handle,
            remote_handle=remote_handle,
            gpu_blocks_per_group=grouped_gpu_blocks_per_group,
            gpu_layouts_per_group=grouped_gpu_layouts_per_group,
            swa_gpu_handles=swa_gpu_handles,
            swa_cpu_handle=swa_cpu_handle,
            swa_ssd_handle=swa_ssd_handle,
            swa_remote_handle=swa_remote_handle,
            swa_layer_groups=self.swa_layer_groups,
            swa_gpu_blocks_per_group=swa_grouped_gpu_blocks_per_group,
            swa_gpu_layouts_per_group=swa_grouped_gpu_layouts_per_group,
            mamba_cpu_handle=mamba_cpu_handle,
            mamba_ssd_handle=mamba_ssd_handle,
            mamba_remote_handle=mamba_remote_handle,
            mamba_layer_groups=self.mamba_layer_groups,
            mamba_gpu_blocks_per_group=mamba_blocks or None,
            mamba_gpu_layouts_per_group=mamba_layouts or None,
        )
        flexkv_logger.info(
            f"Initialized TransferEngine successfully, "
            f"grouped_gpu_handles keys={list(grouped_gpu_handles.keys())}, "
            f"num_gpu_groups={len(grouped_gpu_handles)}"
        )

    def submit(self, transfer_graph: TransferOpGraph) -> None:
        self.transfer_engine.submit_transfer_graph(transfer_graph)

    def submit_batch(self, transfer_graphs: List[TransferOpGraph]) -> None:
        self.transfer_engine.submit_transfer_graph(transfer_graphs)

    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        return self.transfer_engine.get_completed_graphs_and_ops(timeout)

    def start(self) -> None:
        self.transfer_engine.start()

    def shutdown(self) -> None:
        if self.context.closed:
            return
        self.stop_gpu_control_listener()
        try:
            if self.transfer_engine is not None:
                self.transfer_engine.shutdown()
        finally:
            self.recv_from_client.close(linger=0)
            self.gpu_control_socket.close(linger=0)
            self.context.term()

@dataclass
class _PendingRemoteGraph:
    deadline: float
    graph: TransferOpGraph
    task_end_op_id: int
    bindings: RemoteGpuBindings
    task_ids: set[int]


class TransferManagerOnRemote(TransferManager):
    """
    TransferManager for remote mode, used for multi-node tensor parallelism.
    """
    RESULT_SEND_TIMEOUT_MS = 2000
    HEARTBEAT_INTERVAL_S = 1.0
    _PENDING_SLOT_MAPPING_TTL_S = 120.0
    _MAX_PENDING_SLOT_MAPPINGS = 4096

    def __init__(
        self,
        master_host: str,
        master_ports: Tuple[str, str, str],
    ):
        self.master_host = master_host
        self.master_ports = master_ports
        flexkv_logger.info(
            f"[TransferManagerOnRemote] master endpoint: "
            f"host={master_host!r}, ports={master_ports}"
        )

        self._stop_requested = threading.Event()
        self._remote_closed = True
        self._remote_context = zmq.Context()
        self.command_socket = self._remote_context.socket(zmq.PULL)
        self.command_socket.setsockopt(zmq.LINGER, 0)
        self.result_socket = self._remote_context.socket(zmq.PUSH)
        self.result_socket.setsockopt(zmq.LINGER, 0)
        self.result_socket.setsockopt(zmq.SNDTIMEO, self.RESULT_SEND_TIMEOUT_MS)
        self.query_socket = self._remote_context.socket(zmq.REP)
        self.query_socket.setsockopt(zmq.LINGER, 0)
        self.query_socket.setsockopt(zmq.SNDTIMEO, self.RESULT_SEND_TIMEOUT_MS)

        self._is_ready = False

        # key: graph_id, value: task_end_op_id
        self._active_graphs: Dict[int, int] = {}
        self._active_graphs_lock = threading.Lock()

        # Owned by the polling worker after startup. A fused graph can wait
        # on more than one task's independently allocated pages.
        self._pending_graphs: OrderedDict[int, _PendingRemoteGraph] = OrderedDict()
        self._graph_by_task: Dict[int, int] = {}
        self._pending_slot_mappings: OrderedDict[
            int, Tuple[float, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]
        ] = OrderedDict()

        self._worker_thread: threading.Thread | None = None
        self._gpu_control_requests: Queue[Dict[str, Any]] = Queue(maxsize=1)
        self._gpu_control_replies: Queue[Dict[str, Any]] = Queue(maxsize=1)

        try:
            self._connect_to_master_transfer_manager()
            self._initialize_with_config()
        except BaseException:
            self._remote_context.destroy(linger=0)
            raise
        self._remote_closed = False
        flexkv_logger.info("Initialized TransferManagerOnRemote with config successfully")

    def _connect_to_master_transfer_manager(self) -> None:
        try:
            command_addr = f"tcp://{self.master_host}:{self.master_ports[0]}"
            self.command_socket.connect(command_addr)
            flexkv_logger.debug(f"Connected to master command port at {command_addr}")

            result_addr = f"tcp://{self.master_host}:{self.master_ports[1]}"
            self.result_socket.connect(result_addr)
            flexkv_logger.debug(f"Connected to master result port at {result_addr}")

            query_addr = f"tcp://{self.master_host}:{self.master_ports[2]}"
            self.query_socket.connect(query_addr)
            flexkv_logger.debug(f"Connected to master query port at {query_addr}")

            flexkv_logger.debug("Successfully connected to master transfer manager")

        except Exception as e:
            flexkv_logger.error(f"Failed to connect to master transfer manager: {e}")
            raise

    def _initialize_with_config(self) -> None:
        master = f"{self.master_host}:{self.master_ports[0]}"
        timeout_s = float(os.getenv("FLEXKV_REMOTE_INIT_TIMEOUT_S", "120.0"))
        flexkv_logger.info(f"Waiting for config from master at {master}")
        self.command_socket.setsockopt(zmq.RCVTIMEO, max(1, ceil(timeout_s * 1000)))
        try:
            config_msg = self.command_socket.recv_pyobj()
        except zmq.Again as exc:
            raise TimeoutError(
                f"Remote transfer manager timed out after {timeout_s:g}s waiting for config from {master}"
            ) from exc
        finally:
            self.command_socket.setsockopt(zmq.RCVTIMEO, -1)
        if isinstance(config_msg, dict) and config_msg.get('type') == 'config':
            self._generation = config_msg['generation']
            self.model_config = config_msg.get('model_config')
            self.cache_config = config_msg.get('cache_config')
            self.gpu_register_port = config_msg.get('gpu_register_port')
            flexkv_logger.info(f"Received config from master, {self.model_config = }, \
                {self.cache_config = }, {self.gpu_register_port = }.")
        else:
            raise RuntimeError(f"Expected config message, got: {config_msg}")
        flexkv_logger.info("Received config from master successfully")
        super().__init__(self.model_config, self.cache_config, self.gpu_register_port)

    def _send_result(self, result) -> bool:
        return _send_until_stopped(
            self.result_socket, (self._generation, result), self._stop_requested,
            self.RESULT_SEND_TIMEOUT_MS, "Remote transfer result send timed out",
        )

    def _gpu_control_worker(self) -> None:
        while not self._gpu_control_shutdown.is_set():
            try:
                request = self._gpu_control_requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._gpu_control_shutdown.is_set():
                return
            self._gpu_control_replies.put_nowait(self._gpu_control_response(request))

    def _polling_worker(self) -> None:
        flexkv_logger.info("Polling worker thread started")
        exit_reason = "Remote transfer polling loop exited"
        control_pending = False
        control_reply = None
        reply_deadline = 0.0
        try:
            poller = zmq.Poller()
            poller.register(self.command_socket, zmq.POLLIN)
            poller.register(self.query_socket, zmq.POLLIN)
            poller.register(self.gpu_control_socket, zmq.POLLIN)
            # The TP client keeps using the local GPU-registration PUSH socket.
            poller.register(self.recv_from_client, zmq.POLLIN)
            next_heartbeat = 0.0

            while not self._stop_requested.is_set():
                # The engine wait below already supplies the idle wait.
                socks = dict(poller.poll(timeout=0))
                now = time.monotonic()
                self._expire_pending(now)
                if now >= next_heartbeat:
                    # Send from this loop so a stalled completion path cannot
                    # keep the generation alive. Congestion can drop a heartbeat.
                    with suppress(zmq.Again):
                        self.result_socket.send_pyobj((self._generation, None), flags=zmq.DONTWAIT)
                    next_heartbeat = now + self.HEARTBEAT_INTERVAL_S

                # Preserve command ordering across suspend/resume while the
                # control worker is changing GPU mappings.
                if not control_pending and self.command_socket in socks:
                    try:
                        message = self.command_socket.recv_pyobj(zmq.NOBLOCK)

                        if isinstance(message, dict):
                            msg_type = message.get('type')
                            if msg_type in ('submit', 'submit_batch') and message.get('generation') != self._generation:
                                continue
                            if msg_type == 'submit':
                                graph = message.get('graph')
                                task_end_op_id = message.get('task_end_op_id', -1)

                                if graph is not None:
                                    self._handle_submit(graph, task_end_op_id, message.get('slot_bindings'))
                                else:
                                    flexkv_logger.warning("Received submit message without graph")
                            elif msg_type == 'submit_batch':
                                graphs = message.get('graphs', [])
                                bindings = message.get('slot_bindings')
                                if bindings is None:
                                    bindings = [None] * len(graphs)
                                end_ops = message.get('task_end_op_ids')
                                if end_ops is None:
                                    end_ops = [-1] * len(graphs)
                                for graph, task_end_op_id, slot_bindings in zip(graphs, end_ops, bindings, strict=True):
                                    self._handle_submit(graph, task_end_op_id, slot_bindings)
                            else:
                                flexkv_logger.warning(f"Unexpected command message: {message}")
                        else:
                            flexkv_logger.warning(f"Unexpected command message type: {type(message)}")
                    except zmq.Again:
                        pass

                if not control_pending and self.recv_from_client in socks:
                    try:
                        message = self.recv_from_client.recv_pyobj(zmq.NOBLOCK)
                        if isinstance(message, dict) and message.get('type') == 'set_slot_mapping':
                            self._handle_set_slot_mapping(
                                message['task_id'], message['slot_mapping'], message.get('swa_slot_mapping'),
                                message.get('mamba_slot_mapping'),
                            )
                        else:
                            flexkv_logger.warning("Unexpected message on remote GPU-registration socket")
                    except zmq.Again:
                        pass

                # REP allows one outstanding request. The polling thread
                # owns both socket operations, including any reply retries.
                if control_pending:
                    if control_reply is None:
                        with suppress(queue.Empty):
                            control_reply = self._gpu_control_replies.get_nowait()
                            reply_deadline = now + 1.0
                    if control_reply is not None:
                        try:
                            self.gpu_control_socket.send_pyobj(control_reply, flags=zmq.DONTWAIT)
                        except zmq.Again as exc:
                            if now >= reply_deadline:
                                raise TimeoutError(
                                    f"GPU control reply timed out at {self.gpu_control_port}"
                                ) from exc
                        else:
                            control_pending = False
                            control_reply = None
                elif self.gpu_control_socket in socks:
                    with suppress(zmq.Again):
                        request = self.gpu_control_socket.recv_pyobj(zmq.NOBLOCK)
                        self._gpu_control_requests.put_nowait(request)
                        control_pending = True

                if self.query_socket in socks:
                    try:
                        query_msg = self.query_socket.recv_pyobj(zmq.NOBLOCK)

                        if isinstance(query_msg, dict) and query_msg.get('type') == 'query_ready':
                            response = {'ready': self._is_ready, 'generation': self._generation}
                            self.query_socket.send_pyobj(response)
                        else:
                            response = {'error': 'unknown query type'}
                            self.query_socket.send_pyobj(response)
                            flexkv_logger.warning(f"Unknown query message: {query_msg}")
                    except zmq.Again:
                        pass

                try:
                    completed = self.wait(timeout=0.001)

                    if completed:
                        with self._active_graphs_lock:
                            for completed_op in completed:
                                graph_id = completed_op.graph_id
                                if graph_id not in self._active_graphs:
                                    continue
                                task_end_op_id = self._active_graphs[graph_id]
                                terminal = completed_op.is_graph_completed() or completed_op.is_graph_failed()
                                # Preserve backend-specific details, including Mooncake per-block results.
                                report = (
                                    terminal or completed_op.block_results is not None
                                    or (task_end_op_id != -1 and completed_op.op_id == task_end_op_id)
                                )
                                if report and not self._send_result(completed_op):
                                    return
                                if terminal:
                                    del self._active_graphs[graph_id]

                except queue.Empty:
                    pass

        except Exception as exc:
            exit_reason = f"{exit_reason}: {exc}"
            flexkv_logger.exception(exit_reason)
        finally:
            self._is_ready = False
            self._gpu_control_shutdown.set()
            if control_pending and self._stop_requested.is_set():
                with suppress(zmq.ZMQError):
                    self.gpu_control_socket.send_pyobj(
                        {"ok": False, "error": "GPU control listener is shutting down"}, flags=zmq.DONTWAIT,
                    )
            # A congested or disconnected result socket may drop this message.
            # In that case the master detects the loss of heartbeats.
            with suppress(zmq.ZMQError):
                self.result_socket.send_pyobj(
                    (self._generation, TransferWorkerError(exit_reason)), flags=zmq.DONTWAIT,
                )

    def _expire_pending(self, now: float) -> None:
        mappings = self._pending_slot_mappings
        while mappings and next(iter(mappings.values()))[0] <= now:
            mappings.popitem(last=False)
        while self._pending_graphs:
            pending = next(iter(self._pending_graphs.values()))
            if pending.deadline > now:
                break
            graph_id = pending.graph.graph_id
            self._pop_pending_graph(graph_id)
            self._fail_unsubmitted_graph(graph_id, "remote slot mappings timed out")

    def _pop_pending_graph(self, graph_id: int) -> _PendingRemoteGraph:
        pending = self._pending_graphs.pop(graph_id)
        for task_id in pending.task_ids:
            self._graph_by_task.pop(task_id, None)
            self._pending_slot_mappings.pop(task_id, None)
        return pending

    def _handle_set_slot_mapping(
        self, task_id: int, slot_mapping: Optional[np.ndarray], swa_slot_mapping: Optional[np.ndarray] = None,
        mamba_slot_mapping: Optional[np.ndarray] = None,
    ) -> None:
        graph_id = self._graph_by_task.get(task_id)
        if slot_mapping is None:
            self._pending_slot_mappings.pop(task_id, None)
            if graph_id is not None:
                self._pop_pending_graph(graph_id)
                self._fail_unsubmitted_graph(graph_id, f"remote slot mapping for task {task_id} cancelled")
            return

        now = time.monotonic()
        self._expire_pending(now)
        stride = self.cache_config.tokens_per_block
        swa_stride = getattr(self.cache_config.swa, "tokens_per_block", None) or stride
        full = slot_mapping[::stride] // stride
        swa = swa_slot_mapping[::swa_stride] // swa_stride if swa_slot_mapping is not None else None
        mappings = self._pending_slot_mappings
        mappings[task_id] = (now + self._PENDING_SLOT_MAPPING_TTL_S, full, swa, mamba_slot_mapping)
        mappings.move_to_end(task_id)
        graph_id = self._graph_by_task.get(task_id)
        if graph_id is not None:
            self._try_submit_pending(graph_id)
        if len(mappings) > self._MAX_PENDING_SLOT_MAPPINGS:
            mappings.popitem(last=False)

    def _handle_submit(
        self, graph: TransferOpGraph, task_end_op_id: int = -1, slot_bindings: Optional[RemoteGpuBindings] = None
    ) -> None:
        task_ids = {task_id for spans in (slot_bindings or {}).values() for task_id, _, _ in spans}
        if not task_ids or slot_bindings is None:
            self._submit_bound_graph(graph, task_end_op_id)
            return
        now = time.monotonic()
        self._expire_pending(now)
        graph_id = graph.graph_id
        self._pending_graphs[graph_id] = _PendingRemoteGraph(
            now + self._PENDING_SLOT_MAPPING_TTL_S, graph, task_end_op_id, slot_bindings, task_ids,
        )
        for task_id in task_ids:
            self._graph_by_task[task_id] = graph_id
        self._try_submit_pending(graph_id)

    def _try_submit_pending(self, graph_id: int) -> None:
        pending = self._pending_graphs[graph_id]
        mappings = self._pending_slot_mappings
        if any(task_id not in mappings for task_id in pending.task_ids):
            return
        # Allocate and validate every operand before permitting any remote DMA.
        operands = []
        for (op_id, field), spans in pending.bindings.items():
            if not spans:  # A fused layerwise op may have an empty FULL or SWA lane.
                continue
            parts = []
            for task_id, pool, span in spans:
                _, full, swa, mamba = mappings[task_id]
                if pool == PoolId.MAMBA:
                    blocks = mamba
                else:
                    blocks = swa if pool is True or pool == PoolId.SWA else full
                if blocks is None:
                    return
                parts.append(blocks[span])
            op = pending.graph._op_map[op_id]
            ids = parts[0] if len(parts) == 1 else np.concatenate(parts)
            if ids.size != getattr(op, field).size or np.any(ids < 0):
                self._pop_pending_graph(graph_id)
                self._fail_unsubmitted_graph(graph_id, f"invalid remote GPU blocks for op {op_id}, {field}")
                return
            operands.append((op, field, ids))

        self._pop_pending_graph(graph_id)
        for op, field, ids in operands:
            setattr(op, field, ids)
        self._submit_bound_graph(pending.graph, pending.task_end_op_id)

    def _fail_unsubmitted_graph(self, graph_id: int, error: str) -> None:
        flexkv_logger.warning(f"Remote graph {graph_id}: {error}")
        self._send_result(CompletedOp.failed_graph(graph_id))

    def _submit_bound_graph(self, graph: TransferOpGraph, task_end_op_id: int) -> None:
        with self._active_graphs_lock:
            self._active_graphs[graph.graph_id] = task_end_op_id
        self.submit(graph)

    def start(self) -> None:
        self.initialize_transfer_engine()
        super().start()

        control_thread = threading.Thread(
            target=self._gpu_control_worker, name="flexkv-remote-gpu-control", daemon=True,
        )
        control_thread.start()
        self._gpu_control_thread = control_thread

        self._is_ready = True
        self._worker_thread = threading.Thread(
            target=self._polling_worker, daemon=True
        )
        self._worker_thread.start()

        flexkv_logger.info("TransferManagerOnRemote started successfully")

    def shutdown(self) -> None:
        if self._remote_closed:
            return
        flexkv_logger.info("Shutting down TransferManagerOnRemote")

        self._stop_requested.set()
        self._gpu_control_shutdown.set()
        self._is_ready = False
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            if self._worker_thread.is_alive():
                message = "Remote transfer manager worker is still using its sockets"
                flexkv_logger.error(message)
                raise _TransferManagerShutdownTimeout(message)

        # An active control RPC still owns engine resources. If its join
        # times out, keep both contexts available for a later shutdown retry.
        self.stop_gpu_control_listener()
        try:
            super().shutdown()
        finally:
            self.command_socket.close(linger=0)
            self.result_socket.close(linger=0)
            self.query_socket.close(linger=0)
            self._remote_context.term()
            self._remote_closed = True

    def __del__(self) -> None:
        if not getattr(self, "_remote_closed", True):
            self.shutdown()

    @classmethod
    def create_process(cls, **kwargs: Any) -> Process:
        # Serialize the class and kwargs
        cls_data = pickle.dumps(cls)
        kwargs_data = pickle.dumps(kwargs)

        # Create temporary files for serialized data
        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.cls') as f:
            f.write(cls_data)
            cls_file = f.name

        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.kwargs') as f:
            f.write(kwargs_data)
            kwargs_file = f.name

        # Prepare environment - remove MPI-related variables to avoid conflicts
        env = os.environ.copy()
        # CRITICAL: Remove CUDA_VISIBLE_DEVICES to allow access to all GPUs
        # TransferManager needs to access all physical GPUs for IPC
        if 'CUDA_VISIBLE_DEVICES' in env:
            flexkv_logger.info(f"Removing CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} "
                               "for TransferManager subprocess")
            env.pop('CUDA_VISIBLE_DEVICES', None)

        # Create the subprocess script
        transfer_manager_script = textwrap.dedent(f'''
            import os
            import sys
            import pickle
            import tempfile
            from flexkv.common.debug import flexkv_logger

            # Immediately disable MPI to avoid conflicts
            os.environ['MPI4PY_RC_INITIALIZE'] = 'false'

            try:
                # Load the class and kwargs
                with open("{cls_file}", "rb") as f:
                    cls = pickle.load(f)

                with open("{kwargs_file}", "rb") as f:
                    kwargs = pickle.load(f)

                # Create and start TransferManagerOnRemote instance
                flexkv_logger.info(f"Creating TransferManagerOnRemote instance...")
                instance = cls(**kwargs)
                flexkv_logger.info(f"Starting TransferManagerOnRemote instance...")
                instance.start()
                flexkv_logger.info(f"TransferManager instance started successfully")

                # Keep running until worker thread exits
                if hasattr(instance, '_worker_thread') and instance._worker_thread is not None:
                    instance._worker_thread.join()
                instance.shutdown()

            except Exception as e:
                print(f"Error in TransferManager subprocess: {{e}}", file=sys.stderr)
                sys.exit(1)
            finally:
                # Clean up temporary files
                try:
                    os.unlink("{cls_file}")
                    os.unlink("{kwargs_file}")
                except Exception:
                    pass
        ''').strip()

        # Start the subprocess
        process = subprocess.Popen([
            sys.executable, '-c', transfer_manager_script
        ], env=env, stdout=None, stderr=None, text=True)  # None = inherit parent's stdout/stderr
        flexkv_logger.info(f"TransferManager subprocess started, PID: {process.pid}")

        # Clean up temporary files after subprocess completes
        def cleanup_files():
            # Wait for subprocess to complete before cleaning up files
            process.wait()
            try:
                os.unlink(cls_file)
                os.unlink(kwargs_file)
            except Exception:
                pass

        cleanup_thread = threading.Thread(target=cleanup_files, daemon=True)
        cleanup_thread.start()

        # Return a wrapper that mimics multiprocessing.Process interface
        class SubprocessWrapper:
            def __init__(self, popen_process):
                self._popen = popen_process
                self.pid = popen_process.pid

            def is_alive(self):
                return self._popen.poll() is None

            def terminate(self):
                self._popen.terminate()

            def join(self, timeout=None):
                return self._popen.wait(timeout)

            def close(self):
                # Close the subprocess pipes
                if self._popen.stdout:
                    self._popen.stdout.close()
                if self._popen.stderr:
                    self._popen.stderr.close()
                if self._popen.stdin:
                    self._popen.stdin.close()

        return SubprocessWrapper(process)

class TransferManagerHandleBase(ABC):
    @abstractmethod
    def start(self) -> None:
        pass

    @abstractmethod
    def is_ready(self) -> bool:
        pass

    @abstractmethod
    def submit(self, transfer_graph: TransferOpGraph, task_end_op_id: int = -1) -> None:
        pass

    @abstractmethod
    def submit_batch(self, transfer_graphs: List[TransferOpGraph]) -> None:
        pass

    @abstractmethod
    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        pass

    @abstractmethod
    def shutdown(self) -> None:
        pass


class TransferManagerIntraProcessHandle(TransferManagerHandleBase):
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: str):
        self.transfer_manager = TransferManager(model_config, cache_config, gpu_register_port)
        self._is_ready = False

    def start(self) -> None:
        self.transfer_manager.initialize_transfer_engine()
        self.transfer_manager.start()
        # No selector loop here (that is the subprocess mode), so the bound GPU
        # control REP socket needs its own listener.
        self.transfer_manager.start_gpu_control_listener()
        self._is_ready = True

    def is_ready(self) -> bool:
        if self._is_ready:
            self.transfer_manager.transfer_engine.check_health()
        return self._is_ready

    def submit(self, transfer_graph: TransferOpGraph, task_end_op_id: int = -1) -> None:
        self.transfer_manager.submit(transfer_graph)

    def submit_batch(self, transfer_graphs: List[TransferOpGraph]) -> None:
        self.transfer_manager.submit_batch(transfer_graphs)

    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        return self.transfer_manager.wait(timeout)

    def shutdown(self) -> None:
        self.transfer_manager.shutdown()


class TransferManagerInterProcessHandle(TransferManagerHandleBase):
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: str):
        self.mp_ctx = mp.get_context('spawn')

        self.model_config = model_config
        self.cache_config = cache_config
        self.gpu_register_port = gpu_register_port

        self.command_parent_conn, self.command_child_conn = self.mp_ctx.Pipe()
        self.result_parent_conn, self.result_child_conn = self.mp_ctx.Pipe()
        self.error_parent_conn, self.error_child_conn = self.mp_ctx.Pipe(duplex=False)
        self.numa_parent_conn, self.numa_child_conn = self.mp_ctx.Pipe(duplex=False)
        # multiprocessing.Pipe connections are not thread-safe; embedded PP relay
        # and the main scheduler thread may submit/wait concurrently.
        self._command_lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._cpu_numa_metadata = None
        self._worker_error: Optional[str] = None

        self.process: Optional[Process] = None
        self.start_event = self.mp_ctx.Event()
        self.ready_event = self.mp_ctx.Event()
        self.error_parent_conn, self.error_child_conn = self.mp_ctx.Pipe(duplex=False)
        self._worker_error = None

        self._numa_ranges_reader = self._numa_ranges_writer = None
        self._numa_ranges_lock = None
        self.cpu_numa_block_ranges: Optional[Tuple[Tuple[int, int, int], ...]] = None
        if numa_spread_enabled() and cache_config.enable_cpu:
            self._numa_ranges_reader, self._numa_ranges_writer = self.mp_ctx.Pipe(duplex=False)
            self._numa_ranges_lock = self.mp_ctx.Lock()

        self._completed_results: List[CompletedOp] = []

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_command_lock", None)
        state.pop("_result_lock", None)
        return state

    def _start_process(self) -> None:
        if self.process is not None and self.process.is_alive():
            return

        flexkv_logger.debug(
            f"Spawning TransferManager subprocess: "
            f"tp_size={self.model_config.tp_size}, dp_size={self.model_config.dp_size}, "
            f"gpu_register_port={self.gpu_register_port}")
        self.process = self.mp_ctx.Process(
            target=self._process_worker,
            args=(self.model_config,
                  self.cache_config,
                  self.command_child_conn,
                  self.result_child_conn,
                  self.gpu_register_port,
                  self.ready_event,
                  self.start_event,
                  self.error_child_conn,
                  self._numa_ranges_writer),
            daemon=False
        )
        self.process.start()
        if self._numa_ranges_writer is not None:
            self._numa_ranges_writer.close()
        flexkv_logger.debug(f"TransferManager subprocess spawned, pid={self.process.pid}")

    def _process_worker(self,
                        model_config: ModelConfig,
                        cache_config: CacheConfig,
                        command_conn,
                        result_conn,
                        gpu_register_port: str,
                        ready_event,
                        start_event,
                        error_conn,
                        numa_ranges_conn=None) -> None:
        reset_inherited_numa_binding("TransferManager")
        # multiprocessing.Process owns the worker exit status. A generic
        # waitpid(-1) SIGCHLD handler steals it: join() then sees ECHILD and
        # is_alive() can incorrectly remain true even after the worker exits.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)

        # Ignore Ctrl+C (SIGINT): process-group SIGINT would race with parent
        # kill_process_tree(SIGKILL). Only SIGTERM / {'type':'shutdown'} should
        # trigger paired worker unregister. SIGKILL cannot be handled.
        def _on_sigterm(signum, frame):
            flexkv_logger.warning(
                f"TransferManager process received signal {signum}; exiting for graceful cleanup"
            )
            raise SystemExit(0)

        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, _on_sigterm)
        except Exception as e:
            flexkv_logger.warning(
                f"Failed to install TransferManager shutdown signal handlers: {e}"
            )

        try:
            flexkv_logger.debug(f"_process_worker started, pid={os.getpid()}, "
                               f"gpu_register_port={gpu_register_port}")
            start_event.set()
            os.environ['MPI4PY_RC_INITIALIZE'] = 'false'
            transfer_manager = TransferManager(model_config, cache_config, gpu_register_port)
            transfer_manager.initialize_transfer_engine()
            transfer_manager.start()
            flexkv_logger.debug("TransferEngine started successfully, setting ready_event")
            if numa_ranges_conn is not None:
                # Use the registered geometry and actual allocator, including
                # regular shmem fallback when HugePage allocation fails.
                cpu = transfer_manager.storage_engine.get_storage_handle(DeviceType.CPU)
                ranges = ()
                if cpu.numa_regions and cpu.kv_layout.type == KVCacheLayoutType.BLOCKFIRST:
                    block_bytes = (cpu.data.numel() * cpu.data.element_size()
                                   // cpu.kv_layout.num_block)
                    ranges = tuple(
                        (offset // block_bytes, (offset + length) // block_bytes, node)
                        for offset, length, node in cpu.numa_regions
                    )
                numa_ranges_conn.send(ranges)
                numa_ranges_conn.close()
            ready_event.set()

            # Setup selector for event-driven processing (complete zero polling!)
            sel = selectors.DefaultSelector()
            sel.register(command_conn.fileno(), selectors.EVENT_READ, data="command")
            # Also monitor completed_queue for finished ops (now it's mp.Queue with _reader)
            sel.register(transfer_manager.transfer_engine.completed_queue._reader,
                        selectors.EVENT_READ, data="finished_ops")
            sel.register(transfer_manager.gpu_control_socket,
                         selectors.EVENT_READ, data="gpu_control")

            flexkv_logger.info(
                "TransferManager daemon process started with selector-based "
                "event monitoring (command + finished_ops)"
            )

            should_exit = False
            while not should_exit:
                try:
                    # Event-driven: wait for command OR finished_ops.
                    # Graceful exit via {'type': 'shutdown'} command (or SIGTERM→SystemExit).
                    events = sel.select(timeout=None)

                    # Process all events
                    has_finished_ops = False

                    for key, mask in events:
                        if key.data == "command":
                            # New command available
                            inner_range = nvtx.start_range(message="TransferManagerInter.process_worker.req", color="red")
                            try:
                                request = command_conn.recv()
                            except (EOFError, BrokenPipeError, ConnectionResetError) as e:
                                # Parent (scheduler) died without sending shutdown.
                                # Break out and let finally run transfer_manager.shutdown()
                                # so workers get paired cudaHostUnregister.
                                flexkv_logger.warning(
                                    f"TransferManager command pipe closed ({e!r}); "
                                    "parent likely crashed. Exiting for graceful cleanup."
                                )
                                should_exit = True
                                nvtx.end_range(inner_range)
                                break
                            request_type = request.get('type')
                            if request_type == 'submit':
                                transfer_manager.submit(request['transfer_graph'])
                            elif request_type == 'submit_batch':
                                transfer_manager.submit_batch(request['transfer_graphs'])
                            elif request_type == 'shutdown':
                                flexkv_logger.info(
                                    "TransferManager received shutdown command; "
                                    "leaving event loop for graceful cleanup"
                                )
                                should_exit = True
                            else:
                                flexkv_logger.error(f"Unrecognized request type: {request_type}")
                            nvtx.end_range(inner_range)

                        elif key.data == "finished_ops":
                            # Selector reports finished_ops queue has data
                            has_finished_ops = True

                        elif key.data == "gpu_control":
                            # ZeroMQ exposes an edge-triggered FD, so one event
                            # must consume every request that is already queued.
                            transfer_manager.drain_gpu_control_requests()

                    # Only collect finished_ops if selector reported data available
                    if has_finished_ops and not should_exit:
                        inner_range = nvtx.start_range(message="TransferManagerInter.process_worker.results", color="red")
                        try:
                            finished_ops = transfer_manager.wait(timeout=0.0)
                            if finished_ops:
                                result_conn.send(finished_ops)
                        finally:
                            nvtx.end_range(inner_range)

                except TransferWorkerError as exc:
                    # Also wake the task runtime, which selects the result pipe.
                    result_conn.send([exc])
                    raise
                except (EOFError, BrokenPipeError, ConnectionResetError) as e:
                    # Fallback: any IPC-broken exception bubbling up here also
                    # means the parent is gone — exit for graceful cleanup.
                    flexkv_logger.warning(
                        f"TransferManager IPC error ({e!r}); "
                        "parent likely crashed. Exiting for graceful cleanup."
                    )
                    should_exit = True
                except Exception as e:
                    flexkv_logger.error(f"Error in transfer manager process: {e}")

        except Exception as e:
            import traceback
            detail = traceback.format_exc()
            detail = detail[max(0, len(detail) - 8192):]
            with suppress(OSError, EOFError):
                error_conn.send(detail)
            flexkv_logger.error(f"Transfer manager process failed: {e}")
            raise
        finally:
            # Cleanup selector (only if it was created)
            if 'sel' in locals():
                try:
                    sel.close()
                except Exception as e:
                    flexkv_logger.error(f"Error closing selector: {e}")

            # Gracefully shut down transfer engine and its worker subprocesses
            if 'transfer_manager' in locals():
                try:
                    flexkv_logger.info("TransferManager process: shutting down transfer engine")
                    transfer_manager.shutdown()
                except Exception as e:
                    flexkv_logger.error(f"Error shutting down transfer manager: {e}")

            try:
                command_conn.close()
            except Exception:
                pass
            try:
                result_conn.close()
            except Exception:
                pass
            flexkv_logger.info("TransferManager process cleanup complete")

    def start(self) -> None:
        os.environ['MPI4PY_RC_INITIALIZE'] = 'false'
        self._start_process()
        deadline = time.monotonic() + float(os.environ.get("FLEXKV_WORKER_SPAWN_TIMEOUT_S", "60"))
        try:
            while not self.start_event.wait(0.1):
                self._check_worker_health()
                if time.monotonic() >= deadline:
                    raise TimeoutError("TransferManager subprocess did not start within timeout")
            self._check_worker_health()
        finally:
            os.environ['MPI4PY_RC_INITIALIZE'] = 'true'

    def _check_worker_health(self) -> None:
        if not self._worker_error and self.error_parent_conn.poll():
            try:
                self._worker_error = self.error_parent_conn.recv()
            except EOFError:
                self._worker_error = "closed its error pipe"
        if self._worker_error:
            raise RuntimeError("TransferManager subprocess failed:\n" + self._worker_error)
        if self.process is not None and self.process.exitcode is not None:
            raise RuntimeError(f"TransferManager subprocess exited (code={self.process.exitcode})")

    def is_ready(self) -> bool:
        self._check_worker_health()
        if self._numa_ranges_lock is not None:
            with self._numa_ranges_lock:
                reader = self._numa_ranges_reader
                if reader is not None and reader.poll():
                    self.cpu_numa_block_ranges = reader.recv()
                    reader.close()
                    self._numa_ranges_reader = None
        return self.ready_event.is_set() and self._numa_ranges_reader is None

    def submit(self, transfer_graph: TransferOpGraph, task_end_op_id: int = -1) -> None:
        self._check_worker_health()
        nvtx_range = nvtx.start_range(message="TransferManagerInterProcessHandle.submit", color="green")
        with self._command_lock:
            self.command_parent_conn.send({
                'type': 'submit',
                'transfer_graph': transfer_graph
            })
        nvtx.end_range(nvtx_range)

    def submit_batch(self, transfer_graphs: List[TransferOpGraph]) -> None:
        # Batch submit to reduce IPC overhead
        self._check_worker_health()
        nvtx_range = nvtx.start_range(
            message=f"TransferManagerInterProcessHandle.submit_batch count={len(transfer_graphs)}",
            color="green"
        )
        with self._command_lock:
            self.command_parent_conn.send({
                'type': 'submit_batch',
                'transfer_graphs': transfer_graphs
            })
        nvtx.end_range(nvtx_range)

    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        if (
            timeout == 0
            and timeout is not False
            and not self._worker_error
            and (self.process is None or self.process.exitcode is None)
            and _poll_two_fds_idle is not None
        ):
            try:
                r_fd = self.result_parent_conn.fileno()
                e_fd = self.error_parent_conn.fileno()
            except (AttributeError, OSError, ValueError):
                pass
            else:
                if _poll_two_fds_idle(r_fd, e_fd):
                    return []
        self._check_worker_health()
        finished_ops: List[CompletedOp] = []
        try:
            with self._result_lock:
                if self.result_parent_conn.poll(timeout=timeout):
                    received_ops = self.result_parent_conn.recv()
                    finished_ops += received_ops
                    while self.result_parent_conn.poll():
                        received_ops = self.result_parent_conn.recv()
                        finished_ops += received_ops
        except EOFError:
            self._check_worker_health()

        for result in finished_ops:
            if isinstance(result, TransferWorkerError):
                self._worker_error = str(result)
                raise result
        return finished_ops

    def shutdown(self) -> None:
        for conn in (getattr(self, "_numa_ranges_reader", None),
                     getattr(self, "_numa_ranges_writer", None)):
            if conn is not None:
                conn.close()
        if self.process is None:
            return

        if self.process.is_alive():
            try:
                flexkv_logger.info(
                    "Sending graceful shutdown command to TransferManager subprocess "
                    f"(pid={self.process.pid})"
                )
                with self._command_lock:
                    self.command_parent_conn.send({'type': 'shutdown'})
            except (BrokenPipeError, OSError, EOFError) as e:
                flexkv_logger.warning(
                    f"Failed to send TransferManager shutdown command: {e}; "
                    "falling back to terminate"
                )
                self.process.terminate()

            timeout = float(GLOBAL_CONFIG_FROM_ENV.transfer_manager_shutdown_timeout_s)
            self.process.join(timeout=timeout)
            if self.process.is_alive():
                flexkv_logger.warning(
                    f"TransferManager still alive after {timeout:.0f}s graceful wait; "
                    "terminating"
                )
                self.process.terminate()
                self.process.join(timeout=30)
                if self.process.is_alive():
                    flexkv_logger.warning(
                        "TransferManager still alive after terminate; killing"
                    )
                    self.process.kill()
                    self.process.join()

        try:
            self.command_parent_conn.close()
        except Exception:
            pass
        try:
            self.result_parent_conn.close()
        except Exception:
            pass
        self.process = None

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


class TransferManagerMultiNodeHandle(TransferManagerHandleBase):
    REMOTE_START_TIMEOUT_S = 240.0
    REMOTE_LIVENESS_TIMEOUT_S = 10.0

    def _fail_remote_locked(self, reason: str) -> None:
        if self._worker_error is None:
            self._worker_error = TransferWorkerError(
                f"Remote transfer generation {self._generation}: {reason}; in-flight DMA is unconfirmed"
            )
            self._result_buffer.clear()

    def _check_worker_health_locked(self, now: float) -> None:
        if now >= self._remote_deadline:
            self._fail_remote_locked("heartbeat deadline expired")
        if self._worker_error is not None:
            raise TransferWorkerError(str(self._worker_error))

    def _check_worker_health(self) -> None:
        with self._result_buffer_lock:
            self._check_worker_health_locked(time.monotonic())

    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: str,
                 master_host: str,
                 master_ports: Tuple[str, str, str]):  # command, result, query
        self.model_config = model_config
        self.cache_config = cache_config
        self.gpu_register_port = gpu_register_port

        self.master_host = master_host
        self.master_ports = master_ports

        self.context = zmq.Context()
        self.command_socket = self.context.socket(zmq.PUSH)
        self.command_socket.setsockopt(zmq.LINGER, 0)
        self.result_socket = self.context.socket(zmq.PULL)
        self.result_socket.setsockopt(zmq.LINGER, 0)
        self.query_socket = self.context.socket(zmq.REQ)
        self.query_socket.setsockopt(zmq.LINGER, 0)
        self.query_socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.query_socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self.query_socket.setsockopt(zmq.RCVTIMEO, 1000)
        self.query_socket.setsockopt(zmq.SNDTIMEO, 1000)
        self.command_socket.setsockopt(zmq.SNDTIMEO, TransferManagerOnRemote.RESULT_SEND_TIMEOUT_MS)

        self._shutdown_flag = False
        self._connected = False

        self._generation = uuid4().hex
        self._remote_deadline = time.monotonic() + self.REMOTE_START_TIMEOUT_S
        self._remote_ready = False
        self._worker_error: Optional[TransferWorkerError] = None
        self._result_buffer: List[CompletedOp] = []
        self._result_buffer_lock = threading.Lock()

        self._bind_master_ports()

        self._polling_thread: threading.Thread | None = None

    def _bind_master_ports(self) -> None:
        try:
            command_addr = f"tcp://{self.master_host}:{self.master_ports[0]}"
            self.command_socket.bind(command_addr)
            flexkv_logger.info(f"Master bound command port at {command_addr}")

            result_addr = f"tcp://{self.master_host}:{self.master_ports[1]}"
            self.result_socket.bind(result_addr)
            flexkv_logger.info(f"Master bound result port at {result_addr}")

            query_addr = f"tcp://{self.master_host}:{self.master_ports[2]}"
            self.query_socket.bind(query_addr)
            flexkv_logger.info(f"Master bound query port at {query_addr}")

            self.result_socket.setsockopt(zmq.RCVTIMEO, 0)

            self._connected = True
            flexkv_logger.info("Master transfer manager ready for remote connections")

        except Exception as e:
            flexkv_logger.error(f"Master failed to bind ports: {e}")
            try:
                self.command_socket.close()
                self.result_socket.close()
                self.query_socket.close()
                self.context.term()
            except Exception:
                pass
            raise

    def send_config_to_remotes(self) -> None:
        flexkv_logger.info(f"Sending config to remote at {self.master_host}:{self.master_ports[0]}")
        timeout_s = float(os.getenv("FLEXKV_REMOTE_INIT_TIMEOUT_S", "120.0"))
        config_msg = {
            'type': 'config',
            'generation': self._generation,
            'model_config': self.model_config,
            'cache_config': self.cache_config,
            'gpu_register_port': self.gpu_register_port,
        }
        try:
            if not self.command_socket.poll(max(1, ceil(timeout_s * 1000)), zmq.POLLOUT):
                raise zmq.Again()
            self.command_socket.send_pyobj(config_msg, flags=zmq.DONTWAIT)
        except zmq.Again as exc:
            raise TimeoutError(
                f"Timed out after {timeout_s:g}s sending config to remote transfer manager "
                f"at {self.master_host}:{self.master_ports[0]}"
            ) from exc
        flexkv_logger.info(f"Config sent to remote at {self.master_host}:{self.master_ports[0]}")

    def _polling_worker(self) -> None:
        while not self._shutdown_flag:
            try:
                generation, result = self.result_socket.recv_pyobj(zmq.NOBLOCK)
                if generation != self._generation:
                    continue
                with self._result_buffer_lock:
                    if self._worker_error is not None:
                        return
                    if isinstance(result, CompletedOp):
                        self._result_buffer.append(result)
                    elif result is None:
                        now = time.monotonic()
                        self._check_worker_health_locked(now)
                        self._remote_ready = True
                        self._remote_deadline = now + self.REMOTE_LIVENESS_TIMEOUT_S
                    elif isinstance(result, TransferWorkerError):
                        self._fail_remote_locked(str(result))
                        return
                    else:
                        flexkv_logger.warning(f"Unexpected result format from remote: {result}")

            except zmq.Again:
                time.sleep(0.001)
            except TransferWorkerError:
                return
            except Exception as exc:
                if not self._shutdown_flag:
                    with self._result_buffer_lock:
                        self._fail_remote_locked(f"result receive failed: {exc}")
                return

    def start(self) -> None:
        self._polling_thread = threading.Thread(target=self._polling_worker, daemon=True)
        self._polling_thread.start()

    def is_ready(self) -> bool:
        self._check_worker_health()
        if not self._connected:
            flexkv_logger.warning("Master not ready: ports not bound yet")
            return False

        try:
            query_msg = {'type': 'query_ready'}
            self.query_socket.send_pyobj(query_msg)
            response = self.query_socket.recv_pyobj()
        except zmq.Again:
            flexkv_logger.warning("Timeout waiting for ready response from remote")
            return False
        except Exception as e:
            flexkv_logger.error(f"Error checking remote ready status: {e}")
            return False

        if isinstance(response, dict) and response.get('ready') and response.get('generation') == self._generation:
            with self._result_buffer_lock:
                now = time.monotonic()
                self._check_worker_health_locked(now)
                if not self._remote_ready:
                    # Readiness can arrive before the first result-channel
                    # heartbeat. Require that channel to come up promptly.
                    self._remote_ready = True
                    self._remote_deadline = now + self.REMOTE_LIVENESS_TIMEOUT_S
            return True
        flexkv_logger.warning(f"Remote not ready, response: {response}")
        return False

    def _submit(self, message: Dict[str, Any]) -> None:
        self._check_worker_health()
        message['generation'] = self._generation
        try:
            self.command_socket.send_pyobj(message)
        except zmq.ZMQError as exc:
            with self._result_buffer_lock:
                self._fail_remote_locked(f"command send failed: {exc}")
                error = str(self._worker_error)
            raise TransferWorkerError(error) from exc

    def submit(
        self, transfer_graph: TransferOpGraph, task_end_op_id: int = -1, *,
        slot_bindings: Optional[RemoteGpuBindings] = None,
    ) -> None:
        self._submit({
            'type': 'submit',
            'graph': transfer_graph,
            'task_end_op_id': task_end_op_id,
            'slot_bindings': slot_bindings,
        })

    def submit_batch(
        self, transfer_graphs: List[TransferOpGraph], *,
        slot_bindings: Optional[List[RemoteGpuBindings]] = None,
        task_end_op_ids: Optional[List[int]] = None,
    ) -> None:
        self._submit({
            'type': 'submit_batch',
            'graphs': transfer_graphs,
            'slot_bindings': slot_bindings,
            'task_end_op_ids': task_end_op_ids,
        })

    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._result_buffer_lock:
                now = time.monotonic()
                self._check_worker_health_locked(now)
                if self._result_buffer:
                    results = self._result_buffer
                    self._result_buffer = []
                    return results
                if deadline is not None and now >= deadline:
                    return []
            time.sleep(0.001)

    def shutdown(self) -> None:
        flexkv_logger.info("Shutting down TransferManagerMultiNodeHandle")

        self._shutdown_flag = True
        with self._result_buffer_lock:
            self._fail_remote_locked("master transfer manager stopped")

        if self._polling_thread is not None:
            self._polling_thread.join(timeout=5.0)
            if self._polling_thread.is_alive():
                message = "Master transfer manager polling thread is still using its result socket"
                flexkv_logger.error(message)
                raise _TransferManagerShutdownTimeout(message)

        try:
            self.command_socket.close()
            self.result_socket.close()
            self.query_socket.close()
            self.context.term()
        except Exception as e:
            flexkv_logger.error(f"Error closing sockets: {e}")

        flexkv_logger.info("TransferManagerMultiNodeHandle shutdown complete")


class TransferManagerHandle:
    @property
    def completion_reader(self):
        """Local process result pipe, for readiness only. wait() owns reads."""
        return getattr(self._handle, "result_parent_conn", None)

    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 gpu_register_port: Optional[str] = None,
                 mode: str = "process",
                 **kwargs): # process or thread or remote
        flexkv_logger.debug(
            f"Creating TransferManagerHandle: mode={mode}, "
            f"tp_size={model_config.tp_size}, dp_size={model_config.dp_size}, "
            f"pp_size={model_config.pp_size}, nnodes={model_config.nnodes}, "
            f"gpu_register_port={gpu_register_port}")
        self._owned_ipc_path: Optional[str] = None
        if gpu_register_port is None:
            with tempfile.NamedTemporaryFile(delete=False) as endpoint:
                self._owned_ipc_path = endpoint.name
            gpu_register_port = f"ipc://{self._owned_ipc_path}"
        try:
            if mode == "process":
                self._handle: TransferManagerHandleBase = TransferManagerInterProcessHandle(
                    model_config, cache_config, gpu_register_port
                )
            elif mode == "thread":
                self._handle = TransferManagerIntraProcessHandle(
                    model_config, cache_config, gpu_register_port
                )
            elif mode == "remote":
                master_host = kwargs["master_host"]
                master_ports = kwargs["master_ports"]
                self._handle = TransferManagerMultiNodeHandle(
                    model_config, cache_config, gpu_register_port, master_host, master_ports
                )
            else:
                raise ValueError(f"Invalid mode: {mode}, must be process, thread or remote")
        except BaseException:
            self._unlink_owned_ipc_files()
            raise

    def _unlink_owned_ipc_files(self) -> None:
        if self._owned_ipc_path is not None:
            path = self._owned_ipc_path
            for endpoint in (path, f"{path}_control"):
                with suppress(FileNotFoundError):
                    os.unlink(endpoint)
            self._owned_ipc_path = None

    def start(self) -> None:
        self._handle.start()

    def is_ready(self) -> bool:
        return self._handle.is_ready()

    @property
    def cpu_numa_block_ranges(self) -> Optional[Tuple[Tuple[int, int, int], ...]]:
        return getattr(self._handle, "cpu_numa_block_ranges", None)

    def submit(self, transfer_graph: TransferOpGraph, task_end_op_id: int = -1) -> None:
        self._handle.submit(transfer_graph, task_end_op_id)

    def submit_batch(self, transfer_graphs: List[TransferOpGraph]) -> None:
        self._handle.submit_batch(transfer_graphs)

    def wait(self, timeout: Optional[Union[int, float]] = None) -> List[CompletedOp]:
        return self._handle.wait(timeout)

    def shutdown(self) -> None:
        try:
            self._handle.shutdown()
        except _TransferManagerShutdownTimeout:
            raise
        except BaseException:
            self._unlink_owned_ipc_files()
            raise
        self._unlink_owned_ipc_files()
