from flexkv.server.request import CpuPrefixProbeRequest, CpuPrefixProbeResponse
from collections import deque
from dataclasses import fields
from typing import Optional, Dict, List, Union

import tempfile
import uuid
import re
import zmq
import torch
import time
import threading
from threading import Lock
import multiprocessing as mp
import socket
from contextlib import suppress
import os
import secrets
import subprocess
import textwrap

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.debug import flexkv_logger
from flexkv.common.request import KVLaunchPreDispatchError
from flexkv.cache.redis_meta import RedisMeta
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.kvtask import KVTaskEngine
from flexkv.server.utils import get_zmq_socket
from flexkv.server.request import (
    DP_TASK_SEQUENCE_BITS,
    MAX_DP_CLIENT_GENERATION,
    RegisterDPClientRequest,
    RegisterDPClientResponse,
    RegisterTPClientRequest,
    IsReadyRequest,
    PutRequest,
    GetRequest,
    PutMatchRequest, PutMatchBatchRequest, PutMatchBatchResponse,
    GetMatchRequest,
    LaunchTaskRequest,
    LaunchTaskResponse,
    ReportPPStageMappingRequest,
    LaunchPPStageLoadRequest,
    WaitPPStageLoadRequest,
    CancelPPStageLoadRequest,
    CancelTaskRequest,
    WaitRequest,
    TryWaitRequest,
    Response,
    StartRequest,
    ShutdownRequest,
    UnregisterDPClientRequest,
    ResetRequest,
    CheckRunningRequest,
    PrefetchRequest,
    PrefetchControlRequest,
    PrefetchControlResponse,
)
import contextlib

class DPClient:
    def __init__(
        self,
        dp_client_id: int,
        send_to_client: zmq.Socket,
        client_recv_port: str,
        generation: int,
    ):
        self.dp_client_id = dp_client_id
        self.client_recv_port = client_recv_port
        self.generation = generation

        self.send_to_client = send_to_client

        self.is_ready: bool = False

class ClientManager:
    def __init__(
        self,
        max_num_dp_client: int,
    ):
        if max_num_dp_client < 1:
            raise ValueError(f"max_num_dp_client must be >= 1, got {max_num_dp_client}")
        self.max_num_dp_client = max_num_dp_client
        self.client_dict: Dict[int, DPClient] = {}
        # Leave at least half the generation range for registrations, while
        # varying the initial namespace across server lifetimes. Generation 1
        # was the first registration of every server before this change.
        self._generation = 1 + secrets.randbelow(MAX_DP_CLIENT_GENERATION // 2)
        self.server_instance_id = uuid.uuid4().hex

    def register_dp_client(
        self,
        context: zmq.Context,
        dp_client_id: int,
        client_recv_port: str,
    ) -> int:
        existing = self.client_dict.get(dp_client_id)
        if existing is not None and existing.client_recv_port == client_recv_port:
            return existing.generation
        if existing is None and len(self.client_dict) >= self.max_num_dp_client:
            raise RuntimeError(
                f"DP client capacity full ({self.max_num_dp_client}). "
                f"Cannot register {dp_client_id}."
            )
        if self._generation >= MAX_DP_CLIENT_GENERATION:
            raise OverflowError("DP client registration generation exhausted")

        send_to_client = self.open_reply_socket(context, client_recv_port)
        self._generation += 1
        self.client_dict[dp_client_id] = DPClient(
            dp_client_id, send_to_client, client_recv_port, self._generation,
        )
        if existing is not None:
            existing.send_to_client.close(linger=0)
        flexkv_logger.info(
            f"DP client {dp_client_id} registered successfully "
            f"({len(self.client_dict)}/{self.max_num_dp_client})"
        )

        return self._generation

    @staticmethod
    def open_reply_socket(context: zmq.Context, client_recv_port: str) -> zmq.Socket:
        sock = get_zmq_socket(context, zmq.SocketType.PUSH, client_recv_port, False)
        try:
            sock.setsockopt(zmq.SNDTIMEO, 5000)
            sock.setsockopt(zmq.LINGER, 0)
        except Exception:
            sock.close(linger=0)
            raise
        return sock

    def is_current(self, req) -> bool:
        if req.server_instance_id != self.server_instance_id:
            return False
        client = self.client_dict.get(req.dp_client_id)
        return client is not None and client.generation == req.client_generation

    def delete_dp_client(self, dp_client_id: int, *, linger: int = 0) -> None:
        if dp_client_id not in self.client_dict:
            flexkv_logger.error(f"DP client: {dp_client_id} doesn't exist. Delete failed.")
            raise KeyError(f"DP client: {dp_client_id} doesn't exist. Delete failed.")
        client = self.client_dict.pop(dp_client_id)
        if client.send_to_client is not None:
            with suppress(Exception):
                client.send_to_client.close(linger=linger)
        flexkv_logger.info(f"Delete DP client: {dp_client_id} succeeded.")

    def close_all(self) -> None:
        for dp_client_id in list(self.client_dict.keys()):
            client = self.client_dict.pop(dp_client_id, None)
            if client is not None and client.send_to_client is not None:
                with suppress(Exception):
                    client.send_to_client.close(linger=0)

    def get_zmq(self, dp_client_id: int) -> zmq.Socket:
        return self.client_dict[dp_client_id].send_to_client

    def is_dp_client_ready(self, dp_client_id: int) -> bool:
        if dp_client_id in self.client_dict:
            return self.client_dict[dp_client_id].is_ready
        return False

class KVServerHandle:
    def __init__(self, process: Union[mp.Process, 'subprocess.Popen']):
        self.process = process

    def _is_alive(self) -> bool:
        """Check if the process is still running (compatible with both Process and Popen)."""
        if isinstance(self.process, subprocess.Popen):
            return self.process.poll() is None
        return self.process.is_alive()

    def _join(self, timeout: float = None) -> None:
        """Wait for the process to finish (compatible with both Process and Popen)."""
        if isinstance(self.process, subprocess.Popen):
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=timeout)
        else:
            self.process.join(timeout=timeout)

    def shutdown(self) -> None:
        self._join(timeout=5)
        if self._is_alive():
            flexkv_logger.info("force terminate the server process")
            self.process.terminate()
            self._join()

    def __del__(self) -> None:
        if self._is_alive():
            self.shutdown()

class KVServer:
    _SYNC_REQUEST_TYPES = frozenset((
        RegisterDPClientRequest,
        IsReadyRequest,
        GetMatchRequest,
        PutMatchRequest, PutMatchBatchRequest,
        WaitRequest,
        TryWaitRequest,
        ResetRequest,
        UnregisterDPClientRequest,
        CpuPrefixProbeRequest,
    ))

    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        gpu_register_port: str,
        server_recv_port: str,
    ):

        self.model_config = model_config
        self._prefetch_clients = {}
        self._pending_waits = []
        self._sockets_closed = False
        # Init inter-process communication
        self.context = zmq.Context(2)
        self.context.setsockopt(zmq.LINGER, 0)
        self.recv_from_client = get_zmq_socket(
            self.context, zmq.SocketType.PULL, server_recv_port, True)
        self.recv_from_client.setsockopt(zmq.LINGER, 0)
        flexkv_logger.info(
            f"[KVServer] IPC ports bound: server_recv_port={server_recv_port}, "
            f"gpu_register_port={gpu_register_port}"
        )

        # Capacity == instance_num * dp_size; sourced from model_config (single source of truth).
        self.client_manager = ClientManager(max_num_dp_client=model_config.total_clients)

        # Initialize RedisMeta in KVServer for server_client_mode
        self.redis_meta_client = None
        if cache_config.enable_kv_sharing:
            flexkv_logger.info(f"[kv server] initializing RedisMeta and connection to "
                               f"{cache_config.redis_host}:{cache_config.redis_port}")
            self.redis_meta_client = RedisMeta(
                cache_config.redis_host,
                cache_config.redis_port,
                cache_config.redis_password,
                cache_config.local_ip,
                node_ttl_seconds=cache_config.node_ttl_seconds,
            )
            self.redis_meta_client.init_meta()
            # update distributed_node_id
            cache_config.distributed_node_id = self.redis_meta_client.get_node_id()

        self.kv_task_engine = KVTaskEngine(
            model_config, cache_config, gpu_register_port, redis_meta=self.redis_meta_client
        )

        self.req_counter = 0
        self._is_ready = False
        self._running = False

        # Request handler dispatch table
        self.request_handlers = {
            StartRequest: self._handle_start_request,
            RegisterDPClientRequest: self._handle_register_dp_client_request,
            IsReadyRequest: self._handle_is_ready_request,
            GetRequest: self._handle_get_request,
            PutRequest: self._handle_put_request,
            GetMatchRequest: self._handle_get_match_request,
            CpuPrefixProbeRequest: self._handle_cpu_prefix_probe_request,
            PutMatchRequest: self._handle_put_match_request,
            PutMatchBatchRequest: self._handle_put_match_batch_request,
            PrefetchRequest: self._handle_prefetch_request,
            WaitRequest: self._handle_wait_request,
            LaunchTaskRequest: self._handle_launch_task_request,
            ReportPPStageMappingRequest: self._handle_report_pp_stage_mapping_request,
            LaunchPPStageLoadRequest: self._handle_launch_pp_stage_load_request,
            WaitPPStageLoadRequest: self._handle_wait_pp_stage_load_request,
            CancelPPStageLoadRequest: self._handle_cancel_pp_stage_load_request,
            CancelTaskRequest: self._handle_cancel_task_request,
            TryWaitRequest: self._handle_try_wait_request,
            ShutdownRequest: self._handle_shutdown_request,
            UnregisterDPClientRequest: self._handle_unregister_dp_client_request,
            ResetRequest: self._handle_reset_request,
        }

    def is_ready(self) -> bool:
        return self._is_ready

    def start_server(self) -> None:
        self.kv_task_engine.start()
        self._is_ready = True

    @staticmethod
    def _server_process(model_config: ModelConfig,
                       cache_config: CacheConfig,
                       gpu_register_port: str,
                       server_recv_port: str) -> None:
        from flexkv.common.numa import reset_inherited_numa_binding
        reset_inherited_numa_binding("KVServer")
        server = KVServer(model_config, cache_config, gpu_register_port, server_recv_port)
        server.run()

    @classmethod
    def create_server(cls,
                      model_config: ModelConfig,
                      cache_config: CacheConfig,
                      gpu_register_port: str,
                      server_recv_port: Optional[str] = None,
                      child_env: Optional[dict] = None,
                      inherit_env: bool = True) -> 'KVServerHandle':

        # Set spawn method for CUDA compatibility
        with contextlib.suppress(RuntimeError):
            mp.set_start_method("spawn")

        # Prepare environment variables for child process
        if child_env is not None or not inherit_env:
            # Use subprocess for better environment control
            import subprocess
            import pickle
            import sys

            # Prepare environment
            if inherit_env:
                env = os.environ.copy()
                if child_env:
                    env.update(child_env)
            else:
                env = child_env or {}
                # Always propagate FLEXKV_* env vars to child process so that
                # runtime config overrides (e.g. FLEXKV_REBUILD_INTERVAL_MS)
                # are visible when config.py is re-imported in the subprocess.
                for key, val in os.environ.items():
                    if key.startswith("FLEXKV_") and key not in env:
                        env[key] = val
            
            # Keep the client's ordinal map for NUMA planning while allowing
            # the server's CUDA runtime to see all GPUs.
            from flexkv.common.numa import _ENV_CLIENT_CUDA_VISIBLE_DEVICES
            visible_devices = env.pop("CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))
            if visible_devices is not None:
                env[_ENV_CLIENT_CUDA_VISIBLE_DEVICES] = visible_devices

            # Serialize arguments
            args_data = pickle.dumps((model_config, cache_config, gpu_register_port, server_recv_port))

            # Start subprocess
            flexkv_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            server_script = textwrap.dedent(f'''
                import pickle
                import sys
                sys.path.insert(0, "{flexkv_root}")
                from flexkv.server.server import KVServer
                from flexkv.common.numa import reset_inherited_numa_binding

                reset_inherited_numa_binding("KVServer")
                args_data = {args_data!r}
                model_config, cache_config, gpu_register_port, server_recv_port = pickle.loads(args_data)
                server = KVServer(model_config, cache_config, gpu_register_port, server_recv_port)
                server.run()
            ''').strip()
            process = subprocess.Popen([
                sys.executable, '-c', server_script
            ], env=env)

            flexkv_logger.info(
                f"KVServer subprocess started, PID: {process.pid}, "
                f"total_clients: {model_config.total_clients}"
            )
            return KVServerHandle(process)
        else:
            # Use multiprocessing as before
            process = mp.Process(target=cls._server_process,
                                 args=(model_config, cache_config, gpu_register_port, server_recv_port))
            process.start()
            flexkv_logger.info(
                f"KVServer process started, PID: {process.pid}, "
                f"total_clients: {model_config.total_clients}"
            )
            return KVServerHandle(process)

    @staticmethod
    def _validate_task_ids(req, task_ids) -> None:
        for task_id in task_ids:
            if task_id >> DP_TASK_SEQUENCE_BITS != req.client_generation:
                raise ValueError(f"task {task_id} belongs to another DP client registration")

    def _dispatch_request(self, req) -> None:
        req_type = type(req)
        handler = self.request_handlers.get(req_type)
        if handler is None:
            raise TypeError(f"Unrecognized RequestType: {req_type}")
        if (
            req_type not in (StartRequest, RegisterDPClientRequest, PrefetchControlRequest)
            and not self.client_manager.is_current(req)
        ):
            flexkv_logger.warning(
                f"Ignoring {req_type.__name__} from stale DP client "
                f"{req.dp_client_id} generation {req.client_generation}"
            )
            return
        handler(req)

    def _reply(self, req, response) -> None:
        response.rpc_id = req.rpc_id
        self.client_manager.get_zmq(req.dp_client_id).send_pyobj(response)

    def _send_error_reply_if_needed(self, req, exc: Exception) -> None:
        launch_ack = isinstance(req, LaunchTaskRequest) and bool(req.rpc_id)
        cancel_ack = isinstance(req, CancelTaskRequest) and bool(req.rpc_id)
        if not (launch_ack or cancel_ack) and type(req) not in self._SYNC_REQUEST_TYPES:
            return
        error_msg = f"{type(exc).__name__}: {exc}"
        if launch_ack:
            response = LaunchTaskResponse(
                error_msg=error_msg,
                pre_dispatch=isinstance(exc, KVLaunchPreDispatchError),
            )
        elif isinstance(req, CpuPrefixProbeRequest):
            response = CpuPrefixProbeResponse(error_msg=error_msg)
        else:
            response = Response(
                dp_client_id=req.dp_client_id,
                task_id=getattr(req, "task_id", None),
                error_msg=error_msg,
                rpc_id=req.rpc_id,
            )
        try:
            if isinstance(req, RegisterDPClientRequest):
                # A rejected registration may have no socket in the client table.
                reply = self.client_manager.open_reply_socket(self.context, req.client_recv_port)
                try:
                    reply.send_pyobj(response)
                finally:
                    reply.close(linger=1000)
            elif self.client_manager.is_current(req):
                self._reply(req, response)
        except Exception as send_exc:
            flexkv_logger.error(
                f"Failed to send error response to DP client {req.dp_client_id}: {send_exc}"
            )

    def _close_sockets(self) -> None:
        if getattr(self, "_sockets_closed", False):
            return
        self._sockets_closed = True
        client_manager = getattr(self, "client_manager", None)
        if client_manager is not None and hasattr(client_manager, "close_all"):
            with suppress(Exception):
                client_manager.close_all()
        recv_sock = getattr(self, "recv_from_client", None)
        if recv_sock is not None:
            with suppress(Exception):
                recv_sock.close(linger=0)
            self.recv_from_client = None
        ctx = getattr(self, "context", None)
        if ctx is not None:
            with suppress(Exception):
                ctx.destroy(linger=0)
            self.context = None

    def run(self) -> None:
        """Main server loop"""

        flexkv_logger.info("Servering waiting to be started")
        try:
            while True:
                req = self.recv_from_client.recv_pyobj()
                if isinstance(req, StartRequest):
                    flexkv_logger.info(f"Starting KVServer for DP client {req.dp_client_id}")
                    self.start_server()
                    break
                flexkv_logger.warning(f"Ignoring {type(req).__name__} before KVServer startup")
            self._running = True
            self.request_handlers[PrefetchControlRequest] = self._handle_prefetch_control
            while self._running:
                req = None
                try:
                    self._drain_pending_waits()
                    if self._pending_waits and not self.recv_from_client.poll(2):
                        continue
                    flexkv_logger.info("start waiting for req")
                    req = self.recv_from_client.recv_pyobj()
                    flexkv_logger.info(f"recv req: {type(req)} from DP client "
                                       f"(dp_client_id={req.dp_client_id})")

                    self._dispatch_request(req)

                except zmq.ZMQError as e:
                    flexkv_logger.error(f"ZMQ Error: {e}", exc_info=True)
                    self._send_error_reply_if_needed(req, e)
                except Exception as e:
                    flexkv_logger.error(f"Error: {e}", exc_info=True)
                    self._send_error_reply_if_needed(req, e)
        finally:
            # Cleanup after shutdown
            flexkv_logger.info("Server shutting down, cleaning up...")
            engine = getattr(self, "kv_task_engine", None)
            if engine is not None:
                try:
                    engine.shutdown()
                except Exception:
                    flexkv_logger.error("Error shutting down kv_task_engine", exc_info=True)
            self._close_sockets()
            flexkv_logger.info("Server shutdown complete")


    def _verify_model_config(self, model_config: ModelConfig) -> None:
        """Verify that client's model config matches server's config."""
        skip_fields = {"dp_rank"}
        for field in fields(ModelConfig):
            if field.name in skip_fields:
                continue
            client_val = getattr(model_config, field.name)
            server_val = getattr(self.model_config, field.name)
            assert client_val == server_val, \
                f"ModelConfig.{field.name} mismatch: client={client_val}, server={server_val}"

    # Request Handler Methods

    def _handle_start_request(self, req: StartRequest) -> None:
        """Handle start request"""
        flexkv_logger.info(f"Received start request from DP client "
                           f"(dp_client_id={req.dp_client_id})")

    def _handle_register_dp_client_request(self, req: RegisterDPClientRequest) -> None:
        """Handle DP client registration request"""
        self._verify_model_config(req.model_config)
        for name in ("swa", "mamba"):
            expected = getattr(req, f"{name}_enabled", None)
            if expected is not None:
                pool = getattr(self.kv_task_engine.cache_config, name, None)
                if expected != bool(pool is not None and pool.enabled):
                    raise ValueError(f"FlexKV {name.upper()} capability mismatch between client and server")
        existing = self.client_manager.client_dict.get(req.dp_client_id)
        same_endpoint = existing is not None and existing.client_recv_port == req.client_recv_port
        if (req.client_generation or req.server_instance_id) and (
            not same_endpoint or not self.client_manager.is_current(req)
        ):
            raise ValueError("stale DP client registration")
        if existing is not None and not same_endpoint:
            self._cleanup_dp_client_resources(req.dp_client_id, existing.generation)
        generation = self.client_manager.register_dp_client(
            self.context, req.dp_client_id, req.client_recv_port,
        )
        self._reply(req, RegisterDPClientResponse(
            req.dp_client_id, generation, self.client_manager.server_instance_id,
        ))

    def _handle_is_ready_request(self, req: IsReadyRequest) -> None:
        """Handle ready state check request"""
        is_ready = self.kv_task_engine.is_ready()
        response = Response(dp_client_id=req.dp_client_id, is_ready=is_ready)
        self._reply(req, response)

    def _handle_get_request(self, req: GetRequest) -> None:
        """Handle Get request"""
        self._validate_task_ids(req, (req.task_id,))
        req_id = self.kv_task_engine.get_async(
            task_id=req.task_id,
            token_ids=req.token_ids,
            slot_mapping=req.slot_mapping,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            namespace=req.namespace,
        )

    def _handle_put_request(self, req: PutRequest) -> None:
        """Handle Put request"""
        self._validate_task_ids(req, (req.task_id,))
        req_id = self.kv_task_engine.put_async(
            token_ids=req.token_ids,
            slot_mapping=req.slot_mapping,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
        )

    def _handle_get_match_request(self, req: GetMatchRequest) -> None:
        """Handle GetMatch request"""
        self._validate_task_ids(req, (req.task_id,))
        req_id, mask = self.kv_task_engine.get_match(
            token_ids=req.token_ids,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            cpu_only=req.cpu_only,
            task_id=req.task_id,
            namespace=req.namespace,
            swa_aware=req.swa_aware,
            **({"mamba_aware": True} if getattr(req, "mamba_aware", False) else {}),
            **({"mamba_draft_only": True} if getattr(req, "mamba_draft_only", False) else {}),
            **({"count_only": True} if getattr(req, "count_only", False) else {}),
            **({"prepared_prefix": req.prepared_prefix}
               if getattr(req, "prepared_prefix", None) is not None else {}),
        )
        response = Response(dp_client_id=req.dp_client_id,
                            task_id=req_id, mask=mask)
        self._reply(req, response)

    def _handle_put_match_request(self, req: PutMatchRequest) -> None:
        """Handle PutMatch request"""
        self._validate_task_ids(req, (req.task_id,))
        req_id, mask = self.kv_task_engine.put_match(
            token_ids=req.token_ids,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
            skip_empty=req.skip_empty,
            **({"mamba_aware": True} if getattr(req, "mamba_aware", False) else {}),
        )
        response = Response(dp_client_id=req.dp_client_id,
                            task_id=req_id, mask=mask)
        self._reply(req, response)

    def _handle_put_match_batch_request(self, req: PutMatchBatchRequest) -> None:
        self._validate_task_ids(req, (record["task_id"] for record in req.requests))
        results = self.kv_task_engine.put_match_batch(req.requests, dp_client_id=req.dp_client_id)
        self._reply(req, PutMatchBatchResponse(results=results))

    def _handle_prefetch_request(self, req: PrefetchRequest) -> None:
        """Handle Prefetch request"""
        self._validate_task_ids(req, (req.task_id,))
        task_id = self.kv_task_engine.prefetch_async(
            token_ids=req.token_ids,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
            swa_aware=req.swa_aware,
            **({"mamba_aware": True} if getattr(req, "mamba_aware", False) else {}),
        )

    def _handle_prefetch_control(self, req):
        # IPC protocol is local, just like existing KVServer RPC. Never connect
        # to arbitrary network endpoints supplied as a reply address.
        if not re.fullmatch(r"ipc:///tmp/flexkv-prefetch-[0-9a-f]{32}", req.reply_port):
            flexkv_logger.error("Invalid prefetch control reply endpoint")
            return
        result = None
        error = None
        try:
            if req.protocol_version != 1:
                raise ValueError("unsupported prefetch protocol version")
            if not self.client_manager.is_current(req):
                raise ValueError("stale or unregistered prefetch client")
            owner = (req.dp_client_id, req.client_generation)
            if req.action == "cpu_prefix_probe_capabilities":
                cache = self.kv_task_engine.cache_engine
                self._reply_prefetch_control(req, {
                    "protocol_version": 1,
                    "tokens_per_block": cache.tokens_per_block,
                    "supported": bool(cache.index_accel and cache.cache_config.enable_cpu
                                      and not cache.cache_config.enable_p2p_cpu),
                }, None)
                return
            # Retain ownership only while the bounded coordinator ledger does.
            runtime = self.kv_task_engine._runtime
            live = runtime.call(
                lambda: set(self.kv_task_engine._prefetch.sessions)
                | set(self.kv_task_engine._prefetch.expired)
            ) if runtime else set()
            self._prefetch_clients = {h: cid for h, cid in self._prefetch_clients.items() if h in live}
            payload = dict(req.payload)
            for handle in list(payload.get("handles", ())) + list(payload.get("demand_handles", ())):
                if self._prefetch_clients.get(handle) != owner:
                    raise ValueError("prefetch handle belongs to another client")
            if "handle" in payload and self._prefetch_clients.get(payload["handle"]) != owner:
                raise ValueError("unknown prefetch handle or client")
            if req.action == "capabilities":
                result = self.kv_task_engine.prefetch_capabilities()
            elif req.action == "start":
                result = self.kv_task_engine.start_prefetch(dp_client_id=req.dp_client_id, **payload)
                self._prefetch_clients[result] = owner
            elif req.action == "progress":
                result = self.kv_task_engine.progress_prefetch(**payload)
            elif req.action == "stop":
                result = self.kv_task_engine.stop_prefetch(**payload)
            elif req.action == "release":
                result = self.kv_task_engine.release_prefetch(**payload)
            else:
                raise ValueError("unknown prefetch control action")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._reply_prefetch_control(req, result, error)

    def _reply_prefetch_control(self, req, result, error):
        reply = get_zmq_socket(self.context, zmq.SocketType.PUSH, req.reply_port, False)
        try:
            reply.setsockopt(zmq.SNDTIMEO, 100)
            reply.send_pyobj(PrefetchControlResponse(result, error, rpc_id=req.rpc_id))
        finally:
            reply.close(linger=100)

    def _get_pp_stage_coordinator(self):
        coord = getattr(self, "_pp_stage_coordinator", None)
        if coord is None:
            from flexkv.kvtask import PPStageMappingCoordinator

            def _on_ready(task_id, full_map, mamba_map, draft_pages=None):
                pp_summary = {
                    r: (
                        int(mamba_map[r][0]) if mamba_map is not None and len(mamba_map[r]) else None,
                        full_map[r][:4].tolist() if len(full_map[r]) else [],
                    )
                    for r in sorted(full_map.keys())
                }
                flexkv_logger.info(
                    f"[FlexKV-PP-Map] launching task_id={task_id} per-PP mappings "
                    f"(pp_rank -> (mamba_slot, full_slots[:4])): {pp_summary}"
                )
                self.kv_task_engine.launch_tasks(
                    task_ids=[task_id],
                    slot_mappings=[full_map[0]],
                    mamba_slot_mappings=[mamba_map[0]] if mamba_map is not None else None,
                    pp_slot_mappings=[full_map],
                    pp_mamba_slot_mappings=[mamba_map] if mamba_map is not None else None,
                    **({"mamba_draft_gpu_blocks": [draft_pages]} if draft_pages is not None else {}),
                    as_batch=False,
                    layerwise_transfer=False,
                )

            def _on_abort(task_id, reason):
                flexkv_logger.warning(
                    f"[FlexKV-PP-Map] aborting task_id={task_id}: {reason}"
                )
                self.kv_task_engine.cancel_tasks([task_id])

            coord = PPStageMappingCoordinator(
                pp_size=self.model_config.pp_size,
                on_ready=_on_ready,
                on_abort=_on_abort,
            )
            self._pp_stage_coordinator = coord
        return coord

    def _send_pp_reply(self, req, response):
        if not re.fullmatch(r"ipc:///tmp/flexkv_pp_reply_[0-9]+_[0-9]+_[0-9]+", req.reply_addr):
            raise ValueError("Invalid PP reply endpoint")
        reply = get_zmq_socket(self.context, zmq.SocketType.PUSH, req.reply_addr, False)
        try:
            reply.setsockopt(zmq.SNDTIMEO, 1000)
            response.rpc_id = req.rpc_id
            reply.send_pyobj(response)
        finally:
            reply.close(linger=1000)

    def _handle_launch_pp_stage_load_request(
        self, req: LaunchPPStageLoadRequest
    ) -> None:
        error = None
        stage_task_id = -1
        try:
            self._validate_task_ids(req, [req.task_id])
            stage_task_id = self.kv_task_engine.launch_pp_stage_load(
                parent_task_id=req.task_id,
                pp_rank=req.pp_rank,
                slot_mapping=req.slot_mapping,
                mamba_slot_mapping=req.mamba_slot_mapping,
                layerwise_transfer=req.layerwise_transfer,
                counter_id=req.counter_id,
                **({"mamba_draft_gpu_blocks": req.mamba_draft_gpu_blocks}
                   if getattr(req, "mamba_draft_gpu_blocks", None) is not None else {}),
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._send_pp_reply(req,
            Response(
                dp_client_id=req.dp_client_id,
                task_id=stage_task_id,
                error_msg=error,
            )
        )

    def _handle_wait_pp_stage_load_request(
        self, req: WaitPPStageLoadRequest
    ) -> None:
        self._validate_task_ids(req, req.wait_task_ids)
        self._pending_waits.append((req, time.monotonic() + max(0, req.wait_timeout), {}))

    def _handle_cancel_pp_stage_load_request(
        self, req: CancelPPStageLoadRequest
    ) -> None:
        self._validate_task_ids(req, [req.task_id])
        self.kv_task_engine.cancel_pp_stage_load(
            parent_task_id=req.task_id,
            pp_rank=req.pp_rank,
            reason=req.reason or None,
        )

    def _handle_report_pp_stage_mapping_request(
        self, req: ReportPPStageMappingRequest
    ) -> None:
        self._validate_task_ids(req, [req.task_id])
        coord = self._get_pp_stage_coordinator()
        coord.report(
            task_id=req.task_id,
            pp_rank=req.pp_rank,
            slot_mapping=req.slot_mapping,
            mamba_slot_mapping=req.mamba_slot_mapping,
            failed=req.failed,
            error=req.error,
            **({"mamba_draft_gpu_blocks": req.mamba_draft_gpu_blocks}
               if getattr(req, "mamba_draft_gpu_blocks", None) is not None else {}),
        )

    def _handle_launch_task_request(self, req: LaunchTaskRequest) -> None:
        """Handle LaunchTask request"""
        self._validate_task_ids(req, req.task_ids)
        if req.as_batch:
            self._validate_task_ids(req, (req.batch_id,))
        task_ids = self.kv_task_engine.launch_tasks(
            task_ids=req.task_ids,
            slot_mappings=req.slot_mappings,
            swa_slot_mappings=req.swa_slot_mappings,
            **({"mamba_slot_mappings": req.mamba_slot_mappings}
               if req.mamba_slot_mappings is not None else {}),
            as_batch=req.as_batch,
            batch_id=req.batch_id,
            layerwise_transfer=req.layerwise_transfer,
            counter_id=req.counter_id,
        )
        if req.rpc_id:
            self._reply(req, LaunchTaskResponse(task_ids=task_ids))

    def _handle_cancel_task_request(self, req: CancelTaskRequest) -> None:
        """Handle CancelTask request"""
        self._validate_task_ids(req, req.task_ids)
        self.kv_task_engine.cancel_tasks(req.task_ids)
        if req.rpc_id:
            self._reply(req, Response(dp_client_id=req.dp_client_id))

    def _handle_wait_request(self, req: WaitRequest) -> None:
        """Handle Wait request"""
        self._validate_task_ids(req, req.wait_task_ids)
        self._pending_waits.append((req, time.monotonic() + max(0, req.wait_timeout), {}))

    def _drain_pending_waits(self):
        from flexkv.common.request import KVResponse, KVResponseStatus
        coord = getattr(self, "_pp_stage_coordinator", None)
        for entry in list(self._pending_waits):
            req, deadline, results = entry
            if not self.client_manager.is_current(req):
                self._pending_waits.remove(entry)
                continue
            pending = [tid for tid in req.wait_task_ids if tid not in results]
            ready_to_poll = [
                tid for tid in pending
                if coord is None or coord.status(tid)[0] != "pending"
            ]
            try:
                engine = self.kv_task_engine
                runtime = getattr(engine, "_runtime", None)
                if not ready_to_poll:
                    current = {}
                elif runtime is None:
                    current = engine._wait_impl(
                        ready_to_poll, timeout=0, completely=req.completely, only_return_finished=True,
                    )
                else:
                    current = runtime.call(
                        engine._wait_impl, ready_to_poll, timeout=0,
                        completely=req.completely, only_return_finished=True,
                    )
                results.update(current)
                pending = [tid for tid in pending if tid not in results]
                if pending and time.monotonic() < deadline:
                    continue
                results.update({tid: KVResponse(KVResponseStatus.TIMEOUT, tid, None) for tid in pending})
                response = Response(dp_client_id=req.dp_client_id, status=results)
            except Exception as exc:
                # A dead runtime still needs to reply to a pending wait.
                response = Response(
                    dp_client_id=req.dp_client_id,
                    error_msg=str(exc),
                    status={tid: KVResponse(KVResponseStatus.FAILED, tid, None) for tid in pending},
                )
            self._pending_waits.remove(entry)
            try:
                if isinstance(req, WaitPPStageLoadRequest):
                    self._send_pp_reply(req, response)
                else:
                    self._reply(req, response)
            except zmq.ZMQError as exc:
                flexkv_logger.warning(f"Could not reply to DP client {req.dp_client_id} wait: {exc}")

    def _handle_try_wait_request(self, req: TryWaitRequest) -> None:
        """Handle TryWait request"""
        self._validate_task_ids(req, req.try_wait_task_ids)
        coord = getattr(self, "_pp_stage_coordinator", None)
        poll_ids = [
            tid for tid in req.try_wait_task_ids
            if coord is None or coord.status(tid)[0] != "pending"
        ]
        kv_responses = self.kv_task_engine.try_wait(poll_ids) if poll_ids else {}
        response = Response(dp_client_id=req.dp_client_id, status=kv_responses)
        self._reply(req, response)

    def _handle_shutdown_request(self, req: ShutdownRequest) -> None:
        """Handle shutdown request"""
        flexkv_logger.info(f"Received shutdown request from DP client "
                           f"(dp_client_id={req.dp_client_id})")
        self._running = False

    def _cleanup_dp_client_resources(self, dp_client_id: int, client_generation: int) -> None:
        """Release prefetch sessions, pending waits, and unlaunched tasks for one DP client."""
        prefetch_clients = getattr(self, "_prefetch_clients", None)
        if (prefetch_clients
                and getattr(self.kv_task_engine, "_runtime", None) is not None):
            for handle, owner in list(prefetch_clients.items()):
                if owner == (dp_client_id, client_generation):
                    self.kv_task_engine.release_prefetch(handle)
                    prefetch_clients.pop(handle, None)
        coordinator = getattr(self, "_pp_stage_coordinator", None)
        if coordinator is not None:
            coordinator.forget_generation(client_generation)
        pending_waits = getattr(self, "_pending_waits", None)
        if pending_waits is not None:
            self._pending_waits = [
                entry for entry in pending_waits
                if (entry[0].dp_client_id, entry[0].client_generation)
                != (dp_client_id, client_generation)
            ]
        cancel_unlaunched = getattr(
            self.kv_task_engine, "cancel_unlaunched_tasks_for_client", None
        )
        if callable(cancel_unlaunched):
            cancel_unlaunched(dp_client_id, client_generation)
        clear_results = getattr(self.kv_task_engine, "clear_client_task_results", None)
        if callable(clear_results):
            clear_results(client_generation)

    def _handle_unregister_dp_client_request(self, req: UnregisterDPClientRequest) -> None:
        """Detach one client while leaving the shared server running."""
        flexkv_logger.info(f"Received unregister request from DP client "
                           f"(dp_client_id={req.dp_client_id})")
        self._cleanup_dp_client_resources(req.dp_client_id, req.client_generation)
        if req.rpc_id:
            try:
                self._reply(req, Response(dp_client_id=req.dp_client_id))
            finally:
                # Keep the queued acknowledgement eligible for delivery after close.
                self.client_manager.delete_dp_client(req.dp_client_id, linger=1000)
        else:
            self.client_manager.delete_dp_client(req.dp_client_id)

    def _handle_reset_request(self, req: ResetRequest) -> None:
        """Handle cache-reset request: drop radix tree + mempool on all tiers.

        Synchronous (mirrors _handle_is_ready_request): replies only after the
        reset has completed, so the client's reset() blocks until done.
        """
        flexkv_logger.info(f"Received reset request from DP client "
                           f"(dp_client_id={req.dp_client_id})")
        error_msg = None
        try:
            self.kv_task_engine.reset_cache()
        except Exception as e:  # noqa: BLE001
            error_msg = str(e)
            flexkv_logger.error(f"reset_cache failed on server: {error_msg}")
        response = Response(dp_client_id=req.dp_client_id, error_msg=error_msg)
        self._reply(req, response)

    def __del__(self) -> None:
        engine = getattr(self, "kv_task_engine", None)
        if engine is not None:
            with suppress(Exception):
                engine.shutdown()
        self._close_sockets()

    def _handle_cpu_prefix_probe_request(self, req):
        try:
            if req.protocol_version != 1:
                raise ValueError("unsupported CPU probe protocol version")
            hits, errors = self.kv_task_engine.peek_cpu_prefix_batch(req.specs)
            response = CpuPrefixProbeResponse(hits, errors)
        except Exception as exc:
            response = CpuPrefixProbeResponse(error_msg=f"{type(exc).__name__}: {exc}")
        self._reply(req, response)


if __name__ == "__main__":
    import torch
    num_layers = 32
    num_kv_heads = 8
    head_size = 128
    num_cpu_blocks = 300
    num_gpu_blocks = 30
    tp_size = 2
    tokens_per_block = 4

    gpu_kv_layout = KVCacheLayout(
        type=KVCacheLayoutType.LAYERFIRST,
        num_layer=num_layers,
        num_block=num_gpu_blocks,
        tokens_per_block=tokens_per_block,
        num_head=num_kv_heads//tp_size,
        head_size=head_size,
        kv_dim=2,
        num_kv_heads=num_kv_heads,
    )

    model_config = ModelConfig(num_layers=num_layers,
                                num_kv_heads=num_kv_heads,
                                head_size=head_size,
                                kv_dim=2,
                                tp_size=tp_size,
                                dtype=torch.float16)

    cache_config = CacheConfig(enable_cpu=True,
                                enable_ssd=False,
                                enable_remote=False,
                                enable_gds=False,
                                tokens_per_block=tokens_per_block,
                                num_cpu_blocks=num_cpu_blocks,)

    kv_server = KVServer(
        model_config,
        cache_config,
        gpu_register_port="ipc:///tmp/tmp6isie_et_gpu_register",
        server_recv_port="ipc:///tmp/tmp6isie_et",
    )
    kv_server.run()
