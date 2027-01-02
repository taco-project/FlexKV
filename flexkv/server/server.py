from collections import deque
from dataclasses import fields
from typing import Optional, Dict, List, Union

import tempfile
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
import subprocess
import textwrap

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.debug import flexkv_logger
from flexkv.cache.redis_meta import RedisMeta
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.kvtask import KVTaskEngine
from flexkv.server.utils import get_zmq_socket
from flexkv.server.request import (
    RegisterDPClientRequest,
    RegisterTPClientRequest,
    IsReadyRequest,
    PutRequest,
    GetRequest,
    PutMatchRequest,
    GetMatchRequest,
    LaunchTaskRequest,
    LaunchTaskResponse,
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

_INHERITED_ENV_PREFIXES = ("CUDA_", "NCCL_", "UCX_", "NIXL_", "MC_", "RADIXSHMEM_")


class DPClient:
    def __init__(
        self,
        dp_client_id: int,
        send_to_client: zmq.Socket,
    ):
        self.dp_client_id = dp_client_id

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

    def register_dp_client(
        self,
        context: zmq.Context,
        dp_client_id: int,
        client_recv_port: str,
    ) -> int:
        if dp_client_id in self.client_dict:
            flexkv_logger.error(f"DP client {dp_client_id} already registered.")
            raise RuntimeError(f"DP client {dp_client_id} already registered.")
        if len(self.client_dict) >= self.max_num_dp_client:
            flexkv_logger.error(
                f"DP client capacity full ({self.max_num_dp_client}). "
                f"Registration of {dp_client_id} failed."
            )
            raise RuntimeError(
                f"DP client capacity full ({self.max_num_dp_client}). "
                f"Cannot register {dp_client_id}."
            )
        send_to_client = get_zmq_socket(
            context, zmq.SocketType.PUSH, client_recv_port, False
        )

        self.client_dict[dp_client_id] = DPClient(
            dp_client_id=dp_client_id,
            send_to_client=send_to_client,
        )
        flexkv_logger.info(
            f"DP client {dp_client_id} registered successfully "
            f"({len(self.client_dict)}/{self.max_num_dp_client})"
        )

        return dp_client_id

    def delete_dp_client(self, dp_client_id: int) -> None:
        if dp_client_id not in self.client_dict:
            flexkv_logger.error(f"DP client: {dp_client_id} doesn't exist. Delete failed.")
            raise KeyError(f"DP client: {dp_client_id} doesn't exist. Delete failed.")
        self.client_dict.pop(dp_client_id)
        flexkv_logger.info(f"Delete DP client: {dp_client_id} succeeded.")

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
        # Init inter-process communication
        self.context = zmq.Context(2)
        self.recv_from_client = get_zmq_socket(
            self.context, zmq.SocketType.PULL, server_recv_port, True)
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
        self._drain_error: Optional[str] = None
        self._running = False

        # Request handler dispatch table
        self.request_handlers = {
            StartRequest: self._handle_start_request,
            RegisterDPClientRequest: self._handle_register_dp_client_request,
            IsReadyRequest: self._handle_is_ready_request,
            GetRequest: self._handle_get_request,
            PutRequest: self._handle_put_request,
            GetMatchRequest: self._handle_get_match_request,
            PutMatchRequest: self._handle_put_match_request,
            PrefetchRequest: self._handle_prefetch_request,
            WaitRequest: self._handle_wait_request,
            LaunchTaskRequest: self._handle_launch_task_request,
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
        from flexkv.common.cpu_affinity import apply_configured_cpu_affinity
        from flexkv.common.numa import reset_inherited_numa_binding
        reset_inherited_numa_binding("KVServer")
        apply_configured_cpu_affinity("KVServer")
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
                for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
                    if key in os.environ and key not in env:
                        env[key] = os.environ[key]
                # The device and transport setup the workers run under: without
                # it they can number GPUs differently (CUDA_DEVICE_ORDER), join
                # an MPS server the caller kept out of (CUDA_MPS_*), or lose the
                # UCX/NIXL/Mooncake settings of the peer transfers and the
                # radixshmem cluster settings (e.g. the Redis RHT password).
                for key, val in os.environ.items():
                    if key.startswith(_INHERITED_ENV_PREFIXES) and key not in env:
                        env[key] = val

            cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
            if cvd is not None and 'CUDA_VISIBLE_DEVICES' not in env:
                env['CUDA_VISIBLE_DEVICES'] = cvd

            # Serialize arguments
            args_data = pickle.dumps((model_config, cache_config, gpu_register_port, server_recv_port))

            # Start subprocess
            flexkv_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            server_script = textwrap.dedent(f'''
                import pickle
                import sys
                sys.path.insert(0, "{flexkv_root}")
                from flexkv.common.cpu_affinity import apply_configured_cpu_affinity
                from flexkv.common.numa import reset_inherited_numa_binding
                reset_inherited_numa_binding("KVServer")
                apply_configured_cpu_affinity("KVServer")
                from flexkv.server.server import KVServer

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

    def run(self) -> None:
        """Main server loop"""

        # TODO: handle error and return error response
        # TODO: support check finish
        flexkv_logger.info("Servering waiting to be started")
        req = self.recv_from_client.recv_pyobj()
        if isinstance(req, StartRequest):
            flexkv_logger.info(f"Received start request from DP client "
                               f"(dp_client_id={req.dp_client_id}), "
                               f"Starting server...")
            self.start_server()
        else:
            raise TypeError(f"Received RequestType: {type(req)} from DP client "
                            f"dp_client_id={req.dp_client_id} before the start request")
        self._running = True
        self.request_handlers[PrefetchControlRequest] = self._handle_prefetch_control
        while self._running:
            # A departing client will never send another wait. Poll once per
            # turn even under load, and block on recv again after the last graph.
            try:
                draining = self._drain_error is None and self.kv_task_engine.poll_detached_tasks()
            except Exception as exc:
                # A broken result pipe must not starve health or shutdown RPCs.
                # Keep the graph owned until shutdown can confirm completion.
                self._drain_error = f"Detached transfer polling failed: {exc}"
                self._is_ready = False
                flexkv_logger.error(self._drain_error, exc_info=True)
                draining = False
            try:
                self._drain_pending_waits()
                if (draining or self._pending_waits) and not self.recv_from_client.poll(2):
                    continue
                flexkv_logger.debug("start waiting for req")
                req = self.recv_from_client.recv_pyobj()
                # TryWait is a non-blocking poll issued from scheduler ticks;
                # logging it at INFO floods the log at thousands of lines/s.
                log_recv = (flexkv_logger.debug if isinstance(req, TryWaitRequest)
                            else flexkv_logger.info)
                log_recv(f"recv req: {type(req)} from DP client "
                         f"(dp_client_id={req.dp_client_id})")

                # Use dispatch table for request handling
                req_type = type(req)
                handler = self.request_handlers.get(req_type)

                if handler is None:
                    raise TypeError(f"Unrecognized RequestType: {req_type}")

                # Call the corresponding handler method
                handler(req)

                # If the request is a shutdown request, exit the loop
                if req_type == ShutdownRequest:
                    break

            except zmq.ZMQError as e:
                flexkv_logger.error(f"ZMQ Error: {e}", exc_info=True)
            except Exception as e:
                flexkv_logger.error(f"Error: {e}", exc_info=True)

        # Cleanup after shutdown
        flexkv_logger.info("Server shutting down, cleaning up...")
        if hasattr(self, 'kv_task_engine'):
            self.kv_task_engine.shutdown(final=True)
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
        self.client_manager.register_dp_client(
            self.context,
            dp_client_id=req.dp_client_id,
            client_recv_port=req.client_recv_port,
        )

    def _handle_is_ready_request(self, req: IsReadyRequest) -> None:
        """Handle ready state check request.

        ``is_ready()`` raises when the TransferManager subprocess died during
        startup. The client is blocked in a synchronous recv, and the run
        loop's ``except Exception`` would swallow the error without replying,
        so a failure that has a clear cause would surface as an unexplained
        hang. Report it as a response instead.
        """
        error_msg = getattr(self, "_drain_error", None)
        try:
            is_ready = error_msg is None and self.kv_task_engine.is_ready()
        except Exception as e:  # noqa: BLE001
            flexkv_logger.error(f"is_ready check failed: {e}", exc_info=True)
            is_ready = False
            error_msg = str(e)
        response = Response(dp_client_id=req.dp_client_id, is_ready=is_ready, error_msg=error_msg)
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def _handle_get_request(self, req: GetRequest) -> None:
        """Handle Get request"""
        req_id = self.kv_task_engine.get_async(
            task_id=req.task_id,
            token_ids=req.token_ids,
            slot_mapping=req.slot_mapping,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            namespace=req.namespace,
            block_hashes=getattr(req, "block_hashes", None),
        )

    def _handle_put_request(self, req: PutRequest) -> None:
        """Handle Put request"""
        req_id = self.kv_task_engine.put_async(
            token_ids=req.token_ids,
            slot_mapping=req.slot_mapping,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
            block_hashes=getattr(req, "block_hashes", None),
        )

    def _handle_get_match_request(self, req: GetMatchRequest) -> None:
        """Handle GetMatch request"""
        req_id, mask = self.kv_task_engine.get_match(
            token_ids=req.token_ids,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            cpu_only=req.cpu_only,
            task_id=req.task_id,
            namespace=req.namespace,
            block_hashes=getattr(req, "block_hashes", None),
            swa_aware=req.swa_aware,
        )
        response = Response(dp_client_id=req.dp_client_id,
                            task_id=req_id, mask=mask)
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def _handle_put_match_request(self, req: PutMatchRequest) -> None:
        """Handle PutMatch request"""
        req_id, mask = self.kv_task_engine.put_match(
            token_ids=req.token_ids,
            token_mask=req.token_mask,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
            swa=getattr(req, "swa", True),
            block_hashes=getattr(req, "block_hashes", None),
        )
        response = Response(dp_client_id=req.dp_client_id,
                            task_id=req_id, mask=mask)
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def _handle_prefetch_request(self, req: PrefetchRequest) -> None:
        """Handle Prefetch request"""
        task_id = self.kv_task_engine.prefetch_async(
            token_ids=req.token_ids,
            dp_client_id=req.dp_client_id,
            task_id=req.task_id,
            namespace=req.namespace,
            block_hashes=getattr(req, "block_hashes", None),
            swa_aware=req.swa_aware,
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
            if req.dp_client_id not in self.client_manager.client_dict:
                raise ValueError("unregistered prefetch client")
            # Retain ownership only while the bounded coordinator ledger does.
            runtime = self.kv_task_engine._runtime
            live = runtime.call(
                lambda: set(self.kv_task_engine._prefetch.sessions)
                | set(self.kv_task_engine._prefetch.expired)
            ) if runtime else set()
            self._prefetch_clients = {h: cid for h, cid in self._prefetch_clients.items() if h in live}
            payload = dict(req.payload)
            for handle in list(payload.get("handles", ())) + list(payload.get("demand_handles", ())):
                if self._prefetch_clients.get(handle) != req.dp_client_id:
                    raise ValueError("prefetch handle belongs to another client")
            if "handle" in payload and self._prefetch_clients.get(payload["handle"]) != req.dp_client_id:
                raise ValueError("unknown prefetch handle or client")
            if req.action == "capabilities":
                result = self.kv_task_engine.prefetch_capabilities()
            elif req.action == "start":
                result = self.kv_task_engine.start_prefetch(dp_client_id=req.dp_client_id, **payload)
                self._prefetch_clients[result] = req.dp_client_id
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
        reply = get_zmq_socket(self.context, zmq.SocketType.PUSH, req.reply_port, False)
        try:
            reply.setsockopt(zmq.SNDTIMEO, 100)
            reply.send_pyobj(PrefetchControlResponse(result, error))
        finally:
            reply.close(linger=100)

    def _handle_launch_task_request(self, req: LaunchTaskRequest) -> None:
        reply_port = req.reply_port
        if reply_port is not None and not re.fullmatch(
            r"ipc:///tmp/flexkv-launch-[0-9a-f]{32}", reply_port,
        ):
            raise ValueError("Invalid FlexKV layerwise launch reply endpoint")
        try:
            task_ids = self.kv_task_engine.launch_tasks(
                task_ids=req.task_ids,
                slot_mappings=req.slot_mappings,
                swa_slot_mappings=req.swa_slot_mappings,
                as_batch=req.as_batch,
                batch_id=req.batch_id,
                layerwise_transfer=req.layerwise_transfer,
                counter_id=req.counter_id,
            )
            response = LaunchTaskResponse(task_ids=task_ids)
        except Exception as exc:
            if reply_port is None:
                raise
            response = LaunchTaskResponse(error=f"{type(exc).__name__}: {exc}")
        if reply_port is not None:
            reply = get_zmq_socket(self.context, zmq.SocketType.PUSH, reply_port, False)
            try:
                reply.setsockopt(zmq.SNDTIMEO, 100)
                reply.send_pyobj(response)
            finally:
                reply.close(linger=100)

    def _handle_cancel_task_request(self, req: CancelTaskRequest) -> None:
        """Handle CancelTask request"""
        self.kv_task_engine.cancel_tasks(req.task_ids)

    def _handle_wait_request(self, req: WaitRequest) -> None:
        """Handle Wait request"""
        if getattr(self.kv_task_engine, "_runtime", None) is not None:
            self._pending_waits.append((req, time.monotonic() + max(0, req.wait_timeout), {}))
            return
        kv_responses = self.kv_task_engine.wait(
            req.wait_task_ids,
            timeout=req.wait_timeout,
            completely=req.completely,
        )
        response = Response(dp_client_id=req.dp_client_id, status=kv_responses)
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def _drain_pending_waits(self):
        from flexkv.common.request import KVResponse, KVResponseStatus
        for entry in list(self._pending_waits):
            req, deadline, results = entry
            pending = [tid for tid in req.wait_task_ids if tid not in results]
            try:
                current = self.kv_task_engine._runtime.call(
                    self.kv_task_engine._wait_impl, pending, timeout=0,
                    completely=req.completely, only_return_finished=True)
            except Exception as exc:
                # A dead runtime must not trap the server before recv(), which
                # would also prevent independent control RPCs returning errors.
                self._pending_waits.remove(entry)
                if req.dp_client_id in self.client_manager.client_dict:
                    self.client_manager.get_zmq(req.dp_client_id).send_pyobj(Response(
                        dp_client_id=req.dp_client_id,
                        error_msg=str(exc),
                        status={tid: KVResponse(KVResponseStatus.FAILED, tid, None) for tid in pending}))
                continue
            results.update(current)
            pending = [tid for tid in pending if tid not in results]
            if pending and time.monotonic() < deadline:
                continue
            results.update({tid: KVResponse(KVResponseStatus.TIMEOUT, tid, None) for tid in pending})
            self.client_manager.get_zmq(req.dp_client_id).send_pyobj(
                Response(dp_client_id=req.dp_client_id, status=results))
            self._pending_waits.remove(entry)

    def _handle_try_wait_request(self, req: TryWaitRequest) -> None:
        """Handle TryWait request"""
        kv_responses = self.kv_task_engine.try_wait(
            req.try_wait_task_ids,
        )
        response = Response(dp_client_id=req.dp_client_id, status=kv_responses)
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def _handle_shutdown_request(self, req: ShutdownRequest) -> None:
        """Handle shutdown request"""
        flexkv_logger.info(f"Received shutdown request from DP client "
                           f"(dp_client_id={req.dp_client_id})")
        self._running = False

    def _handle_unregister_dp_client_request(self, req: UnregisterDPClientRequest) -> None:
        """Detach one client while leaving the shared server running."""
        flexkv_logger.info(f"Received unregister request from DP client "
                           f"(dp_client_id={req.dp_client_id})")
        if getattr(self.kv_task_engine, "_runtime", None) is not None:
            for handle, client_id in list(self._prefetch_clients.items()):
                if client_id == req.dp_client_id:
                    self.kv_task_engine.release_prefetch(handle)
                    self._prefetch_clients.pop(handle, None)
        self._pending_waits = [entry for entry in self._pending_waits
                               if entry[0].dp_client_id != req.dp_client_id]
        self.kv_task_engine.unregister_dp_client(req.dp_client_id)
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
        result_zmq = self.client_manager.get_zmq(req.dp_client_id)
        result_zmq.send_pyobj(response)

    def __del__(self) -> None:
        self.kv_task_engine.shutdown()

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

    kv_server = KVServer(model_config, cache_config, "ipc:///tmp/tmp6isie_et")
    kv_server.run()
