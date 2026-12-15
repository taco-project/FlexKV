from flexkv.server.request import CpuPrefixProbeRequest, CpuPrefixProbeResponse
import time
from itertools import count
import os
from contextlib import suppress
from concurrent.futures import Future
import uuid
from multiprocessing import Queue
import socket
from threading import Lock, Thread
from multiprocessing.connection import Connection
from queue import Queue as ThreadQueue
from typing import Dict, List, Optional, Tuple, Callable

import tempfile
import torch
import zmq
import numpy as np

from flexkv.common.config import ModelConfig, CacheConfig, LayerGroupSpec
from flexkv.common.debug import flexkv_logger
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout
from flexkv.common.request import KVLaunchPreDispatchError, KVResponseStatus, KVResponse
from flexkv.server.utils import get_zmq_socket
from flexkv.server.request import (
    DP_TASK_SEQUENCE_BITS,
    RegisterDPClientRequest,
    RegisterDPClientResponse,
    RegisterTPClientRequest,
    IsReadyRequest,
    PutRequest,
    GetRequest,
    PutMatchRequest, PutMatchBatchRequest, PP_STAGE_SEQUENCE_START,
    GetMatchRequest,
    LaunchTaskRequest,
    LaunchTaskResponse,
    CancelTaskRequest,
    WaitRequest,
    TryWaitRequest,
    CheckRunningRequest,
    StartRequest,
    ShutdownRequest,
    UnregisterDPClientRequest,
    ResetRequest,
    PrefetchRequest,
    Response
)

_RPC_IDS = count(1)
_SHUTDOWN_RPC_TIMEOUT_MS = 1000


def _get_server_rpc_timeout_ms() -> int:
    raw = os.environ.get("FLEXKV_SERVER_RPC_TIMEOUT_MS", "30000")
    try:
        value = int(raw)
    except ValueError:
        flexkv_logger.warning(
            f"Invalid FLEXKV_SERVER_RPC_TIMEOUT_MS={raw!r}; defaulting to 30000 ms"
        )
        return 30000
    # ZMQ uses -1 for infinite timeout and 0 for non-blocking; map <=0 to infinite.
    return -1 if value <= 0 else value


class _RPCReceiver:
    """Own the PULL socket after startup and deliver replies by RPC ID."""

    def __init__(self, reply_socket):
        self._pending = {}
        self._lock = Lock()
        self._error = None
        stop_read, self._stop_write = socket.socketpair()
        self.thread = Thread(
            target=self._run, args=(reply_socket, stop_read),
            name="flexkv-dp-rpc-receiver", daemon=True,
        )
        try:
            self.thread.start()
        except BaseException:
            stop_read.close()
            self._stop_write.close()
            raise

    def expect(self, rpc_id):
        future = Future()
        with self._lock:
            if self._error is not None:
                raise RuntimeError(self._error)
            self._pending[rpc_id] = future
        return future

    def forget(self, rpc_id):
        with self._lock:
            self._pending.pop(rpc_id, None)

    def _run(self, reply_socket, stop_read):
        error = "FlexKV DP client is closed"
        try:
            poller = zmq.Poller()
            poller.register(reply_socket, zmq.POLLIN)
            stop_fd = stop_read.fileno()
            poller.register(stop_fd, zmq.POLLIN)
            while True:
                ready = dict(poller.poll())
                if stop_fd in ready:
                    break
                response = reply_socket.recv_pyobj()
                with self._lock:
                    future = self._pending.pop(getattr(response, "rpc_id", None), None)
                if future is not None:
                    future.set_result(response)
        except Exception as exc:
            error = f"FlexKV DP receiver failed: {exc}"
        finally:
            with self._lock:
                self._error = error
                pending = self._pending
                self._pending = {}
            for future in pending.values():
                future.set_exception(RuntimeError(error))
            reply_socket.close(linger=0)
            stop_read.close()

    def close(self):
        # Closing the writer signals EOF to the poller, including when idle.
        self._stop_write.close()
        self.thread.join()


class KVDPClient:
    def __init__(
        self,
        server_recv_port: str,
        model_config: ModelConfig,
        dp_client_id: int,
        swa_enabled: Optional[bool] = None,
        mamba_enabled: Optional[bool] = None,
    ):
        # Init inter-process communication
        self._context = zmq.Context(2)
        self._context.setsockopt(zmq.LINGER, 0)
        self._owns_context = True
        self._closed = False
        self._send_lock = Lock()
        self._registration_lock = Lock()
        self._receiver = None
        self._rpc_timeout_ms = _get_server_rpc_timeout_ms()
        self.send_to_server = None
        self.recv_from_server = None
        self._client_recv_path: Optional[str] = None

        try:
            self.send_to_server = get_zmq_socket(
                self._context, zmq.SocketType.PUSH, server_recv_port, False
            )
            self.send_to_server.setsockopt(zmq.SNDTIMEO, self._rpc_timeout_ms)
            self.send_to_server.setsockopt(zmq.LINGER, 0)

            tmp_file = tempfile.NamedTemporaryFile(delete=True)
            self._client_recv_path = tmp_file.name
            tmp_file.close()
            self.client_recv_port = f"ipc://{self._client_recv_path}"
            self.recv_from_server = get_zmq_socket(
                self._context, zmq.SocketType.PULL, self.client_recv_port, True
            )
            self.recv_from_server.setsockopt(zmq.RCVTIMEO, self._rpc_timeout_ms)
            self.recv_from_server.setsockopt(zmq.LINGER, 0)
            self._receiver = _RPCReceiver(self.recv_from_server)
        except Exception:
            self.close()
            raise

        self.dp_client_id = dp_client_id
        self.server_recv_port = server_recv_port
        self.model_config = model_config
        self.swa_enabled = swa_enabled
        self.mamba_enabled = mamba_enabled

        self._registration = (0, "")
        self._task_id_counter = 0
        self._task_id_lock = Lock()
        flexkv_logger.info(f"KVDPClient Initialized! [DP Client ID]: {self.dp_client_id}")

    def close(self) -> None:
        """Close ZMQ sockets, terminate owned context, and unlink IPC file."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        receiver = getattr(self, "_receiver", None)
        if receiver is not None:
            receiver.close()
        elif self.recv_from_server is not None:
            self.recv_from_server.close(linger=0)
        self.recv_from_server = None
        with self._send_lock:
            if self.send_to_server is not None:
                self.send_to_server.close(linger=0)
                self.send_to_server = None
        ctx = getattr(self, "_context", None)
        if ctx is not None and getattr(self, "_owns_context", False):
            with suppress(Exception):
                ctx.destroy(linger=0)
            self._context = None
        ipc_path = getattr(self, "_client_recv_path", None)
        if ipc_path:
            with suppress(FileNotFoundError, OSError):
                os.unlink(ipc_path)
            self._client_recv_path = None

    def __del__(self) -> None:
        if getattr(self, "_owns_context", False):
            self.close()

    @property
    def registration_identity(self):
        return self._registration

    @property
    def _client_generation(self) -> int:
        return self._registration[0]

    @property
    def _server_instance_id(self) -> str:
        return self._registration[1]

    def _send_rpc(self, req, op_name: str = "RPC", *, timeout_ms: Optional[int] = None) -> None:
        timeout_ms = self._rpc_timeout_ms if timeout_ms is None else timeout_ms
        deadline = time.monotonic() + timeout_ms / 1000 if timeout_ms >= 0 else None
        timeout_error = f"KVDPClient {self.dp_client_id}: {op_name} send timed out after {timeout_ms} ms"
        if not self._send_lock.acquire(timeout=timeout_ms / 1000 if deadline is not None else -1):
            raise TimeoutError(timeout_error)
        try:
            if self._closed:
                raise RuntimeError("FlexKV DP client is closed")
            req.client_generation, req.server_instance_id = self._registration
            sock = self.send_to_server
            try:
                sock.send_pyobj(req, flags=zmq.DONTWAIT)
                return
            except zmq.Again:
                pass

            while not self._closed:
                remaining = 100 if deadline is None else int((deadline - time.monotonic()) * 1000)
                if remaining <= 0:
                    raise TimeoutError(timeout_error)
                if sock.poll(min(remaining, 100), zmq.POLLOUT):
                    try:
                        sock.send_pyobj(req, flags=zmq.DONTWAIT)
                        return
                    except zmq.Again:
                        continue
            raise RuntimeError("FlexKV DP client is closed")
        finally:
            self._send_lock.release()

    def _call_rpc(self, req, op_name: str, timeout_ms: Optional[int] = None):
        req.rpc_id = next(_RPC_IDS)
        receiver = self._receiver
        future = receiver.expect(req.rpc_id)
        try:
            self._send_rpc(req, op_name, timeout_ms=timeout_ms)
            effective = self._rpc_timeout_ms if timeout_ms is None else timeout_ms
            try:
                return future.result(timeout=None if effective < 0 else effective / 1000)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"KVDPClient {self.dp_client_id}: {op_name} recv timed out after {effective} ms"
                ) from exc
        except BaseException:
            receiver.forget(req.rpc_id)
            raise

    def prefetch_control(self, action, **payload):
        """Isolated control RPC; a legacy wait never owns this reply socket.

        Each call owns its sockets in the calling thread. Only a local IPC
        endpoint is accepted by the server. Progress calls can be batched.
        """
        from flexkv.server.request import PrefetchControlRequest
        context = zmq.Context.instance()
        path = os.path.join("/tmp", "flexkv-prefetch-" + uuid.uuid4().hex)
        reply_port = "ipc://" + path
        reply = get_zmq_socket(context, zmq.SocketType.PULL, reply_port, True)
        send = get_zmq_socket(context, zmq.SocketType.PUSH, self.server_recv_port, False)
        try:
            send.setsockopt(zmq.SNDTIMEO, 1000)
            generation, instance_id = self._registration
            req = PrefetchControlRequest(
                self.dp_client_id, reply_port, action, payload,
                rpc_id=next(_RPC_IDS), client_generation=generation, server_instance_id=instance_id,
            )
            send.send_pyobj(req)
            if not reply.poll(30000):
                raise TimeoutError("prefetch control RPC timed out; submission outcome may be unknown")
            response = reply.recv_pyobj()
            if getattr(response, "rpc_id", None) != req.rpc_id:
                raise RuntimeError("unexpected prefetch control RPC response ID")
            if response.error:
                raise RuntimeError(response.error)
            return response.result
        finally:
            send.close(linger=0)
            reply.close(linger=0)
            with suppress(FileNotFoundError):
                os.unlink(path)

    def _get_task_id(self) -> int:
        with self._task_id_lock:
            generation, _ = self._registration
            if not generation:
                raise RuntimeError("DP client has not registered")
            if self._task_id_counter >= PP_STAGE_SEQUENCE_START:
                raise OverflowError("DP client task ID sequence exhausted")
            task_id = (generation << DP_TASK_SEQUENCE_BITS) | self._task_id_counter
            self._task_id_counter += 1
            return task_id

    def start_server_and_register(self) -> None:
        # start server and register
        req = StartRequest(self.dp_client_id)
        self._send_rpc(req, "start")
        self.register_to_server(self.model_config, self.client_recv_port)

    def register_to_server(
        self,
        model_config: ModelConfig,
        client_recv_port: str,
    ) -> None:
        register_req = RegisterDPClientRequest(
            dp_client_id=self.dp_client_id,
            model_config=model_config,
            client_recv_port=client_recv_port,
            swa_enabled=getattr(self, "swa_enabled", None),
            mamba_enabled=getattr(self, "mamba_enabled", None),
        )
        with self._registration_lock:
            response = self._call_rpc(register_req, "register")
            if response.error_msg:
                raise RuntimeError(f"DP client registration failed: {response.error_msg}")
            if (not isinstance(response, RegisterDPClientResponse)
                    or response.client_generation <= 0 or not response.server_instance_id):
                raise RuntimeError("missing DP client registration identity")
            registration = (response.client_generation, response.server_instance_id)
            with self._task_id_lock:
                if registration != self._registration:
                    self._registration = registration
                    self._task_id_counter = 0
                    self._cpu_prefix_probe_supported = None
        flexkv_logger.info(f"DP client {self.dp_client_id} registered to server")

    def is_ready(
        self,
    ) -> bool:
        req = IsReadyRequest(self.dp_client_id)
        response: Response = self._call_rpc(req, "is_ready")
        if response.error_msg:
            raise RuntimeError(f"flexkv is_ready failed on server: {response.error_msg}")
        return response.is_ready

    def reset(self) -> None:
        """Invalidate the shared FlexKV cache on the server (drop radix tree +
        mempool on every tier).

        Synchronous round-trip (mirrors is_ready): blocks until the server has
        finished resetting. Only ONE client needs to call this — the cache is
        global to the server process.
        """
        req = ResetRequest(self.dp_client_id)
        response: Response = self._call_rpc(req, "reset")
        if response.error_msg:
            raise RuntimeError(f"flexkv reset failed on server: {response.error_msg}")

    def put_async(
        self,
        token_ids: np.ndarray,
        slot_mapping: np.ndarray,
        token_mask: Optional[np.ndarray],
        namespace: Optional[List[str]] = None,
    ) -> int:
        req = PutRequest(
            dp_client_id=self.dp_client_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask if token_mask is not None else None,
            task_id=self._get_task_id(),
            namespace=namespace,
        )
        self._send_rpc(req, "put_async")
        return req.task_id

    def put_match(
        self,
        token_ids: np.ndarray,
        token_mask: Optional[np.ndarray],
        namespace: Optional[List[str]] = None,
        *,
        skip_empty: bool = False,
        mamba_aware: bool = False,
    ) -> Optional[Tuple[int, np.ndarray]]:
        req = PutMatchRequest(
            dp_client_id=self.dp_client_id,
            token_ids=token_ids,
            token_mask=token_mask if token_mask is not None else None,
            task_id=self._get_task_id(),
            namespace=namespace,
            skip_empty=skip_empty,
            mamba_aware=mamba_aware,
        )
        response: Response = self._call_rpc(req, "put_match")
        if response.error_msg is not None:
            flexkv_logger.error(f"put_match failed, error_msg: {response.error_msg}")
            raise RuntimeError(f"put_match failed on server: {response.error_msg}")
        return response.task_id, response.mask

    def put_match_batch(self, requests):
        records = [dict(request, task_id=self._get_task_id()) for request in requests]
        req = PutMatchBatchRequest(dp_client_id=self.dp_client_id, requests=records)
        response = self._call_rpc(req, "put_match_batch")
        if response.error_msg:
            raise RuntimeError(response.error_msg)
        return response.results

    def prefetch_async(
        self,
        token_ids: np.ndarray,
        namespace: Optional[List[str]] = None,
        swa_aware: bool = False,
        mamba_aware: bool = False,
    ) -> int:
        req = PrefetchRequest(
            dp_client_id=self.dp_client_id,
            token_ids=token_ids,
            task_id=self._get_task_id(),
            namespace=namespace,
            swa_aware=swa_aware,
            mamba_aware=mamba_aware,
        )
        self._send_rpc(req, "prefetch_async")
        return req.task_id

    def get_async(
        self,
        token_ids: np.ndarray,
        slot_mapping: np.ndarray,
        token_mask: Optional[np.ndarray],
        namespace: Optional[List[str]] = None,
    ) -> int:
        req = GetRequest(
            dp_client_id=self.dp_client_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            token_mask=token_mask if token_mask is not None else None,
            task_id=self._get_task_id(),
            namespace=namespace,
        )
        self._send_rpc(req, "get_async")
        return req.task_id

    def get_match(
        self,
        token_ids: np.ndarray,
        token_mask: Optional[np.ndarray],
        cpu_only: bool = False,
        namespace: Optional[List[str]] = None,
        swa_aware: bool = False,
        prepared_prefix=None,
        count_only=False,
        mamba_aware: bool = False,
        mamba_draft_only: bool = False,
    ) -> Optional[Tuple[int, np.ndarray]]:
        req = GetMatchRequest(
            dp_client_id=self.dp_client_id,
            token_ids=token_ids,
            token_mask=token_mask if token_mask is not None else None,
            cpu_only=cpu_only,
            task_id=self._get_task_id(),
            namespace=namespace,
            swa_aware=swa_aware,
            prepared_prefix=prepared_prefix,
            count_only=count_only,
            mamba_aware=mamba_aware,
            mamba_draft_only=mamba_draft_only,
        )
        response: Response = self._call_rpc(req, "get_match")
        if response.error_msg is not None:
            flexkv_logger.error(f"get_match failed, error_msg: {response.error_msg}")
            raise RuntimeError(f"get_match failed on server: {response.error_msg}")
        return (response.task_id if mamba_draft_only else req.task_id), response.mask

    def launch_tasks(
        self,
        task_ids: List[int],
        slot_mappings: List[np.ndarray],
        as_batch: bool = False,
        layerwise_transfer: bool = False,
        counter_id: int = 0,
        swa_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
        *,
        wait_for_dispatch: bool = False,
        mamba_slot_mappings: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[int]:
        batch_id = -1
        if as_batch:
            batch_id = self._get_task_id()
        req = LaunchTaskRequest(
            dp_client_id=self.dp_client_id,
            task_ids=task_ids,
            slot_mappings=slot_mappings,
            swa_slot_mappings=swa_slot_mappings,
            as_batch=as_batch,
            batch_id=batch_id,
            mamba_slot_mappings=mamba_slot_mappings,
            layerwise_transfer=layerwise_transfer,
            counter_id=counter_id,
        )
        expected_ids = [batch_id] if as_batch else task_ids
        if not wait_for_dispatch:
            self._send_rpc(req, "launch_tasks")
            return expected_ids

        response = self._call_rpc(req, "launch_tasks")
        if not isinstance(response, LaunchTaskResponse):
            raise RuntimeError("Invalid FlexKV launch response")
        if response.error_msg is not None:
            if response.pre_dispatch:
                raise KVLaunchPreDispatchError(response.error_msg)
            raise RuntimeError(response.error_msg)
        if response.task_ids != expected_ids:
            raise RuntimeError("FlexKV launch response contained unexpected task IDs")
        return expected_ids

    def _scheduler_poll_timeout_ms(self) -> int:
        # Used for idle progress and fire-and-forget cleanup on the scheduler.
        timeout = self._rpc_timeout_ms
        return min(timeout, 100) if timeout >= 0 else 100

    def cancel_tasks(
        self,
        task_ids: List[int],
        *,
        best_effort: bool = False,
        wait_for_reply: bool = False,
    ) -> None:
        req = CancelTaskRequest(self.dp_client_id, task_ids)
        timeout = self._scheduler_poll_timeout_ms() if best_effort else None
        if wait_for_reply:
            response = self._call_rpc(req, "cancel_tasks", timeout_ms=timeout)
            if response.error_msg:
                raise RuntimeError(response.error_msg)
        else:
            self._send_rpc(req, "cancel_tasks", timeout_ms=timeout)

    def wait(
        self,
        wait_task_ids: List[int],
        wait_timeout: float = 20.0,
        completely: bool = False,
    ) -> Optional[Dict[int, KVResponse]]:
        req = WaitRequest(self.dp_client_id, wait_task_ids, wait_timeout, completely)
        base_timeout_ms = getattr(self, "_rpc_timeout_ms", 30000)
        effective_timeout_ms: Optional[int] = None
        if base_timeout_ms > 0 and wait_timeout is not None:
            caller_ms = int(max(0.0, float(wait_timeout)) * 1000)
            if caller_ms >= base_timeout_ms:
                effective_timeout_ms = caller_ms + min(base_timeout_ms, 5000)
        response: Response = self._call_rpc(req, "wait", timeout_ms=effective_timeout_ms)
        if response.status is not None:
            for k, v in response.status.items():
                if v.status != KVResponseStatus.SUCCESS:
                    flexkv_logger.error(f"wait task {k} failed: {v.status}")
            return response.status
        if response.error_msg is not None:
            flexkv_logger.error(
                f"wait tasks: {wait_task_ids} in dp_client_id={self.dp_client_id} "
                f"failed on server: {response.error_msg}"
            )
            raise RuntimeError(f"wait failed on server: {response.error_msg}")
        flexkv_logger.error(f"wait tasks: {wait_task_ids} in dp_client_id={self.dp_client_id} failed.")
        return None

    def try_wait(
        self,
        try_wait_task_ids: List[int],
    ) -> Optional[Dict[int, KVResponse]]:
        req = TryWaitRequest(self.dp_client_id, try_wait_task_ids)

        timeout = None if try_wait_task_ids else self._scheduler_poll_timeout_ms()
        response: Response = self._call_rpc(req, "try_wait", timeout_ms=timeout)
        if response.status is not None:
            for k, v in response.status.items():
                if v.status != KVResponseStatus.SUCCESS:
                    flexkv_logger.error(f"try_wait task {k} failed: {v.status}")
            return response.status
        if response.error_msg is not None:
            flexkv_logger.error(
                f"try_wait tasks: {try_wait_task_ids} in dp_client_id={self.dp_client_id} "
                f"failed on server: {response.error_msg}"
            )
            raise RuntimeError(f"try_wait failed on server: {response.error_msg}")
        flexkv_logger.error(f"try_wait tasks: {try_wait_task_ids} in dp_client_id={self.dp_client_id} failed.")
        return None

    def shutdown(self) -> None:
        req = ShutdownRequest(self.dp_client_id)
        self._send_rpc(req, "shutdown", timeout_ms=_SHUTDOWN_RPC_TIMEOUT_MS)

    def unregister(self) -> None:
        """Detach this client without stopping the shared KVServer."""
        req = UnregisterDPClientRequest(self.dp_client_id)
        if not self._registration_lock.acquire(timeout=_SHUTDOWN_RPC_TIMEOUT_MS / 1000):
            raise TimeoutError("FlexKV DP client unregister timed out waiting for registration")
        try:
            if not self._client_generation:
                return
            response = self._call_rpc(req, "unregister", timeout_ms=_SHUTDOWN_RPC_TIMEOUT_MS)
            if response.error_msg:
                raise RuntimeError(f"FlexKV DP client unregister failed: {response.error_msg}")
            with self._task_id_lock:
                self._registration = (0, "")
        finally:
            self._registration_lock.release()

    def peek_cpu_prefix_batch(self, specs):
        if not specs:
            return [], []
        supported = getattr(self, "_cpu_prefix_probe_supported", None)
        if supported is None:
            # Use the existing isolated control envelope first. Older
            # servers reject its unknown action with an ordinary response,
            # rather than receiving a request class they cannot unpickle.
            try:
                caps = self.prefetch_control("cpu_prefix_probe_capabilities")
                supported = (isinstance(caps, dict)
                             and caps.get("protocol_version") == 1
                             and caps.get("supported") is True)
            except (RuntimeError, TimeoutError):
                supported = False
            self._cpu_prefix_probe_supported = supported
        if not supported:
            raise NotImplementedError("server does not support local no-pin CPU probes")
        response = self._call_rpc(
            CpuPrefixProbeRequest(self.dp_client_id, specs), "peek_cpu_prefix_batch",
        )
        if not isinstance(response, CpuPrefixProbeResponse):
            err = getattr(response, "error_msg", None)
            if err:
                raise RuntimeError(f"CPU probe failed on server: {err}")
            raise RuntimeError("unexpected CPU probe response")
        if response.error_msg is not None:
            raise RuntimeError(response.error_msg)
        if len(response.hits) != len(specs) or len(response.errors) != len(specs):
            raise RuntimeError("CPU probe result count mismatch")
        for spec, hit, error in zip(specs, response.hits, response.errors):
            if error is not None and not isinstance(error, str):
                raise RuntimeError("malformed CPU probe error")
            if error is None and (isinstance(hit, bool) or not isinstance(hit, int) or hit < 0):
                raise RuntimeError("malformed CPU probe hit")
        return response.hits, response.errors



class KVTPClient:
    def __init__(
        self,
        gpu_register_port: str,
        dp_client_id: int,
        device_id: int,
        pp_rank: int = 0,
        intra_client_id: int = 0,
    ):
        """A TP-level GPU registration client."""
        # Init inter-process communication
        context = zmq.Context(2)
        self.send_to_server = get_zmq_socket(
            context, zmq.SocketType.PUSH, gpu_register_port, False
        )
        self.gpu_control_socket = get_zmq_socket(
            context, zmq.SocketType.REQ,
            f"{gpu_register_port}_control", False,
        )
        self.gpu_control_socket.setsockopt(zmq.RCVTIMEO, 120000)
        self.gpu_control_socket.setsockopt(zmq.SNDTIMEO, 120000)
        self._exported_handles: List[TensorSharedHandle] = []

        self.dp_client_id = dp_client_id
        self.pp_rank = pp_rank
        self.intra_client_id = intra_client_id
        self.device_id = device_id

        flexkv_logger.info(
            f"KVTPClient {device_id} Initialized! "
            f"(gpu_register_port={gpu_register_port}, "
            f"dp_client_id={dp_client_id}, pp_rank={pp_rank}, "
            f"intra_client_id={intra_client_id})")

    def set_slot_mapping(
        self, task_id: int, slot_mapping: np.ndarray | None, swa_slot_mapping: np.ndarray | None = None,
    ) -> None:
        """Send a task's local FULL and SWA mappings over the GPU-registration socket."""
        message = {
            'type': 'set_slot_mapping',
            'task_id': task_id,
            'slot_mapping': slot_mapping,
            'swa_slot_mapping': swa_slot_mapping,
        }
        try:
            self.send_to_server.send_pyobj(message, flags=zmq.NOBLOCK)
            flexkv_logger.debug(
                f"KVTPClient {self.device_id}: set_slot_mapping sent for task_id={task_id}"
            )
        except zmq.Again:
            flexkv_logger.warning(
                f"KVTPClient {self.device_id}: zmq.Again when sending set_slot_mapping, "
                f"retrying with blocking send..."
            )
            self.send_to_server.send_pyobj(message)
            flexkv_logger.info(
                f"KVTPClient {self.device_id}: set_slot_mapping sent (blocking retry) "
                f"for task_id={task_id}"
            )

    def clear_slot_mapping(self, task_id: int) -> None:
        """Discard an unpaired mapping over the same ordered scheduler socket."""
        self.set_slot_mapping(task_id, None)

    def suspend_gpu_mappings(self) -> int:
        self.gpu_control_socket.send_pyobj({
            "type": "suspend_gpu",
            "registration_key": (self.dp_client_id, self.intra_client_id),
        })
        response = self.gpu_control_socket.recv_pyobj()
        if not response.get("ok"):
            raise RuntimeError(
                f"FlexKV GPU unmap failed: {response.get('error')}"
            )
        for handle in self._exported_handles:
            handle.release_exported_vmm_handle()
        self._exported_handles = []
        return int(response.get("released_mappings", 0))

    def register_to_server(
        self,
        kv_caches: List[torch.Tensor],
        kv_layout: KVCacheLayout,
        override_device_id: Optional[int] = None,
        layer_groups: Optional[List[LayerGroupSpec]] = None,
        gpu_layouts: Optional[List[KVCacheLayout]] = None,
        handles_per_group: Optional[List[List[torch.Tensor]]] = None,
        swa_caches: Optional[List[torch.Tensor]] = None,
        swa_layout: Optional[KVCacheLayout] = None,
        swa_layer_groups: Optional[List[LayerGroupSpec]] = None,
        swa_gpu_layouts: Optional[List[KVCacheLayout]] = None,
        swa_handles_per_group: Optional[List[List[torch.Tensor]]] = None,
        resume: bool = False,
        layer_owner_ranks: Optional[List[int]] = None,
        mamba_layer_groups: Optional[List[LayerGroupSpec]] = None,
        mamba_gpu_layouts: Optional[List[KVCacheLayout]] = None,
        mamba_handles_per_group: Optional[List[List[torch.Tensor]]] = None,
    ) -> None:
        # Indexed by original layer id, shared by main KV and Index-K groups.
        # Legacy callers without a plan retain round-robin ownership checks.
        if layer_owner_ranks is not None and layer_groups is None:
            raise ValueError("layer_owner_ranks requires layer_groups")
        group_fields = (layer_groups, gpu_layouts, handles_per_group)
        if any(value is not None for value in group_fields) and not all(
            value is not None for value in group_fields
        ):
            raise ValueError(
                "layer_groups, gpu_layouts, and handles_per_group must be "
                "provided together"
            )
        if layer_groups is not None:
            if not (
                len(layer_groups) == len(gpu_layouts) == len(handles_per_group)
            ):
                raise ValueError("multi-group registration length mismatch")
            for group_idx, (spec, layout, group_handles) in enumerate(
                zip(layer_groups, gpu_layouts, handles_per_group)
            ):
                expected_handles = spec.num_layers
                if mamba_layer_groups is not None:
                    # Hybrid Full groups retain SGLang's K-list then V-list
                    # pointer order; MLA has one buffer per attention layer.
                    expected_handles *= layout.kv_dim
                if spec.num_layers != layout.num_layer or expected_handles != len(group_handles):
                    raise ValueError(
                        "multi-group layer count mismatch: "
                        f"group={group_idx} spec={spec.num_layers} "
                        f"layout={layout.num_layer} handles={len(group_handles)}"
                    )
                shard_size = getattr(spec, "layer_shard_size", 1)
                if shard_size > 1:
                    if self.pp_rank != 0 or not 0 <= self.intra_client_id < shard_size:
                        raise ValueError("Invalid layer-sharded GPU registration identity")
                    if layer_owner_ranks is not None and (
                        any(type(owner) is not int or not 0 <= owner < shard_size
                            for owner in layer_owner_ranks)
                        or any(not 0 <= layer_id < len(layer_owner_ranks)
                               for layer_id in spec.layer_indices)
                    ):
                        raise ValueError("Invalid layer-sharded GPU owner plan")
                    for layer_id, tensor in zip(spec.layer_indices, group_handles):
                        owner = (layer_id % shard_size if layer_owner_ranks is None
                                 else layer_owner_ranks[layer_id])
                        owned = owner == self.intra_client_id
                        if bool(tensor.numel()) != owned:
                            raise ValueError(
                                f"layer-sharded buffer ownership mismatch: layer={layer_id} "
                                f"rank={self.intra_client_id} owned={owned}"
                            )
        if not kv_caches or not kv_caches[0].is_cuda:
            raise ValueError("GPU blocks must be CUDA tensors")
        swa_group_fields = (
            swa_layer_groups,
            swa_gpu_layouts,
            swa_handles_per_group,
        )
        if any(value is not None for value in swa_group_fields) and not all(
            value is not None for value in swa_group_fields
        ):
            raise ValueError(
                "swa_layer_groups, swa_gpu_layouts, and "
                "swa_handles_per_group must be provided together"
            )
        if swa_layer_groups is not None and not (
            len(swa_layer_groups)
            == len(swa_gpu_layouts)
            == len(swa_handles_per_group)
        ):
            raise ValueError("SWA multi-group registration length mismatch")

        mamba_group_fields = (
            mamba_layer_groups, mamba_gpu_layouts, mamba_handles_per_group,
        )
        if any(value is not None for value in mamba_group_fields):
            if not all(value is not None for value in mamba_group_fields):
                raise ValueError("Mamba groups, layouts and handles must be provided together")
            if not mamba_layer_groups or not (
                len(mamba_layer_groups) == len(mamba_gpu_layouts)
                == len(mamba_handles_per_group)
            ):
                raise ValueError("Mamba multi-group registration length mismatch")
            for spec, layout, tensors in zip(*mamba_group_fields, strict=True):
                if spec.num_layers != layout.num_layer or spec.num_layers != len(tensors):
                    raise ValueError("Mamba multi-group layer count mismatch")
                if not tensors or any(not tensor.is_cuda for tensor in tensors):
                    raise ValueError("Mamba group blocks must be non-empty CUDA tensors")

        # Use override_device_id if provided, otherwise use self.device_id
        device_id = override_device_id if override_device_id is not None else self.device_id

        handles = []
        for _, tensor in enumerate(kv_caches):
            handle = TensorSharedHandle(tensor, device_id)
            handles.append(handle)

        # Build per-group shared handles when multi-group registration is requested
        # (heterogeneous KV layouts, including DSA/NSA indexer-as-group).
        handles_per_group_shared: Optional[List[List[TensorSharedHandle]]] = None
        if handles_per_group is not None:
            handles_per_group_shared = []
            for group_tensors in handles_per_group:
                group_handles = [TensorSharedHandle(t, device_id) for t in group_tensors]
                handles_per_group_shared.append(group_handles)

        # SWA dedicated pool handles (channel B): build CUDA IPC handles for
        # the sliding-window-attention GPU buffers so the FlexKV worker process
        # can map them independently of the main-KV pool.
        swa_handles_shared: Optional[List[TensorSharedHandle]] = None
        if swa_caches is not None and len(swa_caches) > 0:
            if not swa_caches[0].is_cuda:
                raise ValueError("SWA blocks must be CUDA tensors")
            swa_handles_shared = [TensorSharedHandle(t, device_id) for t in swa_caches]

        swa_handles_per_group_shared: Optional[
            List[List[TensorSharedHandle]]
        ] = None
        if swa_handles_per_group is not None:
            swa_handles_per_group_shared = []
            for group_tensors in swa_handles_per_group:
                if not group_tensors or not group_tensors[0].is_cuda:
                    raise ValueError("SWA group blocks must be non-empty CUDA tensors")
                swa_handles_per_group_shared.append(
                    [TensorSharedHandle(t, device_id) for t in group_tensors]
                )

        mamba_handles_per_group_shared = None
        if mamba_handles_per_group is not None:
            mamba_handles_per_group_shared = [
                [TensorSharedHandle(t, device_id) for t in tensors]
                for tensors in mamba_handles_per_group
            ]

        register_req = RegisterTPClientRequest(
            dp_client_id=self.dp_client_id,
            pp_rank=self.pp_rank,
            intra_client_id=self.intra_client_id,
            device_id=device_id,
            handles=handles,
            gpu_layout=kv_layout,
            layer_groups=layer_groups,
            gpu_layouts=gpu_layouts,
            handles_per_group=handles_per_group_shared,
            swa_handles=swa_handles_shared,
            swa_layout=swa_layout,
            swa_layer_groups=swa_layer_groups,
            swa_gpu_layouts=swa_gpu_layouts,
            swa_handles_per_group=swa_handles_per_group_shared,
            mamba_layer_groups=mamba_layer_groups,
            mamba_gpu_layouts=mamba_gpu_layouts,
            mamba_handles_per_group=mamba_handles_per_group_shared,
        )

        exported_handles = list(handles)
        for group in handles_per_group_shared or []:
            exported_handles.extend(group)
        exported_handles.extend(swa_handles_shared or [])
        for group in swa_handles_per_group_shared or []:
            exported_handles.extend(group)
        for group in mamba_handles_per_group_shared or []:
            exported_handles.extend(group)

        if resume:
            self.gpu_control_socket.send_pyobj({
                "type": "resume_gpu",
                "registration": register_req,
            })
            response = self.gpu_control_socket.recv_pyobj()
            if not response.get("ok"):
                raise RuntimeError(
                    f"FlexKV GPU remap failed: {response.get('error')}"
                )
            self._exported_handles = exported_handles
            flexkv_logger.info(
                f"KVTPClient {device_id}: post-wake registration accepted "
                f"(ready={response.get('ready')}, "
                f"registered={response.get('registered')})"
            )
            return

        try:
            self.send_to_server.send_pyobj(register_req, flags=zmq.NOBLOCK)
            self._exported_handles = exported_handles
            flexkv_logger.info(
                f"KVTPClient {device_id}: registration message sent "
                f"(dp_client_id={self.dp_client_id}, pp_rank={self.pp_rank}, "
                f"intra_client_id={self.intra_client_id}, "
                f"num_kv_caches={len(kv_caches)})")
        except zmq.Again:
            flexkv_logger.error(
                f"KVTPClient {device_id}: zmq.Again when sending registration "
                f"(send buffer full or no connection). Retrying with blocking send...")
            self.send_to_server.send_pyobj(register_req)
            self._exported_handles = exported_handles
            flexkv_logger.info(f"KVTPClient {device_id}: registration message sent (blocking retry)")


if __name__ == "__main__":
    num_layers = 32
    num_kv_heads = 8
    head_size = 128
    num_cpu_blocks = 300
    tp_size = 2
    tokens_per_block = 4

    model_config = ModelConfig(num_layers=num_layers,
                                num_kv_heads=num_kv_heads,
                                head_size=head_size,
                                kv_dim=2,
                                tp_size=tp_size,
                                dtype=torch.float16)
    dp_client = KVDPClient(
        "ipc:///tmp/tmp6isie_et",
        model_config=model_config,
        dp_client_id=0,
    )
