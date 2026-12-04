"""Storage and IPC failure-path tests. No GPU or Redis server is required."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import ctypes
import errno
from fnmatch import fnmatchcase
from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import zmq

from flexkv.common.transfer import CompletedOp, TransferOpGraph
from flexkv.transfer.worker_op import TransferWorkerError
from tests.flexkv_cpu_test_support import load_control_plane


def _preload_storage_control_plane():
    """Load storage modules while the macOS pytest shim is active."""
    if sys.platform != "darwin" or find_spec("flexkv.c_ext") is not None:
        return
    load_control_plane()
    cdll = ctypes.CDLL

    def load_library(name, *args, **kwargs):
        if name == "libc.so.6":
            return cdll(None, *args, **kwargs)
        if name == "libcudart.so":
            return object()
        return cdll(name, *args, **kwargs)

    sys.modules["flexkv.c_ext"] = import_module("flexkv").c_ext
    try:
        with patch.object(ctypes, "CDLL", load_library):
            import_module("flexkv.cache.redis_meta")
            import_module("flexkv.transfer_manager")
    finally:
        del sys.modules["flexkv.c_ext"]


_preload_storage_control_plane()

from flexkv.cache import redis_meta  # noqa: E402
from flexkv.common import memory_handle  # noqa: E402
from flexkv.server.request import RegisterTPClientRequest  # noqa: E402
import flexkv.transfer_manager as tm  # noqa: E402


def test_redis_cleanup_matches_exact_node_and_its_pipeline_ranks():
    owned = {"meta:1", "meta:1:pp0", "meta:1:pp3", "CPUB:block:1:abc", "PCFSB:block:1:456"}
    other = {"meta:10", "meta:11", "meta:100", "meta:10:pp0", "meta:1:other", "CPUB:block:10:123", "node:1"}
    keys = owned | other

    def scan(cursor, match, count):
        matching = sorted(key for key in keys if fnmatchcase(key, match))
        return (1, matching[:1]) if cursor == 0 and len(matching) > 1 else (0, matching[cursor:])

    def delete(*requested):
        found = keys.intersection(requested)
        keys.difference_update(requested)
        return len(found)

    node = redis_meta.RedisNodeInfo.__new__(redis_meta.RedisNodeInfo)
    node._cleanup_done = True
    node._client = SimpleNamespace(scan=scan, delete=delete)
    node._cleanup_node_data(1)
    assert keys == other


@pytest.mark.parametrize("timeout", [None, "0.125"])
def test_redis_clients_get_timeouts_and_meta_reuses_pool(monkeypatch, timeout):
    if timeout is None:
        monkeypatch.delenv("FLEXKV_REDIS_SOCKET_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("FLEXKV_REDIS_SOCKET_TIMEOUT_S", timeout)
    factory = Mock(side_effect=lambda **kwargs: Mock())
    monkeypatch.setattr(redis_meta, "_redis", SimpleNamespace(Redis=factory))
    monkeypatch.setattr(redis_meta.atexit, "register", Mock())
    monkeypatch.setattr(redis_meta.signal, "signal", Mock())

    meta = redis_meta.RedisMeta("redis.test", 1234, password="pwd", decode_responses=False)
    meta.set_node_id(7)
    client = meta._client()
    client.rpush.return_value = 2
    assert meta.add_node_ids([15, 16]) == 2
    client.hgetall.return_value = {}
    assert meta.get_node_meta(9) == {}
    assert meta._client() is client
    node_client = meta.nodeinfo._get_client()
    assert node_client is not client

    assert factory.call_count == 2
    expected = float(timeout or "5.0")
    for call in factory.call_args_list:
        assert call.kwargs["socket_timeout"] == call.kwargs["socket_connect_timeout"] == expected
    assert factory.call_args_list[0].kwargs["decode_responses"] is False
    assert factory.call_args_list[1].kwargs["decode_responses"] is True


def test_redis_idle_subscription_keeps_connection():
    node = redis_meta.RedisNodeInfo.__new__(redis_meta.RedisNodeInfo)
    node._cleanup_done = True
    stop_event = threading.Event()
    node.scan_active_nodes = Mock()
    client = MagicMock()
    node._get_client = Mock(return_value=client)
    pubsub = client.pubsub.return_value.__enter__.return_value

    messages = iter([None, {"type": "message", "channel": "flexkv_node_id_updated"}])

    def read_message(timeout):
        assert timeout == 1.0
        try:
            return next(messages)
        except StopIteration:
            stop_event.set()
            return None

    pubsub.get_message.side_effect = read_message
    node._listener_worker(stop_event)
    node._get_client.assert_called_once()
    node.scan_active_nodes.assert_called_once()
    client.close.assert_called_once()
    assert pubsub.get_message.call_count == 3


def test_redis_subscription_reconnects_after_timeout():
    node = redis_meta.RedisNodeInfo.__new__(redis_meta.RedisNodeInfo)
    node._cleanup_done = True
    stop_event = threading.Event()
    stop_event.wait = Mock(return_value=False)
    node.scan_active_nodes = Mock()
    stalled, recovered = MagicMock(), MagicMock()
    node._get_client = Mock(side_effect=[stalled, recovered])
    stalled.pubsub.return_value.__enter__.return_value.get_message.side_effect = TimeoutError

    messages = iter([{"type": "message", "channel": "flexkv_node_id_updated"}])

    def receive(timeout):
        message = next(messages, None)
        if message is None:
            stop_event.set()
        return message

    recovered.pubsub.return_value.__enter__.return_value.get_message.side_effect = receive
    node._listener_worker(stop_event)
    stop_event.wait.assert_called_once_with(0.5)
    stalled.close.assert_called_once()
    recovered.close.assert_called_once()
    node.scan_active_nodes.assert_called_once()


def test_redis_registration_retries_without_adopting_unconfirmed_node(monkeypatch):
    monkeypatch.setattr(redis_meta, "_redis", SimpleNamespace(Redis=Mock()))
    monkeypatch.setattr(redis_meta.atexit, "register", Mock())
    monkeypatch.setattr(redis_meta.signal, "signal", Mock())
    meta = redis_meta.RedisMeta("redis.test", 1234)
    node = meta.nodeinfo
    client = MagicMock()
    client.incr.side_effect = [8, 9]
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.side_effect = [TimeoutError("EXEC reply lost"), [1, True, 1]]

    def connect():
        node._client = client
        return True

    node.connect = connect
    assert meta.init_meta() is None
    assert not meta.is_initialized()
    assert node.node_id is None
    assert node._client is None
    assert isinstance(meta.get_init_error(), RuntimeError)
    client.close.assert_called_once()
    pipe.expire.assert_called_once_with("node:8", node.node_ttl_seconds)
    assert client.pipeline.call_args.kwargs["transaction"] is True
    assert [call[0] for call in pipe.method_calls] == ["hset", "expire", "publish", "execute"]
    client.hset.assert_not_called()

    assert meta.init_meta() == 9
    assert node.node_id == 9
    assert meta.get_init_error() is None
    pipe.expire.assert_called_with("node:9", node.node_ttl_seconds)
    node._cleanup_done = True
    node.disconnect()


def test_redis_registration_retry_keeps_new_subscriber_open(monkeypatch):
    monkeypatch.setattr(redis_meta, "_redis", SimpleNamespace(Redis=Mock()))
    monkeypatch.setattr(redis_meta.atexit, "register", Mock())
    monkeypatch.setattr(redis_meta.signal, "signal", Mock())
    meta = redis_meta.RedisMeta("redis.test", 1234)
    node = meta.nodeinfo
    node.THREAD_JOIN_TIMEOUT_S = 0.025
    old_sub, new_sub = MagicMock(), MagicMock()
    subscriptions = iter([old_sub, new_sub])
    node._get_client = lambda: (
        next(subscriptions) if threading.current_thread().name == "redis-node-info-listener" else Mock()
    )
    node._heartbeat_worker = lambda stop_event: stop_event.wait()
    node.scan_active_nodes = Mock()

    old_polling, new_polling = threading.Event(), threading.Event()
    release_old, release_new = threading.Event(), threading.Event()
    new_received_update = threading.Event()
    update = {"type": "message", "channel": "flexkv_node_id_updated"}

    def read_old(timeout):
        old_polling.set()
        release_old.wait(3)
        return update

    def read_new(timeout):
        new_polling.set()
        if release_new.wait(0.05):
            release_new.clear()
            return update

    def register():
        assert old_polling.wait(1)
        return None

    def observe_scan(*, client=None, stop_event=None):
        if client is new_sub:
            new_received_update.set()

    node.scan_active_nodes.side_effect = observe_scan
    old_sub.pubsub.return_value.__enter__.return_value.get_message.side_effect = read_old
    new_sub.pubsub.return_value.__enter__.return_value.get_message.side_effect = read_new
    node.register_node = register
    try:
        assert meta.init_meta() is None
        old_thread, = [thread for thread in node._background_threads if thread.name == "redis-node-info-listener"]
        assert old_thread.is_alive()
        old_sub.close.assert_not_called()
        node.register_node = lambda: 9
        assert meta.init_meta() == 9
        assert new_polling.wait(1)
        assert old_thread in node._background_threads

        release_old.set()
        old_thread.join(timeout=1)
        assert not old_thread.is_alive()
        old_sub.close.assert_called_once()
        new_sub.close.assert_not_called()
        release_new.set()
        assert new_received_update.wait(1)
        assert not any(call.kwargs.get("client") is old_sub for call in node.scan_active_nodes.call_args_list)
    finally:
        release_old.set()
        node.THREAD_JOIN_TIMEOUT_S = 1.0
        node.disconnect()
    new_sub.close.assert_called_once()
    assert node._background_threads == []


@pytest.mark.parametrize("failure", ["registration", "granularity"])
def test_vmm_export_closes_posix_fd_on_failure(monkeypatch, failure):
    def write_value(value):
        def write(output, *args):
            output._obj.value = value
            return memory_handle.CUDA_SUCCESS
        return write

    def allocation_properties(output, handle):
        output._obj.requestedHandleTypes = memory_handle.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        return memory_handle.CUDA_SUCCESS

    def pointer_attribute(output, attribute, ptr):
        output._obj.value = 0x1000 if attribute == memory_handle.CU_POINTER_ATTRIBUTE_RANGE_START_ADDR else 4096
        return memory_handle.CUDA_SUCCESS

    start = Mock(side_effect=RuntimeError("registration failed") if failure == "registration" else None)
    fd_by_key = {}
    exported_fds = []
    monkeypatch.setattr(memory_handle, "_vmm_fd_server_ensure_started", start)
    monkeypatch.setitem(memory_handle._VMM_FD_SERVER_STATE, "fd_by_key", fd_by_key)
    monkeypatch.setitem(memory_handle._VMM_FD_SERVER_STATE, "next_key", 0)
    monkeypatch.setattr(memory_handle, "_EXPORTED_VMM_FDS", exported_fds)

    def granularity(*args):
        assert fd_by_key == {0: fd}
        assert not exported_fds
        return 1

    with open(os.devnull, "rb") as source:
        fd = os.dup(source.fileno())
        try:
            cuda = SimpleNamespace(
                cuPointerGetAttribute=Mock(side_effect=pointer_attribute),
                cuMemRetainAllocationHandle=Mock(side_effect=write_value(1)),
                cuMemGetAllocationPropertiesFromHandle=Mock(side_effect=allocation_properties),
                cuMemExportToShareableHandle=Mock(side_effect=write_value(fd)),
                cuMemGetAllocationGranularity=Mock(side_effect=granularity),
                cuMemRelease=Mock(),
            )
            monkeypatch.setattr(memory_handle, "libcuda", cuda)
            handle = memory_handle.TensorSharedHandle.__new__(memory_handle.TensorSharedHandle)
            error = "registration failed" if failure == "registration" else "cuMemGetAllocationGranularity"
            with pytest.raises(RuntimeError, match=error):
                handle._export_vmm(SimpleNamespace(data_ptr=lambda: 0x1200), -1)
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF
            assert fd_by_key == {}
            assert exported_fds == []
            assert not handle.release_exported_vmm_handle()
            cuda.cuMemRelease.assert_called_once()
        finally:
            with suppress(OSError):
                os.close(fd)


def test_vmm_fd_client_has_receive_timeout(monkeypatch):
    monkeypatch.setenv("FLEXKV_VMM_FD_SOCKET_TIMEOUT_S", "0.025")
    with tempfile.TemporaryDirectory(dir="/tmp") as directory, socket.socket(socket.AF_UNIX) as server:
        monkeypatch.setenv("FLEXKV_VMM_FD_SOCK_DIR", directory)
        server.bind(memory_handle._vmm_fd_server_path())
        server.listen()
        server.settimeout(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            fetch = pool.submit(memory_handle._fetch_remote_fd, os.getpid(), 1)
            conn, _ = server.accept()
            with conn:
                with pytest.raises(TimeoutError):
                    fetch.result(timeout=1)
                assert fetch.done()


def test_vmm_fd_server_recovers_from_stalled_connection(monkeypatch):
    monkeypatch.setenv("FLEXKV_VMM_FD_SOCKET_TIMEOUT_S", "0.025")
    stalled, stalled_peer = socket.socketpair()
    accepted, peer = socket.socketpair()
    read_fd, write_fd = os.pipe()
    server = Mock()
    server.accept.side_effect = [(stalled, None), (accepted, None), OSError()]
    monkeypatch.setattr(memory_handle, "_VMM_FD_SERVER_STATE", {"sock": server, "fd_by_key": {1: read_fd}})
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        peer.settimeout(1)
        peer.sendall((1).to_bytes(4, "little"))
        served = pool.submit(memory_handle._vmm_fd_server_loop)
        msg, ancdata, _, _ = peer.recvmsg(1, socket.CMSG_SPACE(4))
        assert msg == b"\x01"
        assert ancdata[0][:2] == (socket.SOL_SOCKET, socket.SCM_RIGHTS)
        os.close(int.from_bytes(ancdata[0][2][:4], byteorder=sys.byteorder))
        served.result(timeout=1)
        assert stalled.fileno() == accepted.fileno() == -1
    finally:
        stalled_peer.close()
        peer.close()
        pool.shutdown()
        stalled.close()
        accepted.close()
        os.close(read_fd)
        os.close(write_fd)


def test_vmm_fd_socket_atexit_callback_only_unlinks_owners_path(monkeypatch):
    monkeypatch.setattr(memory_handle, "_VMM_FD_SERVER_STATE", {
        "sock": None, "lock": threading.Lock(), "path": None, "thread": None
    })
    register = Mock()
    monkeypatch.setattr(memory_handle.atexit, "register", register)
    monkeypatch.setattr(memory_handle.threading, "Thread", Mock())
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        monkeypatch.setenv("FLEXKV_VMM_FD_SOCK_DIR", directory)
        memory_handle._vmm_fd_server_ensure_started()
        memory_handle._vmm_fd_server_ensure_started()
        register.assert_called_once()
        cleanup, path, owner = register.call_args.args
        assert owner == os.getpid()
        assert Path(path).exists()
        cleanup(path, owner + 1)
        assert Path(path).exists()
        cleanup(path, owner)
        cleanup(path, owner)
        assert not Path(path).exists()
        memory_handle._VMM_FD_SERVER_STATE["sock"].close()


def test_vmm_fd_server_removes_path_after_startup_failure(monkeypatch):
    state = {"sock": None, "lock": threading.Lock(), "path": None, "thread": None}
    monkeypatch.setattr(memory_handle, "_VMM_FD_SERVER_STATE", state)
    monkeypatch.setattr(memory_handle.threading, "Thread", Mock(
        return_value=Mock(start=Mock(side_effect=RuntimeError("thread startup failed"))),
    ))
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        monkeypatch.setenv("FLEXKV_VMM_FD_SOCK_DIR", directory)
        with pytest.raises(RuntimeError, match="thread startup failed"):
            memory_handle._vmm_fd_server_ensure_started()
        assert list(Path(directory).iterdir()) == []
        assert state["sock"] is None


def _model(gpus=1):
    return SimpleNamespace(
        instance_num=1, gpus_per_node=gpus, total_gpus=gpus, nnodes=1, tp_size=gpus, dp_size=1, pp_size=1,
    )


@pytest.mark.parametrize("expected_gpus", [1, 2])
def test_gpu_registration_has_one_deadline_with_partial_progress(monkeypatch, expected_gpus):
    monkeypatch.setenv("FLEXKV_GPU_REGISTER_TIMEOUT_S", "0.2")
    manager = tm.TransferManager(_model(expected_gpus), SimpleNamespace(), "inproc://ha-gpu-register")
    push = manager.context.socket(zmq.PUSH)
    push.connect(manager.gpu_register_port)
    request = RegisterTPClientRequest(0, 0, 0, 0, [], None)
    push.send_pyobj(request)
    registration = Mock(side_effect=lambda req: manager.all_gpu_blocks.update({req.registration_key: req.handles}))
    monkeypatch.setattr(manager, "_handle_gpu_blocks_registration", registration)
    try:
        if expected_gpus == 1:
            manager._register_gpu_blocks_via_socket()
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                startup = pool.submit(manager._register_gpu_blocks_via_socket)
                try:
                    with pytest.raises(TimeoutError, match="1/2 registered"):
                        startup.result(timeout=1)
                finally:
                    if not startup.done():
                        push.send_pyobj(RegisterTPClientRequest(0, 0, 1, 1, [], None))
        registration.assert_called_once_with(request)
    finally:
        push.close(linger=0)
        manager.shutdown()


@pytest.mark.parametrize("engine_error", [None, RuntimeError("shutdown failed")])
def test_transfer_manager_closes_sockets_even_when_engine_shutdown_fails(engine_error):
    manager = tm.TransferManager(_model(), SimpleNamespace(), "inproc://ha-manager-shutdown")
    manager.transfer_engine = Mock()
    manager.transfer_engine.shutdown.side_effect = engine_error
    manager.start_gpu_control_listener()
    thread = manager._gpu_control_thread
    if engine_error is None:
        manager.shutdown()
    else:
        with pytest.raises(RuntimeError, match="shutdown failed"):
            manager.shutdown()
    assert not thread.is_alive()
    assert manager.recv_from_client.closed
    assert manager.gpu_control_socket.closed
    assert manager.context.closed


def test_thread_shutdown_retains_active_control_resources_and_can_retry(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def handle_control(request):
        entered.set()
        release.wait(timeout=3)
        return {"ok": True}

    with tempfile.TemporaryDirectory(dir="/tmp") as directory, zmq.Context() as clients:
        monkeypatch.setattr(tm.tempfile, "tempdir", directory)
        handle = tm.TransferManagerHandle(_model(), SimpleNamespace(), mode="thread")
        manager = handle._handle.transfer_manager
        manager.transfer_engine = Mock()
        manager.handle_gpu_control = Mock(side_effect=handle_control)
        manager.GPU_CONTROL_SHUTDOWN_TIMEOUT_S = 0.05
        path = Path(handle._owned_ipc_path)
        control_path = Path(manager.gpu_control_port.removeprefix("ipc://"))
        manager.start_gpu_control_listener()
        listener = manager._gpu_control_thread
        first, queued = clients.socket(zmq.REQ), clients.socket(zmq.REQ)
        try:
            for client in (first, queued):
                client.connect(manager.gpu_control_port)
            first.send_pyobj({"type": "suspend_gpu"})
            assert entered.wait(1)
            queued.send_pyobj({"type": "resume_gpu"})

            with pytest.raises(TimeoutError, match="engine and sockets are retained"):
                handle.shutdown()
            assert manager._gpu_control_shutdown.is_set()
            assert manager._gpu_control_thread is listener and listener.is_alive()
            assert not manager.gpu_control_socket.closed
            assert not manager.recv_from_client.closed
            assert not manager.context.closed
            assert path.is_socket() and control_path.is_socket()
            manager.transfer_engine.shutdown.assert_not_called()
            manager.start_gpu_control_listener()
            assert manager._gpu_control_thread is listener
            release.set()
            assert first.poll(timeout=1000)
            assert first.recv_pyobj() == {"ok": False, "error": "GPU control listener is shutting down"}
        finally:
            first.close(linger=0)
            queued.close(linger=0)
            release.set()
            manager.GPU_CONTROL_SHUTDOWN_TIMEOUT_S = 1
            handle.shutdown()
        assert not listener.is_alive()
        assert manager._gpu_control_thread is None
        assert manager.context.closed
        assert not path.exists() and not control_path.exists()
        manager.handle_gpu_control.assert_called_once_with({"type": "suspend_gpu"})
        manager.transfer_engine.shutdown.assert_called_once()


def test_thread_shutdown_cancels_backpressured_control_reply(monkeypatch):
    manager = tm.TransferManager(_model(), SimpleNamespace(), "inproc://ha-control-reply")
    manager.transfer_engine = Mock()
    manager.handle_gpu_control = Mock(return_value={"ok": True})
    reply_attempted = threading.Event()
    send_pyobj = zmq.Socket.send_pyobj

    def send(socket, message, *args, **kwargs):
        if socket is manager.gpu_control_socket:
            assert kwargs["flags"] == zmq.DONTWAIT
            reply_attempted.set()
            raise zmq.Again()
        return send_pyobj(socket, message, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "send_pyobj", send)
    request = manager.context.socket(zmq.REQ)
    request.connect(manager.gpu_control_port)
    manager.start_gpu_control_listener()
    listener = manager._gpu_control_thread

    def check_shutdown_order():
        assert not listener.is_alive()
        assert not manager.gpu_control_socket.closed

    manager.transfer_engine.shutdown.side_effect = check_shutdown_order
    try:
        request.send_pyobj({"type": "suspend_gpu"})
        assert reply_attempted.wait(1)
    finally:
        request.close(linger=0)
        manager.shutdown()
    manager.transfer_engine.shutdown.assert_called_once()
    assert manager.gpu_control_socket.closed


@pytest.mark.parametrize("send_config", [False, True])
def test_remote_config_timeout_and_both_contexts_close(monkeypatch, send_config):
    monkeypatch.setenv("FLEXKV_REMOTE_INIT_TIMEOUT_S", "0.2")
    context_factory = zmq.Context
    host = "127.0.0.1"
    with context_factory() as master_context:
        sockets = [master_context.socket(kind) for kind in (zmq.PUSH, zmq.PULL, zmq.REQ)]
        ports = tuple(sock.bind_to_random_port(f"tcp://{host}") for sock in sockets)
        created = []

        def context(*args):
            result = context_factory(*args)
            created.append(result)
            return result

        monkeypatch.setattr(tm.zmq, "Context", context)
        config = {
            "type": "config",
            "generation": "test-generation",
            "model_config": _model(),
            "cache_config": SimpleNamespace(),
            "gpu_register_port": "inproc://ha-remote-register",
        }
        sockets[0].setsockopt(zmq.SNDTIMEO, 1000)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                construction = pool.submit(tm.TransferManagerOnRemote, host, ports)
                if send_config:
                    sockets[0].send_pyobj(config)
                    remote = construction.result(timeout=1)
                    assert remote.command_socket.getsockopt(zmq.RCVTIMEO) == -1
                    remote.shutdown()
                    assert len(created) == 2
                else:
                    try:
                        with pytest.raises(TimeoutError, match=f"waiting for config from {host}:{ports[0]}"):
                            construction.result(timeout=1)
                    finally:
                        if not construction.done():
                            sockets[0].send_pyobj(config)
                            construction.result(timeout=1).shutdown()
                    assert len(created) == 1
            assert all(context.closed for context in created)
        finally:
            for sock in sockets:
                sock.close(linger=0)


def test_remote_shutdown_wakes_blocked_result_send_and_joins_before_close(monkeypatch):
    result_blocked = threading.Event()

    def connect_without_result_peer(self):
        self.command_socket.connect(f"inproc://unused-command-{id(self)}")

    def mock_config(self):
        self._generation = "test-generation"
        tm.TransferManager.__init__(self, _model(), SimpleNamespace(), "inproc://ha-remote-stop")
        self.transfer_engine = Mock()

    def wait_for_completion(self, timeout):
        return [CompletedOp(graph_id=1, op_id=-1)]

    class ObservedStopEvent(threading.Event):
        def wait(self, timeout=None):
            result_blocked.set()
            return super().wait(timeout)

    monkeypatch.setattr(tm.TransferManagerOnRemote, "_connect_to_master_transfer_manager",
                        connect_without_result_peer)
    monkeypatch.setattr(tm.TransferManagerOnRemote, "_initialize_with_config", mock_config)
    monkeypatch.setattr(tm.TransferManagerOnRemote, "initialize_transfer_engine", lambda self: None)
    monkeypatch.setattr(tm.TransferManagerOnRemote, "wait", wait_for_completion)
    remote = tm.TransferManagerOnRemote("127.0.0.1", ("1", "2", "3"))
    remote._stop_requested = ObservedStopEvent()
    sockets = (remote.command_socket, remote.result_socket, remote.query_socket)

    def check_shutdown_order():
        assert not remote._worker_thread.is_alive()
        assert not any(sock.closed for sock in sockets)

    remote.transfer_engine.shutdown.side_effect = check_shutdown_order
    remote._active_graphs[1] = -1
    assert remote.result_socket.getsockopt(zmq.SNDTIMEO) == 2000
    try:
        remote.start()
        assert result_blocked.wait(1)
        begin = time.monotonic()
        remote.shutdown()
        assert time.monotonic() - begin < 1
        assert all(sock.closed for sock in sockets)
        assert remote._remote_context.closed
    finally:
        remote.shutdown()


@pytest.fixture
def remote_pair(monkeypatch):
    monkeypatch.setenv("FLEXKV_REMOTE_INIT_TIMEOUT_S", "2")
    monkeypatch.setattr(tm.TransferManagerOnRemote, "initialize_transfer_engine", lambda self: None)
    monkeypatch.setattr(tm.TransferManagerOnRemote, "HEARTBEAT_INTERVAL_S", 0.025)
    monkeypatch.setattr(tm.TransferManagerMultiNodeHandle, "REMOTE_LIVENESS_TIMEOUT_S", 0.3)
    master = tm.TransferManagerMultiNodeHandle(
        _model(), SimpleNamespace(), "inproc://ha-remote-pair", "127.0.0.1", ("*", "*", "*"),
    )
    master.master_ports = tuple(
        sock.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1]
        for sock in (master.command_socket, master.result_socket, master.query_socket)
    )
    try:
        master.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            construction = pool.submit(tm.TransferManagerOnRemote, master.master_host, master.master_ports)
            master.send_config_to_remotes()
            remote = construction.result(timeout=2)
        try:
            submitted = Queue()
            completed = Queue()
            remote.transfer_engine = Mock()
            remote.transfer_engine.submit_transfer_graph.side_effect = submitted.put

            def get_completions(timeout):
                try:
                    completion = completed.get(timeout=timeout)
                except Empty:
                    return []
                if isinstance(completion, Exception):
                    raise completion
                return [completion]

            remote.transfer_engine.get_completed_graphs_and_ops.side_effect = get_completions
            yield master, remote, submitted, completed
        finally:
            remote.shutdown()
    finally:
        master.shutdown()


def test_remote_heartbeats_preserve_live_generation_and_deliver_completions(remote_pair):
    master, remote, submitted, completed = remote_pair
    remote.start()
    assert master.is_ready()
    assert master.wait(timeout=0.4) == []
    graph = TransferOpGraph()
    master.command_socket.send_pyobj({
        "type": "submit_batch", "graphs": [TransferOpGraph()], "generation": "old-generation",
    })
    master.submit_batch([graph])
    assert submitted.get(timeout=1).graph_id == graph.graph_id
    assert submitted.empty()
    bitmap = CompletedOp(graph_id=graph.graph_id, op_id=2, block_results=(True, False))
    terminal = CompletedOp(graph_id=graph.graph_id, op_id=-1)
    completed.put(bitmap)
    completed.put(terminal)
    results = master.wait(timeout=1)
    if terminal not in results:
        results.extend(master.wait(timeout=1))
    assert results == [bitmap, terminal]


def test_remote_keeps_heartbeats_during_eleven_second_gpu_control(remote_pair, monkeypatch):
    master, remote, submitted, _ = remote_pair
    master.REMOTE_LIVENESS_TIMEOUT_S = 10.0
    remote.HEARTBEAT_INTERVAL_S = 1.0
    clock = time.monotonic()
    monkeypatch.setattr(tm, "time", SimpleNamespace(monotonic=lambda: clock, sleep=time.sleep))
    control_started = threading.Event()
    release_control = threading.Event()
    owner = Queue()

    def handle_control(request):
        owner.put(threading.current_thread())
        control_started.set()
        assert release_control.wait(5)
        return {"ok": True}

    remote.handle_gpu_control = Mock(side_effect=handle_control)
    remote.start()
    request = remote.context.socket(zmq.REQ)
    request.connect(remote.gpu_control_port)
    try:
        assert master.is_ready()
        request.send_pyobj({"type": "suspend_gpu"})
        assert control_started.wait(1)
        graph = TransferOpGraph()
        master.submit_batch([graph])

        # Advance in production heartbeat intervals and wait for the master
        # to observe each heartbeat while the same RPC remains in flight.
        start = clock
        for elapsed in range(1, 12):
            clock = start + elapsed
            wall_deadline = time.monotonic() + 1
            while True:
                with master._result_buffer_lock:
                    if master._remote_deadline == clock + master.REMOTE_LIVENESS_TIMEOUT_S:
                        break
                assert time.monotonic() < wall_deadline, f"heartbeat stalled at {elapsed}s"
                time.sleep(0.001)
            assert master.wait(timeout=0) == []
            assert not request.poll(timeout=0)
        assert master.is_ready()
        assert owner.get_nowait() is remote._gpu_control_thread
        assert master._worker_error is None
        assert submitted.empty()

        release_control.set()
        assert request.poll(timeout=1000)
        assert request.recv_pyobj() == {"ok": True}
        assert submitted.get(timeout=1).graph_id == graph.graph_id
        assert master.wait(timeout=0) == []
    finally:
        release_control.set()
        request.close(linger=0)


def test_remote_shutdown_bounds_active_gpu_control_and_can_retry(remote_pair):
    _, remote, _, _ = remote_pair
    control_started = threading.Event()
    release_control = threading.Event()

    def handle_control(request):
        control_started.set()
        release_control.wait(3)
        return {"ok": True}

    remote.GPU_CONTROL_SHUTDOWN_TIMEOUT_S = 0.05
    remote.handle_gpu_control = Mock(side_effect=handle_control)
    remote.start()
    control_thread = remote._gpu_control_thread
    request = remote.context.socket(zmq.REQ)
    request.connect(remote.gpu_control_port)
    try:
        request.send_pyobj({"type": "suspend_gpu"})
        assert control_started.wait(1)
        with pytest.raises(TimeoutError, match="engine and sockets are retained"):
            remote.shutdown()
        assert not remote._worker_thread.is_alive()
        assert control_thread.is_alive()
        assert not remote.context.closed
        assert not remote._remote_context.closed
        remote.transfer_engine.shutdown.assert_not_called()
        assert request.poll(timeout=1000)
        assert request.recv_pyobj() == {"ok": False, "error": "GPU control listener is shutting down"}
    finally:
        request.close(linger=0)
        release_control.set()
        remote.GPU_CONTROL_SHUTDOWN_TIMEOUT_S = 1.0
        remote.shutdown()
    assert not control_thread.is_alive()
    assert remote.context.closed
    assert remote._remote_context.closed
    remote.transfer_engine.shutdown.assert_called_once()


@pytest.mark.parametrize("drop_fatal_notice", [False, True])
def test_remote_completion_send_timeout_fails_master_and_rejects_submissions(
    remote_pair, monkeypatch, drop_fatal_notice,
):
    master, remote, submitted, completed = remote_pair
    remote.RESULT_SEND_TIMEOUT_MS = 25
    send_pyobj = zmq.Socket.send_pyobj
    result_attempted = threading.Event()

    def send(socket, message, *args, **kwargs):
        if socket is remote.result_socket:
            _, payload = message
            if isinstance(payload, CompletedOp):
                result_attempted.set()
                raise zmq.Again()
            if drop_fatal_notice and isinstance(payload, TransferWorkerError):
                raise zmq.Again()
        return send_pyobj(socket, message, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "send_pyobj", send)
    remote.start()
    assert master.is_ready()
    graph = TransferOpGraph()
    master.submit_batch([graph])
    assert submitted.get(timeout=1).graph_id == graph.graph_id
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(master.wait)
        try:
            completed.put(CompletedOp(graph_id=graph.graph_id, op_id=-1))
            assert result_attempted.wait(1)
            remote._worker_thread.join(timeout=1)
            assert not remote._worker_thread.is_alive()
            assert not remote._is_ready
            assert graph.graph_id in remote._active_graphs
            reason = "heartbeat deadline expired" if drop_fatal_notice else "result send timed out"
            with pytest.raises(TransferWorkerError, match=f"{reason}.*DMA is unconfirmed"):
                waiting.result(timeout=1)
            with pytest.raises(TransferWorkerError, match=reason):
                master.submit(TransferOpGraph())
            with pytest.raises(TransferWorkerError, match=reason):
                master.submit_batch([TransferOpGraph()])
            assert submitted.empty()
        finally:
            if not waiting.done():
                master.shutdown()


def test_remote_generation_rejects_stale_messages_and_latches_expiry(remote_pair):
    master, remote, submitted, _ = remote_pair
    graph = TransferOpGraph()
    obsolete = "old-generation"
    remote.result_socket.send_pyobj((obsolete, TransferWorkerError("stale fatal exit")))
    remote.result_socket.send_pyobj((obsolete, CompletedOp(graph_id=graph.graph_id, op_id=-1)))
    remote.result_socket.send_pyobj((master._generation, None))
    # FIFO on this socket ensures the matching heartbeat follows the stale messages.
    deadline = time.monotonic() + 1
    while not master._remote_ready:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert master.wait(timeout=0) == []
    previous_deadline = master._remote_deadline
    remote.result_socket.send_pyobj((obsolete, None))
    with pytest.raises(TransferWorkerError, match="heartbeat deadline expired"):
        master.wait(timeout=1)
    assert master._remote_deadline == previous_deadline

    # A late heartbeat from the same generation cannot restore admission.
    remote.result_socket.send_pyobj((master._generation, None))
    with pytest.raises(TransferWorkerError, match="heartbeat deadline expired"):
        master.submit(graph)
    assert submitted.empty()


def test_master_submit_detects_expiry_before_any_wait(remote_pair):
    master, remote, _, _ = remote_pair
    with master._result_buffer_lock:
        master._remote_deadline = time.monotonic() - 1
    with pytest.raises(TransferWorkerError, match="heartbeat deadline expired"):
        master.submit(TransferOpGraph())
    assert not remote.command_socket.poll(timeout=0)


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_handle_removes_owned_ipc_paths_and_preserves_caller_path(tmp_path, monkeypatch, shutdown_fails):
    inner = Mock()
    monkeypatch.setattr(tm, "TransferManagerInterProcessHandle", Mock(return_value=inner))
    monkeypatch.setattr(tm.tempfile, "tempdir", str(tmp_path))
    handle = tm.TransferManagerHandle(_model(), SimpleNamespace())
    path = Path(handle._owned_ipc_path)
    control_path = Path(f"{path}_control")
    assert path.exists()
    control_path.touch()
    inner.shutdown.side_effect = RuntimeError("failed") if shutdown_fails else None
    if shutdown_fails:
        with pytest.raises(RuntimeError, match="failed"):
            handle.shutdown()
    else:
        handle.shutdown()
    assert not path.exists()
    assert not control_path.exists()

    provided = tmp_path / "caller"
    provided.touch()
    inner.shutdown.side_effect = None
    tm.TransferManagerHandle(_model(), SimpleNamespace(), f"ipc://{provided}").shutdown()
    assert provided.exists()


def test_handle_unlinks_temporary_file_on_constructor_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(tm.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ValueError, match="Invalid mode"):
        tm.TransferManagerHandle(_model(), SimpleNamespace(), mode="invalid")
    assert list(tmp_path.iterdir()) == []


def test_thread_handle_releases_bound_ipc_endpoints(monkeypatch):
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        monkeypatch.setattr(tm.tempfile, "tempdir", directory)
        handle = tm.TransferManagerHandle(_model(), SimpleNamespace(), mode="thread")
        manager = handle._handle.transfer_manager
        try:
            assert Path(handle._owned_ipc_path).is_socket()
            assert Path(f"{handle._owned_ipc_path}_control").is_socket()
        finally:
            handle.shutdown()
        assert manager.context.closed
        assert not list(Path(directory).iterdir())
