"""KVManager/KVDPClient/KVServer control-plane contracts that once hung or broke."""
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, create_autospec, patch

import pytest
import zmq

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig
from flexkv.kvmanager import KVManager
from flexkv.kvtask import KVTaskEngine
from flexkv.server.client import KVDPClient
from flexkv.server.request import IsReadyRequest, UnregisterDPClientRequest
from flexkv.server.server import KVServer
from flexkv.transfer_manager import TransferManager


@pytest.mark.parametrize("method,args,backend_method,expected", [
    ("cancel", (7,), "cancel_tasks", ([7],)),  # cancel_task was renamed away once
    ("cancel", ([1, 2],), "cancel_tasks", ([1, 2],)),
    ("is_ready", (), "is_ready", None),
    ("wait", (5,), "wait", None),
])
@pytest.mark.parametrize("server_client_mode", [True, False])
def test_kvmanager_calls_methods_both_backends_define(
        server_client_mode, method, args, backend_method, expected):
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = server_client_mode
    # spec_set makes a call to a renamed-away method fail instead of passing silently.
    manager.dp_client = create_autospec(KVDPClient, spec_set=True, instance=True)
    manager.kv_task_engine = create_autospec(KVTaskEngine, spec_set=True, instance=True)
    manager.dp_client.wait.return_value = manager.kv_task_engine.wait.return_value = {}
    getattr(manager, method)(*args)
    backend, other = manager.dp_client, manager.kv_task_engine
    if not server_client_mode:
        backend, other = other, backend
    getattr(backend, backend_method).assert_called_once()
    if expected is not None:
        assert getattr(backend, backend_method).call_args.args == expected
    assert not other.method_calls


@pytest.mark.parametrize("server_client_mode,launch", [
    (True, "embedded"), (True, "external"), (False, "embedded")])
def test_only_the_embedded_owner_starts_and_stops_the_server(
        monkeypatch, server_client_mode, launch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", server_client_mode)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_launch_mode", launch)
    with patch("flexkv.kvmanager.KVServer.create_server") as create_server, \
            patch("flexkv.kvmanager.KVDPClient") as client_cls, \
            patch("flexkv.kvmanager.KVTaskEngine") as engine_cls:
        manager = KVManager(ModelConfig(), CacheConfig(), dp_client_id=0)
        manager.start()
        manager.shutdown()
    client = client_cls.return_value
    if not server_client_mode:
        engine_cls.return_value.start.assert_called_once_with()
        engine_cls.return_value.shutdown.assert_called_once_with()
        create_server.assert_not_called()
    elif launch == "external":
        create_server.assert_not_called()
        client.start_server_and_register.assert_called_once_with()
        client.unregister.assert_called_once_with()
        client.shutdown.assert_not_called()
    else:
        create_server.return_value.shutdown.assert_called_once_with()
        client.shutdown.assert_called_once_with()
        client.unregister.assert_not_called()


def test_unregister_detaches_only_the_requesting_client():
    client = KVDPClient.__new__(KVDPClient)
    client.dp_client_id, client.send_to_server = 3, Mock()
    client.unregister()
    request = client.send_to_server.send_pyobj.call_args.args[0]
    assert isinstance(request, UnregisterDPClientRequest) and request.dp_client_id == 3

    server = KVServer.__new__(KVServer)
    server.client_manager, server._running = Mock(), True
    server.kv_task_engine = Mock(_runtime=object())
    server._prefetch_clients = {"h3": 3, "h4": 4}
    server._pending_waits = [(NS(dp_client_id=3),), (NS(dp_client_id=4),)]
    server._handle_unregister_dp_client_request(request)
    server.kv_task_engine.release_prefetch.assert_called_once_with("h3")
    assert server._prefetch_clients == {"h4": 4}
    assert [w[0].dp_client_id for w in server._pending_waits] == [4]
    server.client_manager.delete_dp_client.assert_called_once_with(3)
    assert server._running


@pytest.mark.parametrize("ready,error", [(True, None), (False, None),
                                         (False, RuntimeError("subprocess exited"))])
def test_is_ready_always_replies_and_client_raises_on_error(ready, error):
    socket = Mock()
    server = KVServer.__new__(KVServer)
    server.client_manager = NS(get_zmq=lambda cid: socket)
    server.kv_task_engine = Mock(**{"is_ready.return_value": ready, "is_ready.side_effect": error})
    server._handle_is_ready_request(IsReadyRequest(dp_client_id=3))
    response = socket.send_pyobj.call_args.args[0]
    assert response.dp_client_id == 3 and response.is_ready is ready
    assert response.error_msg == (None if error is None else "subprocess exited")
    client = KVDPClient.__new__(KVDPClient)
    client.dp_client_id, client.send_to_server = 3, Mock()
    client.recv_from_server = NS(recv_pyobj=lambda: response)
    if error is None:
        assert client.is_ready() is ready
    else:  # returning False would make the caller's polling loop spin forever
        with pytest.raises(RuntimeError, match="subprocess exited"):
            client.is_ready()


def test_gpu_control_listener_answers_every_request_even_when_handler_fails(tmp_path):
    """Thread/remote modes bound the control REP socket but never served it."""
    endpoint = f"ipc://{tmp_path}/gpu_control"
    manager = TransferManager.__new__(TransferManager)
    manager.context = zmq.Context(1)
    manager.gpu_control_socket = manager.context.socket(zmq.REP)
    manager.gpu_control_socket.bind(endpoint)
    manager._gpu_control_shutdown, manager._gpu_control_thread = threading.Event(), None
    manager.handle_gpu_control = MagicMock(side_effect=[{"ok": True}, RuntimeError("boom")])
    manager.start_gpu_control_listener()
    thread = manager._gpu_control_thread
    manager.start_gpu_control_listener()
    client = manager.context.socket(zmq.REQ)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.setsockopt(zmq.LINGER, 0)
    client.connect(endpoint)
    try:
        assert manager._gpu_control_thread is thread
        client.send_pyobj({"value": 1})
        assert client.recv_pyobj() == {"ok": True}
        client.send_pyobj({"type": "suspend_gpu"})  # REQ/REP: no reply would wedge both ends
        failure = client.recv_pyobj()
        assert failure["ok"] is False and "boom" in failure["error"]
    finally:
        client.close()
        manager.stop_gpu_control_listener()
        manager.stop_gpu_control_listener()
        manager.gpu_control_socket.close()
        manager.context.term()
    assert not thread.is_alive()
