# SPDX-License-Identifier: Apache-2.0
"""Shared DP lifecycle over local IPC, with controlled transfer completions."""
import tempfile
import threading
from functools import partial
from queue import Empty, Queue
from unittest.mock import Mock, call

import numpy as np
import pytest
import zmq

from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.common.request import KVResponseStatus
from flexkv.common.transfer import CompletedOp
from flexkv.common.type import MatchResultAccel
from flexkv.kvtask import TaskStatus
from flexkv.server.client import KVDPClient
from flexkv.server.request import ShutdownRequest, StartRequest, UnregisterDPClientRequest
from flexkv.server.server import KVServer
from test_cancel_task_rollback import TPB, _assert_no_locks, _seq, _tokens
from test_dp_unregister import make_engine

_TIMEOUT = 5


def _completed(graph):
    return [CompletedOp(graph.graph_id, op_id) for op_id in graph._op_map] + [
        CompletedOp.completed_graph(graph.graph_id)
    ]


class _Service:
    def __init__(self, monkeypatch, directory, runtime):
        self.address = f"ipc://{directory}/server"
        self.runtime_enabled = runtime
        self.clients = []
        self.submitted = Queue()
        self.completions = Queue()
        self.pollers = set()
        self.unregistered = threading.Event()
        self.idle_poll = threading.Event()
        self.released = threading.Event()
        self.model = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, dp_size=2)
        cache = CacheConfig(tokens_per_block=TPB, enable_ssd=not runtime,
                            num_cpu_blocks=128, num_ssd_blocks=1024,
                            enable_chunked_prefetch=runtime, use_mooncake_store_backend=runtime,
                            mooncake_store_config_path="unused")
        if runtime:
            # The real TaskRuntime is enabled only in the Mooncake configuration.
            remote = Mock()
            # MooncakeStoreCacheEngine has no local pool for the metrics collector.
            del remote.mempool
            remote.match.return_value = MatchResultAccel()
            remote.take.return_value = np.zeros(1, dtype=np.int64)
            monkeypatch.setattr("flexkv.external.mooncake_store_utils.MooncakeStoreCacheEngine",
                                Mock(return_value=remote))
        transfer = Mock()
        transfer.is_ready.return_value = True
        transfer.wait = self._wait
        transfer.submit_batch = self.submitted.put
        monkeypatch.setattr("flexkv.kvtask.TransferManagerHandle", Mock(return_value=transfer))
        self.server = KVServer(self.model, cache, f"ipc://{directory}/gpu", self.address)
        self.engine = self.server.kv_task_engine

        # Signal only after the actual handler and release path have returned.
        unregister = self.server.request_handlers[UnregisterDPClientRequest]
        release = self.engine._release_task

        def observe_unregister(req):
            reply = self.server.client_manager.get_zmq(req.dp_client_id)
            unregister(req)
            reply.close(linger=0)
            self.unregistered.set()

        def observe_release(key):
            release(key)
            if isinstance(key, tuple):
                self.released.set()

        self.server.request_handlers[UnregisterDPClientRequest] = observe_unregister
        monkeypatch.setattr(self.engine, "_release_task", observe_release)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def _wait(self, timeout):
        self.pollers.add(threading.current_thread())
        try:
            return self.completions.get_nowait()
        except Empty:
            if self.unregistered.is_set():
                self.idle_poll.set()
            return []

    def connect(self, dp=0):
        client = KVDPClient(self.address, self.model, dp)
        client.recv_from_server.setsockopt(zmq.RCVTIMEO, _TIMEOUT * 1000)
        client.send_to_server.setsockopt(zmq.SNDTIMEO, _TIMEOUT * 1000)
        self.clients.append(client)
        if len(self.clients) == 1:
            client.start_server_and_register()
        else:
            client.register_to_server(self.model, client.client_recv_port)
        assert client.is_ready()
        return client

    def batch(self, client, start):
        seeds = range(start, start + 2)
        ids = [client.put_match(_tokens(1, seed), None)[0] for seed in seeds]
        slots = [np.arange(TPB) + seed * TPB for seed in seeds]
        (batch_id,) = client.launch_tasks(ids, slots, as_batch=True)
        (graph,) = self.submitted.get(timeout=_TIMEOUT)
        if client.dp_client_id == 0:
            assert ids == [0, 1] and batch_id == 2
        return batch_id, graph

    def detach(self, client):
        client.unregister()
        assert self.unregistered.wait(_TIMEOUT)
        assert client.dp_client_id not in self.server.client_manager.client_dict


@pytest.fixture
def service(monkeypatch, request):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    # Short, per-test paths for both the server and generated client reply sockets.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        monkeypatch.setattr(tempfile, "tempdir", directory)
        svc = _Service(monkeypatch, directory, getattr(request, "param", False))
        svc.thread.start()
        try:
            yield svc
        finally:
            if svc.clients and svc.thread.is_alive():
                svc.clients[0].shutdown()
            svc.thread.join(_TIMEOUT)
            for client in svc.clients:
                client.send_to_server.context.destroy(linger=0)
            svc.server.context.destroy(linger=0)
            assert not svc.thread.is_alive()


def test_shared_server_restart(service):
    first = service.connect()
    other = service.connect(1)
    batch, old = service.batch(first, 0)
    service.detach(first)
    replacement = service.connect()
    reused, new = service.batch(replacement, 2)
    engine = service.engine
    assert batch == reused == 2 and old.graph_id != new.graph_id
    assert engine.graph_to_task == {old.graph_id: (old.graph_id,), new.graph_id: reused}
    assert set(engine.tasks) == {(old.graph_id,), reused}
    assert all(task.status == TaskStatus.RUNNING for task in engine.tasks.values())

    other_id, independent = service.batch(other, 4)
    assert other_id != reused
    service.completions.put(_completed(independent))
    assert other.wait([other_id], completely=True)[other_id].status == KVResponseStatus.SUCCESS

    service.completions.put(_completed(old))
    assert service.released.wait(_TIMEOUT)
    assert replacement.try_wait([reused]) == {}
    assert engine.graph_to_task == {new.graph_id: reused}
    service.completions.put(_completed(new))
    assert replacement.wait([reused], completely=True)[reused].status == KVResponseStatus.SUCCESS
    assert not engine.tasks and not engine.graph_to_task


def test_detached_poll_failure_keeps_server_responsive(service):
    first = service.connect()
    other = service.connect(1)
    _, old = service.batch(first, 0)
    handle = service.engine.transfer_handles[0]
    handle.wait = Mock(side_effect=RuntimeError("TransferManager result pipe closed"))
    try:
        service.detach(first)
        # The worker may still report ready even though its result pipe is gone.
        for _ in range(2):
            with pytest.raises(RuntimeError, match="result pipe closed"):
                other.is_ready()
        handle.wait.assert_called_once_with(0)
        assert service.engine.has_running_graphs() and not service.released.is_set()
        handle.shutdown.assert_not_called()
    finally:
        # Only an actual terminal result allows shutdown to release this graph.
        handle.wait = service._wait
        service.completions.put(_completed(old))

    other.shutdown()
    service.thread.join(_TIMEOUT)
    assert not service.thread.is_alive() and service.released.is_set()
    handle.shutdown.assert_called_once()


@pytest.mark.parametrize("service", [False, True], indirect=True, ids=["ssd", "runtime"])
def test_idle_server_drains(service):
    client = service.connect()
    _, old = service.batch(client, 0)
    service.detach(client)
    engine = service.engine
    assert (engine._runtime is not None) == service.runtime_enabled
    assert engine.has_running_graphs()
    assert not service.server.client_manager.client_dict

    # A single poll in the unregister handler must not suffice. Deliver the
    # completion after an empty poll, without any RPC or manual engine polling.
    assert service.idle_poll.wait(_TIMEOUT)
    service.completions.put(_completed(old))
    assert service.released.wait(_TIMEOUT)
    owner = engine._runtime.thread if engine._runtime else service.thread
    assert service.pollers == {owner}
    assert not engine.tasks and not engine.graph_to_task and not engine._detached_count
    for tier in engine.cache_engine.cpu_cache_engine, engine.cache_engine.ssd_cache_engine:
        if tier is not None:
            _assert_no_locks(tier)
            for seed in (0, 1):
                assert tier.match(_seq(_tokens(1, seed))).num_matched_blocks == 1


def test_shutdown_drains_before_release(monkeypatch):
    engine = make_engine(monkeypatch)
    handle = engine.transfer_handles[0]
    engine.cache_engine.close_ssd = Mock()
    engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)
    graph = engine.tasks[0].graph
    engine.unregister_dp_client(0)
    assert engine.has_running_graphs()
    with pytest.raises(RuntimeError, match="requires drained"):
        engine.reset_cache()
    with pytest.raises(TimeoutError, match="shutdown drain"):
        engine.shutdown(timeout=0)
    assert engine.has_running_graphs()
    assert engine.cache_engine.ssd_cache_engine.mempool.num_used_blocks == 1
    handle.shutdown.assert_not_called()
    engine.cache_engine.close_ssd.assert_not_called()

    def finish(timeout):
        handle.shutdown.assert_not_called()
        engine.cache_engine.close_ssd.assert_not_called()
        return _completed(graph)

    handle.wait.side_effect = finish
    engine.shutdown(timeout=_TIMEOUT)
    assert not engine.has_running_graphs() and not engine.tasks
    handle.shutdown.assert_called_once()
    engine.cache_engine.close_ssd.assert_called_once()


def test_server_shutdown_stops_transfers_after_drain_timeout(monkeypatch):
    engine = make_engine(monkeypatch)
    engine.put_async(_tokens(1, 0), np.arange(TPB), task_id=0)
    engine.unregister_dp_client(0)  # The transfer never reports completion.
    cleanup = Mock()
    engine.transfer_handles[0].shutdown = cleanup.stop_transfer
    engine.cache_engine.close_ssd = cleanup.close_ssd
    engine.shutdown = partial(engine.shutdown, timeout=0)

    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server._drain_error = None
    server._pending_waits = []
    server.request_handlers = {ShutdownRequest: server._handle_shutdown_request}
    server.recv_from_client = Mock()
    server.recv_from_client.recv_pyobj.side_effect = [StartRequest(0), ShutdownRequest(0)]
    with pytest.raises(TimeoutError, match="shutdown drain"):
        server.run()
    assert cleanup.mock_calls == [call.stop_transfer(), call.close_ssd()]
    engine.shutdown()  # Destructors must not poll closed handles or close them twice.
    assert len(cleanup.mock_calls) == 2
