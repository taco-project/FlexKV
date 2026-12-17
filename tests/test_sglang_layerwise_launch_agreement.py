"""Connector and IPC regressions for immediate layerwise dispatch."""

from concurrent.futures import ThreadPoolExecutor
import copy
from types import SimpleNamespace
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import zmq

from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.server import client as client_module
from flexkv.server.client import KVDPClient
from flexkv.server.server import KVServer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("failure", [None, RuntimeError(""), OSError("dispatch failed")])
def test_immediate_launch_agrees_and_fences_on_error(failure):
    barrier = Barrier(2, timeout=5)
    published = None
    votes = [1, 1]
    ranks = []

    def scatter(rank, payload, **kwargs):
        nonlocal published
        if rank == 0:
            published = payload
        barrier.wait()
        result = copy.deepcopy(published)
        barrier.wait()
        return result

    def vote(rank, value):
        votes[rank] = value
        barrier.wait()
        result = min(votes)
        barrier.wait()
        return result

    for rank in range(2):
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector.enable_layerwise = True
        connector._swa_kv_pool = None
        connector._pending_lookups = {"req": 9}
        connector._pending_lookup_contexts = {}
        connector._launched_load_tids = []
        connector._launched_load_contexts = {}
        connector._log_cache_op = Mock()
        connector.layer_done_counter = Mock(
            num_counters=3, consumer_index=-1, events=[Mock(pending_transfers=Mock(return_value=1))],
        )
        connector.layer_done_counter.update_producer.return_value = 0
        connector.layer_done_counter.expected_transfer_count.return_value = 1
        connector._sync_ctx = SimpleNamespace(
            world_rank=rank, is_sync_leader=rank == 0, needs_sync=True,
            should_send_slot_mapping_to_remote=False,
            scatter=Mock(side_effect=lambda payload, rank=rank, **kw: scatter(rank, payload, **kw)),
            all_reduce_min=Mock(side_effect=lambda value, rank=rank: vote(rank, value)),
        )
        connector.kv_manager = Mock(launch=Mock(return_value=[67], side_effect=failure))
        ranks.append(connector)

    def launch(connector):
        if failure is None:
            assert connector.start_load_kv_layerwise("req", torch.arange(4)) == (4, 0)
        else:
            with pytest.raises(RuntimeError, match="Layerwise launch failed") as error:
                connector.start_load_kv_layerwise("req", torch.arange(4))
            with pytest.raises(RuntimeError, match="unknown launch status"):
                connector.start_load_kv_layerwise("req", torch.arange(4))
            connector.layer_done_counter.rollback_prepared_transfer.assert_not_called()
            return str(error.value)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(launch, ranks))
    assert results[0] == results[1]
    assert ranks[0].kv_manager.launch.call_count == 1
    ranks[1].kv_manager.launch.assert_not_called()


@pytest.mark.parametrize("failure", [None, RuntimeError("dispatch failed")])
def test_layerwise_server_acknowledges_actual_dispatch(failure):
    model = Mock()
    context = zmq.Context.instance()
    receiver = context.socket(zmq.PULL)
    port = receiver.bind_to_random_port("tcp://127.0.0.1")
    client = KVDPClient(f"tcp://127.0.0.1:{port}", model, dp_client_id=0)
    server = SimpleNamespace(
        context=context,
        kv_task_engine=Mock(
            launch_tasks=Mock(side_effect=failure),
        ),
    )
    server.kv_task_engine.launch_tasks.side_effect = failure or (
        lambda **kwargs: [kwargs["batch_id"]]
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            reply = pool.submit(
                client.launch_tasks, [1], [np.arange(4)], as_batch=True, layerwise_transfer=True,
            )
            assert receiver.poll(2000)
            request = receiver.recv_pyobj()
            assert not reply.done()
            KVServer._handle_launch_task_request(server, request)
            if failure is None:
                assert reply.result(timeout=2) == [request.batch_id]
            else:
                with pytest.raises(RuntimeError, match="dispatch failed"):
                    reply.result(timeout=2)
    finally:
        client.send_to_server.close(linger=0)
        client.recv_from_server.close(linger=0)
        receiver.close(linger=0)

def test_ack_timeout_does_not_consume_the_legacy_response_socket(monkeypatch):
    monkeypatch.setattr(client_module, "_LAYERWISE_LAUNCH_ACK_TIMEOUT_MS", 20)
    context = zmq.Context.instance()
    with context.socket(zmq.PULL) as receiver:
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        client = KVDPClient(f"tcp://127.0.0.1:{port}", Mock(), dp_client_id=0)
        try:
            with pytest.raises(TimeoutError, match="acknowledgement timed out"):
                client.launch_tasks([1], [np.arange(4)], as_batch=True, layerwise_transfer=True)
            assert receiver.poll(2000)
            expired = receiver.recv_pyobj()
            assert expired.reply_port is not None

            assert client.launch_tasks([2], [np.arange(4)]) == [2]
            assert receiver.poll(2000)
            ordinary = receiver.recv_pyobj()
            assert ordinary.reply_port is None and ordinary.task_ids == [2]
            assert not client.recv_from_server.poll(0)
        finally:
            client.send_to_server.close(linger=0)
            client.recv_from_server.close(linger=0)
