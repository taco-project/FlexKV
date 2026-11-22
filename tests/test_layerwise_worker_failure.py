import os
import socket
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.transfer.layerwise import LayerwiseTransferWorker


@pytest.mark.parametrize("legacy_worker", [False, True])
def test_layer_worker_wakes_every_rank_and_preserves_legacy_ack(tmp_path, monkeypatch, legacy_worker):
    worker = LayerwiseTransferWorker.__new__(LayerwiseTransferWorker)
    worker.layerwise_eventfd_socket = str(tmp_path / "eventfd.sock")
    worker.num_layers = 2
    connectors = []
    if legacy_worker:
        monkeypatch.setattr(socket, "send_fds", lambda sock, buffers, fds: sock.sendall(buffers[0]))
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = executor.submit(worker._receive_eventfds_from_sglang, 2)
        for rank in range(2):
            connector = FlexKVConnector.__new__(FlexKVConnector)
            connector._label = str(rank)
            connector._sync_ctx = SimpleNamespace(is_sync_leader=False)
            connector.rank_info = SimpleNamespace(effective_tp_rank=rank, num_layers_per_pp_stage=2)
            connector.model_config = SimpleNamespace(effective_tp_size_per_node=2)
            connector._layerwise_socket = worker.layerwise_eventfd_socket
            connector._layerwise_eventfd_connect_max_retries = 100
            connector.layer_done_counter = FlexKVLayerDoneCounter(2)
            connector._send_eventfds_to_worker(retry_interval=0.01)
            connectors.append(connector)
        fds = server.result(timeout=5).reshape(3, 2, 2)
    try:
        for rank, connector in enumerate(connectors):
            counter = connector.layer_done_counter
            counter.register_task_with_explicit_counter_id(1, 0)
            counter.set_consumer(1)
            os.eventfd_write(fds[0, rank, 0].item(), 1)
            counter.wait_until(0)
        worker._layer_failure_writer.close()
        for rank, connector in enumerate(connectors):
            counter = connector.layer_done_counter
            if legacy_worker:
                assert counter.events[0].worker_failure_reader is None
                os.eventfd_write(fds[0, rank, 1].item(), 1)
                counter.wait_until(1)
            else:
                # A concurrent success token may not hide loss of the worker.
                os.eventfd_write(fds[0, rank, 1].item(), 1)
                with pytest.raises(RuntimeError, match="worker failed"):
                    counter.wait_until(1)
                with pytest.raises(RuntimeError, match="previous"):
                    counter.wait_until(1)
                assert not counter.can_reuse_dequant_source()
    finally:
        worker._layer_failure_writer.close()
        for fd in fds.flatten().tolist():
            os.close(fd)
        for connector in connectors:
            for event in connector.layer_done_counter.events:
                event.close()
