from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferType
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType
from flexkv.server.client import KVTPClient
from flexkv.transfer_manager import TransferManagerMultiNodeHandle, TransferManagerOnRemote


def _slots(page, stride):
    return np.arange(page * stride, (page + 1) * stride, dtype=np.int64)


@pytest.fixture
def remote_transfer(monkeypatch):
    submitted = Queue()
    received_command = Event()
    completions = Queue()
    model = ModelConfig(nnodes=2, pp_size=2)
    cache = SimpleNamespace(tokens_per_block=4, swa=SimpleNamespace(tokens_per_block=2))

    def bind_ports(handle):
        sockets = (handle.command_socket, handle.result_socket, handle.query_socket)
        handle.master_ports = tuple(str(sock.bind_to_random_port("tcp://127.0.0.1")) for sock in sockets)
        handle._connected = True

    def fake_engine(manager):
        manager.transfer_engine = SimpleNamespace(
            start=lambda: None,
            shutdown=lambda: None,
            submit_transfer_graph=submitted.put_nowait,
            get_completed_graphs_and_ops=lambda timeout: completions.get(timeout=max(0.001, timeout)),
        )

    original_submit = TransferManagerOnRemote._handle_submit

    def observe_command(manager, *args):
        original_submit(manager, *args)
        received_command.set()

    monkeypatch.setattr(TransferManagerMultiNodeHandle, "_bind_master_ports", bind_ports)
    monkeypatch.setattr(TransferManagerOnRemote, "initialize_transfer_engine", fake_engine)
    monkeypatch.setattr(TransferManagerOnRemote, "_handle_submit", observe_command)

    with TemporaryDirectory(prefix="flexkv-pp-", dir="/tmp") as directory:
        endpoint = f"ipc://{directory}/register"
        handle = TransferManagerMultiNodeHandle(model, cache, endpoint, "127.0.0.1", ("", "", ""))
        with ThreadPoolExecutor(max_workers=1) as startup:
            ready = startup.submit(TransferManagerOnRemote, handle.master_host, handle.master_ports)
            handle.send_config_to_remotes()
            manager = ready.result(timeout=3)
        manager.start()
        client = KVTPClient(endpoint, dp_client_id=0, device_id=0, pp_rank=1)
        try:
            yield handle, client, submitted, received_command
        finally:
            context = client.send_to_server.context
            client.send_to_server.close(linger=0)
            client.gpu_control_socket.close(linger=0)
            context.term()
            manager.shutdown()
            handle.shutdown()


def _task(task_id, transfer_type, full_page, swa_page, *, ready):
    graph = TransferOpGraph()
    for is_swa, page, host in ((False, full_page, 3), (True, swa_page, 4)):
        gpu_ids, host_ids = np.array([page], dtype=np.int64), np.array([host], dtype=np.int64)
        src, dst = (host_ids, gpu_ids) if transfer_type == TransferType.H2D else (gpu_ids, host_ids)
        op = TransferOp(graph.graph_id, transfer_type, src, dst, is_swa=is_swa)
        graph.add_transfer_op(op)
    tokens = np.arange(4, dtype=np.int64)
    return KVTask(
        task_id=task_id,
        task_type=TaskType.GET if transfer_type == TransferType.H2D else TaskType.PUT,
        task_end_op_id=op.op_id,
        task_end_op_finished=False,
        status=TaskStatus.READY if ready else TaskStatus.UNREADY,
        token_ids=tokens,
        slot_mapping=_slots(full_page, 4),
        token_mask=np.ones_like(tokens, dtype=np.bool_),
        graph=graph,
        return_mask=np.ones_like(tokens, dtype=np.bool_),
        callback=None,
        op_callback_dict={},
    )


@pytest.mark.parametrize(
    ("kind", "transfer_type"),
    [("single", TransferType.H2D), ("single", TransferType.D2H),
     ("batch", TransferType.H2D), ("batch", TransferType.D2H),
     ("merged", TransferType.H2D), ("merged", TransferType.D2H),
     ("layerwise", TransferType.H2D)],
)
def test_remote_pp_uses_stage_local_full_and_swa_pages(remote_transfer, monkeypatch, kind, transfer_type):
    handle, client, submitted, received_command = remote_transfer
    num_tasks = 2 if kind in {"merged", "layerwise"} else 1
    task_ids = list(range(10001, 10001 + num_tasks))
    tasks = [_task(tid, transfer_type, 7 + i, 9 + i, ready=kind == "single")
             for i, tid in enumerate(task_ids)]
    assert all(task.task_id != task.graph.graph_id for task in tasks)

    local = Mock()
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config, engine.cache_config = handle.model_config, handle.cache_config
    engine.tracer = Mock()
    engine.cache_engine = GlobalCacheEngine
    engine.transfer_handles = [local, SimpleNamespace(_handle=handle, shutdown=lambda: None)]
    engine.tasks = dict(zip(task_ids, tasks, strict=True))
    engine.graph_to_task = {task.graph.graph_id: task.task_id for task in tasks}
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", kind == "layerwise")

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.tp_client = client
    if kind == "single":
        # Mapping before graph. The task ID intentionally differs from graph ID.
        connector._send_slot_mapping_to_remote(
            task_ids[0], torch.from_numpy(_slots(19, 4)), torch.from_numpy(_slots(29, 2)),
        )
        engine._launch_task(task_ids[0])
        leader_graph = local.submit.call_args.args[0]
    else:
        # Graph before mapping. Even after FULL arrives, SWA must be resolved.
        engine.launch_tasks(
            task_ids, [_slots(7 + i, 4) for i in range(num_tasks)],
            [_slots(9 + i, 2) for i in range(num_tasks)], as_batch=True,
            batch_id=10099, layerwise_transfer=kind == "layerwise",
        )
        assert received_command.wait(2)
        for i, tid in enumerate(task_ids):
            client.set_slot_mapping(tid, _slots(19 + i, 4))
        with pytest.raises(Empty):
            submitted.get(timeout=0.05)
        for i, tid in enumerate(task_ids):
            connector._send_slot_mapping_to_remote(
                tid, torch.from_numpy(_slots(19 + i, 4)), torch.from_numpy(_slots(29 + i, 2)),
            )
        leader_graph = local.submit_batch.call_args.args[0][0]

    remote_graph = submitted.get(timeout=2)
    assert remote_graph.graph_id == leader_graph.graph_id
    assert set(remote_graph._op_map) == set(leader_graph._op_map)
    if kind == "layerwise":
        op = next(iter(remote_graph._op_map.values()))
        assert op.dst_block_ids_h2d.tolist() == [19, 20]
        assert op.swa_dst_block_ids_h2d.tolist() == [29, 30]
    else:
        gpu_field = "dst_block_ids" if transfer_type == TransferType.H2D else "src_block_ids"
        host_field = "src_block_ids" if gpu_field == "dst_block_ids" else "dst_block_ids"
        for op in remote_graph._op_map.values():
            if op.transfer_type != transfer_type:
                continue
            start, leader_start = (29, 9) if op.is_swa else (19, 7)
            leader_op = leader_graph._op_map[op.op_id]
            assert getattr(op, gpu_field).tolist() == list(range(start, start + num_tasks))
            assert getattr(leader_op, gpu_field).tolist() == list(range(leader_start, leader_start + num_tasks))
            assert getattr(op, host_field).tolist() == getattr(leader_op, host_field).tolist()
