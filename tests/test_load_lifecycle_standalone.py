"""CPU-only lifecycle contracts executing production methods with fake transports."""

import __future__
import ast
import logging
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = "flexkv/integration/sglang/connector.py"


def load_method(path, owner, name, **values):
    tree = ast.parse((ROOT / path).read_text())
    nodes = tree.body if owner is None else next(
        node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    method = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    method.decorator_list = []
    namespace = dict(time=time, replace=replace, np=np, logger=logging.getLogger(__name__),
                     put_trace=Mock(ENABLED=False),
                     flexkv_logger=logging.getLogger(__name__), _SGLANG_REQ_ID_UNSET=object())
    namespace.update(values)
    exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


comm_tree = ast.parse((ROOT / "flexkv/integration/sglang/comm.py").read_text())
channel_nodes = [node for node in comm_tree.body if
                 isinstance(node, ast.ClassDef) and node.name == "FlexKVScatterChannel" or
                 isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                 {"_SCATTER_CHANNEL_OFFSETS", "_SCATTER_CHANNEL_TYPES"} for t in node.targets)]
channel_ns = dict(Enum=Enum)
try:
    import torch
except ImportError:
    torch = SimpleNamespace(Tensor=object)
channel_ns["torch"] = torch
exec(compile(ast.Module(body=channel_nodes, type_ignores=[]), "comm.py", "exec"), channel_ns)
Channel = channel_ns["FlexKVScatterChannel"]
status_value = load_method(CONNECTOR, None, "_status_value")


@dataclass
class Context:
    task_id: int = 11
    start_ns: int = 0
    operation: str = "load"


values = dict(_status_value=status_value, FlexKVScatterChannel=Channel)
retrieve = load_method(CONNECTOR, "FlexKVConnector", "retrieve_kv", **values)
drain = load_method(CONNECTOR, "FlexKVConnector", "drain_launched_loads", **values)


def response(status):
    return SimpleNamespace(status=status)


def engine(leader=True, payload=None):
    context = Context()
    obj = SimpleNamespace(
        _sync_ctx=SimpleNamespace(is_sync_leader=leader, needs_sync=True,
                                  should_send_slot_mapping_to_remote=False, world_rank=0,
                                  all_reduce_min=lambda x: x,
                                  scatter=Mock(side_effect=lambda value, **kw: value if leader else payload)),
        kv_manager=SimpleNamespace(launch=Mock(return_value=[71]),
                                   wait=Mock(return_value={71: response("success")}), cancel=Mock()),
        _pending_lookups={"r": 11}, _pending_lookup_contexts={"r": context},
        _launched_load_tids=[], _launched_load_contexts={}, _prepared_layerwise_loads={},
        _layerwise_batch_launch_error=None,
        _pop_context=lambda *args: context, _log_cache_op=Mock(),
        _to_cpu_int64=lambda x: x, _build_swa_slot_mapping=lambda x: None,
        enable_layerwise=True,
        layer_done_counter=Mock(consumer_index=0, num_counters=2,
                                events=[Mock(pending_transfers=lambda: 1)]),
    )
    obj.layer_done_counter.update_producer.return_value = 0
    obj.layer_done_counter.expected_transfer_count.return_value = 1
    return obj


def slots():
    return SimpleNamespace(numel=lambda: 8)


def test_sync_load_tracks_actual_ids_and_waits_whole_completion():
    obj = engine()
    assert retrieve(obj, "r", slots()) == 8
    assert obj.kv_manager.launch.call_args.kwargs["as_batch"] is False
    obj.kv_manager.wait.assert_called_once_with([71], timeout=30.0, completely=True)
    assert obj._launched_load_tids == [] and obj._launched_load_contexts == {}
    assert obj._sync_ctx.scatter.call_args.kwargs["channel"] == Channel.LOAD_COMPLETION


@pytest.mark.parametrize("status,retained", [("failed", False), ("timeout", True),
                                             ("not_found", True), (None, True)])
def test_sync_load_failure_is_broadcast_and_unknown_writer_retained(status, retained):
    obj = engine()
    obj.kv_manager.wait.return_value = {71: response(status)}
    with pytest.raises(RuntimeError, match="synchronous restore failed"):
        retrieve(obj, "r", slots())
    assert (71 in obj._launched_load_tids) is retained
    payload = obj._sync_ctx.scatter.call_args.args[0]
    follower = engine(False, payload)
    with pytest.raises(RuntimeError, match="synchronous restore failed"):
        retrieve(follower, "r", slots())
    follower.kv_manager.launch.assert_not_called()
    assert payload["loaded"] == 0


def test_drain_retires_known_terminals_but_reports_failure():
    obj = engine()
    obj._launched_load_tids = [71, 72, 73]
    obj.kv_manager.wait.return_value = {71: response("success"), 72: response("failed")}
    with pytest.raises(RuntimeError, match="72"):
        drain(obj)
    assert obj._launched_load_tids == [73]


server_launch = load_method("flexkv/server/server.py", "KVServer", "_handle_launch_task_request")


def test_server_rejection_preserves_original_exception():
    original = RuntimeError("submission rejected")
    manager = SimpleNamespace(launch_tasks=Mock(side_effect=original), reject_launch=Mock())
    req = SimpleNamespace(task_ids=[11], slot_mappings=[], swa_slot_mappings=[], as_batch=False,
                          batch_id=-1, layerwise_transfer=False, counter_id=0)
    with pytest.raises(RuntimeError) as result:
        server_launch(SimpleNamespace(kv_task_engine=manager), req)
    assert result.value is original
    manager.reject_launch.assert_called_once_with([11], -1, "submission rejected")


def real_task_engine():
    from dataclasses import field
    from types import MethodType
    tree = ast.parse((ROOT / "flexkv/kvtask.py").read_text())
    declarations = [node for node in tree.body if isinstance(node, ast.ClassDef)
                    and node.name in {"KVTask", "TaskStatus", "TaskType"}]
    namespace = dict(__name__=__name__, dataclass=dataclass, field=field, Enum=Enum, time=time)
    exec(compile(ast.Module(body=declarations, type_ignores=[]), "kvtask.py", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    task_status, task_type, task_cls = (namespace[key] for key in ("TaskStatus", "TaskType", "KVTask"))
    logger = Mock(is_enabled_for=lambda level: False)
    response_status = Enum("ResponseStatus", "NOTFOUND UNREADY SUCCESS FAILED TIMEOUT")
    deps = dict(TaskStatus=task_status, TaskType=task_type, KVTask=task_cls,
                nvtx=Mock(), flexkv_logger=logger, logging=logging,
                GLOBAL_CONFIG_FROM_ENV=SimpleNamespace(enable_layerwise_transfer=True),
                KVResponse=SimpleNamespace, KVResponseStatus=response_status,
                convert_to_response_status=lambda value: response_status.FAILED
                if value is task_status.FAILED else response_status.SUCCESS)
    obj = SimpleNamespace(tasks={}, graph_to_task={}, _terminal_tasks={}, prefetch_tasks={},
                          _inherited_dependants={},
                          transfer_handles=[Mock()], tracer=Mock(),
                          cache_config=SimpleNamespace(tokens_per_block=64),
                          cache_engine=Mock(), _abort_task_plans=Mock(), _log_task_terminal=Mock(),
                          _update_tasks=Mock())
    manager_methods = ("set_slot_mappings", "_set_slot_mapping_impl", "check_task_ready", "_fail_task",
                       "_release_task")
    engine_methods = ("reject_launch", "launch_tasks", "_wait_impl")
    for owner, names in (("KVTaskManager", manager_methods), ("KVTaskEngine", engine_methods)):
        for name in names:
            setattr(obj, name, MethodType(load_method("flexkv/kvtask.py", owner, name, **deps), obj))
    obj.check_completed = lambda tid, **kw: obj.tasks[tid].is_completed()
    for tid in (11, 12):
        graph = Mock(graph_id=tid, num_ops=1)
        task = task_cls(tid, task_type.GET, tid, False, task_status.UNREADY,
                        np.arange(8), None, None, graph, np.ones(8, dtype=bool), None, {})
        obj.tasks[tid] = task
        obj.graph_to_task[tid] = tid
    return obj, task_status, response_status


@pytest.mark.parametrize("batch", [False, True])
def test_real_launch_rejection_does_not_leave_unsubmitted_running_task(batch):
    obj, status, responses = real_task_engine()
    req = SimpleNamespace(task_ids=[11, 12], slot_mappings=[np.arange(8)], swa_slot_mappings=None,
                          as_batch=batch, batch_id=71 if batch else -1,
                          layerwise_transfer=batch, counter_id=0)
    with pytest.raises(ValueError, match="corresponding slot mapping"):
        server_launch(SimpleNamespace(kv_task_engine=obj), req)
    obj.transfer_handles[0].submit_batch.assert_not_called()
    assert obj.tasks[11].status is status.FAILED
    assert obj.tasks[12].status is status.FAILED
    waited = [71] if batch else [11, 12]
    result = obj._wait_impl(waited, timeout=0, completely=True)
    assert all(item.status is responses.FAILED for item in result.values())
    assert all(tid not in obj.tasks for tid in waited)
