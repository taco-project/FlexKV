"""CPU-only contracts for opt-in PUT/GET timelines and diagnostic isolation."""

import __future__
import ast
import importlib.util
import json
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trace(monkeypatch):
    for name in ("FLEXKV_PUT_TRACE_CONFIG", "FLEXKV_PUT_TRACE_RUN_ID",
                 "FLEXKV_PUT_TRACE", "FLEXKV_PUT_TRACE_FILE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    spec = importlib.util.spec_from_file_location(
        "put_trace_contract", ROOT / "flexkv/transfer/put_trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    module.configure()
    module._close_file()


def test_default_disabled_is_no_io_no_clock(trace, tmp_path, monkeypatch):
    assert trace.ENABLED is False
    path = tmp_path / "disabled.jsonl"
    assert trace.configure({"enabled": False, "output_file": str(path)})["enabled"] is False
    monkeypatch.setattr(trace.time, "perf_counter_ns", Mock(side_effect=AssertionError("clock")))
    trace.emit("unused")
    assert trace.now() == 0
    trace.request_created(1)
    trace.bind_graph(None, 1, 0)
    trace.submitted(None, None, 0)
    trace.worker_begin(None, 0)
    trace.worker_end(None, 0, "ok")
    assert not path.exists()


@pytest.mark.parametrize("operation,direction", [("put", "D2H"), ("get", "H2D")])
def test_jsonl_links_request_graph_worker_and_retirement(trace, tmp_path, operation, direction):
    output = tmp_path / "timeline.jsonl"
    trace.configure({"enabled": True, "output_file": str(output)})
    op = SimpleNamespace(op_id=8, graph_id=7, transfer_type=SimpleNamespace(name=direction),
                         predecessors=set())
    graph = SimpleNamespace(graph_id=7, _op_map={8: op})
    created = trace.request_created(5, operation)
    trace.bind_graph(graph, 5, created, operation=operation)
    task = SimpleNamespace(graph=graph, _put_trace=graph._put_trace)
    trace.graph_event("submit_graph", graph)
    trace.graph_event("scheduler_admit", graph)
    child = SimpleNamespace(op_id=9, graph_id=7, transfer_type=op.transfer_type)
    trace.replica(op, child)
    worker_op = SimpleNamespace(valid_block_num=3, _received_ns=trace.now())
    trace.submitted(child, worker_op, 1)
    trace.batch_prepared([worker_op], trace.now())
    trace.worker_begin(worker_op, trace.now())
    trace.mark("producer_fence_begin")
    trace.mark("producer_fence_end")
    trace.volume(bytes=768)
    trace.worker_end(worker_op, trace.now(), "ok")
    trace.task_event("gpu_release_eligible", task)
    task.graph = None
    trace.task_event("task_terminal", task, status="completed")
    trace.task_event("retired", task)
    events = [json.loads(line) for line in output.read_text().splitlines()]
    assert [e["event"] for e in events] == [
        "request_created", "planned", "submit_graph", "scheduler_admit", "worker_submit",
        "worker_done", "gpu_release_eligible", "task_terminal", "retired"]
    assert len({e["request"] for e in events}) == 1
    assert {e["operation"] for e in events} == {operation}
    done = events[5]
    assert done["parent_op"] == 8 and done["op"] == 9
    assert done["physical"] == events[4]["ticket"]
    assert done["direction"] == direction
    assert done["volume"]["bytes"] == 768 and done["logical_blocks"] == 3
    assert "producer_fence_end" in [name for name, _ in done["points"]]
    assert all(e["wall_ns"] > 0 for e in events)


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("failure", ["write", "metadata"])
def test_diagnostics_do_not_change_worker_results(trace, tmp_path, monkeypatch, success, failure):
    trace.configure({"enabled": True, "output_file": str(tmp_path / "worker.jsonl")})
    tree = ast.parse((ROOT / "flexkv/transfer/workers/runtime.py").read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "TransferWorkerBase")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "run")
    transfer_type = Enum("TransferType", "H2D D2H LAYERWISE")
    namespace = dict(put_trace=trace, trace=Mock(build_worker_metrics=Mock(return_value=None)),
                     time=time, nvtx=Mock(), flexkv_logger=Mock(), _WORKER_IDLE_POLL_S=60,
                     TransferType=transfer_type, WorkerTransferResult=type("WorkerTransferResult", (), {}),
                     get_nvtx_range_color=lambda _: "blue")
    exec(compile(ast.Module(body=[method], type_ignores=[]), "runtime.py", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    ops = [SimpleNamespace(transfer_type=transfer_type.D2H, transfer_op_id=i,
                           transfer_graph_id=2, valid_block_num=3,
                           _put_diag={"ticket": f"worker/{i}"}) for i in (1, 2)]
    connection = SimpleNamespace(poll=Mock(return_value=True), recv=Mock(side_effect=ops + [None]))
    launch = Mock(return_value=True) if success else Mock(side_effect=RuntimeError("DMA failed"))
    worker = SimpleNamespace(transfer_conn=connection, worker_id=1, launch_transfer=launch,
                             finished_ops_queue=Mock(), _trace_bytes_per_block=lambda: 128)
    if failure == "write":
        monkeypatch.setattr(trace.os, "write", Mock(side_effect=OSError("disk full")))
        with pytest.warns(RuntimeWarning, match="disabled"):
            namespace["run"](worker)
        assert trace.os.write.call_count == 1
    else:
        monkeypatch.setattr(trace, "batch_prepared", Mock(side_effect=ValueError("bad metadata")))
        namespace["run"](worker)
        trace.batch_prepared.assert_called_once()
    assert [call.args[0] for call in launch.call_args_list] == ops
    assert [call.args[0] for call in worker.finished_ops_queue.put.call_args_list] == [
        (1, success, None), (2, success, None)]
