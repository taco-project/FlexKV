"""Native imports, real task-engine dispatch, ZMQ control and rank agreement."""

from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from types import SimpleNamespace as NS
from unittest.mock import Mock
import threading
import time
import uuid

import numpy as np
import pytest
import torch

pytest.importorskip("flexkv.c_ext")
import zmq

from flexkv.common.config import ModelConfig, CacheConfig, SWAPoolConfig
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvtask import KVTaskEngine, KVTaskManager, TaskStatus
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.prefetch.types import PrefetchOptions, PrefetchCapabilities
from flexkv.server.client import KVDPClient
from flexkv.server.server import KVServer
from flexkv.server.request import DP_TASK_SEQUENCE_BITS, PrefetchControlRequest, WaitRequest
from test_coordinator import Backend, Clock


@pytest.mark.parametrize(
    "enabled,explicit,server_policy,expected",
    [
        (True, "wait_complete", "timeout", False),
        (True, None, "wait_complete", False),
        (True, "timeout", "wait_complete", True),
        (True, None, "timeout", True),
        (True, "best_effort", "wait_complete", True),
        (False, "timeout", "timeout", False),
    ],
)
def test_connector_routes_policy_before_runtime_creation(
    monkeypatch, enabled, explicit, server_policy, expected
):
    import flexkv.integration.sglang.connector as module

    cfg = CacheConfig(
        enable_chunked_prefetch=enabled,
        prefetch_options={"policy": explicit} if explicit is not None else {},
    )
    config = NS(
        cache_config=cfg,
        model_config=ModelConfig(),
        post_init_from_sglang_config=Mock(return_value=NS()),
    )
    monkeypatch.setattr(module.FlexKVConfig, "from_env", lambda: config)

    class ConfigResolved(Exception):
        pass

    # Stop before distributed/GPU setup; routing must already be finalized
    # before the downstream KVManager sees its cache configuration.
    monkeypatch.setattr(module.FlexKVComm, "__init__", Mock(side_effect=ConfigResolved))
    connector = FlexKVConnector.__new__(FlexKVConnector)
    with pytest.raises(ConfigResolved):
        connector.__init__(
            sgl_model_config=NS(),
            server_args=NS(hicache_storage_prefetch_policy=server_policy),
            page_size=64,
            kvcache=None,
            tp_rank=0,
            dp_rank=0,
            pp_rank=0,
            attn_cp_rank=0,
        )
    assert connector._chunked_prefetch is expected
    assert cfg.enable_chunked_prefetch is expected
    if enabled:
        assert cfg.prefetch_options["policy"] == (explicit or server_policy)


@pytest.mark.parametrize("dedup", [False, True])
def test_connector_keeps_snapshot_budget_when_resolving_indexer_group(monkeypatch, dedup):
    import flexkv.integration.sglang.connector as module

    monkeypatch.setenv("FLEXKV_DEDUP_INDEXER_GROUP", "1" if dedup else "0")
    cfg = CacheConfig(swa=SWAPoolConfig(enabled=True))
    config = NS(
        cache_config=cfg,
        model_config=ModelConfig(),
        post_init_from_sglang_config=Mock(return_value=NS()),
    )
    monkeypatch.setattr(module.FlexKVConfig, "from_env", lambda: config)
    monkeypatch.setattr(
        module, "FlexKVComm", lambda **kwargs: NS(all_reduce_min=lambda value: value)
    )
    kvcache = NS(
        kv_buffer=[torch.empty((8, 1, 4))],
        index_k_with_scale_buffer=[
            torch.empty((8, 4), dtype=torch.uint8),
            torch.empty((0, 4), dtype=torch.uint8),
            torch.empty((8, 4), dtype=torch.uint8),
        ],
        skip_topk_layers=[False, True, False],
        swa_kv_pool=NS(kv_buffer=[
            torch.empty((8, 4, 3), dtype=torch.float16),
            torch.empty((8, 4, 5), dtype=torch.uint8),
        ]),
    )

    class GeometryResolved(Exception):
        pass

    # Both geometries must survive constructor setup before capacity sizing
    # and KVManager creation; no GPU registration is needed for this check.
    def check_geometry(self, buffers, indexer_group):
        assert buffers[0] is kvcache.kv_buffer[0]
        if dedup:
            assert indexer_group.layer_indices == (0, 2)
        else:
            assert indexer_group.layer_indices == (0, 1, 2)
        assert cfg.swa.snapshot_bytes == 44
        raise GeometryResolved

    monkeypatch.setattr(
        FlexKVConnector, "_apply_layer_groups_for_cache_sizing", check_geometry
    )
    with pytest.raises(GeometryResolved):
        FlexKVConnector(
            sgl_model_config=NS(), server_args=NS(), page_size=64, kvcache=kvcache,
            tp_rank=0, dp_rank=0, pp_rank=0, attn_cp_rank=0,
        )


@pytest.fixture
def chunked_connector():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._prefetch_enabled = True
    connector._chunked_prefetch = True
    connector._prefetch_sessions = {}
    connector._prefetch_result_sessions = {}
    connector._chunked_prefetch_options = PrefetchOptions(policy="timeout")
    connector._swa_kv_pool = None
    connector._sync_ctx = NS(is_sync_leader=True, needs_sync=False)
    connector.kv_manager = Mock()
    return connector


@pytest.mark.parametrize("namespace", [None, ["sglang:radix:v1", '["tenant","salt"]']])
def test_chunked_connector_keeps_namespace(chunked_connector, namespace):
    from flexkv.prefetch.types import PrefetchHandle

    connector = chunked_connector
    connector.kv_manager.start_prefetch.return_value = PrefetchHandle("epoch", 7)
    assert connector.prefetch_async(
        "r", [1, 2, 3, 4], namespace=namespace, candidate_start_token=2
    ) == 7
    args, kwargs = connector.kv_manager.start_prefetch.call_args
    np.testing.assert_array_equal(args[0], [1, 2, 3, 4])
    assert args[1].candidate_start_token == 2
    assert kwargs == {"namespace": namespace}


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("prefetch session capacity exhausted"), -2),
        (RuntimeError("RuntimeError: prefetch session capacity exhausted"), -2),
        (ValueError("prefetch session capacity exhausted"), -1),
        (RuntimeError("prefetch admission is closed"), -1),
    ],
)
def test_chunked_prefetch_reports_only_session_capacity(
    chunked_connector, error, expected
):
    connector = chunked_connector
    connector.kv_manager.start_prefetch.side_effect = error
    connector._sync_ctx.needs_sync = True
    scatter = Mock(side_effect=lambda payload, **kwargs: payload)
    connector._sync_ctx.scatter = scatter

    assert connector.PREFETCH_SESSION_CAPACITY_EXHAUSTED == -2
    assert (
        connector.prefetch_async("leader", [1, 2], report_session_capacity=True)
        == expected
    )
    assert connector.prefetch_async("legacy", [1, 2]) == -1

    # A follower gets the decision from the leader without submitting another request.
    leader_payload = scatter.call_args.args[0]
    connector._sync_ctx.is_sync_leader = False
    connector._sync_ctx.scatter = Mock(return_value=leader_payload)
    connector.kv_manager.start_prefetch.reset_mock()
    assert (
        connector.prefetch_async("follower", [1, 2], report_session_capacity=True)
        == expected
    )
    connector.kv_manager.start_prefetch.assert_not_called()
    assert not connector._prefetch_sessions


@pytest.fixture
def engine():
    e = KVTaskEngine.__new__(KVTaskEngine)
    e.transfer_handles = []
    e.tasks = {}
    e._terminal_tasks = OrderedDict()
    e.graph_to_task = {}
    e._update_tasks = lambda timeout=0: None
    e._wait_impl = lambda *args, **kwargs: {}  # a legacy request remains running
    e._prefetch_options = PrefetchOptions()
    e._prefetch = PrefetchCoordinator(Backend(), clock=Clock())
    e._runtime = TaskRuntime(e)
    e._runtime.start()
    yield e
    e._runtime.stop()
    e._runtime = None  # __del__ has no owned transfer process


def test_chunked_prefetch_retries_after_coordinator_releases_slot(
    engine, chunked_connector
):
    engine._runtime.call(setattr, engine._prefetch, "max_sessions", 1)
    engine._runtime.call(setattr, engine._prefetch.backend, "metadata_ready", False)
    chunked_connector.kv_manager = engine
    submit = chunked_connector.prefetch_async
    first = submit("held", [1, 2])
    assert first >= 0
    assert submit("next", [3, 4], report_session_capacity=True) == -2
    assert submit("next", [3, 4]) == -1
    assert "next" not in chunked_connector._prefetch_sessions
    engine.release_prefetch(chunked_connector._prefetch_sessions["held"])
    engine._runtime.call(engine._prefetch.tick)
    assert submit("next", [3, 4], report_session_capacity=True) > first


def test_runtime_polls_running_store_tail_but_not_held_plan(engine):
    def check():
        engine.tasks[7] = NS(status=TaskStatus.RUNNING)
        engine.graph_to_task[107] = 7
        assert engine._next_runtime_wakeup(0.002) == 0.002
        engine.tasks[7].status = TaskStatus.UNREADY
        assert engine._next_runtime_wakeup(0.002) is None
        engine.tasks.clear()
        engine.graph_to_task.clear()

    engine._runtime.call(check)


def test_retained_result_expires_without_foreground_polling(engine):
    def start():
        engine._prefetch = PrefetchCoordinator(
            Backend(target=0), result_ttl_s=0.03)
        return engine._prefetch.start([1], PrefetchOptions())

    handle = engine._runtime.call(start)
    with engine._runtime.changed:
        assert engine._runtime.changed.wait_for(
            lambda: handle in engine._prefetch.expired, timeout=2)
    assert len(engine._prefetch.backend.releases) == 1


def test_capability_gate_runs_before_any_resource_allocation(monkeypatch):
    init = Mock(side_effect=AssertionError("allocated before validating"))
    monkeypatch.setattr(KVTaskManager, "__init__", init)
    with pytest.raises(ValueError, match="Mooncake"):
        KVTaskEngine(ModelConfig(), CacheConfig(enable_chunked_prefetch=True))
    init.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefetch_max_sessions", 0),
        ("prefetch_max_reserved_bytes", -1),
        ("prefetch_max_pinned_bytes", -1),
        ("prefetch_result_ttl_s", float("nan")),
    ],
)
def test_invalid_runtime_limit_rejected_before_allocation(monkeypatch, field, value):
    init = Mock(side_effect=AssertionError("allocated before validating"))
    monkeypatch.setattr(KVTaskManager, "__init__", init)
    cfg = CacheConfig(
        enable_chunked_prefetch=True,
        enable_ssd=False,
        use_mooncake_store_backend=True,
        mooncake_store_config_path="unused.json",
    )
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match="limits"):
        KVTaskEngine(ModelConfig(), cfg)
    init.assert_not_called()


def test_real_zmq_control_is_independent_of_pending_legacy_wait(engine, tmp_path):
    address = "ipc://" + str(tmp_path / "server")
    ready, stop = threading.Event(), threading.Event()
    errors = []
    legacy_responses = []
    server = KVServer.__new__(KVServer)
    server.kv_task_engine = engine
    server._prefetch_clients = {}
    server._pending_waits = []
    server.client_manager = NS(
        is_current=lambda req: req.client_generation == req.dp_client_id + 1,
        get_zmq=lambda cid: NS(send_pyobj=legacy_responses.append),
    )

    def serve():
        ctx = zmq.Context()
        server.context = ctx
        sock = ctx.socket(zmq.PULL)
        sock.bind(address)
        ready.set()
        try:
            while not stop.is_set():
                if sock.poll(2):
                    req = sock.recv_pyobj()
                    if isinstance(req, PrefetchControlRequest):
                        server._handle_prefetch_control(req)
                    else:
                        server._handle_wait_request(req)
                server._drain_pending_waits()
        except BaseException as exc:
            errors.append(exc)
        finally:
            sock.close(0)
            ctx.term()

    worker = threading.Thread(target=serve)
    worker.start()
    assert ready.wait(2)
    client = KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    client._registration = (1, "test-instance")
    other = KVDPClient.__new__(KVDPClient)
    other.server_recv_port, other.dp_client_id = address, 1
    other._registration = (2, "test-instance")
    ctx = zmq.Context()
    send = ctx.socket(zmq.PUSH)
    send.connect(address)
    try:
        send.send_pyobj(
            WaitRequest(dp_client_id=0, client_generation=1,
                        wait_task_ids=[(1 << DP_TASK_SEQUENCE_BITS) + 99], wait_timeout=10)
        )
        before = time.monotonic()
        assert client.prefetch_control("capabilities") == PrefetchCapabilities(
            partial_swa_checkpoints=True
        )
        assert time.monotonic() - before < 2
        assert server._pending_waits and not legacy_responses
        with ThreadPoolExecutor(max_workers=8) as pool:
            caps = list(
                pool.map(lambda _: client.prefetch_control("capabilities"), range(32))
            )
        assert all(c.protocol_version == 1 for c in caps)
        h = client.prefetch_control(
            "start",
            token_ids=np.arange(32, dtype=np.int64),
            options=PrefetchOptions(policy="best_effort"),
        )
        with pytest.raises(RuntimeError, match="another client"):
            other.prefetch_control("progress", handles=[h])
        snapshot = client.prefetch_control("progress", handles=[h], demand_handles=[h])[
            h
        ]
        assert snapshot.stop_reason in ("demand", "complete")
        client.prefetch_control("release", handle=h)
        client.prefetch_control("release", handle=h)
        assert not legacy_responses
    finally:
        stop.set()
        worker.join(2)
        send.close(0)
        ctx.term()
    server.kv_task_engine = NS(shutdown=lambda: None)  # fixture owns runtime teardown
    assert not worker.is_alive() and not errors


def test_follower_publishes_same_terminal_span_and_does_no_rpc():
    from flexkv.prefetch.types import PrefetchHandle, PrefetchSnapshot

    h = PrefetchHandle("epoch", 7)
    snapshot = PrefetchSnapshot(
        h,
        5,
        "terminal",
        True,
        "partial",
        "demand",
        40,
        16,
        ((8, 16),),
        0,
        0,
        1,
        1,
        True,
    )
    c = FlexKVConnector.__new__(FlexKVConnector)
    c._prefetch_enabled = c._chunked_prefetch = True
    c._chunked_prefetch_options = PrefetchOptions(policy="best_effort")
    c._prefetch_sessions, c._prefetch_result_sessions = {}, {}
    c._prefetch_loaded_tokens, c._prefetch_loaded_spans = {}, {}
    c.kv_manager = Mock()
    c._sync_ctx = NS(
        is_sync_leader=False,
        needs_sync=True,
        scatter=Mock(
            side_effect=[
                {"handle": h, "error": None},
                {"snapshot": snapshot, "error": None},
            ]
        ),
    )
    assert c.prefetch_async("r", [1, 2, 3, 4]) == 7
    assert c.check_prefetch_progress("r")
    assert c.pop_prefetch_loaded_span("r") == (8, 8)
    assert c.pop_prefetch_loaded_span("r") == (0, None)
    c._release_prefetch_result("r")
    assert not c.kv_manager.mock_calls


def test_failed_runtime_cannot_starve_control_receiver(engine):
    server = KVServer.__new__(KVServer)
    replies = []
    server.kv_task_engine = NS(
        _runtime=NS(call=Mock(side_effect=RuntimeError("unhealthy"))),
        _wait_impl=Mock(),
        shutdown=lambda: None,
    )
    task_id = (1 << DP_TASK_SEQUENCE_BITS) + 7
    req = WaitRequest(0, [task_id], 10, rpc_id=11, client_generation=1)
    server._pending_waits = [(req, time.monotonic() + 10, {})]
    server.client_manager = NS(
        is_current=lambda request: request.client_generation == 1,
        get_zmq=lambda cid: NS(send_pyobj=replies.append),
    )
    server._drain_pending_waits()
    assert not server._pending_waits
    assert len(replies) == 1 and replies[0].error_msg == "unhealthy"
    assert replies[0].rpc_id == 11


def test_running_legacy_cancel_retains_callbacks_until_terminal(engine):
    from flexkv.kvtask import TaskStatus
    from flexkv.common.transfer import CompletedOp
    from test_kvtask_lifecycle import _make_task, _FakeGraph

    callback = Mock()
    task = _make_task(
        task_id=7, graph=_FakeGraph(107), status=TaskStatus.RUNNING, callback=callback
    )
    engine._runtime.call(lambda: engine.tasks.update({7: task}))
    engine._runtime.call(lambda: engine.graph_to_task.update({107: 7}))
    engine.cancel_tasks([7])
    assert engine._runtime.call(lambda: engine.tasks[7]) is task
    assert task.request_returned and task.status == TaskStatus.RUNNING
    assert task.cancel_requested
    callback.assert_not_called()
    callback.abort.assert_not_called()
    engine._get_completed_ops = lambda timeout: [CompletedOp.completed_graph(107)]
    engine._runtime.call(KVTaskManager._update_tasks, engine, 0)
    # Internal cancellation rolls back after drain instead of publishing the plan.
    callback.assert_not_called()
    callback.abort.assert_called_once()
    assert task.status == TaskStatus.CANCELLED
    assert 7 not in engine.tasks and 107 not in engine.graph_to_task


def test_terminal_legacy_reaper_preserves_active_ownership(engine):
    from collections import OrderedDict
    from flexkv.kvtask import TaskStatus
    from test_kvtask_lifecycle import _make_task, _FakeGraph

    def install():
        engine.tasks = {
            1: _make_task(
                task_id=1, graph=_FakeGraph(101), status=TaskStatus.COMPLETED
            ),
            2: _make_task(task_id=2, graph=_FakeGraph(102), status=TaskStatus.RUNNING),
        }
        engine.graph_to_task = {102: 2}
        engine._terminal_tasks = OrderedDict({1: time.monotonic() - 2000})
        engine._reap_completed_tasks()
        return set(engine.tasks)

    assert engine._runtime.call(install) == {2}


def test_existing_positional_cache_config_is_preserved():
    from flexkv.common.config import UserConfig

    assert CacheConfig(32).tokens_per_block == 32
    assert UserConfig(8).cpu_cache_gb == 8


def test_user_configuration_propagates_prefetch_limits(monkeypatch):
    from flexkv.common.config import (
        load_user_config_from_env,
        update_default_config_from_user_config,
        RankInfo,
    )

    monkeypatch.setenv("FLEXKV_ENABLE_CHUNKED_PREFETCH", "1")
    monkeypatch.setenv(
        "FLEXKV_PREFETCH_OPTIONS", '{"policy":"timeout","timeout_budget_s":0.02}'
    )
    monkeypatch.setenv("FLEXKV_PREFETCH_MAX_SESSIONS", "17")
    user = load_user_config_from_env()
    cfg = CacheConfig()
    update_default_config_from_user_config(RankInfo(ModelConfig()), cfg, user)
    assert cfg.enable_chunked_prefetch and cfg.prefetch_max_sessions == 17
    assert cfg.prefetch_options["policy"] == "timeout"
