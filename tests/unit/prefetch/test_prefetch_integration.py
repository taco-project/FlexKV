"""Chunked prefetch wiring: SGLang connector, KVTaskEngine gates, server control path."""
from collections import OrderedDict
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import zmq

from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.integration.sglang import connector as connector_module
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvtask import KVTaskEngine, KVTaskManager
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.prefetch.types import (
    PrefetchCapabilities, PrefetchHandle, PrefetchOptions, PrefetchSnapshot)
from flexkv.server.client import KVDPClient
from flexkv.server.request import PrefetchControlRequest, WaitRequest
from flexkv.server.server import KVServer
from prefetch_fakes import Backend, Clock

RANKS = dict(tp_rank=0, dp_rank=0, pp_rank=0, attn_cp_rank=0)


class Stop(Exception):
    pass


def use_cache_config(monkeypatch, cfg):
    config = NS(cache_config=cfg, model_config=ModelConfig(),
                post_init_from_sglang_config=Mock(return_value=NS()))
    monkeypatch.setattr(connector_module.FlexKVConfig, "from_env", lambda: config)


@pytest.mark.parametrize("enabled,explicit,server_policy,expected", [
    (True, "wait_complete", "timeout", False),
    (True, None, "wait_complete", False),
    (True, None, "timeout", True),
    (True, "best_effort", "wait_complete", True),
    (False, "timeout", "timeout", False),
])
def test_connector_routes_policy_before_runtime_creation(
        monkeypatch, enabled, explicit, server_policy, expected):
    cfg = CacheConfig(enable_chunked_prefetch=enabled,
                      prefetch_options={"policy": explicit} if explicit else {})
    use_cache_config(monkeypatch, cfg)
    # Stop before distributed setup: routing must be final before KVManager exists.
    monkeypatch.setattr(connector_module.FlexKVComm, "__init__", Mock(side_effect=Stop))
    connector = FlexKVConnector.__new__(FlexKVConnector)
    with pytest.raises(Stop):
        connector.__init__(sgl_model_config=NS(), page_size=64, kvcache=None, **RANKS,
                           server_args=NS(hicache_storage_prefetch_policy=server_policy))
    assert connector._chunked_prefetch is expected
    assert cfg.enable_chunked_prefetch is expected
    if enabled:
        assert cfg.prefetch_options["policy"] == (explicit or server_policy)


@pytest.mark.parametrize("dedup", [False, True])
def test_connector_keeps_snapshot_budget_when_resolving_indexer_group(monkeypatch, dedup):
    monkeypatch.setenv("FLEXKV_DEDUP_INDEXER_GROUP", "1" if dedup else "0")
    cfg = CacheConfig(swa=SWAPoolConfig(enabled=True))
    use_cache_config(monkeypatch, cfg)
    monkeypatch.setattr(connector_module, "FlexKVComm",
                        lambda **kw: NS(all_reduce_min=lambda value: value))
    u8 = dict(dtype=torch.uint8)
    kvcache = NS(
        kv_buffer=[torch.empty((8, 1, 4))],
        index_k_with_scale_buffer=[torch.empty((8, 4), **u8), torch.empty((0, 4), **u8),
                                   torch.empty((8, 4), **u8)],
        skip_topk_layers=[False, True, False],
        swa_kv_pool=NS(kv_buffer=[torch.empty((8, 4, 3), dtype=torch.float16),
                                  torch.empty((8, 4, 5), **u8)]),
    )

    def check_geometry(self, buffers, indexer_group):
        assert buffers[0] is kvcache.kv_buffer[0]
        assert indexer_group.layer_indices == ((0, 2) if dedup else (0, 1, 2))
        assert cfg.swa.snapshot_bytes == 44
        raise Stop

    monkeypatch.setattr(FlexKVConnector, "_apply_layer_groups_for_cache_sizing",
                        check_geometry)
    with pytest.raises(Stop):
        FlexKVConnector(sgl_model_config=NS(), server_args=NS(), page_size=64,
                        kvcache=kvcache, **RANKS)


def test_follower_publishes_same_terminal_span_and_does_no_rpc():
    h = PrefetchHandle("epoch", 7)
    snapshot = PrefetchSnapshot(h, 5, "terminal", True, "partial", "demand", 40, 16,
                                ((8, 16),), 0, 0, 1, 1, True)
    c = FlexKVConnector.__new__(FlexKVConnector)
    c._prefetch_enabled = c._chunked_prefetch = True
    c._chunked_prefetch_options = PrefetchOptions(policy="best_effort")
    c._prefetch_sessions, c._prefetch_result_sessions = {}, {}
    c._prefetch_loaded_tokens, c._prefetch_loaded_spans = {}, {}
    c.kv_manager = Mock()
    c._sync_ctx = NS(is_sync_leader=False, needs_sync=True, scatter=Mock(side_effect=[
        {"handle": h, "error": None}, {"snapshot": snapshot, "error": None}]))
    assert c.prefetch_async("r", [1, 2, 3, 4]) == 7
    assert c.check_prefetch_progress("r")
    assert c.pop_prefetch_loaded_span("r") == (8, 8)
    assert c.pop_prefetch_loaded_span("r") == (0, None)
    c._release_prefetch_result("r")
    assert not c.kv_manager.mock_calls


@pytest.mark.parametrize("field,value,match", [
    (None, None, "Mooncake"),
    ("prefetch_max_sessions", 0, "limits"),
    ("prefetch_max_pinned_bytes", -1, "limits"),
    ("prefetch_result_ttl_s", float("nan"), "limits"),
])
def test_engine_rejects_bad_prefetch_config_before_allocating(monkeypatch, field, value, match):
    init = Mock(side_effect=AssertionError("allocated before validating"))
    monkeypatch.setattr(KVTaskManager, "__init__", init)
    mooncake = dict(enable_ssd=False, use_mooncake_store_backend=True,
                    mooncake_store_config_path="unused.json")
    cfg = CacheConfig(enable_chunked_prefetch=True, **(mooncake if field else {}))
    if field:
        setattr(cfg, field, value)
    with pytest.raises(ValueError, match=match):
        KVTaskEngine(ModelConfig(), cfg)
    init.assert_not_called()


def test_user_configuration_propagates_prefetch_limits(monkeypatch):
    from flexkv.common.config import (
        RankInfo, UserConfig, load_user_config_from_env, update_default_config_from_user_config)

    monkeypatch.setenv("FLEXKV_ENABLE_CHUNKED_PREFETCH", "1")
    monkeypatch.setenv("FLEXKV_PREFETCH_OPTIONS", '{"policy":"timeout","timeout_budget_s":0.02}')
    monkeypatch.setenv("FLEXKV_PREFETCH_MAX_SESSIONS", "17")
    cfg = CacheConfig()
    update_default_config_from_user_config(RankInfo(ModelConfig()), cfg,
                                           load_user_config_from_env())
    assert cfg.enable_chunked_prefetch and cfg.prefetch_max_sessions == 17
    assert cfg.prefetch_options["policy"] == "timeout"
    # New fields must not shift existing positional arguments.
    assert CacheConfig(32).tokens_per_block == 32 and UserConfig(8).cpu_cache_gb == 8


@pytest.fixture
def engine():
    e = KVTaskEngine.__new__(KVTaskEngine)
    e.transfer_handles, e.tasks, e.graph_to_task = [], {}, {}
    e._terminal_tasks, e._inherited_dependants = OrderedDict(), {}
    e._update_tasks = lambda timeout=0: None
    e._wait_impl = lambda *args, **kwargs: {}  # a legacy request stays pending
    e._prefetch_options = PrefetchOptions()
    e._prefetch = PrefetchCoordinator(Backend(), clock=Clock())
    e._runtime = TaskRuntime(e)
    e._runtime.start()
    yield e
    e._runtime.stop()
    e._runtime = None  # no transfer process to shut down in __del__


def test_runtime_failure_wakes_callers_and_retains_failure(engine):
    engine._runtime.call(setattr, engine._prefetch, "tick", Mock(side_effect=RuntimeError("x")))
    engine._runtime.thread.join(timeout=2)
    assert not engine._runtime.thread.is_alive()
    with pytest.raises(RuntimeError, match="retained"):
        engine._runtime.call(lambda: None)


def test_real_zmq_control_is_independent_of_pending_legacy_wait(engine, tmp_path):
    address = f"ipc://{tmp_path}/server"
    ready, stop, errors, legacy = threading.Event(), threading.Event(), [], []
    server = KVServer.__new__(KVServer)
    server.kv_task_engine, server._prefetch_clients, server._pending_waits = engine, {}, []
    server.client_manager = NS(client_dict={0: None, 1: None},
                               get_zmq=lambda cid: NS(send_pyobj=legacy.append))

    def serve():
        server.context = ctx = zmq.Context()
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
    client, other = KVDPClient.__new__(KVDPClient), KVDPClient.__new__(KVDPClient)
    client.server_recv_port, client.dp_client_id = address, 0
    other.server_recv_port, other.dp_client_id = address, 1
    ctx = zmq.Context()
    send = ctx.socket(zmq.PUSH)
    send.connect(address)
    try:
        send.send_pyobj(WaitRequest(dp_client_id=0, wait_task_ids=[99], wait_timeout=10))
        before = time.monotonic()
        caps = client.prefetch_control("capabilities")
        assert caps == PrefetchCapabilities(partial_swa_checkpoints=True)
        assert time.monotonic() - before < 2
        assert server._pending_waits and not legacy
        h = client.prefetch_control("start", token_ids=np.arange(32, dtype=np.int64),
                                    options=PrefetchOptions(policy="best_effort"))
        with pytest.raises(RuntimeError, match="another client"):
            other.prefetch_control("progress", handles=[h])
        s = client.prefetch_control("progress", handles=[h], demand_handles=[h])[h]
        assert s.stop_reason in ("demand", "complete")
        client.prefetch_control("release", handle=h)
        client.prefetch_control("release", handle=h)
        assert not legacy
    finally:
        stop.set()
        worker.join(2)
        send.close(0)
        ctx.term()
    server.kv_task_engine = NS(shutdown=lambda: None)  # the fixture owns the runtime
    assert not worker.is_alive() and not errors
