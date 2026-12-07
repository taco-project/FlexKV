"""Process-local Mooncake SDK ownership and independent bounded metadata lanes."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import base64
from dataclasses import asdict, replace
import gc
import json
import multiprocessing
import os
import queue
import sys
import threading
import time
import weakref
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, GLOBAL_CONFIG_FROM_ENV, ModelConfig
from flexkv.external import mooncake_store_utils as mc
from flexkv.integration.sglang import connector
from flexkv.integration.sglang.direct_l3_publisher import DirectL3Publisher
from flexkv import kvtask
from flexkv.prefetch.types import PrefetchOptions


_real_warm_up = mc.MooncakeStoreClient.warm_up
_real_check_server = mc.MooncakeStoreClient.check_server


@pytest.fixture
def sdk(monkeypatch):
    # Restore the original environment even when native setup binds a JSON-only ID.
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "")
    monkeypatch.delenv("MC_STORE_CLUSTER_ID", raising=False)
    monkeypatch.delenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", raising=False)
    class Store:
        setup = Mock(return_value=0)

        def batch_is_exist(self, keys):
            return [1] * len(keys)

    module = ModuleType("mooncake.store")
    module.MooncakeDistributedStore = Store
    monkeypatch.setitem(sys.modules, module.__name__, module)
    mc._reset_shared_mooncake_stores_for_test()
    monkeypatch.setattr(mc.MooncakeStoreClient, "check_server", Mock())
    monkeypatch.setattr(mc.MooncakeStoreClient, "warm_up", Mock())
    yield Store
    mc._reset_shared_mooncake_stores_for_test()


@pytest.fixture
def config():
    return mc.MooncakeStoreConfig(master_addr="etcd://master:2379")


@pytest.mark.parametrize("query_only", [True, False])
def test_concurrent_clients_initialize_one_store(sdk, config, query_only):
    workers = 8
    ready = threading.Barrier(workers)
    in_setup, finish_setup = threading.Event(), threading.Event()

    def setup(*args):
        in_setup.set()
        assert finish_setup.wait(3)
        return 0

    def connect():
        ready.wait(timeout=3)
        return mc.MooncakeStoreClient(config, query_only=query_only)

    sdk.setup.side_effect = setup
    with ThreadPoolExecutor(max_workers=workers) as pool:
        calls = [pool.submit(connect) for _ in range(workers)]
        try:
            assert in_setup.wait(2)
        finally:
            finish_setup.set()
        clients = [call.result(timeout=3) for call in calls]

    assert all(c._store is clients[0]._store for c in clients)
    clients[0].setup()
    sdk.setup.assert_called_once()
    assert sdk.setup.call_args.args[4] == ("rpc_only" if query_only else "rdma")
    assert mc.MooncakeStoreClient.check_server.call_count == int(not query_only)
    assert mc.MooncakeStoreClient.warm_up.call_count == int(not query_only)
    query = mc.MooncakeStoreClient(replace(config, global_segment_size=0), query_only=True)
    assert query._store is clients[0]._store
    sdk.setup.assert_called_once()



def test_read_only_store_setup_does_not_gate_on_http_or_write_warmup(sdk, config):
    mc.MooncakeStoreClient.check_server.side_effect = RuntimeError("metrics unavailable")
    mc.MooncakeStoreClient.warm_up.side_effect = RuntimeError("PUT unavailable")
    reader = mc.MooncakeStoreClient(config, read_only=True)

    assert reader.batch_exists_impl(["existing"]) == [1]
    assert sdk.setup.call_args.args[4] == "rdma"
    mc.MooncakeStoreClient.check_server.assert_not_called()
    mc.MooncakeStoreClient.warm_up.assert_not_called()

    mc.MooncakeStoreClient.check_server.side_effect = None
    with pytest.raises(RuntimeError, match="PUT unavailable"):
        mc.MooncakeStoreClient(config)
    mc.MooncakeStoreClient.check_server.assert_called_once()
    mc.MooncakeStoreClient.warm_up.assert_called_once()
    assert reader.batch_exists_impl(["existing"]) == [1]


@pytest.mark.parametrize("mismatch", [
    None, {"protocol": "tcp"}, {"device_name": "mlx5_2"},
    {"local_hostname": "host2"}, {"global_segment_size": 0}, {"metadata_server": "other"},
])
def test_incompatible_etcd_store_cannot_start_a_second_watch(sdk, config, mismatch):
    first = mc.MooncakeStoreClient(config, query_only=mismatch is None)
    other = replace(config, **(mismatch or {}))
    with pytest.raises(RuntimeError, match="master_view.*existing=.*requested="):
        mc.MooncakeStoreClient(other)
    assert mc.MooncakeStoreClient(config, query_only=True)._store is first._store
    sdk.setup.assert_called_once()


def test_direct_master_allows_separate_query_and_data_stores(sdk, config):
    config = replace(config, master_addr="master:50051")
    query = mc.MooncakeStoreClient(config, query_only=True)
    writer = mc.MooncakeStoreClient(config)
    assert query._store is not writer._store
    assert mc.MooncakeStoreClient(config, query_only=True)._store is writer._store
    assert sdk.setup.call_count == 2


@pytest.mark.parametrize("mode,ipc", [("decode", False), ("prefill", False), ("decode", True)])
def test_sglang_startup_shares_store_only_when_colocated(sdk, config, monkeypatch, mode, ipc):
    monkeypatch.setattr(mc.MooncakeStoreConfig, "from_file", lambda *_: config)
    monkeypatch.delenv("SGLANG_DSV41_DECODE_L3", raising=False)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", ipc)
    publisher_config = replace(config, global_segment_size=0)
    monkeypatch.setattr(
        connector, "load_mooncake_store_config_and_settings", lambda: (publisher_config, {}),
    )
    sdk.register_buffer = Mock(return_value=0)
    sdk.unregister_buffer = Mock(return_value=0)
    bridge = connector.FlexKVConnector.__new__(connector.FlexKVConnector)
    bridge._is_dsv4 = True
    bridge.page_size = 256
    bridge.cache_config = SimpleNamespace(
        tokens_per_block=4, enable_remote=True, use_mooncake_store_backend=True,
    )
    bridge.model_config = SimpleNamespace(dp_size=1, instance_num=1)
    server_args = SimpleNamespace(
        disaggregation_mode=mode, enable_dp_attention=True,
        tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1,
    )
    bridge._prepare_shared_decode_l3_store(server_args)
    remote = mc.MooncakeStoreCacheEngine(bridge.cache_config)
    publisher = None
    colocated = mode == "decode" and not ipc
    try:
        if colocated:
            assert bridge._decode_l3_store_owner is not None
            store_ref = weakref.ref(remote.mooncake_store_client._store)
            remote.stop()
            del remote
            gc.collect()
            # Simulate a gap before KVManager and the publisher attach again.
            bridge._prepare_shared_decode_l3_store(server_args)
            remote = mc.MooncakeStoreCacheEngine(bridge.cache_config)
            publisher = DirectL3Publisher(
                store_cfg=publisher_config, device=torch.device("cpu"), full_page_bytes=16, capacity=64,
            )
            assert store_ref() is remote.mooncake_store_client._store is publisher.client._store
            assert sdk.setup.call_args.args[2:5] == (0, mc.DEFAULT_LOCAL_BUFFER_SIZE, "rdma")
        else:
            assert bridge._decode_l3_store_owner is None
            assert sdk.setup.call_args.args[4] == "rpc_only"

        sequence = SequenceMeta(np.arange(8, dtype=np.int64), 4)
        assert remote.match(sequence).num_matched_blocks == 2
        sdk.setup.assert_called_once()
    finally:
        remote.stop()
        if publisher is not None:
            publisher.close()
    del publisher, remote
    gc.collect()
    if colocated:
        assert store_ref() is not None
    bridge._sync_ctx = SimpleNamespace(is_sync_leader=True)
    bridge._label = "decode-l3-test"
    bridge._remote_process = bridge.kv_manager = None
    bridge.shutdown()
    assert bridge._decode_l3_store_owner is None
    if colocated:
        gc.collect()
        assert store_ref() is None


def test_failed_sdk_setup_is_retried(sdk, config):
    sdk.setup.side_effect = [1, 0]
    with pytest.raises(RuntimeError, match="setup"):
        mc.MooncakeStoreClient(config)
    recovered = mc.MooncakeStoreClient(config)
    assert mc.MooncakeStoreClient(config)._store is recovered._store
    assert sdk.setup.call_count == 2


def test_failed_etcd_setup_does_not_pin_master_addr_for_concurrent_waiter(sdk, config):
    entered, release = threading.Event(), threading.Event()
    calls = 0

    def setup(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5)
            return 1
        return 0

    sdk.setup.side_effect = setup
    other = replace(config, master_addr="etcd://other:2379")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(mc.MooncakeStoreClient, config)
        assert entered.wait(5)
        second = pool.submit(mc.MooncakeStoreClient, other)
        # Let second fetch the shared group and wait on group.lock before first fails.
        time.sleep(0.02)
        release.set()
        with pytest.raises(RuntimeError, match="setup"):
            first.result(timeout=5)
        client = second.result(timeout=5)
    assert client._shared_entry.group.master_addr == "etcd://other:2379"
    assert mc.MooncakeStoreClient(other, query_only=True)._store is client._store
    with pytest.raises(RuntimeError, match="already uses 'etcd://other:2379'"):
        mc.MooncakeStoreClient(config, query_only=True)


def test_sglang_startup_accepts_enum_mode_and_whitespace_env(sdk, config, monkeypatch):
    monkeypatch.setattr(mc.MooncakeStoreConfig, "from_file", lambda *_: config)
    monkeypatch.setenv("SGLANG_DSV41_DECODE_L3", " true ")
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", False)
    publisher_config = replace(config, global_segment_size=0)
    monkeypatch.setattr(
        connector, "load_mooncake_store_config_and_settings", lambda: (publisher_config, {}),
    )
    bridge = connector.FlexKVConnector.__new__(connector.FlexKVConnector)
    bridge._is_dsv4 = True
    bridge.page_size = 256
    bridge.cache_config = SimpleNamespace(
        tokens_per_block=4, enable_remote=True, use_mooncake_store_backend=True,
    )
    bridge.model_config = SimpleNamespace(dp_size=1, instance_num=1)
    server_args = SimpleNamespace(
        disaggregation_mode=SimpleNamespace(value="decode"), enable_dp_attention=True,
        tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1,
    )
    bridge._prepare_shared_decode_l3_store(server_args)
    assert bridge._decode_l3_store_owner is not None
    sdk.setup.assert_called_once()


@pytest.mark.parametrize("stage", ["check_server", "warm_up"])
@pytest.mark.parametrize("keep_owner", [True, False])
def test_failed_readiness_can_be_retried_or_reclaimed(sdk, config, monkeypatch, stage, keep_owner):
    failed = mc.MooncakeStoreClient.__new__(mc.MooncakeStoreClient)
    owner = entry_ref = store_ref = None

    def fail(client):
        nonlocal owner, entry_ref, store_ref
        entry_ref = weakref.ref(client._shared_entry)
        store_ref = weakref.ref(client._store)
        if keep_owner:
            owner = mc.MooncakeStoreClient(config, query_only=True)
        raise RuntimeError("unavailable")

    with monkeypatch.context() as patcher:
        patcher.setattr(mc.MooncakeStoreClient, stage, fail)
        with pytest.raises(RuntimeError, match="unavailable") as failure:
            failed.__init__(config)
    assert failure.value is not None  # Keep the traceback alive across collection.
    assert failed._store is failed._shared_entry is None and not failed._is_setup
    gc.collect()
    if keep_owner:
        assert owner._shared_entry is entry_ref()
    else:
        assert entry_ref() is None and store_ref() is None
        assert not mc._shared_stores
    failed.setup()
    assert mc.MooncakeStoreClient(config)._shared_entry is failed._shared_entry
    if keep_owner:
        assert failed._shared_entry is owner._shared_entry
    assert sdk.setup.call_count == (1 if keep_owner else 2)
    assert mc.MooncakeStoreClient.check_server.call_count == (2 if stage == "warm_up" and not keep_owner else 1)
    mc.MooncakeStoreClient.warm_up.assert_called_once()


def test_registry_scopes_native_watch(sdk, config, monkeypatch):
    config = replace(config, master_addr=" etcd://b:2379/, a:2379/ ", metadata_server=" meta ")
    canonical = replace(config, master_addr="etcd://a:2379,b:2379", metadata_server="meta")
    first = mc.MooncakeStoreClient(config)
    second = mc.MooncakeStoreClient(canonical)
    assert first._store is second._store
    assert sdk.setup.call_args.args[1] == "meta"
    assert sdk.setup.call_args.args[6] == canonical.master_addr
    assert list(mc._shared_stores) == [(os.getpid(), sdk, "etcd://", mc.DEFAULT_CLUSTER_ID)]
    assert mc._canonical_master_addr("  host:50051 ") == "host:50051"
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "other-sdk-cluster")
    assert mc.MooncakeStoreClient(config)._store is not first._store
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "")
    assert mc.MooncakeStoreClient(config)._store is first._store
    with pytest.raises(RuntimeError, match="already uses.*requested"):
        mc.MooncakeStoreClient(replace(config, master_addr="etcd://other:2379"), query_only=True)
    assert mc.MooncakeStoreClient(replace(config, master_addr="other:2379"))._store is not first._store
    other_cls = type("Other", (sdk,), {})
    monkeypatch.setattr(sys.modules["mooncake.store"], "MooncakeDistributedStore", other_cls)
    assert mc.MooncakeStoreClient(config)._store is not first._store
    monkeypatch.setattr(sys.modules["mooncake.store"], "MooncakeDistributedStore", sdk)
    assert mc.MooncakeStoreClient(config)._store is first._store
    assert sdk.setup.call_count == 4


def test_query_can_use_store_during_data_readiness(sdk, config):
    checking, release = threading.Event(), threading.Event()

    def check():
        checking.set()
        assert release.wait(3)

    mc.MooncakeStoreClient.check_server.side_effect = check
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(mc.MooncakeStoreClient, config)
        try:
            assert checking.wait(1)
            second = pool.submit(mc.MooncakeStoreClient, config)
            query = pool.submit(mc.MooncakeStoreClient, config, query_only=True).result(timeout=1)
            assert query.batch_exists_impl(["k"]) == [1]
            assert not first.done() and not second.done()
            mc.MooncakeStoreClient.warm_up.assert_not_called()
        finally:
            release.set()
        assert first.result()._shared_entry is second.result()._shared_entry is query._shared_entry
    mc.MooncakeStoreClient.check_server.assert_called_once()
    mc.MooncakeStoreClient.warm_up.assert_called_once()
    sdk.setup.assert_called_once()


def test_dead_entries_are_pruned_and_last_wrapper_releases_watch(sdk, config):
    data = mc.MooncakeStoreClient(config)
    alias = mc.MooncakeStoreClient(config, query_only=True)
    data_ref, store_ref = weakref.ref(data._shared_entry), weakref.ref(data._store)
    owner = SimpleNamespace()
    try:
        assert mc.run_client_bounded_metadata_rpc(
            data, data.batch_exists_impl, ["k"], lane_owner=owner,
        ) == (True, [1])
        del data
        gc.collect()
        assert alias._shared_entry is data_ref()
        del alias
        gc.collect()
        assert data_ref() is None and store_ref() is None
    finally:
        mc.close_client_bounded_metadata_rpc(owner)
    query = mc.MooncakeStoreClient(config, query_only=True)
    assert mc.MooncakeStoreClient(config, query_only=True)._store is query._store
    assert not query._shared_entry.group.data_stores
    query_ref = weakref.ref(query._store)
    del query
    gc.collect()
    assert query_ref() is None and not mc._shared_stores
    mc.MooncakeStoreClient(config)
    assert sdk.setup.call_count == 3


@pytest.mark.parametrize("query_only", [True, False])
def test_strict_mode_prevents_second_watch(sdk, config, monkeypatch, query_only):
    monkeypatch.setenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", "1")
    config = replace(config, master_addr="master:50051", device_name="mlx5_0,mlx5_1")
    original = mc.MooncakeStoreClient(config, query_only=query_only)
    with pytest.raises(RuntimeError, match="existing=.*requested=.*mlx5_1,mlx5_0"):
        mc.MooncakeStoreClient(replace(config, device_name="mlx5_1,mlx5_0"))
    assert mc.MooncakeStoreClient(config, query_only=True)._store is original._store
    sdk.setup.assert_called_once()


def test_lane_owner_must_be_writable_before_worker_starts():
    with patch.object(threading.Thread, "start") as start:
        with pytest.raises(TypeError, match="lane_owner"):
            mc.run_client_bounded_metadata_rpc(SimpleNamespace(), lambda: 42,
                                               timeout_s=5, lane_owner=object())
        start.assert_not_called()


def test_lane_closed_before_first_submission_stays_closed():
    owner = SimpleNamespace()
    mc.close_client_bounded_metadata_rpc(owner)
    rpc = Mock()
    assert mc.run_client_bounded_metadata_rpc(owner, rpc, timeout_s=5) == (False, None)
    rpc.assert_not_called()
    assert owner._bounded_rpc_lane.thread is None


@pytest.mark.parametrize("same_owner", [False, True])
def test_lane_allocation_allows_reentrant_l2_shutdown(monkeypatch, same_owner):
    engine = object.__new__(kvtask.KVTaskEngine)
    closing_owner = engine._store_lookup_rpc_lane = SimpleNamespace()
    owner = closing_owner if same_owner else SimpleNamespace()
    new_lane = mc._ClientMetadataRPCLane
    shutdown_started = False

    def allocate():
        nonlocal shutdown_started
        # GC can run KVTaskEngine.__del__ while allocating the lane. Fail
        # before reentering the old lock so a regression cannot hang pytest.
        assert not mc._METADATA_LANE_INIT_LOCK.locked()
        if not shutdown_started:
            shutdown_started = True
            engine.__del__()
        return new_lane()

    monkeypatch.setattr(mc, "_ClientMetadataRPCLane", allocate)
    try:
        result = mc.run_client_bounded_metadata_rpc(owner, lambda: 42, timeout_s=1)
        assert result == ((False, None) if same_owner else (True, 42))
        assert closing_owner._bounded_rpc_lane.closing
    finally:
        monkeypatch.setattr(mc, "_ClientMetadataRPCLane", new_lane)
        del engine._store_lookup_rpc_lane
        mc.close_client_bounded_metadata_rpc(owner)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fork_uses_child_store_even_if_parent_registry_is_locked(sdk, config):
    parent = mc.MooncakeStoreClient(config, query_only=True)
    assert parent.run_bounded_metadata_rpc(parent.batch_exists_impl, ["k"]) == (True, [1])
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)

    def connect_in_child():
        inherited_calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [
            (parent.setup, ()), (parent.batch_exists_impl, (["k"],)),
            (parent.zero_copy_put_impl, ([], [], [])), (parent.zero_copy_get_impl, ([], [], [])),
            (parent.register_buffer, (1, 4)), (parent.unregister_buffer, (1,)),
            (parent.batch_put, ([], [], [])), (parent.batch_get, ([], [], [])),
            (parent.run_bounded_metadata_rpc, (parent.batch_exists_impl, ["k"])),
            (parent.close_metadata_rpc_guard, ()), (parent.has_peer_fault_state, ()),
            (parent.all_read_lanes_wedged, (1,)),
        ]
        for fn, args in inherited_calls:
            with pytest.raises(RuntimeError) as error:
                fn(*args)
            assert str(error.value) == (
                "MooncakeStoreClient cannot be reused across os.fork(); create a new client in the child process"
            )
        with pytest.raises(RuntimeError, match="metadata RPC lane cannot be reused across os.fork"):
            mc.run_client_bounded_metadata_rpc(parent, lambda: 0)
        mc.close_client_bounded_metadata_rpc(parent)
        parent._is_setup = False
        with pytest.raises(RuntimeError, match="cannot be reused across os.fork"):
            parent._ensure_setup()
        with pytest.raises(RuntimeError, match="cannot be reused across os.fork"):
            _real_warm_up(parent)
        parent.shutdown_get_workers()
        child = mc.MooncakeStoreClient(config, query_only=True)
        send.send((child._store is parent._store, sdk.setup.call_count, child.batch_exists_impl(["k"])))

    proc = ctx.Process(target=connect_in_child)
    with mc._shared_stores_lock, parent._get_lock, parent._bounded_rpc_lane.cond:
        proc.start()
    send.close()
    try:
        assert recv.poll(3)
        assert recv.recv() == (False, 2, [1])
    finally:
        recv.close()
        proc.join(timeout=1)
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert proc.exitcode == 0
    assert mc.MooncakeStoreClient(config, query_only=True)._store is parent._store
    parent.shutdown_get_workers()
    sdk.setup.assert_called_once()


@pytest.fixture
def metadata_engine(sdk, config, monkeypatch):
    monkeypatch.setenv("FLEXKV_PREFETCH_BOOTSTRAP_QUERY_WORKERS", "4")
    monkeypatch.setattr(mc.MooncakeStoreConfig, "from_file", lambda *args, **kwargs: config)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    monkeypatch.setattr(kvtask, "TransferManagerHandle", Mock())
    engine = kvtask.KVTaskEngine(
        ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
        CacheConfig(tokens_per_block=4, num_cpu_blocks=64, enable_chunked_prefetch=True,
                    use_mooncake_store_backend=True, enable_remote=True, mooncake_store_config_path="test"),
    )
    engine._store_lookup_executor = ThreadPoolExecutor(max_workers=1)
    try:
        yield engine
    finally:
        engine._prefetch_backend.shutdown()
        engine.shutdown()


def test_foreground_put_prefetch_and_four_bootstrap_workers_use_one_client(
    sdk, metadata_engine, monkeypatch,
):
    engine = metadata_engine
    remote = engine.cache_engine.remote_cache_engine
    planner = engine._prefetch_backend
    tokens = np.arange(8, dtype=np.int64)
    seq = SequenceMeta(tokens, 4)
    entered = queue.Queue()
    release = threading.Event()
    foreground = threading.Event()
    clients = []
    exists = mc.MooncakeStoreClient.batch_exists_impl

    def observe(client, keys):
        clients.append(client)
        if not foreground.is_set():
            entered.put(threading.get_ident())
            assert release.wait(5)
        return exists(client, keys)

    monkeypatch.setattr(mc.MooncakeStoreClient, "batch_exists_impl", observe)
    remote._metadata_timeout_s = 4
    lookup = engine.submit_store_lookup(tokens, None)
    try:
        queries = [planner.begin(tokens, None, 0, PrefetchOptions())]
        for _ in range(4):
            queries.append(planner.begin(tokens, None, 0, PrefetchOptions(),
                                         bootstrap_query=SimpleNamespace()))
        # Every background caller has reached the SDK before any of them returns.
        assert len({entered.get(timeout=2) for _ in range(6)}) == 6
        foreground.set()
        assert remote.match(seq).num_matched_blocks == 2
    finally:
        release.set()
    assert lookup.result(timeout=2).num_matched_blocks == 2
    assert [q.future.result(timeout=2)[1] for q in queries] == [2] * 5
    assert clients == [remote.mooncake_store_client] * 7
    sdk.setup.assert_called_once()

    owners = [planner._query_lane, *planner._bootstrap_lanes.values()]
    planner.shutdown()
    assert all(owner._bounded_rpc_lane.closing for owner in owners)
    assert remote.match(seq).num_matched_blocks == 2

    # KVTaskManager ultimately stops its remote cache. Observe the foreground
    # lane at that boundary, after KVTaskEngine has shut down the PUT executor.
    stop = remote.stop

    def stop_remote():
        assert engine._store_lookup_rpc_lane._bounded_rpc_lane.closing
        assert remote.match(seq).remote_unavailable
        stop()

    with patch.object(remote, "stop", side_effect=stop_remote) as stopped:
        engine.shutdown()
        stopped.assert_called_once()
    assert remote._fg_rpc_lane._bounded_rpc_lane.closing


def test_wedged_lookup_only_bypasses_its_own_lane(metadata_engine, monkeypatch):
    engine = metadata_engine
    remote = engine.cache_engine.remote_cache_engine
    remote._swa_enabled = True
    remote._metadata_timeout_s = 0.05
    tokens = np.arange(8, dtype=np.int64)
    seq = SequenceMeta(tokens, 4)
    entered, release = threading.Event(), threading.Event()

    def exists(keys):
        if not entered.is_set():
            entered.set()
            assert release.wait(3)
        return [1] * len(keys)

    exists = Mock(side_effect=exists)
    monkeypatch.setattr(remote.mooncake_store_client, "batch_exists_impl", exists)
    try:
        lookup = engine.submit_store_lookup(tokens, None)
        assert entered.wait(1)
        assert lookup.result(timeout=1).remote_unavailable
        assert engine.submit_store_lookup(tokens, None).result(timeout=1).remote_unavailable
        assert exists.call_count == 1
        assert remote.match(seq).num_matched_blocks == 2
        assert remote.swa_tail_key_status("tail") is True
        query = engine._prefetch_backend.begin(tokens, None, 0, PrefetchOptions())
        assert query.future.result(timeout=1)[1] == 2
        assert exists.call_count == 4
    finally:
        release.set()


def test_stopping_remote_cache_preserves_external_and_default_client_lanes(metadata_engine):
    remote = metadata_engine.cache_engine.remote_cache_engine
    client = remote.mooncake_store_client
    seq = SequenceMeta(np.arange(8, dtype=np.int64), 4)
    owner = SimpleNamespace()
    try:
        assert remote.match(seq).num_matched_blocks == 2
        assert remote.match(seq, query_client=client, rpc_lane_owner=owner).num_matched_blocks == 2
        assert client.run_bounded_metadata_rpc(client.batch_exists_impl, ["k"]) == (True, [1])
        remote.stop()
        assert remote.match(seq).remote_unavailable
        assert mc.run_client_bounded_metadata_rpc(
            client, client.batch_exists_impl, ["k"], lane_owner=owner,
        ) == (True, [1])
        mc.close_client_bounded_metadata_rpc(owner)
        assert client.run_bounded_metadata_rpc(client.batch_exists_impl, ["k"]) == (True, [1])
    finally:
        mc.close_client_bounded_metadata_rpc(owner)
        client.close_metadata_rpc_guard()


def test_legacy_separate_query_client_has_its_own_lane(metadata_engine, config):
    remote = metadata_engine.cache_engine.remote_cache_engine
    remote._metadata_timeout_s = 5.0
    seq = SequenceMeta(np.arange(8, dtype=np.int64), 4)
    entered, release = threading.Event(), threading.Event()
    other = mc.MooncakeStoreClient(config, query_only=True)

    def hung(keys):
        entered.set()
        release.wait(5)
        return [1] * len(keys)

    other.batch_exists_impl = hung
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            background = pool.submit(remote.match, seq, query_client=other)
            assert entered.wait(1)
            assert remote.match(seq).num_matched_blocks == 2
            assert remote.match(seq, query_client=other).remote_unavailable
            remote.stop()
            assert background.result(timeout=0.1).remote_unavailable
            assert other._bounded_rpc_lane.closing
        finally:
            release.set()


@pytest.mark.parametrize("component", ["planner", "kv_task_engine"])
def test_shutdown_wakes_inflight_metadata_within_100ms(metadata_engine, monkeypatch, component, record_property):
    engine = metadata_engine
    planner = engine._prefetch_backend
    remote = engine.cache_engine.remote_cache_engine
    remote._metadata_timeout_s = 5.0
    entered, release = queue.Queue(), threading.Event()

    def hung(keys):
        entered.put(True)
        release.wait(10)
        return [1] * len(keys)

    monkeypatch.setattr(remote.mooncake_store_client, "batch_exists_impl", hung)
    tokens = np.arange(8, dtype=np.int64)
    try:
        if component == "planner":
            calls = [planner.begin(tokens, None, 0, PrefetchOptions()).future]
            calls.extend(planner.begin(tokens, None, 0, PrefetchOptions(),
                                       bootstrap_query=SimpleNamespace()).future for _ in range(4))
            planner._fallback_client = SimpleNamespace()
            shutdown = planner.shutdown
        else:
            calls = [engine.submit_store_lookup(tokens, None)]
            shutdown = engine.shutdown
        for _ in calls:
            entered.get(timeout=2)
        start = time.monotonic()
        shutdown()
        elapsed = time.monotonic() - start
        record_property("shutdown_ms", elapsed * 1000)
        assert elapsed < 0.1
        assert all(f.done() for f in calls)
        if component == "planner":
            assert all(f.result()[1] == 0 for f in calls)
            assert planner._fallback_client._bounded_rpc_lane.closing
        else:
            with pytest.raises(RuntimeError, match="shutting down"):
                calls[0].result()
    finally:
        release.set()


def test_bare_planner_shutdown_is_idempotent():
    from flexkv.prefetch.planner import MooncakeChunkPlanner

    planner = object.__new__(MooncakeChunkPlanner)
    planner.shutdown()
    planner.shutdown()
    assert planner._queries_closing


@pytest.mark.parametrize("master", ["etcd://master:2379", "master:2379"])
def test_json_cluster_drives_native_setup_and_etcd_probe(sdk, config, monkeypatch, tmp_path, master):
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps(dict(asdict(config), master_addr=master,
                                    cluster_id="prod-ha/", global_segment_size=0)))
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(path))
    cfg = mc.MooncakeStoreConfig.from_file(None)
    observed = []

    def native_setup(*args):
        observed.append(os.environ.get("MC_STORE_CLUSTER_ID"))
        return 0

    sdk.setup.side_effect = native_setup
    view = b'ha::MasterView{leader_address:"10.0.0.1:50051" view_version:7}'
    response = Mock()
    response.json.return_value = {"kvs": [{"value": base64.b64encode(view).decode()}]}
    probe = Mock(return_value=response)
    metrics = Mock(return_value=SimpleNamespace(text="mounted-segment"))
    monkeypatch.setattr(mc.requests, "post", probe)
    monkeypatch.setattr(mc.requests, "get", metrics)
    monkeypatch.setattr(mc.time, "sleep", lambda _: pytest.fail("unexpected readiness retry"))
    monkeypatch.setattr(mc.MooncakeStoreClient, "check_server", _real_check_server)
    client = mc.MooncakeStoreClient(cfg)
    assert observed == ["prod-ha/"]
    probe.assert_called_once_with(
        "http://master:2379/v3/kv/range",
        json={"key": base64.b64encode(b"mooncake-store/prod-ha/master_view").decode()},
        timeout=mc.ETCD_REQUEST_TIMEOUT,
    )
    metrics.assert_called_once_with("http://10.0.0.1:9003/get_all_segments", timeout=3)
    assert mc.MooncakeStoreClient(replace(cfg, cluster_id="prod-ha"), query_only=True)._store is client._store
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "another-cluster")
    assert client._resolve_master_host() == "10.0.0.1"
    assert probe.call_args == probe.call_args_list[0]
    sdk.setup.assert_called_once()


@pytest.mark.parametrize("value,host", [
    ("leader.example:50051", "leader.example"),
    ('{"leader_address":"[2001:db8::1]:50051"}', "[2001:db8::1]"),
    ('{"master_address":"previous:50051"}', "previous"),
    ('ha::MasterView{leader_address:"[::1]:50051", view_version:42}', "[::1]"),
    ('ha::MasterView{view_version:7}', None),
    ('ha::MasterView{leader_address:"" view_version:7}', None),
    ("__mooncake_service_warming__:123", None),
])
def test_parse_master_view_for_readiness(value, host):
    assert mc._parse_master_view_value(value) == host


def test_conflicting_ha_cluster_fails_before_native_setup_or_reuse(sdk, config, monkeypatch):
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "sdk-ha")
    wrong = replace(config, cluster_id="json-ha")
    with pytest.raises(ValueError, match="cluster_id='json-ha'.*MC_STORE_CLUSTER_ID='sdk-ha'"):
        mc.MooncakeStoreClient(wrong)
    sdk.setup.assert_not_called()
    owner = mc.MooncakeStoreClient(config)
    with pytest.raises(ValueError, match="cluster_id='json-ha'.*MC_STORE_CLUSTER_ID='sdk-ha'"):
        mc.MooncakeStoreClient(wrong, query_only=True)
    assert mc.MooncakeStoreClient(config, query_only=True)._store is owner._store
    sdk.setup.assert_called_once()


def test_json_cluster_cannot_redirect_an_existing_default_watch(sdk, config):
    owner = mc.MooncakeStoreClient(config, query_only=True)
    with pytest.raises(ValueError, match="cluster_id='prod-ha'.*MC_STORE_CLUSTER_ID='mooncake_cluster'"):
        mc.MooncakeStoreClient(replace(config, cluster_id="prod-ha"))
    assert mc.MooncakeStoreClient(config, query_only=True)._store is owner._store
    sdk.setup.assert_called_once()


@pytest.mark.parametrize("separator", [",", ";"])
def test_canonical_etcd_tokens_share_store_and_readiness_urls(sdk, config, separator):
    config = replace(config, master_addr=f"etcd://b:2379/{separator}etcd://a:2379/")
    first = mc.MooncakeStoreClient(config)
    other = mc.MooncakeStoreClient(replace(config, master_addr="etcd://a:2379,etcd://b:2379"))
    assert first._store is other._store
    assert sdk.setup.call_args.args[6] == "etcd://a:2379,b:2379"
    assert first._etcd_endpoints() == other._etcd_endpoints() == ["http://a:2379", "http://b:2379"]


@pytest.mark.parametrize("raw,effective", [
    ("test/", "test"), ("test//", "test/"), ("/", ""),
])
def test_registry_uses_sdk_cluster_id(sdk, config, monkeypatch, raw, effective):
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", raw)
    client = mc.MooncakeStoreClient(replace(config, cluster_id=""))
    assert client._cluster_id() == effective
    assert list(mc._shared_stores) == [(os.getpid(), sdk, "etcd://", effective)]
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "new-cluster")
    assert client._cluster_id() == effective
    if effective and not effective.endswith("/"):
        monkeypatch.setenv("MC_STORE_CLUSTER_ID", effective)
        assert mc.MooncakeStoreClient(config)._store is client._store


def test_cluster_change_while_waiting_for_group_lock_cannot_reuse_stale_key(sdk, config, monkeypatch):
    client = mc.MooncakeStoreClient(config)
    selected = threading.Event()
    sdk_cluster_id = mc._sdk_cluster_id

    def read_cluster():
        value = sdk_cluster_id()
        selected.set()
        return value

    monkeypatch.setattr(mc, "_sdk_cluster_id", read_cluster)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with client._shared_entry.group.lock:
            connecting = pool.submit(mc.MooncakeStoreClient, config)
            assert selected.wait(1)
            monkeypatch.setenv("MC_STORE_CLUSTER_ID", "new-cluster")
        with pytest.raises(RuntimeError, match="MC_STORE_CLUSTER_ID changed"):
            connecting.result(timeout=1)
    sdk.setup.assert_called_once()


def test_cluster_change_during_native_setup_does_not_publish(sdk, config, monkeypatch):
    def change_cluster(*args):
        monkeypatch.setenv("MC_STORE_CLUSTER_ID", "second")
        return 0

    sdk.setup.side_effect = change_cluster
    with pytest.raises(RuntimeError, match="MC_STORE_CLUSTER_ID changed"):
        mc.MooncakeStoreClient(config)
    gc.collect()
    assert not mc._shared_stores
    client = mc.MooncakeStoreClient(config)
    monkeypatch.delenv("MC_STORE_CLUSTER_ID")
    sdk.setup.side_effect = None
    assert mc.MooncakeStoreClient(config)._store is not client._store


def test_readiness_cached_per_http_target(sdk, config):
    first = mc.MooncakeStoreClient(config)
    targets = [config, replace(config, master_metrics_port=9010)]
    for target in targets * 2:
        assert mc.MooncakeStoreClient(target)._shared_entry is first._shared_entry
    assert first._shared_entry.checked_targets == {
        (mc.DEFAULT_CLUSTER_ID, target.master_metrics_port, False) for target in targets
    }
    assert mc.MooncakeStoreClient.check_server.call_count == len(targets)
    mc.MooncakeStoreClient.warm_up.assert_called_once()
    sdk.setup.assert_called_once()


def test_buffer_registration_shared_ownership_and_native_failures(sdk, config):
    first, second = (mc.MooncakeStoreClient(config) for _ in range(2))
    ptr, size = 4096, 128
    entry = first._shared_entry
    register = first._store.register_buffer = Mock(side_effect=[-1, 0])
    unregister = first._store.unregister_buffer = Mock(side_effect=[-1, 0])
    with pytest.raises(RuntimeError, match="register_buffer failed"):
        first.register_buffer(ptr, size)
    assert entry.registered_buffers == first._registered_buffers == {}
    with patch.object(mc.flexkv_logger, "info", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            first.register_buffer(ptr, size)
    assert entry.registered_buffers == {ptr: (size, 1)}
    assert first._registered_buffers == {ptr: size}
    with pytest.raises(ValueError, match="already registered"):
        second.register_buffer(ptr, size + 1)
    with pytest.raises(ValueError, match="not registered by this client"):
        second.unregister_buffer(ptr)
    second.register_buffer(ptr, size)
    second.register_buffer(ptr, size)
    assert register.call_count == 2
    register.assert_called_with(ptr, size)
    assert entry.registered_buffers == {ptr: (size, 2)}
    first.unregister_buffer(ptr)
    unregister.assert_not_called()
    with pytest.raises(RuntimeError, match="unregister_buffer failed"):
        second.unregister_buffer(ptr)
    assert second._registered_buffers == {ptr: size}
    assert entry.registered_buffers == {ptr: (size, 1)}
    second.unregister_buffer(ptr)
    assert entry.registered_buffers == first._registered_buffers == second._registered_buffers == {}
    assert unregister.call_count == 2


def test_timed_out_replica_lookup_keeps_entry_until_native_return(sdk, config):
    entered, release = threading.Event(), threading.Event()

    def lookup(keys):
        entered.set()
        assert release.wait(5)
        return {}

    client = mc.MooncakeStoreClient(config)
    client._metadata_timeout_s = 0.05
    client._store.batch_get_replica_desc = lookup
    entry = weakref.ref(client._shared_entry)
    try:
        assert client._lookup_key_peers(["k"]) is None
        assert entered.is_set()
        worker = client._bounded_rpc_lane.thread
        mc.close_client_bounded_metadata_rpc(client)
        del client
        gc.collect()
        assert entry() is not None
        alias = mc.MooncakeStoreClient(config)
        assert alias._shared_entry is entry()
        del alias
        sdk.setup.assert_called_once()
    finally:
        release.set()
    worker.join(timeout=2)
    gc.collect()
    assert entry() is None


@pytest.mark.parametrize("timeout", [0, -1])
def test_no_deadline_metadata_uses_shutdown_wakeable_lane(timeout):
    owner = SimpleNamespace()
    entered, release = threading.Event(), threading.Event()

    def hung():
        entered.set()
        assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            waiting = pool.submit(mc.run_client_bounded_metadata_rpc, owner, hung, timeout_s=timeout)
            assert entered.wait(1)
            assert mc.run_client_bounded_metadata_rpc(owner, pytest.fail, timeout_s=timeout) == (False, None)
            assert not waiting.done()
            mc.close_client_bounded_metadata_rpc(owner)
            assert waiting.result(timeout=0.5) == (False, None)
        finally:
            release.set()
            mc.close_client_bounded_metadata_rpc(owner)
    owner._bounded_rpc_lane.thread.join(timeout=1)


def test_nonwritable_legacy_client_does_not_poison_stop(metadata_engine):
    remote = metadata_engine.cache_engine.remote_cache_engine
    with pytest.raises(TypeError, match="lane_owner"):
        remote._run_bounded_metadata_rpc(object(), pytest.fail)
    assert remote._legacy_query_clients == {}
    remote.stop()
    object.__new__(mc.MooncakeStoreCacheEngine).stop()


def test_engine_shutdown_wakes_foreground_runtime_owner_before_drain(metadata_engine, monkeypatch):
    from flexkv.prefetch.runtime import TaskRuntime

    engine = metadata_engine
    remote = engine.cache_engine.remote_cache_engine
    remote._metadata_timeout_s = 0
    entered, release = threading.Event(), threading.Event()

    def hung(keys):
        entered.set()
        assert release.wait(5)
        return [1] * len(keys)

    monkeypatch.setattr(remote.mooncake_store_client, "batch_exists_impl", hung)
    engine.transfer_handles = []
    runtime = engine._runtime = TaskRuntime(engine)
    runtime.start()
    seq = SequenceMeta(np.arange(8, dtype=np.int64), 4)
    match = runtime.submit(remote.match, seq)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert entered.wait(1)
            pool.submit(engine.shutdown).result(timeout=1)
            assert match.result().remote_unavailable
            assert not runtime.thread.is_alive()
            assert remote._fg_rpc_lane._bounded_rpc_lane.thread.is_alive()
        finally:
            release.set()
