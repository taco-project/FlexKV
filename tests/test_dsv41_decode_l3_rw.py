"""Byte-level Store and allocator ownership contracts, without an SGLang runtime."""

import ctypes
import errno
import fcntl
import gc
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import weakref
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import xxhash

from flexkv.common.block import SequenceMeta
from flexkv.common.hash_utils import gen_hashes, hash_row_to_int
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.external import mooncake_store_utils
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.integration.sglang import (
    DecodeL3Reader,
    DecodeL3Writer,
    PageLayout,
    PullSettings,
    inspect_multimodal_l3_request,
    is_multimodal_l3_compatible,
    try_compute_full_cache_namespace,
)
from flexkv.integration.sglang.decode_l3_cost_model import DecodeL3CostModel
from flexkv.integration.sglang.decode_l3_writer import Prefix, Transfer
from flexkv.integration.sglang.dsv41_decode_l3_common import (
    MM_PAD_MAX_VALUE,
    MM_PAD_SHIFT_VALUE,
    PAGE,
    _load_store_config_and_settings,
    _target_full_groups,
    cache_namespace,
    namespace_hasher,
)


class MemoryStore(MooncakeStoreClient):
    """Exercise the SDK wrapper's real result-length and short-read validation."""

    def __init__(self):
        super().__init__(MooncakeStoreConfig(global_segment_size=0))
        self._bw_limit_bps = 0
        self.data = {}
        self.error_codes = {}
        self.waves = []
        self.registered = None
        self.before_get = lambda: None

    def setup(self) -> None:
        self._is_setup = True

    def register_buffer(self, tensor_or_ptr, size: int = 0):
        assert self.registered is None
        if isinstance(tensor_or_ptr, torch.Tensor):
            self.registered = (tensor_or_ptr.data_ptr(), tensor_or_ptr.nbytes)
        else:
            self.registered = (int(tensor_or_ptr), int(size))

    def unregister_buffer(self, buffer_or_ptr):
        ptr = (
            buffer_or_ptr.data_ptr()
            if isinstance(buffer_or_ptr, torch.Tensor)
            else int(buffer_or_ptr)
        )
        assert self.registered is not None and self.registered[0] == ptr
        self.registered = None

    def zero_copy_get_impl(self, keys_strs, buffer_ptrs, buffer_sizes):
        self.waves.append(list(keys_strs))
        self.before_get()
        result = []
        assert self.registered is not None
        base, capacity = self.registered
        for key, ptr, size in zip(keys_strs, buffer_ptrs, buffer_sizes, strict=True):
            assert base <= ptr and ptr + size <= base + capacity
            if key in self.error_codes:
                result.append(self.error_codes[key])
                continue
            data = self.data.get(key, b"")
            ctypes.memmove(ptr, data, min(size, len(data)))
            result.append(len(data) if data else -704)
        return result

    def batch_put(self, key_strs, buffer_ptrs, buffer_sizes):
        self.data.update(
            (k, ctypes.string_at(p, s))
            for k, p, s in zip(key_strs, buffer_ptrs, buffer_sizes, strict=True)
        )
        return [True] * len(key_strs)


def pool(prefill, device="cpu"):
    target = SimpleNamespace(
        page_size=256,
        request_window=object() if prefill else None,
        swa_kv_pool=None if prefill else object(),
        sources_by_ratio={1: [12, 21], 2: [4]},
        kv_pools={},
        index_pools={},
    )
    generator = torch.Generator().manual_seed(1234)
    for ratio, layers in target.sources_by_ratio.items():
        logical = PAGE // ratio

        def rows(n, width):
            if prefill:
                return torch.randint(0, 256, (n, width), generator=generator, dtype=torch.uint8).to(device)
            return torch.full((n, width), 0xCC, dtype=torch.uint8, device=device)

        target.kv_pools[ratio] = SimpleNamespace(page_size=logical, kv_buffer=[rows(12, logical * 3) for _ in layers])
        pieces = [rows(12 * logical // 64, 64 * w) for w in (4, 1) for _ in layers]
        target.index_pools[ratio] = SimpleNamespace(
            page_size=64, uses_aiter_fp4_layout=True, contiguous_page_row_buffers=lambda buffers=pieces: buffers
        )
    return target


class Case:
    def __init__(self, tmp_path, *, device="cpu", args=None, reader_args=None, **options):
        self.src, self.dst = pool(True, device), pool(False, device)
        self.source = PageLayout.full(_target_full_groups(self.src))
        self.target = PageLayout.full(_target_full_groups(self.dst))
        self.args = args or SimpleNamespace(model_path="flash", revision="v1")
        self.ns = try_compute_full_cache_namespace(self.src, "fp8_e4m3", self.args)
        self.tokens = np.arange(PAGE * 7, dtype=np.int64)
        self.store = MemoryStore()
        settings = replace(
            PullSettings(),
            **(dict(slot_bytes=7 * self.target.size, pod_lock_dir=str(tmp_path), wave_pages=2) | options),
        )
        self.reader = DecodeL3Reader(
            self.target, self.ns if reader_args is None else try_compute_full_cache_namespace(
                self.dst, "fp8_e4m3", reader_args
            ), self.store._config, settings, client_factory=lambda cfg: self.store
        )

    def seed(self, namespace=None, salt="tenant"):
        ns = cache_namespace(namespace or self.ns, "model", salt)
        hashes = SequenceMeta(self.tokens, PAGE, ns).block_hashes
        keys = [build_key(h, PoolKind.KV) for h in hashes]
        assert hashes.shape == (7, 2)
        ref_hashes = gen_hashes(self.tokens, PAGE, namespace_hasher(ns))
        assert np.array_equal(hashes, ref_hashes)
        dev = self.source.buffers[0].device
        src_pages = torch.tensor([8, 2, 5, 1, 6, 7, 4], device=dev)
        packed = torch.empty((7, self.source.size), device=dev, dtype=torch.uint8)
        self.source.gather(src_pages, packed)
        packed = packed.cpu()
        assert self.store.batch_put(keys, [row.data_ptr() for row in packed], [self.source.size] * 7) == [True] * 7
        return keys

    def submit(self, key, start=0, end=7):
        return self.reader.submit_prefetch(*key, self.tokens, start, end, extra_key="model", cache_salt="tenant")

    def wait_get(self, key):
        with self.reader.condition:
            assert self.reader.condition.wait_for(lambda: self.reader.attempts[key].get_done, 3)


@pytest.fixture
def cases(tmp_path):
    created = []

    def make(**options):
        case = Case(tmp_path, **options)
        created.append(case)
        return case

    yield make
    for case in created:
        case.reader.close()


def until(fn):
    deadline = time.monotonic() + 3
    while not fn():
        assert time.monotonic() < deadline
        time.sleep(0.001)


@pytest.fixture
def mooncake_sdk(monkeypatch):
    """Fake the native SDK boundary, keeping the real client and buffer lifetimes."""

    class Store:
        instances = []
        setup = Mock(return_value=0)

        def __init__(self):
            self.instances.append(self)
            self.buffers = {}
            self.data = {}

        def register_buffer(self, ptr, size):
            assert ptr not in self.buffers
            self.buffers[ptr] = size
            return 0

        def unregister_buffer(self, ptr):
            del self.buffers[ptr]
            return 0

        def batch_is_exist(self, keys):
            return [int(key in self.data) for key in keys]

        def batch_put_from(self, keys, ptrs, sizes):
            for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
                assert size <= self.buffers[ptr]
                self.data[key] = ctypes.string_at(ptr, size)
            return [0] * len(keys)

        def batch_get_into(self, keys, ptrs, sizes):
            for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
                assert len(self.data[key]) == size <= self.buffers[ptr]
                ctypes.memmove(ptr, self.data[key], size)
            return sizes

    monkeypatch.setitem(sys.modules, "mooncake.store", SimpleNamespace(MooncakeDistributedStore=Store))
    monkeypatch.delenv("MC_STORE_CLUSTER_ID", raising=False)
    monkeypatch.delenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", raising=False)
    mooncake_store_utils._reset_shared_mooncake_stores_for_test()
    monkeypatch.setattr(MooncakeStoreClient, "check_server", Mock())
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", Mock())
    yield Store
    mooncake_store_utils._reset_shared_mooncake_stores_for_test()


@pytest.mark.parametrize("stage", ["check_server", "warm_up"])
def test_concurrent_mooncake_clients_share_initialized_store(mooncake_sdk, stage):
    cfg = MooncakeStoreConfig(global_segment_size=0)
    warming, release = threading.Event(), threading.Event()

    def slow_readiness():
        if not warming.is_set():
            warming.set()
            assert release.wait(5)

    getattr(MooncakeStoreClient, stage).side_effect = slow_readiness
    with ThreadPoolExecutor(4) as workers:
        first = workers.submit(MooncakeStoreClient, cfg)
        try:
            assert warming.wait(3)
            second = workers.submit(MooncakeStoreClient, replace(cfg, get_concurrency=2))
            query = workers.submit(MooncakeStoreClient, cfg, query_only=True)
            assert query.result(timeout=3).batch_exists_impl(["missing"]) == [0]
            # An incompatible data store in the same watch group can also initialize.
            other = workers.submit(MooncakeStoreClient, replace(cfg, device_name="other"))
            other_store = other.result(timeout=3)._store
            assert not second.done()
        finally:
            release.set()
        data = first.result()
        peer = second.result()
        assert data._store is peer._store is query.result()._store
        assert data._store is not other_store
        assert len(mooncake_sdk.instances) == mooncake_sdk.setup.call_count == 2
        assert MooncakeStoreClient.check_server.call_count == MooncakeStoreClient.warm_up.call_count == 2
        peer.shutdown_get_workers()


@pytest.mark.parametrize("failure", ["setup", "check_server", "warm_up"])
def test_failed_mooncake_initialization_is_retried(mooncake_sdk, failure):
    cfg = MooncakeStoreConfig(global_segment_size=0)
    if failure == "setup":
        mooncake_sdk.setup.side_effect = [1, 0]
    else:
        hook = getattr(MooncakeStoreClient, failure)

        def fail_once():
            if hook.call_count == 1:
                raise RuntimeError(failure)

        hook.side_effect = fail_once
    failed = MooncakeStoreClient.__new__(MooncakeStoreClient)
    with pytest.raises(RuntimeError, match=failure):
        failed.__init__(cfg)
    assert failed._store is failed._shared_entry is None and not failed._is_setup
    abandoned = weakref.ref(mooncake_sdk.instances.pop())
    gc.collect()
    assert abandoned() is None
    assert not mooncake_store_utils._shared_stores
    client = MooncakeStoreClient(cfg)
    instances = mooncake_sdk.instances
    assert MooncakeStoreClient(cfg)._store is client._store is instances[len(instances) - 1]
    assert mooncake_sdk.setup.call_count == 2
    assert MooncakeStoreClient.check_server.call_count == (1 if failure == "setup" else 2)
    assert MooncakeStoreClient.warm_up.call_count == (2 if failure == "warm_up" else 1)
    entry = weakref.ref(client._shared_entry)
    del client
    gc.collect()
    assert entry() is None


@pytest.mark.parametrize("failure", ["check_server", "warm_up"])
@pytest.mark.parametrize("keep_owner", [True, False])
def test_readiness_retry_reuses_live_entry(mooncake_sdk, failure, keep_owner):
    cfg = MooncakeStoreConfig()
    query = None

    def fail_once():
        nonlocal query
        if hook.call_count == 1:
            if keep_owner:
                query = MooncakeStoreClient(cfg, query_only=True)
            raise RuntimeError(failure)

    hook = getattr(MooncakeStoreClient, failure)
    hook.side_effect = fail_once
    with pytest.raises(RuntimeError, match=failure) as error:
        MooncakeStoreClient(cfg)
    assert error.value is not None  # Keep the traceback alive across collection.
    gc.collect()
    client = MooncakeStoreClient(cfg)
    if keep_owner:
        assert client._shared_entry is query._shared_entry
        mooncake_sdk.setup.assert_called_once()
        assert MooncakeStoreClient.check_server.call_count == (2 if failure == "check_server" else 1)
    else:
        assert mooncake_sdk.setup.call_count == 2
        assert MooncakeStoreClient.check_server.call_count == 2
    assert hook.call_count == 2


def test_rpc_only_store_promotes_for_future_clients(mooncake_sdk, monkeypatch):
    warning = Mock()
    monkeypatch.setattr(mooncake_store_utils.flexkv_logger, "warning", warning)
    cfg = MooncakeStoreConfig(global_segment_size=0)
    rpc = MooncakeStoreClient(cfg, query_only=True)
    assert rpc._store is MooncakeStoreClient(cfg, query_only=True)._store
    assert mooncake_sdk.setup.call_args.args[2:5] == (0, 0, "rpc_only")
    MooncakeStoreClient.check_server.assert_not_called()
    MooncakeStoreClient.warm_up.assert_not_called()
    data = MooncakeStoreClient(cfg)
    assert data._store is not rpc._store
    assert MooncakeStoreClient(cfg, query_only=True)._store is MooncakeStoreClient(cfg)._store is data._store
    assert len(mooncake_sdk.instances) == mooncake_sdk.setup.call_count == 2
    warning.assert_called_once()
    template, *args = warning.call_args.args
    message = template % tuple(args)
    assert "Incompatible MooncakeDistributedStore" in message
    assert "rpc_only" in message and "requested=" in message
    assert f"mooncake-store/{mooncake_store_utils.DEFAULT_CLUSTER_ID}/master_view" in message


@pytest.mark.parametrize("field,value", [
    ("metadata_server", "other"), ("protocol", "tcp"), ("device_name", "nic1,nic0"),
    ("local_hostname", "host2"), ("global_segment_size", 4096),
])
def test_distinct_data_plane_configs_keep_their_own_store(mooncake_sdk, field, value):
    cfg = MooncakeStoreConfig(global_segment_size=0, device_name="nic0,nic1")
    other_cfg = replace(cfg, **{field: value})
    first, other = MooncakeStoreClient(cfg), MooncakeStoreClient(other_cfg)
    assert first._store is not other._store
    assert MooncakeStoreClient(cfg)._store is first._store
    assert MooncakeStoreClient(other_cfg)._store is other._store
    assert len(mooncake_sdk.instances) == 2


def test_mooncake_registry_watch_and_sdk_identity(mooncake_sdk, monkeypatch):
    cfg = MooncakeStoreConfig(master_addr="etcd://a:2379,b:2379", cluster_id="configured")
    alias = replace(cfg, master_addr="  etcd://b:2379/ , a:2379/ , etcd://a:2379  ",
                    cluster_id="configured", metadata_server=" P2PHANDSHAKE ")
    first = MooncakeStoreClient(alias)
    assert mooncake_sdk.setup.call_args.args[1] == cfg.metadata_server
    assert mooncake_sdk.setup.call_args.args[6] == cfg.master_addr
    assert os.environ["MC_STORE_CLUSTER_ID"] == "configured"
    assert MooncakeStoreClient(cfg)._shared_entry is first._shared_entry
    assert (os.getpid(), mooncake_sdk, "etcd://", "configured") in mooncake_store_utils._shared_stores
    assert MooncakeStoreClient(alias, query_only=True)._store is first._store
    with pytest.raises(ValueError, match="conflicts with MC_STORE_CLUSTER_ID"):
        MooncakeStoreClient(replace(cfg, cluster_id="other"))
    with pytest.raises(RuntimeError, match="already uses.*requested"):
        MooncakeStoreClient(replace(cfg, master_addr="etcd://other:2379"), query_only=True)
    with pytest.raises(RuntimeError, match="Incompatible MooncakeDistributedStore"):
        MooncakeStoreClient(replace(cfg, device_name="other"))
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "tenant")
    tenant_cfg = replace(cfg, cluster_id="tenant")
    tenant = MooncakeStoreClient(replace(alias, cluster_id="tenant"))
    assert tenant._store is not first._store
    assert MooncakeStoreClient(tenant_cfg)._store is tenant._store

    class OtherStore(mooncake_sdk):
        pass

    monkeypatch.setattr(sys.modules["mooncake.store"], "MooncakeDistributedStore", OtherStore)
    assert type(MooncakeStoreClient(tenant_cfg, query_only=True)._store) is OtherStore
    assert len(mooncake_sdk.instances) == 3


def test_failed_etcd_setup_does_not_pin_master_addr_for_concurrent_waiter(mooncake_sdk):
    cfg = MooncakeStoreConfig(master_addr="etcd://a:2379", global_segment_size=0)
    other = replace(cfg, master_addr="etcd://b:2379")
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

    mooncake_sdk.setup.side_effect = setup
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(MooncakeStoreClient, cfg)
        assert entered.wait(5)
        second = pool.submit(MooncakeStoreClient, other)
        time.sleep(0.02)
        release.set()
        with pytest.raises(RuntimeError, match="setup"):
            first.result(timeout=5)
        client = second.result(timeout=5)
    assert client._shared_entry.group.master_addr == "etcd://b:2379"
    assert MooncakeStoreClient(other, query_only=True)._store is client._store
    with pytest.raises(RuntimeError, match="already uses 'etcd://b:2379'"):
        MooncakeStoreClient(cfg, query_only=True)


@pytest.mark.parametrize("pull_only", [False, True])
def test_connector_prepares_shared_decode_l3_store_with_rank_device(mooncake_sdk, monkeypatch, pull_only):
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    from flexkv.integration.sglang import connector, dsv41_decode_l3_common

    cfg = MooncakeStoreConfig(master_addr="etcd://a:2379", device_name="ionic_0", global_segment_size=0)
    monkeypatch.setattr(MooncakeStoreConfig, "from_file", lambda *_, **__: replace(cfg, device_name="ionic_0,ionic_1"))
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", False)
    if pull_only:
        monkeypatch.setenv("SGLANG_DSV41_DECODE_L3", "0")
        monkeypatch.setenv("SGLANG_DSV41_DECODE_L3_PULL", "1")
    else:
        monkeypatch.delenv("SGLANG_DSV41_DECODE_L3", raising=False)
        monkeypatch.delenv("SGLANG_DSV41_DECODE_L3_PULL", raising=False)
    monkeypatch.setattr(
        dsv41_decode_l3_common,
        "_load_store_config_and_settings",
        lambda rank=0, ib_device=None: (replace(cfg, device_name=f"{ib_device or 'ionic'}_{rank}"), {}),
    )
    bridge = connector.FlexKVConnector.__new__(connector.FlexKVConnector)
    bridge._is_dsv4 = True
    bridge.page_size = 256
    bridge.rank_info = SimpleNamespace(local_rank=3)
    bridge.cache_config = SimpleNamespace(
        tokens_per_block=4, enable_remote=True, use_mooncake_store_backend=True,
    )
    bridge.model_config = SimpleNamespace(dp_size=1, instance_num=1)
    server_args = SimpleNamespace(
        disaggregation_mode=SimpleNamespace(value="decode"),
        disaggregation_ib_device="mlx5",
        enable_dp_attention=True,
        tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1,
    )
    bridge._decode_l3_store_owner = None
    bridge._prepare_shared_decode_l3_store(server_args)
    assert bridge._decode_l3_store_owner is not None
    assert bridge._decode_l3_store_owner._get_closed
    query = MooncakeStoreClient(replace(cfg, device_name="ionic_0,ionic_1"), query_only=True)
    # Subsequent DecodeL3Writer/Reader using the same rank-resolved device reuses the store.
    worker = MooncakeStoreClient(replace(cfg, device_name="mlx5_3"))
    assert worker._store is query._store
    mooncake_sdk.setup.assert_called_once()
    assert mooncake_sdk.setup.call_args.args[5] == "mlx5_3"


@pytest.mark.parametrize("sep", [",", ";"])
def test_etcd_endpoints_and_per_target_readiness(mooncake_sdk, monkeypatch, sep):
    addr = sep.join(("etcd://b:2379/", "etcd://a:2379", "b:2379"))
    cfg = MooncakeStoreConfig(master_addr=addr, global_segment_size=0)
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "tenant/")
    first = MooncakeStoreClient(cfg)
    assert first._etcd_endpoints() == ["http://a:2379", "http://b:2379"]
    canonical = "etcd://a:2379,b:2379"
    assert mooncake_sdk.setup.call_args.args[6] == canonical
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "tenant")
    port = cfg.master_metrics_port
    for cluster, metrics_port in [("tenant/", port), ("", port + 1), ("tenant", port + 1)]:
        client = MooncakeStoreClient(replace(cfg, master_addr=canonical, cluster_id=cluster,
                                             master_metrics_port=metrics_port))
        assert client._shared_entry is first._shared_entry
    with pytest.raises(ValueError, match="conflicts with MC_STORE_CLUSTER_ID"):
        MooncakeStoreClient(replace(cfg, master_addr=canonical, cluster_id="other"))
    assert first._shared_entry.checked_targets == {
        ("tenant", port, True), ("tenant", port + 1, True),
    }
    assert MooncakeStoreClient.check_server.call_count == 2
    MooncakeStoreClient.warm_up.assert_called_once()
    mooncake_sdk.setup.assert_called_once()
    for value, expected in [("/", ""), ("tenant//", "tenant/")]:
        monkeypatch.setenv("MC_STORE_CLUSTER_ID", value)
        assert mooncake_store_utils._sdk_cluster_id() == expected


def test_env_change_cannot_reuse_or_publish_a_miskeyed_store(mooncake_sdk, monkeypatch):
    cfg = MooncakeStoreConfig()
    first = MooncakeStoreClient(cfg)
    read_id = mooncake_store_utils._sdk_cluster_id

    def change_after_key_read():
        cluster = read_id()
        monkeypatch.setenv("MC_STORE_CLUSTER_ID", "new")
        return cluster

    with monkeypatch.context() as patch:
        patch.setattr(mooncake_store_utils, "_sdk_cluster_id", change_after_key_read)
        with pytest.raises(RuntimeError, match="MC_STORE_CLUSTER_ID changed"):
            MooncakeStoreClient(cfg, query_only=True)
    mooncake_sdk.setup.assert_called_once()

    def change_during_setup(*args):
        monkeypatch.setenv("MC_STORE_CLUSTER_ID", "third")
        return 0

    mooncake_sdk.setup.side_effect = change_during_setup
    with pytest.raises(RuntimeError, match="MC_STORE_CLUSTER_ID changed"):
        MooncakeStoreClient(cfg)
    mooncake_sdk.setup.side_effect = None
    monkeypatch.setenv("MC_STORE_CLUSTER_ID", "new")
    retry = MooncakeStoreClient(cfg)
    assert retry._store is not first._store
    assert mooncake_sdk.setup.call_count == 3


def test_shared_buffer_registration_ownership_and_retry(mooncake_sdk, monkeypatch):
    cfg = MooncakeStoreConfig()
    clients = [MooncakeStoreClient(cfg) for _ in range(2)]
    first, last = clients
    store = first._store
    register = Mock(wraps=store.register_buffer)
    unregister = Mock(wraps=store.unregister_buffer)
    monkeypatch.setattr(store, "register_buffer", register)
    monkeypatch.setattr(store, "unregister_buffer", unregister)
    tensor = torch.empty(8, dtype=torch.uint8)
    ptr = tensor.data_ptr()
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(client.register_buffer, tensor) for client in clients]
        for future in futures:
            future.result(timeout=3)
    first.register_buffer(ptr, 8)
    with pytest.raises(ValueError, match="size"):
        last.register_buffer(ptr, 4)
    register.assert_called_once_with(ptr, 8)
    shared = first._shared_entry.registered_buffers
    assert shared == {ptr: (8, 2)}
    first.unregister_buffer(tensor)
    with pytest.raises(ValueError, match="not registered by this client"):
        first.unregister_buffer(ptr)
    unregister.assert_not_called()
    unregister.return_value = 1
    with pytest.raises(RuntimeError, match="unregister_buffer failed"):
        last.unregister_buffer(ptr)
    assert shared == {ptr: (8, 1)} and last._registered_buffers == {ptr: 8}
    assert store.buffers == {ptr: 8}
    unregister.side_effect = mooncake_sdk.unregister_buffer.__get__(store)
    last.unregister_buffer(ptr)
    assert not (store.buffers or shared or last._registered_buffers)


def test_warmup_rejects_inherited_pid_before_sdk_io(monkeypatch):
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: None)
    client = MooncakeStoreClient(MooncakeStoreConfig())
    monkeypatch.setattr(os, "getpid", lambda: client._init_pid + 1)
    with pytest.raises(RuntimeError, match="fork"):
        client.warm_up()


@pytest.mark.parametrize("query_only", [False, True])
def test_strict_single_client_and_weakref_reclamation(mooncake_sdk, monkeypatch, query_only):
    monkeypatch.setenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", "1")
    cfg = MooncakeStoreConfig()
    first = MooncakeStoreClient(cfg, query_only=query_only)
    query = MooncakeStoreClient(cfg, query_only=True)
    assert query._shared_entry is first._shared_entry
    other_cfg = replace(cfg, metadata_server="other")
    del first
    with pytest.raises(RuntimeError, match="incompatible|Incompatible"):
        MooncakeStoreClient(other_cfg)
    mooncake_sdk.setup.assert_called_once()
    entry, store = weakref.ref(query._shared_entry), weakref.ref(query._store)
    mooncake_sdk.instances.clear()
    del query
    gc.collect()
    assert entry() is store() is None
    assert not mooncake_store_utils._shared_stores
    other = MooncakeStoreClient(other_cfg)
    assert MooncakeStoreClient(cfg, query_only=True)._store is other._store
    assert mooncake_sdk.setup.call_count == 2


def test_query_falls_back_to_a_live_store_after_preferred_store_expires(mooncake_sdk, monkeypatch):
    cfg = MooncakeStoreConfig()
    rpc = MooncakeStoreClient(cfg, query_only=True)
    first = MooncakeStoreClient(cfg)
    second = MooncakeStoreClient(replace(cfg, device_name="other"))
    assert MooncakeStoreClient(cfg, query_only=True)._store is second._store
    monkeypatch.setenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT", "1")
    del second
    assert MooncakeStoreClient(cfg, query_only=True)._store is first._store
    del first
    assert MooncakeStoreClient(cfg, query_only=True)._store is rpc._store
    assert not rpc._shared_entry.group.data_stores
    with pytest.raises(RuntimeError, match="rpc_only"):
        MooncakeStoreClient(cfg)
    assert mooncake_sdk.setup.call_count == 3


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_fork_rejects_inherited_client_and_creates_new_client_under_parent_locks(mooncake_sdk):
    cfg = MooncakeStoreConfig()
    parent = MooncakeStoreClient(cfg)
    with mooncake_store_utils._shared_stores_lock, parent._get_lock:
        pid = os.fork()
        if pid == 0:
            try:
                signal.alarm(5)  # Bound a regression on either inherited lock.
                child = MooncakeStoreClient(cfg)
                assert child._store is not parent._store and mooncake_sdk.setup.call_count == 2
                assert child.batch_get([], [], []) == []
                for call in (
                    parent.setup,
                    parent._ensure_setup,
                    lambda: parent.batch_exists_impl([]),
                    lambda: parent.zero_copy_put_impl([], [], []),
                    lambda: parent.zero_copy_get_impl([], [], []),
                    lambda: parent.register_buffer(1, 1),
                    lambda: parent.unregister_buffer(1),
                    lambda: parent.batch_put([], [], []),
                    lambda: parent.batch_get([], [], []),
                ):
                    with pytest.raises(RuntimeError) as error:
                        call()
                    assert str(error.value) == (
                        "MooncakeStoreClient cannot be reused across os.fork(); "
                        "create a new client in the child process"
                    )
                # Shutdown must avoid touching the inherited GET lock. An
                # unfinished parent setup must also reject reuse in the child.
                parent.shutdown_get_workers()
                assert not parent._get_closed
                parent._is_setup = False
                with pytest.raises(RuntimeError, match="fork"):
                    parent.setup()
                with pytest.raises(RuntimeError, match="fork"):
                    parent._ensure_setup()
                child.shutdown_get_workers()
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert MooncakeStoreClient(cfg)._store is parent._store
    mooncake_sdk.setup.assert_called_once()


@pytest.fixture
def cpu_writer(monkeypatch, tmp_path):
    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps(vars(MooncakeStoreConfig(master_addr="etcd://master:2379", global_segment_size=0))))
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    args = SimpleNamespace(pp_size=1, attn_cp_size=1, enable_dp_attention=True, tp_size=1, dp_size=1,
                           model_path="flash", revision="v1")
    scheduler = SimpleNamespace(
        server_args=args, disaggregation_mode=SimpleNamespace(value="decode"), page_size=PAGE,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.empty(1)), token_to_kv_pool_allocator=None,
        forward_stream=None, tp_worker=SimpleNamespace(model_runner=SimpleNamespace(token_to_kv_pool=pool(False))),
    )
    envs = Mock()
    for name, value in {
        "EXPORT_SWA": False, "SLOTS": 1, "GPU_STAGING_SLOTS": 1, "MAX_RETRIES": 0,
        "PROBE_TIMEOUT_MS": 50, "FINISH_WAIT_MS": 0, "BACKFILL_PROMPT": True,
        "PAGES_PER_STEP": 0, "AUDIT_DIR": None, "BLOCK_ON_BACKPRESSURE": False,
    }.items():
        getattr(envs, f"SGLANG_DSV41_DECODE_L3_{name}").get.return_value = value

    def cpu_staging(writer):
        writer.host_storage = torch.full((writer.capacity,), 37, dtype=torch.uint8)
        writer.gpu_storage = torch.empty_like(writer.host_storage)
        writer.host = writer.host_storage.view(1, -1)
        writer.valid = torch.ones((1, 1), dtype=torch.bool)
        writer.events = [Mock()]

    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(DecodeL3Writer, "_allocate_staging", cpu_staging)
    monkeypatch.setattr(DecodeL3Writer, "_prewarm_kernels", lambda self: None)
    def make(**model_args):
        for name, value in model_args.items():
            setattr(args, name, value)
        return DecodeL3Writer(scheduler, envs=envs, resolved_dtype="fp8_e4m3",
                              strip_thinking_cache=False, rank=0, ib_device="nic0")

    return make


@pytest.mark.parametrize("reader_first", [True, False])
def test_decode_l3_clients_close_independently(mooncake_sdk, cpu_writer, reader_first):
    cfg, _ = _load_store_config_and_settings(0, "nic0")
    layout = PageLayout.full(_target_full_groups(pool(False)))
    settings = PullSettings(slot_bytes=layout.size, wave_pages=1, get_concurrency=3)
    with ExitStack() as cleanup:
        if not reader_first:
            writer = cpu_writer()
            cleanup.callback(writer.close)
        reader = DecodeL3Reader(layout, "ns", cfg, settings)
        cleanup.callback(reader.close)
        if reader_first:
            writer = cpu_writer()
            cleanup.callback(writer.close)
        store, = mooncake_sdk.instances
        mooncake_sdk.setup.assert_called_once()
        MooncakeStoreClient.check_server.assert_called_once()
        MooncakeStoreClient.warm_up.assert_called_once()
        assert reader.client._store is writer.client._store is store
        rp, wp = reader.host.data_ptr(), writer.host_storage.data_ptr()
        assert rp != wp and store.buffers == {rp: reader.host.nbytes, wp: writer.host_storage.nbytes}
        assert reader.client._get_concurrency == 3 and writer.client._get_concurrency == 2
        assert reader.client._get_executor is not writer.client._get_executor
        assert writer._batch_put(["page"], [wp], [1]) == [True]
        if reader_first:
            reader.close()
            until(lambda: rp not in store.buffers)
            assert store.buffers == {wp: writer.host_storage.nbytes}
            assert reader.client._get_executor is None and not writer.client._get_closed
            assert writer._batch_put(["new"], [wp], [1]) == [True]
            assert writer._batch_exists(["page", "new", "missing"]) == [1, 1, 0]
        else:
            writer.close()
            assert store.buffers == {rp: reader.host.nbytes}
            assert writer.client._get_executor is None and not reader.client._get_closed
            assert reader.client.batch_get(["page"], [rp], [1]) == [True]
            assert reader.host.flatten()[0].item() == 37
    until(lambda: not store.buffers)


def test_writer_prompt_probe_overlaps_put_and_close(mooncake_sdk, cpu_writer, monkeypatch):
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    factory = Mock(wraps=MooncakeStoreClient)
    monkeypatch.setattr(writer_module, "MooncakeStoreClient", factory)
    writer = cpu_writer()
    store, = mooncake_sdk.instances
    put_started, release_put = threading.Event(), threading.Event()
    probe_started, release_probe = threading.Event(), threading.Event()
    put_from, lookup = store.batch_put_from, store.batch_is_exist
    prompt = np.arange(PAGE, dtype=np.int64)
    prefix = Prefix(["model"])
    prompt_hash, = SequenceMeta(prompt, PAGE, prefix.namespace).block_hashes
    prompt_key = build_key(prompt_hash, PoolKind.KV)
    store.data[prompt_key] = b"cached prompt"
    req = SimpleNamespace(origin_input_ids=prompt)

    def slow_put(*args):
        put_started.set()
        assert release_put.wait(5)
        return put_from(*args)

    def wedged_probe(keys):
        assert keys == [prompt_key]
        probe_started.set()
        release_probe.wait()
        return lookup(keys)

    with ThreadPoolExecutor(1) as worker:
        try:
            factory.assert_called_once()
            mooncake_sdk.setup.assert_called_once()
            assert writer.backfill_prompt and writer.probe_client is None
            assert writer.probes._thread.daemon
            monkeypatch.setattr(store, "batch_put_from", slow_put)
            put = worker.submit(writer._batch_put, ["page"], [writer.host_storage.data_ptr()], [1])
            assert put_started.wait(3) and writer._client_lock.locked()
            monkeypatch.setattr(store, "batch_is_exist", wedged_probe)
            assert writer._submit_prompt_probe(req, prefix, 1)
            assert probe_started.wait(3)
            release_put.set()
            assert put.result(timeout=3) == [True]
            worker.submit(writer.close).result(timeout=3)
            assert not prefix.probe.done() and writer.probes._thread.is_alive()
            assert not store.buffers and writer.client._get_closed
            acquire_slot = Mock(wraps=writer.probe_slots.acquire)
            monkeypatch.setattr(writer.probe_slots, "acquire", acquire_slot)
            assert not writer._submit_prompt_probe(req, Prefix(["model"]), 1)
            acquire_slot.assert_not_called()
        finally:
            release_put.set()
            release_probe.set()
            writer.close()
    status, hit, hasher = prefix.probe.result(timeout=3)
    assert status == "hit"
    assert hit == 1 and hasher.digest() == hash_row_to_int(prompt_hash)
    writer.probes._thread.join(timeout=3)
    assert not writer.probes._thread.is_alive()


def test_wedged_probe_releases_writer_and_staging_on_close(mooncake_sdk, cpu_writer, monkeypatch):
    writer = cpu_writer()
    entered, release = threading.Event(), threading.Event()
    thread = writer.probes._thread

    def wedged(keys):
        entered.set()
        release.wait()
        return [0] * len(keys)

    monkeypatch.setattr(writer.client._store, "batch_is_exist", wedged)
    refs = [weakref.ref(obj) for obj in (writer, writer.host_storage, writer.gpu_storage)]
    prefix = Prefix(["model"])
    try:
        assert writer._submit_prompt_probe(SimpleNamespace(origin_input_ids=range(PAGE)), prefix, 1)
        assert entered.wait(3)
        writer.close()
        del writer
        gc.collect()
        assert thread.is_alive() and not prefix.probe.done()
        assert all(ref() is None for ref in refs)
    finally:
        release.set()
        if refs[0]() is not None:
            refs[0]().close()
        thread.join(timeout=3)
    assert not thread.is_alive()


def test_close_orders_finishing_capture_before_sentinel(mooncake_sdk, cpu_writer, monkeypatch):
    writer = cpu_writer()
    entered, release, sentinel = threading.Event(), threading.Event(), threading.Event()
    job = Transfer(writer.free.get_nowait(), Prefix(["model"]), array("q", range(PAGE)),
                   1, False, None, time.monotonic())
    writer.begin_step()
    writer._step_captures.append(job)
    enqueued = []
    put = writer.pending.put

    def record(item):
        enqueued.append(item)
        put(item)
        if item is None:
            sentinel.set()

    def capture(items, *, copy_done):
        entered.set()
        assert release.wait(3)
        writer.pending.put(items[0])

    monkeypatch.setattr(writer.pending, "put", record)
    monkeypatch.setattr(writer, "_execute_capture_chunk", capture)
    with ThreadPoolExecutor(2) as callers:
        try:
            finish = callers.submit(writer.finish_step)
            assert entered.wait(3)
            close = callers.submit(writer.close)
            until(lambda: writer._closed)
            assert not sentinel.wait(0.05)
        finally:
            release.set()
            writer.close()
        finish.result(timeout=3)
        close.result(timeout=3)
    writer.finish_step()
    assert enqueued == [job, None]
    assert len(writer.client._store.data) == 1
    assert not writer.client._store.buffers


def test_strict_close_drains_even_if_final_capture_fails(mooncake_sdk, cpu_writer, monkeypatch):
    writer = cpu_writer()
    writer.strict = True
    writer.begin_step()
    writer._step_captures.append(SimpleNamespace(slot=writer.free.get_nowait(), prefix=Prefix([])))
    monkeypatch.setattr(writer, "_execute_capture_chunk", Mock(side_effect=ValueError("final capture failed")))
    with pytest.raises(RuntimeError, match="final capture failed"):
        writer.close()
    writer.probes._thread.join(timeout=3)
    assert not writer.thread.is_alive() and not writer.probes._thread.is_alive()
    assert writer._stop_event.is_set() and writer.client._get_closed
    assert not writer.client._store.buffers


def test_probe_worker_completes_system_exit_and_cancels_queue():
    from flexkv.integration.sglang.direct_l3_publisher import _DaemonProbeWorker

    worker = _DaemonProbeWorker()
    entered, release = threading.Event(), threading.Event()

    def exit_probe():
        entered.set()
        assert release.wait(3)
        raise SystemExit("probe exit")

    worker.start()
    try:
        failed = worker.submit(exit_probe)
        assert entered.wait(3)
        queued = worker.submit(lambda: None)
        release.set()
        with pytest.raises(SystemExit, match="probe exit"):
            failed.result(timeout=3)
        worker._thread.join(timeout=3)
        assert not worker._thread.is_alive() and queued.cancelled()
        with pytest.raises(RuntimeError, match="after shutdown"):
            worker.submit(lambda: None)
    finally:
        release.set()
        worker.shutdown(wait=True)


@pytest.mark.parametrize("strict", [False, True])
def test_writer_unregisters_after_a_put_outlives_close(mooncake_sdk, cpu_writer, monkeypatch, strict):
    writer = cpu_writer()
    writer.strict = strict
    store, = mooncake_sdk.instances
    put_started, release_put = threading.Event(), threading.Event()
    put_from = store.batch_put_from
    unregister = Mock(wraps=writer.client.unregister_buffer)
    shutdown = Mock(wraps=writer.client.shutdown_get_workers)
    monkeypatch.setattr(writer.client, "unregister_buffer", unregister)
    monkeypatch.setattr(writer.client, "shutdown_get_workers", shutdown)
    join = writer.thread.join
    monkeypatch.setattr(writer.thread, "join", lambda timeout: join(timeout=0.01))

    def slow_put(*args):
        put_started.set()
        assert release_put.wait(5)
        return put_from(*args)

    monkeypatch.setattr(store, "batch_put_from", slow_put)
    prompt = array("q", range(PAGE))
    job = Transfer(writer.free.get_nowait(), Prefix(["model"]), prompt, 1, False, None, time.monotonic())
    writer.pending.put(job)
    try:
        assert put_started.wait(3)
        if strict:
            with pytest.raises(RuntimeError, match="^Decode L3 drain timed out with worker still active$"):
                writer.close()
        else:
            writer.close()
        assert writer.thread.is_alive()
        assert writer.host_storage.data_ptr() in store.buffers
        unregister.assert_not_called()
        shutdown.assert_not_called()
    finally:
        release_put.set()
        writer.close()
        join(timeout=3)
    assert not writer.thread.is_alive()
    assert len(store.data) == 1 and not store.buffers
    writer.close()
    unregister.assert_called_once_with(writer.host_storage)
    shutdown.assert_called_once_with()


@pytest.mark.parametrize("failure", ["register_buffer", "register_log", "probe_start", "probe_started", "writer_start"])
def test_writer_constructor_rolls_back(mooncake_sdk, cpu_writer, monkeypatch, failure):
    start = threading.Thread.start
    started_probes = []

    class StartFailed(BaseException):
        pass

    def start_or_fail(thread):
        if (thread.name, failure) in (("decode-l3-prefix", "probe_start"), ("decode-flexkv-l3", "writer_start")):
            raise StartFailed(thread.name)
        start(thread)
        if thread.name == "decode-l3-prefix":
            started_probes.append(thread)
            if failure == "probe_started":
                raise StartFailed(thread.name)

    if failure == "register_buffer":
        monkeypatch.setattr(mooncake_sdk, "register_buffer", Mock(return_value=1))
    if failure == "register_log":
        def interrupt_log(message, *args):
            if "Registered buffer ptr=" in message:
                raise KeyboardInterrupt

        monkeypatch.setattr(mooncake_store_utils.flexkv_logger, "info", interrupt_log)
    monkeypatch.setattr(threading.Thread, "start", start_or_fail)
    unregister = Mock(side_effect=mooncake_sdk.unregister_buffer)
    shutdown = Mock(side_effect=MooncakeStoreClient.shutdown_get_workers)
    monkeypatch.setattr(mooncake_sdk, "unregister_buffer", lambda self, ptr: unregister(self, ptr))
    monkeypatch.setattr(MooncakeStoreClient, "shutdown_get_workers", lambda self: shutdown(self))
    expected = {"register_buffer": RuntimeError, "register_log": KeyboardInterrupt}.get(failure, StartFailed)
    with pytest.raises(expected):
        cpu_writer()
    store, = mooncake_sdk.instances
    assert not store.buffers
    assert unregister.call_count == int(failure != "register_buffer")
    shutdown.assert_called_once()
    assert shutdown.call_args.args[0]._get_closed
    assert len(started_probes) == int(failure in ("writer_start", "probe_started"))
    for thread in started_probes:
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_failed_unregister_keeps_pinned_storage_alive_and_shuts_down_workers(mooncake_sdk, cpu_writer, monkeypatch):
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    monkeypatch.setattr(writer_module, "_retained_registrations", [])
    writer = cpu_writer()
    store, = mooncake_sdk.instances
    unregister = Mock(return_value=1)
    monkeypatch.setattr(store, "unregister_buffer", unregister)
    client, host = weakref.ref(writer.client), weakref.ref(writer.host_storage)
    ptr = writer.host_storage.data_ptr()
    writer.close()
    writer.close()
    writer.probes._thread.join(timeout=3)
    del writer
    gc.collect()
    assert ptr in store.buffers
    assert len(writer_module._retained_registrations) == 1
    retained_client, retained_host = writer_module._retained_registrations[0]
    assert retained_client is client() and retained_client._get_closed
    assert retained_host is host() and retained_host.data_ptr() == ptr
    unregister.assert_called_once_with(ptr)


def test_reader_unregister_failure_pins_arena_and_closes_pod_fd(cases, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    pins = []
    monkeypatch.setattr(reader_module, "_retained_registrations", pins)
    case = cases()
    case.seed()
    assert case.submit((1, 1))
    case.wait_get((1, 1))
    reader = case.reader
    assert reader.commit_h2d(1, 1, 0, [1])
    fd, = reader.pod_fds
    monkeypatch.setattr(reader.client, "unregister_buffer", Mock(side_effect=KeyboardInterrupt))
    reader.close()
    until(lambda: not reader.attempts)
    assert not reader.pod_fds
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF
    (client, host), = pins
    assert client is reader.client and host is reader.host
    assert client._get_closed and client.registered == (host.data_ptr(), host.nbytes)


def test_reader_constructor_rollback_pins_failed_unregistration(mooncake_sdk, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    pins = []
    monkeypatch.setattr(reader_module, "_retained_registrations", pins)
    monkeypatch.setattr(mooncake_sdk, "unregister_buffer", Mock(side_effect=SystemExit))
    submit = ThreadPoolExecutor.submit

    def fail_copy_init(executor, fn, *args):
        if executor._thread_name_prefix == "decode-l3-h2d":
            raise RuntimeError("copy worker init failed")
        return submit(executor, fn, *args)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", fail_copy_init)
    layout = PageLayout.full(_target_full_groups(pool(False)))
    settings = PullSettings(wave_pages=1, slot_bytes=layout.size)
    with pytest.raises(RuntimeError, match="copy worker init failed"):
        DecodeL3Reader(layout, "ns", MooncakeStoreConfig(global_segment_size=0), settings)
    (client, host), = pins
    assert client._get_closed and client._store.buffers == {host.data_ptr(): host.nbytes}


@pytest.mark.parametrize("backend", ["ce", "triton"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA/ROCm for native copy engine and Triton"
            ),
        ),
    ],
)
def test_full_page_roundtrip(cases, backend, device):
    c = cases(scatter_backend=backend, device=device)
    assert re.fullmatch(r"sglang-full-cache-v1:[0-9a-f]{16}", c.ns)
    assert c.ns == try_compute_full_cache_namespace(c.dst, "fp8_e4m3", c.args)
    assert c.source.offsets == c.target.offsets
    groups = _target_full_groups(c.src)
    assert [g["name"] for g in groups] == [
        "c1",
        "c2",
        "c1_indexer_payload",
        "c1_indexer_scale",
        "c2_indexer_payload",
        "c2_indexer_scale",
    ]
    keys = c.seed()
    k = (41, 2)
    assert c.submit(k, 1, 6)
    c.wait_get(k)
    assert c.store.waves == [keys[1:3], keys[3:5], keys[5:6]]
    assert c.reader.ready_end(*k, 0, 6) == 0
    assert c.reader.ready_end(*k, 2, 6) == 6
    dst = [9, 10, 3, 7]
    fence = c.reader.allocation_fence(*k, torch.cuda.current_stream() if device == "cuda" else None)
    assert c.reader.commit_h2d(*k, 2, dst, fence_event=fence)
    until(lambda: c.reader.poll_h2d(*k) == "READY")
    c.reader.finish(*k, torch.cuda.current_stream() if device == "cuda" else None)
    # Compare original physical FP4 subpages, independently of PageLayout's packed views.
    for ratio in (1, 2):
        for src, out in zip(c.src.kv_pools[ratio].kv_buffer, c.dst.kv_pools[ratio].kv_buffer, strict=True):
            assert torch.equal(out[dst], src[[5, 1, 6, 7]])
            assert (out[[0, 1, 2, 4, 5, 6, 8, 11]] == 0xCC).all()
        subpages = PAGE // ratio // 64
        for src, out in zip(
            c.src.index_pools[ratio].contiguous_page_row_buffers(),
            c.dst.index_pools[ratio].contiguous_page_row_buffers(),
            strict=True,
        ):
            for d, source in zip(dst, [5, 1, 6, 7], strict=True):
                assert torch.equal(
                    out[d * subpages : (d + 1) * subpages], src[source * subpages : (source + 1) * subpages]
                )
    assert c.reader.snapshot()["adopted_bytes"] == c.source.size * 4


@pytest.mark.parametrize("short", [False, True])
def test_hole_truncates_even_if_later_page_arrives(cases, short):
    c = cases(wave_pages=4)
    keys = c.seed()
    if short:
        data = c.store.data[keys[2]]
        c.store.data[keys[2]] = data[:len(data) - 1]
    else:
        del c.store.data[keys[2]]
    assert c.submit((7, 1), 1)
    c.wait_get((7, 1))
    assert c.reader.ready_end(7, 1, 1, 7) == 2
    assert c.reader.ready_end(7, 1, 3, 7) == 3
    assert not c.reader.commit_h2d(7, 1, 1, [1, 2])
    assert c.store.waves == [keys[1:5]]


def test_compat_namespace_retries_only_unverified_suffix(cases):
    c = cases(compatible_namespaces=("older-compatible-layout",))
    primary = c.seed()
    alternate = c.seed("older-compatible-layout")
    del c.store.data[primary[2]]
    assert c.submit((2, 2), 1, 4)
    c.wait_get((2, 2))
    assert c.reader.ready_end(2, 2, 1, 4) == 4
    assert c.store.waves == [primary[1:3], alternate[2:4]]


def test_cancelled_primary_wave_does_not_count_as_a_namespace_miss(cases):
    c = cases(cost_model=True, pd_rdma_bw_mbps=1, compatible_namespaces=("legacy",))
    legacy = c.seed("legacy")
    entered, release = threading.Event(), threading.Event()

    def block_primary():
        entered.set()
        assert release.wait(3)

    c.store.before_get = block_primary
    initial = c.reader.snapshot()["cost_model"]
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        c.reader.cancel_prefetch(1, 1)
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    after_cancel = c.reader.snapshot()["cost_model"]
    assert after_cancel["zero_hit_streak"] == initial["zero_hit_streak"]
    assert after_cancel["ewma_hit_rate"] == initial["ewma_hit_rate"]
    assert len(c.store.waves) == 1

    assert c.submit((1, 2))
    c.wait_get((1, 2))
    assert c.reader.ready_end(1, 2, 0, 7) == 7
    assert c.store.waves[0] == c.store.waves[1]
    assert [key for wave in c.store.waves[2:] for key in wave] == legacy


def test_cancel_waits_for_both_dma_lanes_and_frozen_prefix(cases):
    c = cases(host_slots=1)
    c.seed()
    entered, release = threading.Event(), threading.Event()

    def slow_second_wave():
        if len(c.store.waves) == 2:
            entered.set()
            assert release.wait(3)

    c.store.before_get = slow_second_wave
    k = (33, 1)
    assert c.submit(k)
    assert entered.wait(3)
    assert c.reader.ready_end(*k, 0, 7) == 2
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    assert c.reader.commit_h2d(*k, 0, [1, 2])
    until(lambda: c.reader.attempts[k].event_recorded)
    assert not c.reader.cancel_and_poll_quiescent(*k)
    assert not c.submit((33, 2))
    release.set()
    c.wait_get(k)
    assert not c.reader.cancel_and_poll_quiescent(*k)
    assert not c.submit((33, 2))
    done.set()
    assert c.reader.cancel_and_poll_quiescent(*k)
    assert c.submit((33, 2))
    assert len(c.store.waves) >= 2


def test_prefetch_cancel_holds_registration_and_slot(cases):
    c = cases(host_slots=1, wait_budget_s=0.01)
    req = SimpleNamespace(origin_input_ids=array("q", c.tokens))
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert release.wait(3)

    c.store.before_get = slow
    try:
        assert c.reader.submit_prefetch(1, 1, req.origin_input_ids, 0, 7) and entered.wait(2)
        assert c.reader.ready_end(1, 1, 0, 7, 0) == 0
        assert c.reader.ready_end(1, 1, 0, 7) == 0
        assert not c.reader.cancel_and_poll_quiescent(1, 1)
        assert not c.submit((1, 2))
        del req.origin_input_ids[len(req.origin_input_ids) - 2 :]
        req.origin_input_ids.extend([1, 2, 3, 4])
        assert len(req.origin_input_ids) == 7 * PAGE + 2
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    assert c.reader.cancel_and_poll_quiescent(1, 1)


def test_rank_and_process_shared_pod_limit(cases):
    c = cases(max_inflight=1, pod_max_inflight=1)
    c.seed()
    for key in ((1, 1), (2, 1)):
        assert c.submit(key)
        c.wait_get(key)
    assert c.reader.commit_h2d(1, 1, 0, [1])
    assert not c.reader.commit_h2d(2, 1, 0, [2])
    probe = """import fcntl, sys
with open(sys.argv[1], 'a') as f:
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit(17)
"""
    cmd = [sys.executable, "-c", probe, str(c.reader.pod_paths[0])]
    assert subprocess.run(cmd).returncode == 17
    peer = cases(max_inflight=2, pod_max_inflight=1)
    peer.seed()
    assert peer.submit((4, 1))
    peer.wait_get((4, 1))
    assert not peer.reader.commit_h2d(4, 1, 0, [4])
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    c.reader.finish(1, 1, None)
    assert subprocess.run(cmd).returncode == 0
    assert peer.reader.commit_h2d(4, 1, 0, [4])
    assert peer.reader.snapshot()["skip_pod_limit"] == c.reader.snapshot()["skip_rank_limit"] == 1


@pytest.mark.parametrize("results,threshold,window", [([False] * 3, 3, 8), ([False, True, False, True], 4, 4)])
def test_error_circuit_cooldown_and_hot_switch(cases, results, threshold, window):
    c = cases(failure_threshold=threshold, window_size=window, cooldown_s=0.04)

    def fail():
        raise OSError("injected GET transport error")

    for attempt, ok in enumerate(results):
        c.store.before_get = (lambda: None) if ok else fail
        assert c.submit((8, attempt), 0, 1)
        c.wait_get((8, attempt))
        assert c.reader.cancel_and_poll_quiescent(8, attempt)
    assert c.reader.snapshot()["breaker_trips"] == 1
    assert not c.submit((8, 9))
    until(c.reader.accepting)
    assert c.reader.set_enabled(False) and not c.submit((8, 10))
    assert c.reader.set_enabled(True)
    c.reader.quarantine()
    assert not c.reader.set_enabled(True) and not c.submit((8, 11))


def test_pre_submission_bandwidth_and_deadline(cases):
    c = cases(bw_limit_mbps=1.0, wave_pages=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    assert len(c.store.waves) == 7
    assert c.reader.snapshot()["get_bandwidth_waits"] > 0
    assert c.reader.ready_end(1, 1, 0, 7) == 7
    assert c.reader.commit_h2d(1, 1, 0, list(range(1, 8)))
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    late = cases(prefetch_timeout_s=0.01)
    late.seed()
    late.store.before_get = lambda: time.sleep(0.025)
    assert late.submit((3, 2))
    late.wait_get((3, 2))
    assert late.reader.ready_end(3, 2, 0, 7) == 0


def test_rank_nic_map_applies_to_zero_segment_configs(tmp_path, monkeypatch):
    values = {str(i): f"ionic_{7 - i}" for i in range(8)}
    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps(vars(MooncakeStoreConfig(global_segment_size=1952, device_name="ionic_0"))))
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(cfg))
    mapping = tmp_path / "rdma.json"
    mapping.write_text(json.dumps(values))
    for spec in [values, json.dumps(values), str(mapping)]:
        for i in range(8):
            config, _ = _load_store_config_and_settings(i, spec)
            assert config.global_segment_size == 0 and config.device_name == values[str(i)]
    monkeypatch.chdir(tmp_path)
    assert _load_store_config_and_settings(7, "ionic_0,ionic_1")[0].device_name == "ionic_0,ionic_1"
    monkeypatch.delenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH")
    monkeypatch.setenv("MOONCAKE_MASTER", "master:50051")
    monkeypatch.setenv("MOONCAKE_DEVICE_MAP", str(mapping))
    assert _load_store_config_and_settings(6)[0].device_name == "ionic_1"
    assert _load_store_config_and_settings(6, "ionic_0")[0].device_name == "ionic_0"
    with pytest.raises(ValueError):
        _load_store_config_and_settings(6, {"0": "ionic_0"})
    monkeypatch.delenv("MOONCAKE_DEVICE_MAP")
    monkeypatch.setenv("MOONCAKE_DEVICE", "ionic_3")
    assert _load_store_config_and_settings(6)[0].device_name == "ionic_3"


def test_pitched_dma_coalesces_adjacent_rows_with_blockfirst_pitch(cases):
    c = cases()
    c.seed()
    scatter = c.reader.scatter
    calls = []

    def memcpy2d(dst, dpitch, src, spitch, width, height, kind, stream):
        assert (kind, stream) == (1, 17)
        calls.append((dpitch, spitch, width, height))
        for row in range(height):
            ctypes.memmove(dst + row * dpitch, src + row * spitch, width)
        return 0

    scatter.stream = SimpleNamespace(cuda_stream=17)
    scatter.memcpy = memcpy2d
    packed = torch.stack([torch.tensor(list(v), dtype=torch.uint8) for v in c.store.data.values()])
    scatter._copy_ce(packed[:5], [3, 4, 5, 8, 9])
    assert calls == [(entry.width, c.target.size, entry.width, n) for n in (3, 2) for entry in c.target.entries]
    for index, row in enumerate([3, 4, 5, 8, 9]):
        for entry in c.target.entries:
            assert torch.equal(entry.buffer[row], packed[index, entry.offset : entry.offset + entry.width])


def test_partial_h2d_failure_reclaims_local_slot_after_event(cases):
    c = cases(host_slots=1)
    c.seed()
    k = (71, 1)
    assert c.submit(k, 1, 3)
    c.wait_get(k)
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)

    def fail_after_first_row(source, pages):
        c.target.entries[0].buffer[pages[0]].copy_(source[0, : c.target.entries[0].width])
        raise RuntimeError("injected after first copy")

    c.reader.scatter._copy_ce = fail_after_first_row
    assert c.reader.commit_h2d(*k, 1, [7, 8])
    until(lambda: c.reader.poll_h2d(*k) == "FAILED")
    assert c.reader.snapshot()["h2d_errors"] == 1
    assert not c.reader.cancel_and_poll_quiescent(*k)
    done.set()
    until(lambda: c.reader.cancel_and_poll_quiescent(*k))
    assert c.reader.snapshot()["active_h2d"] == 0
    assert c.reader.cancel_and_poll_quiescent(*k)
    assert c.submit((71, 2))


def test_hot_disable_keeps_committed_copy_and_positive_wait_budget(cases):
    c = cases(wait_budget_s=1)
    c.seed()
    release = threading.Event()
    c.store.before_get = lambda: release.wait(2)
    key = (19, 1)
    assert c.submit(key, 1, 2)
    timer = threading.Timer(0.01, release.set)
    timer.start()
    try:
        assert c.reader.ready_end(*key, 1, 2) == 2
    finally:
        timer.join()
    assert c.reader.commit_h2d(*key, 1, [5])
    c.reader.set_enabled(False)
    assert not c.submit((19, 2))
    until(lambda: c.reader.poll_h2d(*key) == "READY")
    c.reader.finish(*key, None)
    assert c.reader.snapshot()["active_h2d"] == 0
    c.reader.set_enabled(True)
    assert c.submit((19, 2))


def test_stuck_copy_fails_but_timeout_cannot_prove_drain(cases):
    c = cases(h2d_timeout_s=0, host_slots=1)
    c.seed()
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    assert c.submit((1, 1), 0, 1)
    c.wait_get((1, 1))
    assert c.reader.commit_h2d(1, 1, 0, [1])
    assert c.reader.poll_h2d(1, 1) == "FAILED"
    assert not c.reader.cancel_and_poll_quiescent(1, 1)
    assert not c.submit((2, 1))
    done.set()
    until(lambda: c.reader.cancel_and_poll_quiescent(1, 1))
    assert c.reader.snapshot()["h2d_timeouts"] == 1


def test_raw_fallback_preserves_tenant_salt(cases):
    c = cases(compatible_namespaces=(None,))
    raw_scoped = SequenceMeta(c.tokens, PAGE, cache_namespace(None, "model", "tenant")).block_hashes
    c.store.data[build_key(raw_scoped[0], PoolKind.KV)] = bytes(c.source.size)
    for attempt, salt, expected in ((1, "tenant", 1), (2, "other", 0)):
        assert c.reader.submit_prefetch(8, attempt, c.tokens, 0, 1, extra_key="model", cache_salt=salt)
        c.wait_get((8, attempt))
        assert c.reader.ready_end(8, attempt, 0, 1) == expected
        assert c.reader.cancel_and_poll_quiescent(8, attempt)


def test_page_entries_match_prefill_connectors_registered_rows(cases):
    from test_dsv41_layer_groups import _connector_for_resolve

    c = cases()
    connector = _connector_for_resolve(swa_multi_group=0)
    c.src.compression_ratios = [1] * 40
    for p in c.src.kv_pools.values():
        p.get_bytes_per_token = lambda: 3
    connector._resolve_kv_buffers(c.src)
    registered = [
        (g["ratio"], layer, g["name"], raw.data_ptr(), raw[0].nbytes)
        for g in connector._dsv4_layer_groups
        for layer, raw in zip(g["layer_ids"], g["buffers"], strict=True)
    ]
    assert registered == [(e.ratio, e.source_layer_id, e.component, e.base, e.width) for e in c.source.entries]


@pytest.mark.parametrize("prefix", [0, 3])
def test_repeated_cold_or_partial_misses_keep_breaker_closed(cases, prefix):
    c = cases(failure_threshold=2, window_size=2)
    keys = c.seed()
    del c.store.data[keys[prefix]]
    for i in range(5):
        assert c.submit((3, i))
        c.wait_get((3, i))
        assert c.reader.ready_end(3, i, 0, 7) == prefix
        c.reader.cancel_prefetch(3, i)
    stats = c.reader.snapshot()
    assert stats["store_partial_hits" if prefix else "store_misses"] == 5
    assert stats["breaker_trips"] == stats["store_errors"] == 0


def test_store_failure_preserves_preceding_wave_and_breaks_only_new_attempts(cases):
    c = cases(failure_threshold=1)
    c.seed()

    def fail_second_wave():
        if len(c.store.waves) == 2:
            raise TimeoutError("SDK timeout")

    c.store.before_get = fail_second_wave
    assert c.submit((5, 1))
    c.wait_get((5, 1))
    assert not c.submit((5, 2))
    assert c.reader.ready_end(5, 1, 0, 7) == 2
    assert c.reader.commit_h2d(5, 1, 0, [2, 3])
    until(lambda: c.reader.poll_h2d(5, 1) == "READY")
    c.reader.finish(5, 1, None)


@pytest.mark.parametrize("failure", ["scatter", "wave", "timeout"])
def test_repeated_copy_failures_trip_breaker_despite_healthy_gets(cases, failure):
    c = cases(failure_threshold=2, wave_pages=1)
    c.seed()
    events = c.reader.scatter.events
    if failure == "scatter":

        def fail(src, dst):
            raise RuntimeError("CE failed")

        c.reader.scatter._copy_ce = fail
    elif failure == "wave":
        c.reader._admit_copy_wave = lambda job, n: next(waves)
    for i in range(2):
        key = (6, i)
        assert c.submit(key, 0, 2)
        c.wait_get(key)
        slot = c.reader.attempts[key].slot
        waves = iter([True, False])
        done = threading.Event()
        if failure == "timeout":
            events[slot] = SimpleNamespace(query=done.is_set)
        assert c.reader.commit_h2d(*key, 0, [4, 5])
        c.reader.copy_worker.submit(lambda: None).result(timeout=3)
        if failure == "timeout":
            c.reader.attempts[key].h2d_deadline = time.monotonic()
        if failure == "wave":
            assert (c.target.entries[0].buffer[5] == 0xCC).all()
        assert c.reader.poll_h2d(*key) == c.reader.poll_h2d(*key) == "FAILED"
        assert c.reader.attempts[key].copy_failed
        done.set()
        assert c.reader.cancel_and_poll_quiescent(*key)
    stats = c.reader.snapshot()
    assert stats["h2d_errors"] + stats["h2d_timeouts"] == 2
    assert stats["breaker_trips"] == 1 and not c.submit((6, 2))


@pytest.mark.parametrize("cancel", [True, False])
def test_bandwidth_wait_obeys_deadline_and_cancel(cases, cancel):
    c = cases(wave_pages=1, bw_limit_mbps=1e-6, prefetch_timeout_s=30 if cancel else 0.05)
    c.seed()
    assert c.submit((8, 1))
    until(lambda: c.reader.snapshot().get("get_bandwidth_waits", 0))
    if cancel:
        c.reader.cancel_prefetch(8, 1)
        until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    else:
        c.wait_get((8, 1))
        assert c.reader.ready_end(8, 1, 0, 7) == 1
    assert c.reader.snapshot()["store_errors"] == int(not cancel)
    assert len(c.store.waves) == 1


def test_local_reaping_releases_live_flock_without_remote_ack(cases):
    c = cases(host_slots=1, pod_max_inflight=1)
    c.seed()
    peer = cases(host_slots=1, pod_max_inflight=1)
    peer.seed()
    done = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=done.is_set)
    for owner in (c, peer):
        assert owner.submit((1, 1), 0, 1)
        owner.wait_get((1, 1))
    assert c.reader.commit_h2d(1, 1, 0, [1])
    c.reader.copy_worker.submit(lambda: None).result(timeout=3)
    assert not c.reader.cancel_and_poll_quiescent(1, 1)
    c.reader.quarantine(1)
    assert not peer.reader.commit_h2d(1, 1, 0, [2])
    done.set()
    c.reader.poll_local_resources()
    assert c.reader.snapshot()["active_attempts"] == c.reader.snapshot()["active_h2d"] == 0
    assert c.reader.free == [0]
    assert peer.reader.commit_h2d(1, 1, 0, [2])


def test_wedged_sdk_timeout_and_bounded_close_hold_arena(cases):
    c = cases(host_slots=1, prefetch_timeout_s=2, failure_threshold=1)
    release = threading.Event()
    c.store.before_get = lambda: release.wait()
    try:
        assert c.submit((1, 1))
        until(lambda: bool(c.store.waves))
        c.reader.attempts[1, 1].deadline = time.monotonic()
        c.reader.poll_local_resources()
        assert c.reader.snapshot()["breaker_trips"] == 1
        c.reader.cancel_prefetch(1, 1)
        closed = threading.Event()
        threading.Thread(target=lambda: (c.reader.close(), closed.set())).start()
        assert closed.wait(2)
        assert c.store.registered is not None
    finally:
        release.set()
    until(lambda: c.store.registered is None)
    assert c.reader.snapshot()["store_errors"] == 1


def test_wave_size_cannot_exceed_host_slot(cases):
    with pytest.raises(ValueError, match="wave_pages"):
        cases(wave_pages=8)


def test_checkpoint_replacement_rotates_full_and_draft_keys(tmp_path, monkeypatch):
    import os
    from test_sglang_draft_cache import mla, plan

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "memo"))
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"flash"}')
    weights = path / "part.safetensors"
    weights.write_bytes(b"version a")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": weights.name}}))
    args = SimpleNamespace(model_path=str(path), revision="constant")
    target = pool(False)

    def fingerprints():
        return (
            try_compute_full_cache_namespace(target, "fp8_e4m3", args),
            plan(mla(2), mla(1), vars(args)).fingerprint,
            plan(mla(2), mla(1), {"speculative_draft_model_path": str(path)}).fingerprint,
        )

    before = fingerprints()
    assert before == fingerprints()
    stamp = weights.stat()
    weights.write_bytes(b"version b")
    os.utime(weights, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert all(a != b for a, b in zip(before, fingerprints(), strict=True))
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "release-A")
    first, *unused = fingerprints()
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "release-B")
    assert first != fingerprints()[0]


def test_canonical_model_id_preserves_weight_generation_across_mounts(tmp_path, monkeypatch):
    from flexkv.integration.sglang import direct_l3_publisher as publisher
    from flexkv.integration.sglang.connector import FlexKVConnector
    from test_sglang_draft_cache import mla, plan

    monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_REVISION", raising=False)
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "flash-prod")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "memo"))
    paths = [tmp_path / "prefill", tmp_path / "decode"]
    for path in paths:
        path.mkdir()
        (path / "part.safetensors").write_bytes(b"weights A")
    prefill, decode = pool(True), pool(False)

    def identities(path):
        args = SimpleNamespace(model_path=str(path), kv_cache_dtype="fp8_e4m3")
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector.cache_format_namespace = None
        connector._is_dsv4 = True
        connector._dsv4_layer_groups = [object()]
        connector._swa_kv_pool = None
        connector.page_size = PAGE
        connector._maybe_bind_dsv4_full_only_namespace(prefill, args, args)
        namespace = try_compute_full_cache_namespace(decode, args.kv_cache_dtype, args)
        assert namespace == connector.cache_format_namespace
        assert namespace == publisher.try_compute_full_cache_namespace(decode, args.kv_cache_dtype, args)
        fp = publisher.full_layout_fingerprint(
            publisher.build_dsv4_full_groups(decode), args.kv_cache_dtype, model_path=args.model_path
        )
        assert namespace.startswith(publisher.full_cache_format_namespace(fp) + ":weights:")
        return namespace, plan(mla(2), mla(1), vars(args)).fingerprint

    original = identities(paths[0])
    assert original == identities(paths[1])
    (paths[1] / "part.safetensors").write_bytes(b"weights B")
    assert all(a != b for a, b in zip(original, identities(paths[1]), strict=True))


def test_weight_fingerprint_hashes_all_medium_shard_bytes(tmp_path):
    from flexkv.integration.sglang.weights_identity import _sha256

    shard = tmp_path / "part.bin"
    with shard.open("wb") as output:
        output.truncate(32 << 20)
    before = _sha256(shard)
    with shard.open("r+b") as output:
        output.seek(16 << 20)
        output.write(b"x")
    assert _sha256(shard) != before


def test_large_safetensors_hashes_header_outside_sample_windows(tmp_path):
    from flexkv.integration.sglang.weights_identity import _sha256

    shard = tmp_path / "part.safetensors"
    header_len = 4 << 20
    with shard.open("wb") as output:
        output.write(header_len.to_bytes(8, "little"))
        output.write(b'{"__metadata__":{"revision":"a"}}'.ljust(header_len, b" "))
        output.truncate(80 << 20)
    before = _sha256(shard)
    with shard.open("r+b") as output:
        output.seek(3 << 19)
        output.write(b"\t")
    assert _sha256(shard) != before


def test_weight_fingerprint_ignores_memo_from_old_sampling_scheme(tmp_path, monkeypatch):
    import hashlib
    import os

    from flexkv.integration.sglang.weights_identity import _sha256, _shard_digest

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    shard = tmp_path / "part.bin"
    shard.write_bytes(b"weights")
    stat = shard.stat()
    memo_dir = tmp_path / "flexkv/weight-digests"
    memo_dir.mkdir(parents=True)
    memo = memo_dir / hashlib.sha256(os.fsencode(shard)).hexdigest()
    old_signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    memo.write_text(json.dumps([old_signature, "0" * 64]))
    assert _shard_digest(shard) == _sha256(shard)


@pytest.mark.parametrize("native", [True, False])
def test_ce_self_test_uses_pitched_scratch_and_untimed_event(monkeypatch, native):
    from unittest.mock import Mock
    from flexkv.integration.sglang import dsv41_decode_l3_scatter as scatter
    from contextlib import nullcontext

    stream = Mock(cuda_stream=17)
    events = []

    def event(**kwargs):
        assert not kwargs.get("enable_timing", False)
        result = Mock()
        events.append(result)
        return result

    def pitched(dst, dpitch, src, spitch, width, height, kind, handle):
        assert (dpitch, spitch, width, height, kind, handle) == (4, 8, 4, 2, 1, 17)
        for i in range(height):
            ctypes.memmove(dst + i * dpitch, src + i * spitch, width)
        return 0

    memcpy = Mock(side_effect=pitched)
    monkeypatch.setattr(scatter, "_memcpy2d", lambda: memcpy if native else None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    factory = Mock(return_value=stream)
    monkeypatch.setattr(torch.cuda, "stream_priority_range", lambda: (2, -1), raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    monkeypatch.setattr(torch.cuda, "Event", event)
    arange, empty = torch.arange, torch.empty
    monkeypatch.setattr(torch, "arange", lambda n, dtype, pin_memory: arange(n, dtype=dtype))
    monkeypatch.setattr(torch, "empty", lambda shape, dtype, device: empty(shape, dtype=dtype))
    device = torch.device("cuda:0")
    layout = SimpleNamespace(buffers=[SimpleNamespace(device=device)])
    engine = scatter.PageScatter(layout, "ce", 2, 1, 2)
    factory.assert_called_once_with(device=device, priority=2)
    assert engine.copy_method == ("ce_memcpy2d" if native else "ce_torch_copy")
    assert memcpy.call_count == int(native)
    for gate in events:
        gate.record.assert_called_once_with(stream)
    stream.synchronize.assert_called_once()


def test_legacy_alias_cannot_read_old_generation(cases, tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_MODEL_WEIGHTS_DIGEST", "new-generation")
    c = cases(compatible_namespaces=("legacy-layout", None))
    primary = c.seed()
    c.store.data.clear()
    c.seed("legacy-layout")
    assert c.submit((2, 1), 0, 1)
    c.wait_get((2, 1))
    assert c.reader.ready_end(2, 1, 0, 1) == 0
    c.reader.cancel_prefetch(2, 1)
    qualified = "legacy-layout:weights:" + c.ns.split(":weights:")[1]
    c.seed(qualified)
    assert c.submit((2, 2), 0, 1)
    c.wait_get((2, 2))
    assert c.reader.ready_end(2, 2, 0, 1) == 1
    assert primary[0] not in c.store.data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm Triton")
def test_native_scatter_masks_each_components_capacity():
    from flexkv.integration.sglang.dsv41_decode_l3_scatter import PageScatter

    a = torch.zeros((2, 8), dtype=torch.uint8, device="cuda")
    b = torch.zeros((4, 8), dtype=torch.uint8, device="cuda")
    layout = PageLayout([{"buffers": [a, b]}])
    scatter = PageScatter(layout, "triton", 1, 1, 1)
    with scatter.context():
        scatter._scatter_wave(torch.full_like(scatter.stage, 37), scatter.rows.fill_(2))
    scatter.stream.synchronize()
    assert a.count_nonzero() == 0 and b[2].eq(37).all()


def test_wait_budget_expires_across_nonblocking_scheduler_ticks(cases):
    c = cases(wait_budget_s=0.025)
    release = threading.Event()
    c.store.before_get = lambda: release.wait(2)
    try:
        assert c.submit((4, 1))
        assert c.reader.should_wait_for_prefetch(4, 1)
        until(lambda: not c.reader.should_wait_for_prefetch(4, 1))
        assert not c.reader.attempts[4, 1].get_done
        assert c.reader.ready_end(4, 1, 0, 7, wait_budget_s=0) == 0
    finally:
        release.set()


def test_mounted_checkout_can_load_only_native_extension_from_wheel(tmp_path):
    import os
    import shlex
    import shutil
    import sysconfig
    from pathlib import Path

    # Model an unbuilt checkout even when the test host itself has a local c_ext.
    source = tmp_path / "checkout"
    (source / "flexkv").mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "flexkv/__init__.py", source / "flexkv/__init__.py")
    dist = tmp_path / "flexkv-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: flexkv\nVersion: 1.0\n")
    package = tmp_path / "flexkv"
    package.mkdir()
    (package / "__init__.py").write_text('raise AssertionError("stale wheel Python loaded")')
    c_file = tmp_path / "stub.c"
    c_file.write_text(
        "#include <Python.h>\n"
        'static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "c_ext", NULL, -1, NULL};\n'
        "PyMODINIT_FUNC PyInit_c_ext(void) { return PyModule_Create(&module); }\n"
    )
    binary = package / ("c_ext" + sysconfig.get_config_var("EXT_SUFFIX"))
    linker = shlex.split(sysconfig.get_config_var("LDSHARED") or "")
    include = Path(sysconfig.get_path("include"))
    if not linker or not shutil.which(linker[0]) or not (include / "Python.h").is_file():
        pytest.skip("Python extension compiler unavailable")
    subprocess.run([*linker, "-fPIC", "-I", str(include), str(c_file), "-o", str(binary)], check=True)
    env = dict(os.environ, FLEXKV_ROOT=str(source), PYTHONPATH=os.pathsep.join(map(str, (source, tmp_path))))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import flexkv, sys; from pathlib import Path; from flexkv import c_ext; "
            "assert Path(flexkv.__file__).resolve().parent.parent == Path(sys.argv[1]); "
            "assert Path(c_ext.__file__) == Path(sys.argv[2]); "
            "assert sys.modules['flexkv.c_ext'] is c_ext",
            str(source),
            str(binary),
        ],
        cwd=source,
        env=env,
        check=True,
    )


@pytest.mark.parametrize("limit_mbps", [0.0, 0.5])
def test_130k_tokens_adopt_all_507_pages_across_32_waves(tmp_path, limit_mbps):
    tokens = np.arange(130_000, dtype=np.int64)
    pages = len(tokens) // PAGE
    store = MemoryStore()
    ns = "sglang-full-cache-v1:test"
    width = 128
    dest = torch.zeros((pages + 1, width), dtype=torch.uint8)
    layout = PageLayout([{"buffers": [dest]}])
    settings = PullSettings(slot_bytes=pages * width, pod_lock_dir=str(tmp_path), bw_limit_mbps=limit_mbps)
    hashes = SequenceMeta(tokens, PAGE, cache_namespace(ns)).block_hashes
    for i, h in enumerate(hashes):
        store.data[build_key(h, PoolKind.KV)] = bytes([i % 251]) * width
    reader = DecodeL3Reader(layout, ns, store._config, settings, client_factory=lambda _: store)
    try:
        assert reader.submit_prefetch(1, 1, tokens, 0, pages)
        until(lambda: reader.attempts[1, 1].get_done)
        assert len(store.waves) == 32 and reader.ready_end(1, 1, 0, pages) == 507
        assert reader.commit_h2d(1, 1, 0, list(range(1, pages + 1)))
        until(lambda: reader.poll_h2d(1, 1) == "READY")
        reader.finish(1, 1, None)
        assert dest[1:, 0].tolist() == [i % 251 for i in range(pages)]
        assert reader.snapshot()["adopted_pages"] == 507
    finally:
        reader.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm Triton")
def test_native_gather_scatter_offsets_cross_signed_32_bit_boundary():
    from flexkv.integration.sglang.dsv41_decode_l3_kernels import _gather_rows, _scatter_rows

    stride = 1 << 30
    if torch.cuda.mem_get_info()[0] < 3 << 30:
        pytest.skip("requires 3 GiB free for the 2 GiB addressing boundary")
    # Three one-byte rows at offsets 0, 2^30 and 2^31. The rest is never touched.
    stage = torch.empty(2 * stride + 1, dtype=torch.uint8, device="cuda")
    buf = torch.tensor([[0], [19], [37], [71]], dtype=torch.uint8, device="cuda")
    layout = PageLayout([{"buffers": [buf]}])
    rows = torch.arange(1, 4, device="cuda", dtype=torch.int64)
    _gather_rows[(1, 3)](rows, layout.ptrs, layout.capacities, layout.tile_map, stage, rows, 4, stride, 1, False)
    assert stage[::stride].tolist() == [19, 37, 71]
    buf.zero_()
    _scatter_rows[(1, 3)](rows, layout.ptrs, layout.capacities, layout.tile_map, stage, stride, 1)
    assert buf.flatten().tolist() == [0, 19, 37, 71]


def test_finished_h2d_releases_gpu_even_with_outstanding_host_get(cases):
    c = cases(host_slots=1, pod_max_inflight=1)
    release = threading.Event()
    second = threading.Event()

    def slow_wave():
        if len(c.store.waves) == 2:
            second.set()
            release.wait()

    c.store.before_get = slow_wave
    c.seed()
    try:
        assert c.submit((4, 7))
        assert second.wait(3)
        assert c.reader.commit_h2d(4, 7, 0, [1, 2])
        until(lambda: c.reader.poll_h2d(4, 7) == "READY")
        assert c.reader.cancel_and_poll_quiescent(4, 7, gpu_only=True)
        assert not c.reader.cancel_and_poll_quiescent(4, 7)
        assert not c.reader.has_free_slot_and_accepting()
    finally:
        release.set()
    until(c.reader.has_free_slot_and_accepting)
    assert c.reader.snapshot()["active_h2d"] == 0


def test_decoupled_get_wave_pages_and_full_prefix_wait_budget(cases):
    c = cases(wave_pages=2, get_wave_pages=4, wait_budget_s=0.5)
    c.seed()
    wave1_done, release_wave2 = threading.Event(), threading.Event()

    def gate_second_wave():
        if len(c.store.waves) == 2:
            wave1_done.set()
            assert release_wave2.wait(3)

    c.store.before_get = gate_second_wave
    try:
        assert c.submit((9, 1))
        assert wave1_done.wait(2)
        until(lambda: c.reader.attempts[9, 1].ready == 4)
        # Wave 1 is staged (ready=4 > start=0), but wave 2 (pages 4..7) is still
        # in flight within wait_budget_s: scheduler ticks must keep waiting for get_done.
        assert c.reader.should_wait_for_prefetch(9, 1)
    finally:
        release_wave2.set()
    until(lambda: not c.reader.should_wait_for_prefetch(9, 1))
    assert c.reader.attempts[9, 1].get_done
    assert [len(w) for w in c.store.waves] == [4, 3]
    assert c.reader.ready_end(9, 1, 0, 7, wait_budget_s=0) == 7
    assert c.reader.commit_h2d(9, 1, 0, list(range(1, 8)))
    until(lambda: c.reader.poll_h2d(9, 1) == "READY")
    c.reader.finish(9, 1, None)
    snap = c.reader.snapshot()
    assert snap["adopted_pages"] == 7
    assert snap["get_wave_pages"] == 4 and snap["h2d_wave_pages"] == 2


def image_request(tokens, *images):
    ids = array("q", tokens)
    items = []
    for pad, offsets in images:
        items.append(SimpleNamespace(modality="IMAGE", pad_value=pad, offsets=offsets))
        for start, end in offsets:
            ids[start : end + 1] = array("q", [pad]) * (end - start + 1)
    return SimpleNamespace(origin_input_ids=ids, multimodal_inputs=SimpleNamespace(mm_items=items))


@pytest.mark.parametrize("cap,expected", [(None, 14), (-1, 0), (3, 1), (10, 4), (100, 14)])
def test_multimodal_inclusive_spans_and_prefix_cap(cap, expected):
    req = image_request(range(32), (MM_PAD_MAX_VALUE, [(25, 27), (8, 16)]), (MM_PAD_SHIFT_VALUE, [(2, 3)]))
    req.multimodal_inputs.mm_items[0].modality = SimpleNamespace(name="IMAGE")
    assert inspect_multimodal_l3_request(req, max_token_len=cap) == (True, expected, 14)
    assert is_multimodal_l3_compatible(req)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("modality", "AUDIO"),
        ("modality", SimpleNamespace(name="VIDEO")),
        ("modality", None),
        ("pad_value", None),
        ("pad_value", True),
        ("pad_value", 1e6),
        ("pad_value", MM_PAD_SHIFT_VALUE - 1),
        ("pad_value", MM_PAD_MAX_VALUE + 1),
        ("offsets", []),
        ("offsets", object()),
        ("offsets", [None]),
        ("offsets", [(1,)]),
        ("offsets", [(True, 2)]),
        ("offsets", [(0, 2.0)]),
        ("offsets", [(4, 2)]),
        ("offsets", [(-1, 2)]),
        ("offsets", [(2, 16)]),
        ("offsets", [(2, 4), (4, 6)]),
    ],
)
def test_invalid_image_item_is_ineligible(attribute, value):
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    setattr(req.multimodal_inputs.mm_items[0], attribute, value)
    assert inspect_multimodal_l3_request(req) == (False, 0, 0)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("multimodal_inputs", object()),
        ("multimodal_inputs", SimpleNamespace(mm_items=object())),
        ("multimodal_inputs", SimpleNamespace(mm_items=[None])),
        ("mm_features", [object()]),
        ("mm_features", torch.zeros(2)),
        ("origin_input_ids", None),
        ("origin_input_ids", array("q")),
    ],
)
def test_invalid_mm_envelope(attribute, value):
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    setattr(req, attribute, value)
    assert not is_multimodal_l3_compatible(req)


@pytest.mark.parametrize("bad_position", [6, 7, 9])
def test_validate_entire_pad_even_beyond_candidate(bad_position):
    req = image_request(range(12), (MM_PAD_SHIFT_VALUE, [(6, 9)]))
    req.origin_input_ids[bad_position] = 4
    assert inspect_multimodal_l3_request(req, max_token_len=3) == (False, 0, 0)


def test_empty_mm_and_mrope():
    req = SimpleNamespace(mm_features=torch.empty(0))
    assert inspect_multimodal_l3_request(req) == (True, 0, 0)
    req.multimodal_inputs = SimpleNamespace(mm_items=())
    assert inspect_multimodal_l3_request(req) == (True, 0, 0)
    for attr in ("mrope_positions", "mrope_position_delta"):
        setattr(req.multimodal_inputs, attr, torch.tensor(0))
        assert not is_multimodal_l3_compatible(req)
        delattr(req.multimodal_inputs, attr)


def test_session_mm_compatibility_is_rechecked_after_in_place_merge():
    req = image_request(range(16), (MM_PAD_SHIFT_VALUE, [(2, 6)]))
    req.session = object()
    compatible = DecodeL3Writer._is_multimodal_compatible
    assert compatible(req)
    items = req.multimodal_inputs.mm_items
    new_item = SimpleNamespace(modality="IMAGE", pad_value=MM_PAD_MAX_VALUE, offsets=[(10, 11)])
    items.append(new_item)
    assert not compatible(req)
    req.origin_input_ids[10:12] = array("q", [new_item.pad_value]) * 2
    new_item.offsets[0] = (10, 10)
    assert compatible(req)
    new_item.pad_value = MM_PAD_SHIFT_VALUE
    assert not compatible(req)


@pytest.mark.parametrize("session", [None, object()])
def test_writer_hashes_prompt_snapshot_without_locking_request_array(session, monkeypatch):
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    prompt = array("q", range(PAGE + 3))
    expected = np.array(prompt[:PAGE], dtype=np.int64, copy=True)
    req = SimpleNamespace(
        session=session,
        origin_input_ids=prompt,
        output_ids=array("q", range(PAGE - 2)),
        owned_kv_len=lambda: 2 * PAGE,
        skip_radix_cache_insert=False,
        finished_len=None,
        input_embeds=None,
        beam_group=None,
        kv_rotation_base=0,
        kv=SimpleNamespace(req_pool_idx=0),
        extra_key=None,
        cache_salt=None,
    )
    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.enabled, writer.backfill_prompt = True, False
    writer.cache_format_namespace = "writer-seed"
    writer._emit_range = Mock()
    writer.checkpoint(req)
    writer._emit_range.assert_called_once()
    state = req._decode_l3_prefix
    assert state.prompt_seed_len == PAGE
    oracle = namespace_hasher(state.namespace)
    gen_hashes(expected, PAGE, oracle)
    if session is not None:
        del prompt[PAGE - 4 :]
        prompt.extend([-1] * 7)
    real_gen_hashes = writer_module.gen_hashes

    def checked_gen_hashes(tokens, page_size, hasher):
        assert state.prompt_seed_src is None
        del prompt[len(prompt) - 2 :]
        prompt.extend([1, 2, 3, 4])
        return real_gen_hashes(tokens, page_size, hasher)

    monkeypatch.setattr(writer_module, "gen_hashes", checked_gen_hashes)
    assert writer._ensure_hasher(state).digest() == oracle.digest()
    assert state.prompt_seed_len == 0


@pytest.mark.parametrize("backfill", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_image_prefill_reader_writer_keys_and_full_payload(
    cases, monkeypatch, backfill, canonical, mooncake_sdk, cpu_writer
):
    from flexkv.common.hash_utils import gen_hashes
    from flexkv.integration.sglang import decode_l3_writer as writer_module
    from flexkv.integration.sglang import direct_l3_publisher as publisher
    from flexkv.integration.sglang.connector import FlexKVConnector

    if canonical:
        monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "flash-release")
        monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", "immutable-v1")
        monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)
    args = SimpleNamespace(model_path="prefill/flash" if canonical else "flash", revision=None if canonical else "v1")
    decode_args = SimpleNamespace(**vars(args))
    if canonical:
        decode_args.model_path = "decode/flash"
    c = cases(args=args, reader_args=decode_args)
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.cache_format_namespace = None
    connector._is_dsv4, connector._dsv4_layer_groups, connector._swa_kv_pool = True, [object()], None
    connector.page_size = PAGE
    config = SimpleNamespace(kv_cache_dtype="fp8_e4m3")
    connector._maybe_bind_dsv4_full_only_namespace(c.src, config, args)
    publisher_ns = publisher.try_compute_full_cache_namespace(c.src, "fp8_e4m3", args)
    reader_ns = try_compute_full_cache_namespace(c.dst, "fp8_e4m3", decode_args)
    identity_writer = cpu_writer(**vars(decode_args))
    try:
        writer_ns = identity_writer.cache_format_namespace
    finally:
        identity_writer.close()
    assert connector.cache_format_namespace == publisher_ns == reader_ns == writer_ns == c.reader.namespace
    prompt = 5 * PAGE
    req = image_request(c.tokens[:prompt], (MM_PAD_SHIFT_VALUE, [(250, 270)]), (MM_PAD_MAX_VALUE, [(911, 1200)]))
    c.tokens[:prompt] = req.origin_input_ids
    keys = c.seed(connector.cache_format_namespace)
    publisher_hasher = publisher.DirectL3Publisher.make_hasher(cache_namespace(publisher_ns, "model", "tenant"))
    publisher_hashes = gen_hashes(c.tokens, PAGE, publisher_hasher)
    assert keys == [build_key(h, PoolKind.KV) for h in publisher_hashes]
    reference = c.store.data.copy()
    assert c.reader.submit_prefetch(
        5, 1, req.origin_input_ids, 0, 5, extra_key="model", cache_salt="tenant", mm_candidate_tokens=311
    )
    c.wait_get((5, 1))
    assert c.reader.commit_h2d(5, 1, 0, [1, 2, 3, 4, 5])
    until(lambda: c.reader.poll_h2d(5, 1) == "READY")
    c.reader.finish(5, 1, None)
    assert c.reader.snapshot()["mm_prefetch_attempts"] == 1
    # Supply reference KV for two newly generated pages after the restored prompt.
    for src, dst in zip(c.source.buffers, c.target.buffers, strict=True):
        dst[6:8] = src[[7, 4]]
    c.store.data = {} if backfill else {k: reference[k] for k in keys[:5]}

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.backfill_prompt, writer.export_swa = backfill, False
    writer.cache_format_namespace, writer.client = writer_ns, c.store
    writer.full, writer.swa = c.target, None
    writer.lock, writer.stats, writer.free = threading.Lock(), Counter(), queue.Queue()
    writer.free.put(0)
    writer.host = torch.empty((1, 7 * c.target.size), dtype=torch.uint8)
    writer.valid = torch.ones((1, 1), dtype=torch.bool)
    writer.table = torch.arange(PAGE, 8 * PAGE).view(1, -1)
    writer.allocator = SimpleNamespace(translate_kv_indices_for_transfer=lambda rows: rows)

    def gather_and_publish(captures, *, copy_done):
        # Replace only the GPU stream/DMA submission with synchronous CPU gather.
        (item,) = captures
        writer.full.gather(item.rows, writer.host[item.slot])
        writer._publish([Transfer(item.slot, item.prefix, item.tokens, item.count, False, None, time.monotonic())])

    writer._flush_staged_captures = gather_and_publish
    req.extra_key, req.cache_salt = "model", "tenant"
    req.skip_radix_cache_insert = False
    req.input_embeds = req.beam_group = req.kv_rotation_base = req.finished_len = None
    req.output_ids = array("q", range(prompt, prompt + PAGE + 1))
    req.owned_kv_len = lambda: prompt + len(req.output_ids) - 1
    req.kv = SimpleNamespace(req_pool_idx=0, swa_evicted_seqlen=0)
    validate = Mock(wraps=is_multimodal_l3_compatible)
    monkeypatch.setattr(writer_module, "is_multimodal_l3_compatible", validate)
    writer.checkpoint(req)
    for token in range(prompt + PAGE + 1, prompt + 2 * PAGE + 1):
        req.output_ids.append(token)
        writer.checkpoint(req)
    assert c.store.data == reference
    assert writer.stats["full_pages"] == (7 if backfill else 2)
    assert writer.stats["mm_requests_recorded"] == 1
    validate.assert_called_once_with(req)
    req.origin_input_ids = req.origin_input_ids[:]
    req.origin_input_ids[251] = 0
    assert not writer._is_multimodal_compatible(req)
    assert validate.call_count == 2


@pytest.mark.parametrize(
    "name,bad",
    [
        ("cost_model", 1),
        ("min_pull_pages", 0),
        ("min_commit_pages", float("inf")),
        ("probe_wave_pages", 1.5),
        ("slot_reserve_pages", True),
        ("cold_hit_threshold", -0.1),
        ("cold_hit_threshold", 1.01),
        ("cold_hit_threshold", float("nan")),
        ("pd_rdma_bw_mbps", 0),
        ("pd_rdma_bw_mbps", 1e-320),
        ("pd_rdma_bw_mbps", float("inf")),
        ("min_net_gain_ms", float("nan")),
        ("min_net_gain_ms", float("inf")),
        ("min_net_gain_ms", -0.1),
        ("max_decode_load", 0),
        ("max_decode_load", 1.01),
        ("max_decode_load", float("nan")),
    ],
)
def test_invalid_cost_settings(name, bad):
    with pytest.raises(ValueError):
        PullSettings(**{name: bad})


def test_cost_admission_rules_and_probe_floor():
    settings = PullSettings(cost_model=True)
    model = DecodeL3CostModel(settings, slot_pages=64)
    args = dict(candidate_pages=32, page_bytes=2_000_000, free_slots=2, total_slots=2, active_h2d=0, max_inflight=1)
    assert DecodeL3CostModel(PullSettings(), 1).evaluate_admission(**(args | {"candidate_pages": 1})) == (True, None)

    def evaluate(**overrides):
        return model.evaluate_admission(**(args | overrides))

    assert evaluate(candidate_pages=3) == (False, "skip_cost_min_pages")
    assert evaluate(free_slots=1) == (False, "skip_cost_slot_reserve")
    assert evaluate(free_slots=1, candidate_pages=64) == (True, None)
    assert evaluate(free_slots=1, mm_candidate_tokens=4 * PAGE - 1) == (False, "skip_cost_slot_reserve")
    assert evaluate(free_slots=1, mm_candidate_tokens=4 * PAGE) == (True, None)
    assert evaluate(decode_load=0.9, active_h2d=1) == (False, "skip_cost_tpot_pressure")
    assert evaluate(page_bytes=32, mm_candidate_tokens=32 * PAGE) == (False, "skip_cost_low_roi")
    model.ewma_hit_rate = 0.0
    assert evaluate() == (True, None)


def test_cost_model_calibration():
    model = DecodeL3CostModel(PullSettings(cost_model=True), 128)
    model.observe_attempt_result(0, 64)
    model.observe_store_wave(32_000_000, 4, 4, 0.002)
    store_bw = 8000 * 0.8 + 0.2 * (32_000_000 / (0.0012 * 1e6))
    assert model.ewma_store_mbps == pytest.approx(store_bw)
    assert model.ewma_store_rpc_ms == pytest.approx(0.8 * 0.8 + 0.2 * 0.05)
    assert model.zero_hit_streak == 0
    model.observe_h2d_copy(32_000_000, 1)
    assert model.ewma_h2d_mbps == 25600
    model.observe_attempt_result(2, 4)
    assert model.ewma_hit_rate == pytest.approx(0.65 * 0.75**2 + 0.25 * 0.5)
    model.observe_store_wave(1, 0, 1, 1e6)
    assert model.ewma_store_rpc_ms == 50 and model.ewma_store_mbps == pytest.approx(store_bw)
    model.observe_h2d_copy(32_000_000, 1e-6)
    assert model.ewma_h2d_mbps == 200000


def test_pod_pressure_rejects_before_get_and_preserves_last_slot_for_large_prefix(cases, monkeypatch):
    c = cases(cost_model=True, pod_max_inflight=2, pd_rdma_bw_mbps=1)
    c.seed()
    get = Mock(wraps=c.store.batch_get)
    monkeypatch.setattr(c.store, "batch_get", get)
    first, last = c.reader.pod_paths
    with last.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert not c.submit((1, 1), end=4)
        with first.open("a") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not c.submit((1, 2))
        get.assert_not_called()
        stats = c.reader.snapshot()
        assert stats["skip_cost_pod_pressure"] == 2
        assert stats["prefetched_bytes"] == stats["prefetch_attempts"] == stats["active_attempts"] == 0
        assert len(c.reader.free) == c.reader.settings.host_slots
        assert c.submit((1, 3))
        c.wait_get((1, 3))
        assert c.reader.ready_end(1, 3, 0, 7) == 7
        assert c.reader.commit_h2d(1, 3, 0, list(range(1, 8)))
    assert c.reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 0


def test_adoption_feedback_tightens_admission_and_recovers():
    model = DecodeL3CostModel(PullSettings(cost_model=True), slot_pages=1024)

    def admit(pages, **hints):
        return model.evaluate_admission(pages, 417_920, 3, 4, 1, 2, **hints)

    assert model.snapshot()["ewma_adoption_rate"] == 0.9
    assert admit(8) == (True, None)
    model.observe_adoption(0, 8)
    assert model.snapshot()["ewma_adoption_rate"] == pytest.approx(0.72)
    assert admit(8) == (False, "skip_cost_low_roi")
    assert admit(384, decode_load=0.9, pod_busy=7, pod_max_inflight=8) == (True, None)
    before = model.snapshot()
    model.observe_adoption(0, 0)
    assert model.snapshot() == before
    for _ in range(8):
        model.observe_adoption(8, 8)
    assert admit(8) == (True, None)
    stats = model.snapshot()
    assert stats["ewma_adoption_rate"] > 0.9
    assert stats["wasted_prefetched_pages"] == 8 and stats["settled_prefetched_pages"] == 72


@pytest.mark.parametrize(
    "cold,adoption,expected",
    [
        (False, 0.90, [32, 64, 128]),
        (True, 0.90, [16, 32, 96, 128]),
        (False, 0.70, [16, 32, 96, 128]),
    ],
)
def test_progressive_get_wave_sizes(cold, adoption, expected):
    model = DecodeL3CostModel(PullSettings(cost_model=True), 1024)
    model.ewma_adoption_rate = adoption
    if cold:
        model.zero_hit_streak = 2
    ready = 0
    for wave in expected:
        assert model.select_get_wave_pages(128, ready) == wave
        ready += wave
    assert model.select_get_wave_pages(8, 0) == 8
    assert model.select_get_wave_pages(8, ready) == 8
    assert DecodeL3CostModel(PullSettings(), 1024).select_get_wave_pages(128, 0) == 128


def test_commit_counts_late_and_noncontiguous_store_hits_once(cases):
    c = cases(cost_model=True, pd_rdma_bw_mbps=1, get_wave_pages=4, host_slots=1, pod_max_inflight=1)
    peer = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    keys = c.seed()
    del c.store.data[keys[5]]
    entered, release = threading.Event(), threading.Event()

    def hold_second_wave():
        if len(c.store.waves) == 2:
            entered.set()
            assert release.wait(3)

    c.store.before_get = hold_second_wave
    copied = threading.Event()
    c.reader.scatter.events[0] = SimpleNamespace(query=copied.is_set)
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        assert c.reader.ready_end(1, 1, 0, 7) == 4
        assert c.reader.commit_h2d(1, 1, 1, [1, 2])
        until(lambda: c.reader.attempts[(1, 1)].event_recorded)
        assert c.reader.poll_h2d(1, 1) == "PENDING"
        assert not peer.submit((2, 1))
        copied.set()
        assert c.reader.poll_h2d(1, 1) == "READY"
        assert peer.submit((2, 2))  # H2D is free before the scheduler finishes the remote handoff.
        c.reader.finish(1, 1, None)
        assert not c.reader.has_free_slot_and_accepting()  # The trailing GET still owns the host slot.
        assert c.reader.snapshot()["cost_model"]["settled_prefetched_pages"] == 0
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    c.reader.cancel_prefetch(1, 1)
    c.reader.close()
    stats = c.reader.snapshot()
    assert stats["prefetched_pages"] == 4 and stats["adopted_pages"] == 2
    model = stats["cost_model"]
    assert model["settled_prefetched_pages"] == 6 and model["wasted_prefetched_pages"] == 4
    assert model["ewma_adoption_rate"] == pytest.approx(0.9 * 0.8 + 0.2 * (2 / 6))


@pytest.mark.parametrize("elapsed_ms", [0, 8])
def test_untimed_h2d_observes_wall_clock_only_on_first_ready(cases, monkeypatch, elapsed_ms):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert c.reader.commit_h2d(1, 1, 0, [1, 2])
    job = c.reader.attempts[(1, 1)]
    until(lambda: job.event_recorded)
    assert c.reader.scatter.copy_starts == [] and job.copy_submitted_at == now[0]
    with monkeypatch.context() as m:
        # Exercise untimed GPU polling after the CPU fixture completed the physical copy.
        m.setattr(c.reader.scatter, "gpu", True)
        m.setattr(c.reader.scatter.events[job.slot], "query", Mock(side_effect=[False, True, True]))
        assert c.reader.poll_h2d(1, 1) == "PENDING"
        assert c.reader.cost_model.ewma_h2d_mbps == 24000
        now[0] += elapsed_ms / 1000
        assert c.reader.poll_h2d(1, 1) == "READY"
        expected = 24000 * 0.8 + 0.2 * 2 * c.target.size / (max(0.05, elapsed_ms) * 1000)
        assert c.reader.cost_model.ewma_h2d_mbps == pytest.approx(expected)
        assert c.reader.poll_h2d(1, 1) == "READY"
        assert c.reader.cost_model.ewma_h2d_mbps == pytest.approx(expected)


@pytest.mark.parametrize("cancel", [False, True])
def test_commit_retries_pod_slot_without_blocking_cancel(cases, monkeypatch, cancel):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    first_miss = threading.Event()
    take_slot = c.reader._take_pod_slot

    def probed_take():
        fd = take_slot()
        if fd is None:
            first_miss.set()
        return fd

    monkeypatch.setattr(c.reader, "_take_pod_slot", probed_take)
    # Leave enough real time for the peer thread to be scheduled on a busy CI host.
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: time.monotonic() / 1000))
    with c.reader.pod_paths[0].open("a") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def release():
            assert first_miss.wait(3)
            with c.reader.condition:
                if cancel:
                    c.reader.cancel_prefetch(1, 1)
                fcntl.flock(peer, fcntl.LOCK_UN)

        released = c.reader.get_workers.submit(release)
        assert c.reader.commit_h2d(1, 1, 0, list(range(1, 8))) is (not cancel)
        released.result(timeout=3)
    stats = c.reader.snapshot()
    assert stats["adopted_pages"] == (0 if cancel else 7)
    assert stats["cost_model"]["wasted_prefetched_pages"] == (7 if cancel else 0)
    assert stats.get("skip_pod_limit", 0) == 0


def test_commit_pod_retry_expires_within_budget(cases, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, pod_max_inflight=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    now = [0.0]
    waits = []

    def advance(delay):
        waits.append(delay)
        now[0] += delay

    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(c.reader.condition, "wait", advance)
    with c.reader.pod_paths[0].open("a") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not c.reader.commit_h2d(1, 1, 0, [1, 2])
    assert 0 < max(waits) <= 0.0002 and sum(waits) == pytest.approx(0.0015)
    assert c.reader.snapshot()["skip_pod_limit"] == 1
    c.reader.cancel_prefetch(1, 1)
    assert c.reader.snapshot()["cost_model"]["wasted_prefetched_pages"] == 7


def test_store_wave_island_hits_calibrate_bandwidth_without_resetting_discovery():
    model = DecodeL3CostModel(PullSettings(cost_model=True), 64)
    model.observe_attempt_result(0, 64)
    model.cold_probe_skips = 2
    model.observe_store_wave(2 * 417_920, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == pytest.approx(0.8 * 8000 + 0.2 * 417.92)
    assert model.zero_hit_streak == 1 and model.cold_probe_skips == 2
    bw = model.ewma_store_mbps
    model.observe_store_wave(2 * 4096, 0, 2, 0.001, transfer_hit_pages=1)
    assert model.ewma_store_mbps == bw
    model.observe_store_wave(2 * 4096, 1, 2, 0.001, transfer_hit_pages=1)
    assert model.zero_hit_streak == model.cold_probe_skips == 0
    assert model.ewma_store_mbps == bw


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_cost_model_rejects_nonfinite_samples_and_defaults_nonfinite_hints(invalid):
    model = DecodeL3CostModel(PullSettings(cost_model=True, wait_budget_s=0.035), 64)
    before = model.snapshot()
    model.observe_store_wave(4_000_000, 4, 4, invalid)
    model.observe_h2d_copy(4_000_000, invalid)
    assert model.snapshot() == before
    args = (64, 417_920, 2, 2, 0, 1)
    assert model.evaluate_admission(*args, decode_load=invalid, suffix_tokens=invalid) == (True, None)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0, suffix_tokens=0)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert baseline > 0
    job.decode_load = job.suffix_tokens = invalid
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == baseline
    assert model.compute_wait_budget_s(job, 417_920, 0, 1, decode_load=invalid) == baseline


def test_store_congestion_reduces_admission_and_wait_unless_prefill_can_overlap():
    model = DecodeL3CostModel(PullSettings(cost_model=True, pd_rdma_bw_mbps=12000.0, wait_budget_s=0.035), 64)
    args = (64, 417_920, 2, 2, 0, 1)
    job = SimpleNamespace(start=0, ready=16, target_end=64, decode_load=0.0, suffix_tokens=0)
    assert model.evaluate_admission(*args) == (True, None)
    baseline = model.compute_wait_budget_s(job, 417_920, 0, 1)
    model.ewma_store_mbps = 100
    assert model.evaluate_admission(*args) == (False, "skip_cost_low_roi")
    congested = model.compute_wait_budget_s(job, 417_920, 0, 1)
    assert 0 < congested < baseline / 20
    job.suffix_tokens = 150_000
    # Overlap hides request latency. Wasted traffic on the slow Store still costs fabric time.
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (False, "skip_cost_low_roi")
    for _ in range(16):
        model.observe_adoption(64, 64)
    assert model.evaluate_admission(*args, suffix_tokens=job.suffix_tokens) == (True, None)
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) > baseline


def test_flash_12k_multimodal_admitted_after_large_cross_node_wave():
    model = DecodeL3CostModel(PullSettings(cost_model=True, wait_budget_s=0.035), 128)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.001)
    model.observe_store_wave(128 * 417_920, 128, 128, 0.0052)
    assert model.ewma_store_rpc_ms == 0.8
    assert model.evaluate_admission(48, 417_920, 2, 4, 0, 2, suffix_tokens=256, mm_candidate_tokens=212) == (
        True,
        None,
    )


def test_cost_commit_rejects_short_prefix_before_consuming_resources(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1)
    keys = c.seed()
    del c.store.data[keys[1]]
    assert not c.submit((1, 1), 0, 3)
    assert c.reader.snapshot()["skip_cost_min_pages"] == 1 and not c.store.waves
    assert c.submit((1, 2))
    c.wait_get((1, 2))
    assert not c.reader.commit_h2d(1, 2, 0, [1])
    stats = c.reader.snapshot()
    assert stats["active_h2d"] == stats["adopted_pages"] == 0 and stats["skip_cost_min_commit_pages"] == 1
    c.reader.cancel_prefetch(1, 2)
    assert len(c.reader.free) == c.reader.settings.host_slots


def test_last_slot_and_load_use_actual_reader_occupancy(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1)
    c.seed()
    assert c.submit((1, 1))
    c.wait_get((1, 1))
    assert not c.submit((2, 1), end=4)  # Last slot reserved for a full seven-page slot.
    assert c.reader.commit_h2d(1, 1, 0, [1, 2])
    hints = dict(mm_candidate_tokens=4 * PAGE, extra_key="model", cache_salt="tenant")
    waves = len(c.store.waves)
    assert not c.reader.submit_prefetch(2, 2, c.tokens, 0, 4, decode_load=1, **hints)
    assert not c.reader.submit_prefetch(2, 3, c.tokens, 0, 4, decode_load=0, **hints)
    assert len(c.store.waves) == waves
    until(lambda: c.reader.poll_h2d(1, 1) == "READY")
    c.reader.finish(1, 1, None)
    assert c.reader.submit_prefetch(2, 4, c.tokens, 0, 4, decode_load=0, **hints)
    c.wait_get((2, 4))
    stats = c.reader.snapshot()
    assert stats["skip_cost_slot_reserve"] == 1 and stats["skip_cost_rank_busy"] == 2
    assert stats["prefetch_attempts"] == 2 and stats["mm_prefetch_attempts"] == 1


def test_wait_probability_and_saturation_bounds():
    model = DecodeL3CostModel(
        PullSettings(cost_model=True, pd_rdma_bw_mbps=12000.0, wait_budget_s=0.035), slot_pages=128
    )
    for _ in range(4):
        model.observe_attempt_result(0, 64)
    job = SimpleNamespace(start=5, ready=5, target_end=69, decode_load=0.0, suffix_tokens=0)

    def budget(size, active=0):
        return model.compute_wait_budget_s(job, size, active, 1)

    assert budget(100_000_000) == 0
    job.ready += 1
    assert budget(100_000_000) == 0.035
    normal = budget(2_000_000)
    nbytes = 63 * 2_000_000
    save_s = nbytes / 12e9
    store_s = 0.0008 + nbytes / 8e9
    assert normal == pytest.approx(0.85 * (save_s - nbytes / 24e9) * save_s / store_s)
    assert budget(2_000_000, active=1) == pytest.approx(normal / 2)
    job.mm_candidate_tokens = 64 * PAGE
    assert budget(2_000_000) == normal
    job.suffix_tokens = 4096
    assert budget(2_000_000) == pytest.approx(0.85 * (save_s - nbytes / 24e9))
    job.ready = job.target_end
    assert budget(100_000_000) == 0
    assert model.last_dynamic_wait_ms == 0


def test_unconfirmed_wait_caps_at_store_rpc_multiple():
    model = DecodeL3CostModel(PullSettings(cost_model=True, pd_rdma_bw_mbps=1, wait_budget_s=0.035), 64)
    job = SimpleNamespace(start=0, ready=0, target_end=64, decode_load=0.0)
    store_s = 0.0008 + 64 * 417_920 / 8e9
    assert model.compute_wait_budget_s(job, 417_920, 0, 1) == pytest.approx(2.5 * store_s)


def test_cancelled_cold_probe_can_rediscover_hits_without_adopting_them(cases):
    c = cases(cost_model=True, min_net_gain_ms=0, pd_rdma_bw_mbps=1, probe_wave_pages=2)
    c.seed()
    for _ in range(4):
        c.reader.cost_model.observe_attempt_result(0, 7)
    entered, release = threading.Event(), threading.Event()

    def hold_probe():
        entered.set()
        assert release.wait(3)

    c.store.before_get = hold_probe
    try:
        assert c.submit((1, 1)) and entered.wait(3)
        c.reader.cancel_prefetch(1, 1)
    finally:
        release.set()
    until(lambda: c.reader.snapshot()["active_attempts"] == 0)
    stats = c.reader.snapshot()
    assert stats["prefetched_pages"] == stats["adopted_pages"] == 0
    assert stats["cost_model"]["zero_hit_streak"] == 0
    assert stats["cost_model"]["wasted_prefetched_pages"] == stats["cost_model"]["settled_prefetched_pages"] == 2
    assert stats["cost_model"]["ewma_adoption_rate"] == pytest.approx(0.72)


@pytest.mark.parametrize("contended,misses", [(False, 100), (True, 10)])
def test_flash_default_cost_policy_recovers_after_cold_misses(tmp_path, monkeypatch, contended, misses):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    # Exercise production page size with the in-memory SDK. Use a fixed clock
    # so host test timing does not train or throttle the Store cost estimates.
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: 0.0))
    pages, page_bytes = 64, 417_920
    layout = PageLayout([{"buffers": [torch.empty((2, page_bytes), dtype=torch.uint8)]}])
    store = MemoryStore()
    tokens = np.arange(pages * PAGE, dtype=np.int64)
    namespace = "flash"
    settings = PullSettings(
        cost_model=True, slot_bytes=pages * page_bytes, get_wave_pages=pages, pod_lock_dir=str(tmp_path)
    )
    reader = DecodeL3Reader(layout, namespace, store._config, settings, client_factory=lambda cfg: store)

    def wait_get(key):
        with reader.condition:
            assert reader.condition.wait_for(lambda: reader.attempts[key].get_done, 3)

    try:
        for i in range(misses):
            key = (1, i)
            assert reader.submit_prefetch(*key, tokens, 0, pages)
            wait_get(key)
            if not contended or i != misses - 1:
                reader.cancel_prefetch(*key)
        assert reader.cost_model.ewma_hit_rate < 0.05
        assert [len(wave) for wave in store.waves] == [32] * 2 + [16] * (misses - 2)
        for i in range(3 if contended else 0):
            assert not reader.submit_prefetch(2, i, tokens, 0, pages)
            assert reader.cost_model.snapshot()["cold_probe_skips"] == i + 1
        hashes = SequenceMeta(tokens, PAGE, [namespace]).block_hashes
        page = bytes(page_bytes)
        store.data = {build_key(h, PoolKind.KV): page for h in hashes}
        assert reader.submit_prefetch(2, 3, tokens, 0, pages)
        wait_get((2, 3))
        assert reader.ready_end(2, 3, 0, pages) == pages
        assert [len(wave) for wave in store.waves[misses:]] == [16, 32, 16]
        stats = reader.snapshot()["cost_model"]
        assert stats["zero_hit_streak"] == stats["cold_probe_skips"] == 0
        assert stats["cost_cold_probes"] == misses - 1 and not reader.cost_model.is_cold()
    finally:
        reader.close()


def test_cold_probes_recover_in_one_wave(cases):
    c = cases(cost_model=True, get_wave_pages=64, slot_bytes=2 << 20, pd_rdma_bw_mbps=100)
    pages = 144
    c.tokens = np.arange(pages * PAGE, dtype=np.int64)
    for attempt in range(12):
        assert c.submit((1, attempt), end=pages)
        c.wait_get((1, attempt))
        c.reader.cancel_prefetch(1, attempt)
    assert [len(w) for w in c.store.waves] == [32, 32] + [16] * 10
    assert c.reader.cost_model.ewma_hit_rate < 0.025
    hashes = SequenceMeta(c.tokens, PAGE, cache_namespace(c.ns, "model", "tenant")).block_hashes
    c.store.data = {build_key(h, PoolKind.KV): bytes(c.target.size) for h in hashes}
    assert c.submit((2, 1), end=pages)
    c.wait_get((2, 1))
    assert [len(w) for w in c.store.waves[12:]] == [16, 32, 64, 32]
    snap = c.reader.snapshot()["cost_model"]
    assert snap["zero_hit_streak"] == 0 and snap["ewma_hit_rate"] >= 0.25
    assert snap["cost_probe_waves"] == 13 and snap["cost_ramp_waves"] == 1 and snap["cost_full_waves"] == 2
    assert c.reader.commit_h2d(2, 1, 0, [1, 2])
    until(lambda: c.reader.poll_h2d(2, 1) == "READY")
    bandwidth = c.reader.cost_model.ewma_h2d_mbps
    assert bandwidth != 24000
    assert c.reader.poll_h2d(2, 1) == "READY" and c.reader.cost_model.ewma_h2d_mbps == bandwidth


def test_dynamic_wait_uses_live_progress_load_and_one_tick_clock(cases, monkeypatch):
    from flexkv.integration.sglang import decode_l3_reader as reader_module

    c = cases(cost_model=True, pd_rdma_bw_mbps=1, wait_budget_s=0.05, probe_wave_pages=2)
    c.seed()
    now = [100.0]
    monkeypatch.setattr(reader_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    model = c.reader.cost_model
    model.observe_attempt_result(0, 7)
    model.observe_attempt_result(0, 7)
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def block_wave():
        i = len(c.store.waves) - 1
        if i < 2:
            entered[i].set()
            assert release[i].wait(3)

    c.store.before_get = block_wave
    try:
        assert c.submit((2, 1)) and entered[0].wait(3)
        now[0] += 1  # Free bootstrap overlap before WaitingForInput.
        assert c.reader.should_wait_for_prefetch(2, 1)
        assert model.last_dynamic_wait_ms == pytest.approx(2)
        now[0] += 0.0021
        assert not c.reader.should_wait_for_prefetch(2, 1)
        release[0].set()
        assert entered[1].wait(3)
        assert model.zero_hit_streak == 0
        assert c.reader.should_wait_for_prefetch(2, 1, decode_load=0.5)
        warm = model.last_dynamic_wait_ms
        assert 2 < warm <= 50
        for load, factor in ((0.7, 0.575), (0.9, 0.15)):
            c.reader.should_wait_for_prefetch(2, 1, decode_load=load)
            assert model.last_dynamic_wait_ms == pytest.approx(warm * factor)
        now[0] += warm / 1000
        assert not c.reader.should_wait_for_prefetch(2, 1, decode_load=0)
        assert model.stats["cost_wait_checks"] == 6
    finally:
        for gate in release:
            gate.set()


def test_mooncake_negative_transport_codes_trip_breaker_while_miss_codes_do_not(cases):
    c = cases(failure_threshold=2, cooldown_s=0.05, wave_pages=4)
    keys = c.seed()
    # Benign Mooncake C++ miss / eviction codes (-704 OBJECT_NOT_FOUND, -707 LEASE_EXPIRED, -712 REPLICA_IS_GONE)
    # must NOT count as store transport errors or trip the breaker.
    for attempt, code in enumerate((-704, -707, -712)):
        c.store.error_codes[keys[1]] = code
        assert c.submit((30, attempt), 0, 4)
        c.wait_get((30, attempt))
        assert c.reader.ready_end(30, attempt, 0, 4) == 1
        c.reader.cancel_prefetch(30, attempt)
    stats = c.reader.snapshot()
    assert stats["store_partial_hits"] == 3
    assert stats["store_errors"] == 0
    assert stats["store_transport_errors"] == 0
    assert stats["breaker_trips"] == 0

    # Real Mooncake transport/RPC codes (-800 TRANSFER_FAIL, -901 RPC_TIMEOUT) must preserve any
    # preceding byte-verified prefix, count as store_transport_errors, and trip the breaker.
    for attempt, code in enumerate((-800, -901), start=10):
        c.store.error_codes[keys[1]] = code
        assert c.submit((30, attempt), 0, 4)
        c.wait_get((30, attempt))
        assert c.reader.ready_end(30, attempt, 0, 4) == 1
        c.reader.cancel_prefetch(30, attempt)
    stats = c.reader.snapshot()
    assert stats["store_transport_errors"] == 2
    assert stats["store_errors"] == 2
    assert stats["breaker_trips"] == 1
    assert not c.reader.accepting()
    until(c.reader.accepting)


def test_wedged_get_immediately_trips_breaker_and_holds_open_until_unblocked(cases):
    # Default failure_threshold=3 and host_slots=2: a single wedged batch_get past
    # prefetch_timeout_s must immediately trip the breaker so subsequent requests skip
    # via skip_disabled_or_breaker rather than consuming the remaining host slots.
    c = cases(
        host_slots=2, prefetch_timeout_s=1.0, failure_threshold=3,
        cooldown_s=0.05, max_wedged_workers=0,
    )
    c.seed()
    entered = threading.Event()
    release = threading.Event()
    c.store.before_get = lambda: (entered.set(), release.wait())
    try:
        assert c.submit((40, 1))
        assert entered.wait(3)
        c.reader.attempts[40, 1].deadline = time.monotonic() - 0.01
        c.reader.poll_local_resources()
        stats = c.reader.snapshot()
        assert stats["store_timeouts"] == 1
        assert stats["store_errors"] == 1
        assert stats["breaker_trips"] == 1
        assert not c.reader.accepting()
        # Next request is rejected by the breaker, NOT by consuming slot #2.
        assert not c.submit((40, 2))
        assert c.reader.snapshot()["skip_disabled_or_breaker"] >= 1
        assert len(c.reader.free) == 1
        # Even after cooldown elapses while still wedged, poll_local_resources extends
        # cooldown without spamming breaker_trips.
        c.reader.cooldown_until = time.monotonic() - 0.01
        c.reader.poll_local_resources()
        assert not c.reader.accepting()
        assert c.reader.snapshot()["breaker_trips"] == 1
        c.reader.cancel_prefetch(40, 1)
    finally:
        release.set()
    until(lambda: len(c.reader.free) == 2)
    until(c.reader.accepting)
    assert c.reader.snapshot()["breaker_trips"] == 1


def test_batch_get_with_errors_flags_quarantined_peer_and_transport_codes():
    store = MemoryStore()
    buf = torch.zeros(16, dtype=torch.uint8)
    store.register_buffer(buf)
    store.data["hit"] = b"12345678"
    store.error_codes["miss"] = -704
    store.error_codes["evicted"] = -712
    store.error_codes["rdma_fail"] = -800

    hits, err = store.batch_get_with_errors(["hit", "miss", "evicted"], [buf.data_ptr()] * 3, [8, 8, 8])
    assert hits == [True, False, False]
    assert err is False

    hits, err = store.batch_get_with_errors(["hit", "rdma_fail"], [buf.data_ptr()] * 2, [8, 8])
    assert hits == [True, False]
    assert err is True

    # Simulate an active peer quarantine: skipping a key on a quarantined peer must flag transport error.
    store._quarantined_peers["peer-dead"] = time.perf_counter_ns() + 10_000_000_000
    store._lookup_key_peers = lambda keys: {"hit": ("peer-dead",)}
    hits, err = store.batch_get_with_errors(["hit"], [buf.data_ptr()], [8])
    assert hits == [False]
    assert err is True
    store.unregister_buffer(buf)


def test_full_identity_rejects_unqualified_canonical_checkpoint(monkeypatch):
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "shared")
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_REVISION", raising=False)
    monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)
    target = pool(False)
    for path in ("model/a", "model/b"):
        with pytest.raises(ValueError, match="FLEXKV_CANONICAL_MODEL_REVISION"):
            try_compute_full_cache_namespace(target, "fp8_e4m3", SimpleNamespace(model_path=path, revision=None))


@pytest.mark.parametrize("backfill", [False, True])
def test_decode_l3_partial_hit_continuation_kv_and_swa_key_parity(cases, backfill):
    """Pre-seed page 1 in L3, let DecodeL3Writer continue from page 2 (both
    partial-hit prompt probe and skip-prompt seeding), and verify full-sequence
    DecodeL3Reader reads back page 2 and both FULL and SWA 128-bit keys match."""
    from flexkv.integration.sglang import decode_l3_writer as writer_module

    c = cases()
    tokens = np.arange(2 * PAGE, dtype=np.int64)
    ns = cache_namespace(c.ns, "model", "tenant")
    full_hashes = gen_hashes(tokens, PAGE, namespace_hasher(ns))
    assert full_hashes.shape == (2, 2)
    expected_kv_keys = [build_key(h, PoolKind.KV) for h in full_hashes]
    expected_swa_key_p2 = build_key(full_hashes[1], PoolKind.SWA)

    # Pre-seed only page 1 in L3.
    page1_payload = bytes([0x5A]) * c.target.size
    c.store.data = {expected_kv_keys[0]: page1_payload}
    c.store.batch_exists_impl = lambda keys: [1 if k in c.store.data else 0 for k in keys]

    # Build a minimal SWA layout (single 16-byte buffer per page) alongside FULL.
    swa_buf = torch.full((4, 16), 0x3C, dtype=torch.uint8)
    swa_layout = PageLayout([{"buffers": [swa_buf]}])
    for buf in c.target.buffers:
        buf[1].fill_(0x7E)

    writer = DecodeL3Writer.__new__(DecodeL3Writer)
    writer.enabled = True
    writer.backfill_prompt = backfill
    writer.export_swa = True
    writer.cache_format_namespace = c.ns
    writer.client = c.store
    writer.full = c.target
    writer.swa = swa_layout
    writer.lock = threading.Lock()
    writer.stats = Counter()
    writer.free = queue.Queue()
    writer.free.put(0)
    writer.host = torch.empty((1, c.target.size + swa_layout.size), dtype=torch.uint8)
    writer.valid = torch.ones((1, 1), dtype=torch.bool)
    writer.table = torch.arange(0, 2 * PAGE).view(1, -1)
    writer.allocator = SimpleNamespace(translate_kv_indices_for_transfer=lambda rows: rows)

    prefix = Prefix(ns)
    if backfill:
        # Exercise _probe_prompt partial-hit recovery (page 1 hits, page 2 misses).
        probe_slots = threading.BoundedSemaphore(1)
        assert probe_slots.acquire(blocking=False)
        status, hit, hasher = writer_module._probe_prompt(
            c.store, tokens, ns, threading.Event(), probe_slots
        )
        assert status == "hit" and hit == 1
        prefix.hasher = hasher
        prefix.emitted = PAGE
    else:
        # Exercise skip-prompt seeding via _ensure_hasher (page 1 skipped).
        prefix.prompt_seed_src = tokens[:PAGE]
        prefix.prompt_seed_len = PAGE
        prefix.emitted = PAGE

    # Gather page 2 FULL and SWA payloads into writer.host[0] and publish via writer._publish().
    rows = torch.tensor([1], dtype=torch.int64)
    writer.full.gather(rows, writer.host[0, : c.target.size].view(1, c.target.size))
    writer.swa.gather(
        rows,
        writer.host[0, c.target.size : c.target.size + swa_layout.size].view(1, swa_layout.size),
    )
    writer._publish(
        [
            Transfer(
                slot=0,
                prefix=prefix,
                tokens=tokens[PAGE : 2 * PAGE],
                pages=1,
                swa=True,
                expected=None,
                enqueued=time.monotonic(),
            )
        ]
    )

    assert expected_kv_keys[1] in c.store.data
    assert expected_swa_key_p2 in c.store.data
    assert len(c.store.data[expected_kv_keys[1]]) == c.target.size
    assert c.store.data[expected_swa_key_p2] == bytes([0x3C]) * swa_layout.size

    # Verify DecodeL3Reader reads back BOTH page 1 (pre-seeded) and page 2 (written by D)
    # using the full 2-page token sequence.
    assert c.reader.submit_prefetch(99, 1, tokens, 0, 2, extra_key="model", cache_salt="tenant")
    c.wait_get((99, 1))
    assert c.reader.ready_end(99, 1, 0, 2) == 2
    c.reader.cancel_prefetch(99, 1)


def test_native_cpp_128bit_chained_hash_equivalence(monkeypatch):
    """Verify real C++ 128-bit chained hashing equivalence across:
    1) incremental gen_hashes_chained vs full gen_hashes,
    2) seeded Hasher continuation vs single-shot gen_hashes,
    3) SequenceMeta.extend_from_prefix vs full SequenceMeta,
    4) pure-Python fallback vs native C++ extension (both u32-packed and i64 fallback)."""
    from flexkv.common import hash_utils

    if hash_utils._native_hash_module() is None:
        pytest.skip("requires native flexkv.c_ext")

    ns = ["ns-v1", "salt-a"]
    u32_tokens = np.arange(4 * PAGE, dtype=np.int64)
    i64_tokens = u32_tokens.copy()
    i64_tokens[0] = -7
    i64_tokens[2 * PAGE + 3] = (1 << 40) + 123

    for tokens in (u32_tokens, i64_tokens):
        # Full single-shot computation via native C++ Hasher.
        full_hashes = gen_hashes(tokens, PAGE, namespace_hasher(ns))
        assert full_hashes.shape == (4, 2)

        # 1) Seed first 2 pages, then continue last 2 pages with the same Hasher.
        seeded_hasher = namespace_hasher(ns)
        first_two = gen_hashes(tokens[: 2 * PAGE], PAGE, seeded_hasher)
        last_two = gen_hashes(tokens[2 * PAGE :], PAGE, seeded_hasher)
        np.testing.assert_array_equal(np.vstack([first_two, last_two]), full_hashes)

        # 2) Delta continuation via gen_hashes_chained from page 2 anchor.
        delta_two = hash_utils.gen_hashes_chained(
            tokens[2 * PAGE :], PAGE, prior_hash=first_two[-1]
        )
        np.testing.assert_array_equal(delta_two, full_hashes[2:])

        # 3) SequenceMeta.extend_from_prefix vs full SequenceMeta.
        full_seq = SequenceMeta(tokens, PAGE, ns)
        ext_seq = SequenceMeta.extend_from_prefix(tokens, PAGE, ns, first_two)
        np.testing.assert_array_equal(full_seq.block_hashes, full_hashes)
        np.testing.assert_array_equal(ext_seq.block_hashes, full_hashes)

        # 4) Pure-Python fallback matches native C++ bit-for-bit.
        monkeypatch.setattr(hash_utils, "_native_hash_module", lambda: None)
        py_hasher = namespace_hasher(ns)
        py_hashes = hash_utils.gen_hashes(tokens, PAGE, py_hasher)
        py_delta = hash_utils.gen_hashes_chained(
            tokens[2 * PAGE :], PAGE, prior_hash=py_hashes[1]
        )
        monkeypatch.undo()
        np.testing.assert_array_equal(py_hashes, full_hashes)
        np.testing.assert_array_equal(py_delta, full_hashes[2:])
        assert py_hasher.digest() == seeded_hasher.digest()
