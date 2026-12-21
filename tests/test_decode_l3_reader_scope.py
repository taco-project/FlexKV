"""CPU contracts for GLM scope snapshots and the native read-only Store."""

import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.block import SequenceMeta
from flexkv.common.hash_utils import gen_hashes
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.integration.sglang.decode_l3_reader import DecodeL3Reader, PullSettings
from flexkv.integration.sglang.decode_l3_writer import DecodeL3Writer, Prefix
from flexkv.integration.sglang.dsv41_decode_l3_common import PAGE, PageLayout, cache_namespace

pytestmark = pytest.mark.unit
TOKENS = np.arange(PAGE, dtype=np.int64)


def _reader(**kwargs):
    layout = PageLayout([{"buffers": [torch.zeros(3, 64, dtype=torch.uint8)]}])
    return DecodeL3Reader(
        layout, "model", MooncakeStoreConfig(global_segment_size=0),
        PullSettings(slot_bytes=layout.size, host_slots=1, wave_pages=1),
        layout_version="test", **kwargs,
    )


def _key(namespace):
    return build_key(SequenceMeta(TOKENS, PAGE, namespace).block_hashes[0], PoolKind.KV, layout_version="test")


def test_scope_is_frozen_before_worker_reads(monkeypatch):
    factory = Mock()
    entered, release = threading.Event(), threading.Event()
    with closing(_reader(client_factory=factory)) as reader:
        factory.assert_called_once()
        assert not factory.call_args.kwargs
        prefetch = reader._prefetch

        def paused(*args):
            entered.set()
            assert release.wait(3)
            prefetch(*args)

        monkeypatch.setattr(reader, "_prefetch", paused)
        store = {_key(["model", "B"])}
        reader.client.batch_get.side_effect = lambda keys, *_: [k in store for k in keys]
        scope = ["A"]
        try:
            assert reader.submit_prefetch(1, 1, TOKENS, 0, 1, scope=scope)
            assert entered.wait(3)
            scope[:] = ["B"]
        finally:
            release.set()
        reader.attempts[1, 1].future.result(timeout=3)
        assert reader.client.batch_get.call_args.args[0] == [_key(["model", "A"])]
        assert reader.ready_end(1, 1, 0, 1) == 0


def test_invalid_scopes_do_not_claim_attempts_or_slots():
    with closing(_reader(client_factory=Mock())) as reader:
        for kwargs in (
            dict(scope=""), dict(scope=b""), dict(scope=[None]), dict(scope={"A"}),
            dict(scope=[], extra_key=""), dict(scope=["A"], cache_salt="B"),
        ):
            with pytest.raises(ValueError, match="scope"):
                reader.submit_prefetch(1, 1, TOKENS, 0, 1, **kwargs)
        assert reader.free == [0] and not reader.attempts and reader.stats["prefetch_attempts"] == 0
        reader.client.batch_get.return_value = [True]
        assert reader.submit_prefetch(1, 1, TOKENS, 0, 1, scope=None, extra_key="")
        reader.attempts[1, 1].future.result(timeout=3)
        assert reader.client.batch_get.call_args.args[0] == [_key(cache_namespace("model", ""))]


@pytest.mark.parametrize("scope", [None, [], ['["sglang-cache-v1","","tenant"]']])
def test_default_reader_get_survives_failed_write_warmup(mooncake_sdk, scope):
    with closing(_reader()) as reader:
        MooncakeStoreClient.check_server.assert_not_called()
        MooncakeStoreClient.warm_up.assert_not_called()
        store, = mooncake_sdk.instances
        assert reader.host.data_ptr() in store.buffers
        MooncakeStoreClient.warm_up.side_effect = RuntimeError("PUT unavailable")
        with pytest.raises(RuntimeError, match="PUT unavailable"):
            MooncakeStoreClient(reader.client._config)
        mooncake_sdk.setup.assert_called_once()
        MooncakeStoreClient.check_server.assert_called_once()

        writer = DecodeL3Writer.__new__(DecodeL3Writer)
        writer.cache_format_namespace = "model"
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1), origin_input_ids=[0])
        _, namespace, _ = writer._glm_checkpoint(req, None, PAGE, PAGE, scope, None, False)
        h = gen_hashes(TOKENS, PAGE, writer._ensure_hasher(Prefix(namespace)))[0]
        key = build_key(h, PoolKind.KV, layout_version="test")
        assert key == _key(["model", *(scope or ())])
        store.data[key] = bytes([42]) * reader.layout.size
        assert reader.submit_prefetch(1, 1, TOKENS, 0, 1, scope=scope)
        reader.attempts[1, 1].future.result(timeout=3)
        assert reader.ready_end(1, 1, 0, 1) == 1
        assert torch.all(reader.host == 42)
