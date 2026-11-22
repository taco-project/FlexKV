"""Synchronous Store ownership and follower overhead; no async-prepare API."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from test_sglang_store_protocol import _follower_connector

from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.integration.sglang.connector import FlexKVConnector

pytestmark = pytest.mark.unit


def payload():
    return dict(rid="request", task_id=17, active=True, slot_count=4,
                unmatched_count=4, unmatched_mask=[], error="")


def leader():
    connector = _follower_connector(payload())
    connector._sync_ctx.is_sync_leader = True
    connector._sync_ctx.needs_sync = False
    connector.kv_manager = MagicMock()
    connector._swa_kv_pool = None
    return connector


def test_follower_skips_numpy_conversion_and_preserves_aligned_store(monkeypatch):
    connector = _follower_connector(payload())
    connector.page_size = 4

    def forbidden(*args, **kwargs):
        pytest.fail("follower converted tokens it never consumes")

    monkeypatch.setattr(np, "asarray", forbidden)
    assert connector.store_kv("request", [1, 2, 3, 4, 5], torch.arange(5)) == 17
    assert connector._inflight_stores == {"request": 17}


def test_leader_converts_only_the_aligned_tokens(monkeypatch):
    connector = leader()
    connector.page_size = 4
    connector.kv_manager.put_match.return_value = None
    original = np.asarray
    converted = []

    def convert(tokens, **kwargs):
        converted.append(list(tokens))
        return original(tokens, **kwargs)

    monkeypatch.setattr(np, "asarray", convert)
    assert connector.store_kv("request", [1, 2, 3, 4, 5], torch.arange(5)) == -1
    assert converted == [[1, 2, 3, 4]]


def test_duplicate_store_cannot_replace_an_inflight_owner():
    connector = _follower_connector(payload())
    assert connector.store_kv("request", [1, 2, 3, 4], torch.arange(4)) == 17
    context = connector._inflight_store_contexts["request"]
    with pytest.raises(RuntimeError, match="still owns source slots"):
        connector.store_kv("request", [5, 6, 7, 8], torch.arange(4))
    assert connector._inflight_stores == {"request": 17}
    assert connector._inflight_store_contexts["request"] is context
    assert connector._sync_ctx.scatter.call_count == 1


@pytest.mark.parametrize("first", ["timeout", "exception", "missing"])
def test_wait_retains_owner_until_the_synchronized_completion_sweep(first):
    connector = leader()
    connector.cache_config = SimpleNamespace(enable_ssd=False, enable_remote=True)
    connector._inflight_stores = {"request": 17}
    context = SimpleNamespace(task_id=17)
    connector._inflight_store_contexts = {"request": context}
    initial = (RuntimeError("injected wait failure") if first == "exception" else
               {} if first == "missing" else
               {17: KVResponse(KVResponseStatus.TIMEOUT, 17, None)})
    success = {17: KVResponse(KVResponseStatus.SUCCESS, 17, None)}
    tail_pending = {17: KVResponse(KVResponseStatus.TIMEOUT, 17, None)}
    connector.kv_manager.wait.side_effect = [
        initial, success, tail_pending, success, success
    ]
    assert connector.wait_store("request", timeout=0) is False
    assert connector._inflight_stores == {"request": 17}
    assert connector._inflight_store_contexts["request"] is context
    assert connector.wait_store("request", timeout=0) is True
    assert connector._inflight_stores == {"request": 17}
    # The explicit wait fences the GPU source. L3 completion remains tracked
    # by task ID even after the replicated sweep releases the request owner.
    connector.kv_manager.wait.assert_called_with([17], timeout=0, completely=False)
    assert connector.check_completed_stores() == ["request"]
    assert connector._inflight_stores == {} and connector._inflight_store_contexts == {}
    assert connector._store_tail_tasks == {17: context}
    assert connector.check_completed_stores() == []
    assert not connector._store_tail_tasks


def test_follower_wait_never_retires_source_ownership_locally():
    connector = _follower_connector(payload())
    connector.store_kv("request", [1, 2, 3, 4], torch.arange(4))
    assert connector.wait_store("request", timeout=0) is False
    assert connector._inflight_stores == {"request": 17}


def test_unknown_store_is_already_complete():
    connector = _follower_connector(payload())
    assert connector.wait_store("unknown", timeout=0) is True
