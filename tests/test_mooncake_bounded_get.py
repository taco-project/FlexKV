"""SDK batching/completion contract, without a running Store or GPU allocation."""
from types import SimpleNamespace
import os
import threading
import pytest
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig


@pytest.mark.parametrize("rate", ["-1", "nan", "inf", "-inf"])
def test_invalid_remote_bandwidth_limit(monkeypatch, rate):
    monkeypatch.setenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", rate)
    with pytest.raises(ValueError, match="FLEXKV_REMOTE_BW_LIMIT_MBPS must be finite and nonnegative"):
        MooncakeStoreClient(MooncakeStoreConfig())


def test_remote_bandwidth_limit_paces_successful_bytes(monkeypatch):
    import flexkv.external.mooncake_store_utils as store
    monkeypatch.setenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", "2")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    monkeypatch.setattr(store.time, "monotonic", lambda: 100.0)
    sleeps = []
    monkeypatch.setattr(store.time, "sleep", sleeps.append)
    c = MooncakeStoreClient(MooncakeStoreConfig())
    c.zero_copy_get_impl = lambda keys, ptrs, sizes: [sizes[0], -1]
    assert c.batch_get(["hit", "miss"], [1, 2], [500_000, 500_000]) == [True, False]
    assert sleeps == [pytest.approx(0.25)]


def initialized_client():
    c = MooncakeStoreClient.__new__(MooncakeStoreClient)
    c._is_setup = True
    c._init_pid = os.getpid()
    return c


def client(limit, responses=None):
    c = initialized_client()
    c._config = SimpleNamespace(max_get_batch_bytes=limit)
    c._get_lock = threading.Lock()
    c._get_closed = False
    c._get_concurrency = 1
    c._get_max_inflight_bytes = 512 * 1024 * 1024
    c._get_executor = None
    c._bw_limit_bps = 0.0
    calls = []
    def get(keys, ptrs, sizes):
        calls.append((list(keys),list(ptrs),list(sizes)))
        return responses.pop(0) if responses is not None else list(sizes)
    c.zero_copy_get_impl = get
    return c,calls


def test_padding_budget_order_and_serial_batches():
    c,calls = client(2*(4096+8192))
    assert c.batch_get(['a','b','c','d','e'],[100,200,300,400,500],[1,4096,2,3,4]) == [True]*5
    assert calls == [(['a','b'],[100,200],[1,4096]),(['c','d'],[300,400],[2,3]),(['e'],[500],[4])]


def test_short_zero_failed_and_complete_reads_remain_per_key():
    c,_ = client(0,[[9,0,-704,10]])
    assert c.batch_get(list('abcd'),[1,2,3,4],[10]*4) == [False,False,False,True]
    c,_ = client(0,[[0]])
    assert c.get('a',1,10) is False


def test_oversize_and_mismatched_vectors_never_call_sdk():
    c,calls = client(12288)
    with pytest.raises(ValueError):
        c.batch_get(['a'],[1],[4097])
    with pytest.raises(ValueError):
        c.batch_get(['a'],[],[1])
    with pytest.raises(ValueError):
        c.batch_get(['a'],[1],[0])
    assert not calls


def test_wrong_sdk_result_count_is_not_silent_success():
    c,_ = client(0,[[10]])
    with pytest.raises(RuntimeError):
        c.batch_get(['a','b'],[1,2],[10,10])


def test_default_unbounded_and_empty_inputs():
    c,calls = client(0)
    assert c.batch_get([],[],[]) == []
    assert calls == []
    assert c.batch_get(['a','b'],[1,2],[1<<30,1<<30]) == [True,True]
    assert len(calls) == 1
    assert MooncakeStoreConfig().max_get_batch_bytes == 0
    with pytest.raises(ValueError):
        MooncakeStoreConfig(max_get_batch_bytes=-1)


def test_put_batches_preserve_partial_failures_without_retry(monkeypatch):
    monkeypatch.setenv('FLEXKV_MOONCAKE_PUT_BATCH_BYTES', '10')
    calls = []

    def put(keys, ptrs, sizes):
        calls.append((list(keys), list(sizes)))
        return [-200 if key == 'b' else 0 for key in keys]

    c = initialized_client()
    c._store = SimpleNamespace(batch_put_from=put)
    assert c.zero_copy_put_impl(list('abcd'), [1, 2, 3, 4], [6, 4, 11, 2]) == [0, -200, 0, 0]
    assert calls == [(['a', 'b'], [6, 4]), (['c'], [11]), (['d'], [2])]


def test_put_rejects_mismatched_sdk_results(monkeypatch):
    monkeypatch.setenv('FLEXKV_MOONCAKE_PUT_BATCH_BYTES', '0')
    c = initialized_client()
    c._store = SimpleNamespace(batch_put_from=lambda *args: [0])
    with pytest.raises(RuntimeError, match='mismatched result count'):
        c.zero_copy_put_impl(['a', 'b'], [1, 2], [1, 1])
