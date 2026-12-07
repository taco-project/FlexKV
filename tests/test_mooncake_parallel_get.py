"""Bounded SDK concurrency and destination ownership; no live Store is needed."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from time import monotonic, sleep

import pytest

from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

pytestmark = pytest.mark.unit


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "2")
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(2 * 12288))
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)
    c = MooncakeStoreClient(MooncakeStoreConfig(max_get_batch_bytes=12288))
    c._is_setup = True
    yield c
    c.shutdown_get_workers()


def test_parallel_window_keeps_result_order_and_padded_byte_bound(client):
    # Each one-byte object consumes one 4 KiB page plus 8 KiB SDK overhead.
    # A barrier requires two simultaneous calls; a third cannot enter this window.
    barrier = Barrier(2)
    calls = []

    def get(keys, ptrs, sizes):
        assert len(keys) == 1
        calls.append(keys[0])
        barrier.wait(timeout=5)
        return [0 if keys[0] == "b" else sizes[0]]

    client.zero_copy_get_impl = get
    assert client.batch_get(list("abcd"), [1, 2, 3, 4], [1] * 4) == [True, False, True, True]
    assert set(calls[:2]) == {"a", "b"}
    assert set(calls[2:]) == {"c", "d"}


@pytest.mark.parametrize("failure", ["sdk", "result_count", "submit"])
@pytest.mark.parametrize("preserve_partial", [False, True])
def test_every_accepted_call_drains_before_error_escapes(client, failure, preserve_partial):
    entered, release, failed = Event(), Event(), Event()
    executor = client._get_executor

    def get(keys, ptrs, sizes):
        if keys == ["a"] and failure != "submit":
            assert entered.wait(5)
            failed.set()
            if failure == "sdk":
                raise RuntimeError("injected SDK failure")
            return []
        entered.set()
        assert release.wait(5)
        return sizes

    class RejectSecondSubmission:
        count = 0

        def submit(self, *args, **kwargs):
            self.count += 1
            if self.count == 2:
                assert entered.wait(5)
                failed.set()
                raise RuntimeError("injected submission failure")
            return executor.submit(*args, **kwargs)

        def shutdown(self, **kwargs):
            executor.shutdown(**kwargs)

    if failure == "submit":
        client._get_executor = RejectSecondSubmission()
    client.zero_copy_get_impl = get
    with ThreadPoolExecutor(max_workers=1) as caller:
        batch_get = client.batch_get_with_status if preserve_partial else client.batch_get
        result = caller.submit(batch_get, list("ab"), [1, 2], [1, 1])
        try:
            assert failed.wait(5)
            assert not result.done(), "caller released buffers before the accepted SDK call drained"
        finally:
            release.set()
        if preserve_partial:
            assert result.result(timeout=5) == ([1, None] if failure == "submit" else [None, 1])
        else:
            with pytest.raises(RuntimeError):
                result.result(timeout=5)



def test_failed_after_enqueue_does_not_start_an_unowned_sdk_write(client, monkeypatch):
    executor = client._get_executor
    first_started = Event()
    attempted_write = []
    adjust = executor._adjust_thread_count

    def adjust_thread_count():
        if executor._threads:
            assert first_started.wait(5)
            raise RuntimeError("second executor thread could not start after enqueue")
        adjust()

    def get(keys, ptrs, sizes):
        attempted_write.extend(keys)
        first_started.set()
        return sizes

    monkeypatch.setattr(executor, "_adjust_thread_count", adjust_thread_count)
    client.zero_copy_get_impl = get
    assert client.batch_get_with_status(["a", "b"], [1, 2], [4096, 4096]) == [4096, None]
    # The accepted thread consumes both queue entries before shutdown returns.
    # The second entry must never enter the SDK, even though it was enqueued.
    client.shutdown_get_workers()
    assert attempted_write == ["a"]


def test_closed_client_never_performs_lazy_setup(client, monkeypatch):
    client.shutdown_get_workers()
    client._is_setup = False
    monkeypatch.setattr(client, "setup", lambda: pytest.fail("setup after shutdown"))
    with pytest.raises(RuntimeError, match="closed"):
        client.batch_get(["a"], [1], [1])


def test_query_client_stays_serial(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "4")
    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    client = MooncakeStoreClient(MooncakeStoreConfig(), query_only=True)
    try:
        assert client._get_concurrency == 1
        assert client._get_executor is None
    finally:
        client.shutdown_get_workers()


@pytest.mark.parametrize("parallel", [False, True])
def test_internal_per_call_limit_counts_padding(client, parallel):
    if not parallel:
        client._get_executor.shutdown()
        client._get_executor = None
        client._get_concurrency = 1
    client._config.max_get_batch_bytes = 2 * 12288
    calls = []

    def get(keys, pointers, sizes):
        assert sum(((size + 4095) // 4096) * 4096 + 8192 for size in sizes) <= 2 * 12288
        calls.append(list(keys))
        return sizes

    client.zero_copy_get_impl = get
    assert client.batch_get(list("abc"), [1, 2, 3], [1] * 3) == [True] * 3
    assert len(calls) >= 2
    client._config.max_get_batch_bytes = 12287
    with pytest.raises(ValueError):
        client.batch_get(["a"], [1], [1])


@pytest.mark.parametrize("batch_limit", [0, 4 * 1024 * 1024 + 8192])
def test_small_reads_use_available_workers_even_with_large_budget(client, batch_limit):
    client._get_executor.shutdown()
    client._get_concurrency = 4
    client._get_executor = ThreadPoolExecutor(max_workers=4)
    client._get_max_inflight_bytes = 512 * 1024 * 1024
    client._config.max_get_batch_bytes = batch_limit
    barrier = Barrier(4)

    def get(keys, pointers, sizes):
        if batch_limit:
            assert sum(((size + 4095) // 4096) * 4096 + 8192 for size in sizes) <= batch_limit
        barrier.wait(timeout=5)
        return sizes

    client.zero_copy_get_impl = get
    assert client.batch_get(list("abcdefgh"), list(range(1, 9)), [4 * 1024 * 1024] * 8) == [True] * 8


def test_fast_completion_admits_next_read_before_slow_peer_finishes(client):
    slow_entered, release_slow, third_entered = Event(), Event(), Event()

    def get(keys, pointers, sizes):
        if keys == ["a"]:
            slow_entered.set()
            assert release_slow.wait(5)
        elif keys == ["b"]:
            assert slow_entered.wait(5)
        elif keys == ["c"]:
            third_entered.set()
        return [0] if keys == ["b"] else sizes

    client.zero_copy_get_impl = get
    with ThreadPoolExecutor(max_workers=1) as caller:
        result = caller.submit(client.batch_get, list("abc"), [1, 2, 3], [1] * 3)
        try:
            assert third_entered.wait(5), "free worker waited for the slow peer"
            assert not result.done(), "caller returned before the slow read drained"
        finally:
            release_slow.set()
        assert result.result(timeout=5) == [True, False, True]


def test_large_blocks_reduce_concurrency_and_preserve_aggregate_budget(client):
    client._get_executor.shutdown()
    client._get_concurrency = 8
    client._get_executor = ThreadPoolExecutor(max_workers=8)
    client._get_max_inflight_bytes = 512 * 1024 * 1024
    client._config.max_get_batch_bytes = 0
    block_bytes = 64 * 1024 * 1024
    cost = block_bytes + 8192
    barrier, lock = Barrier(7), Lock()
    active = peak = 0

    def get(keys, pointers, sizes):
        nonlocal active, peak
        assert len(keys) == 1
        with lock:
            active += 1
            peak = max(peak, active)
            assert active * cost <= client._get_max_inflight_bytes
        try:
            if keys[0] != "h":
                barrier.wait(timeout=5)
            return sizes
        finally:
            with lock:
                active -= 1

    client.zero_copy_get_impl = get
    assert client.batch_get(list("abcdefgh"), list(range(1, 9)), [block_bytes] * 8) == [True] * 8
    assert peak == 7 and active == 0


def test_object_fitting_only_one_worker_is_read(client):
    client._config.max_get_batch_bytes = 0
    client.zero_copy_get_impl = lambda keys, pointers, sizes: sizes
    # Padded cost is 20 KiB: fits the 24 KiB total but not a 12 KiB share.
    assert client.batch_get(["large"], [1], [12288]) == [True]


@pytest.mark.parametrize("batch_limit,size", [(0, 20000), (8, 9)])
def test_oversized_object_is_rejected_before_any_submission(client, batch_limit, size):
    client._config.max_get_batch_bytes = batch_limit
    client.zero_copy_get_impl = lambda *args: pytest.fail("unexpected SDK call")
    with pytest.raises(ValueError):
        client.batch_get(["small", "large"], [1, 2], [1, size])


@pytest.mark.parametrize("recovery_lane", [False, True])
def test_saturated_outer_admission_respects_decode_recovery_lane(client, monkeypatch, recovery_lane):
    client._max_outer_get_lanes = client._get_concurrency = 1
    client._peer_suspect_ns = 1_000_000
    client._config.get_recovery_lane = recovery_lane
    monkeypatch.setattr(client, "_lookup_key_peers", lambda keys: {k: (k,) for k in keys})
    entered, release = Event(), Event()
    recovery_entered = Event()
    sdk_keys = []

    def get(keys, pointers, sizes):
        sdk_keys.extend(keys)
        if keys == ["offline"]:
            entered.set()
            assert release.wait(5)
        if keys == ["healthy"]:
            recovery_entered.set()
            assert release.wait(5)
        return sizes

    def await_wedged_lanes(count):
        deadline = monotonic() + 2
        while not client.all_read_lanes_wedged(count):
            assert monotonic() < deadline
            sleep(0.001)

    client.zero_copy_get_impl = get
    with ThreadPoolExecutor(max_workers=2) as caller:
        blocked = caller.submit(client.batch_get, ["offline"], [1], [1])
        try:
            assert entered.wait(2)
            await_wedged_lanes(1)
            recovery = caller.submit(client.batch_get_with_status, ["healthy"], [2], [1])
            if recovery_lane:
                assert recovery_entered.wait(2)
                await_wedged_lanes(2)
                assert client.batch_get_with_status(["third"], [3], [1]) == [None]
            else:
                assert recovery.result(timeout=2) == [None]
            assert not blocked.done()
            assert sdk_keys == (["offline", "healthy"] if recovery_lane else ["offline"])
        finally:
            release.set()
        assert blocked.result(timeout=2) == [True]
        assert recovery.result(timeout=2) == [1 if recovery_lane else None]
