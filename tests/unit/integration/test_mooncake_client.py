"""MooncakeStoreClient against a fake SDK and a fake etcd: exact-length reads,
byte-bounded batches, bounded parallel GETs that never release a destination
while an accepted SDK call may still write it, and master discovery."""
import base64
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from types import SimpleNamespace

import pytest

import flexkv.external.mooncake_store_utils as mc
from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig
from flexkv.transfer.backends import MooncakeStoreBackend

@pytest.fixture
def make_client(monkeypatch):
    made = []

    def make(concurrency=1, inflight=2 * 12288, raw_limit=8, get=None, put=None, exists=()):
        monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", str(concurrency))
        monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(inflight))
        for name in ("setup", "check_server", "warm_up"):
            monkeypatch.setattr(MooncakeStoreClient, name, lambda self: None)
        c = MooncakeStoreClient(MooncakeStoreConfig(max_get_batch_bytes=raw_limit,
                                                    max_put_batch_bytes=raw_limit))
        c.calls = []

        def sdk(op, results):
            def call(keys, pointers, sizes):
                c.calls.append((op, list(keys), list(pointers), list(sizes)))
                return [results[k] for k in keys] if results else (
                    list(sizes) if op == "get" else [0] * len(keys))
            return call
        c._store = SimpleNamespace(batch_get_into=sdk("get", get), batch_put_from=sdk("put", put),
                                   batch_is_exist=lambda keys: [int(k in exists) for k in keys])
        c._is_setup = True
        made.append(c)
        return c
    yield make
    for c in made:
        c.shutdown_get_workers()


@pytest.mark.parametrize("limit,groups", [(8, [["a", "b"], ["c"], ["d"]]),
                                          (0, [["a", "b", "c", "d"]])])
def test_get_batches_keep_order_within_the_byte_limit(make_client, limit, groups):
    c = make_client(raw_limit=limit, get={"a": 4, "b": -1, "c": 4, "d": 5})
    assert c.batch_get(list("abcd"), [10, 20, 30, 40], [4, 4, 4, 5]) == [True, False, True, True]
    assert [call[1] for call in c.calls] == groups
    assert [p for call in c.calls for p in call[2]] == [10, 20, 30, 40]
    # A short, long or failed read of one object is a miss; it is not retried.
    assert [c.get(k, 100, 4) for k in "abd"] == [True, False, False]


def test_put_skips_existing_keys_and_reports_per_key(make_client):
    c = make_client(put={"a": 0, "c": -1, "d": 0}, exists=["b"])
    assert c.batch_put(list("abcd"), [10, 20, 30, 40], [4, 4, 5, 4]) == [True, True, False, True]
    assert [call[1] for call in c.calls] == [["a"], ["c"], ["d"]]
    assert c.put("a", 10, 4) is True


@pytest.mark.parametrize("op", ["batch_get", "batch_put"])
@pytest.mark.parametrize("sizes", [[4], [4, 0], [4, -1], [4, 9]])
def test_invalid_buffers_fail_before_any_io(make_client, op, sizes):
    c = make_client()
    with pytest.raises(ValueError):
        getattr(c, op)(["a", "b"], [10, 20], sizes)
    assert getattr(c, op)([], [], []) == [] and c.calls == []


@pytest.mark.parametrize("failure", ["sdk", "result_count"])
def test_every_accepted_call_drains_before_an_error_escapes(make_client, failure):
    c = make_client(concurrency=2)
    entered, release, failed = Event(), Event(), Event()

    def get(keys, ptrs, sizes):
        if keys == ["a"]:
            assert entered.wait(5)
            failed.set()
            if failure == "sdk":
                raise RuntimeError("injected SDK failure")
            return []
        entered.set()
        assert release.wait(5)
        return sizes
    c._store.batch_get_into = get
    with ThreadPoolExecutor(max_workers=1) as caller:
        result = caller.submit(c.batch_get, list("ab"), [1, 2], [1, 1])
        try:
            assert failed.wait(5)
            assert not result.done(), "buffers released before the accepted SDK call drained"
        finally:
            release.set()
        with pytest.raises(RuntimeError):
            result.result(timeout=5)


def test_closed_client_never_sets_up_again_and_query_clients_stay_serial(
        make_client, monkeypatch):
    c = make_client(concurrency=2)
    c.shutdown_get_workers()
    c._is_setup = False
    monkeypatch.setattr(c, "_ensure_setup", lambda: pytest.fail("setup after shutdown"))
    with pytest.raises(RuntimeError, match="closed"):
        c.batch_get(["a"], [1], [1])
    query = MooncakeStoreClient(MooncakeStoreConfig(), query_only=True)
    assert (query._get_concurrency, query._get_executor) == (1, None)


def test_backend_drains_gets_before_unregistering_destinations():
    events = []
    backend = MooncakeStoreBackend.__new__(MooncakeStoreBackend)
    backend.mooncake_client = SimpleNamespace(
        shutdown_get_workers=lambda: events.append("drained"),
        unregister_buffer=lambda ptr: events.append(ptr) if events else pytest.fail("not drained"))
    backend._registered_regions = [(1, 4096), (2, 4096)]
    backend.shutdown()
    assert events == ["drained", 2, 1] and backend._registered_regions == []


DEFAULT_KEY = "mooncake-store/mooncake_cluster/master_view"


def _client(master_addr, **kwargs):
    c = MooncakeStoreClient.__new__(MooncakeStoreClient)
    c._config = MooncakeStoreConfig(master_addr=master_addr, **kwargs)
    return c


def _response(body=None, text="", error=None):
    def raise_for_status():
        if error:
            raise error
    return SimpleNamespace(json=lambda: body or {}, text=text, raise_for_status=raise_for_status)


def _view(value):
    return _response({"kvs": [{"key": "k", "value": base64.b64encode(value.encode()).decode()}]})


@pytest.fixture
def etcd(monkeypatch):
    """Route etcd range requests to per-endpoint handlers and record them."""
    calls, handlers = [], {}
    monkeypatch.delenv("MC_STORE_CLUSTER_ID", raising=False)

    def post(url, json=None, timeout=None):
        endpoint = url[:-len("/v3/kv/range")]
        calls.append((endpoint, base64.b64decode(json["key"]).decode()))
        handler = handlers[endpoint]
        result = handler() if callable(handler) else handler
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(mc.requests, "post", post)
    return calls, handlers


@pytest.mark.parametrize("addr,expected", [
    ("etcd://10.0.0.1:2379;10.0.0.2:2379", ["http://10.0.0.1:2379", "http://10.0.0.2:2379"]),
    ("etcd://a:2379; b:2379 ,c:2379;", ["http://a:2379", "http://b:2379", "http://c:2379"]),
    ("etcd://h1", ["http://h1:2379"]),
    ("etcd://[::1]", ["http://[::1]:2379"]),
    ("etcd://https://h1:2380/", ["https://h1:2380"]),
    ("10.0.0.1:50051", []),
])
def test_etcd_endpoints_are_parsed_from_master_addr(addr, expected):
    assert _client(addr)._etcd_endpoints() == expected
    if not expected:  # a direct master address
        assert _client(addr)._resolve_master_host() == "10.0.0.1"


@pytest.mark.parametrize("handlers,leader", [
    ({"http://a:2379": ConnectionError("down"), "http://b:2379": _view("10.9.9.9:50051")},
     "10.9.9.9"),
    ({"http://a:2379": _view("[fd00::1]:50051")}, "[fd00::1]"),
    ({"http://a:2379": _response(error=RuntimeError("401"))}, None),
    ({"http://a:2379": _response({})}, None),
    ({"http://a:2379": _response({"kvs": [{"key": "k"}]})}, None),  # gateway drops empty value
])
def test_master_is_resolved_from_the_first_answering_endpoint(etcd, handlers, leader):
    calls, routes = etcd
    routes.update(handlers)
    assert _client("etcd://" + ";".join(h[7:] for h in handlers))._resolve_master_host() == leader
    assert calls == [(endpoint, DEFAULT_KEY) for endpoint in handlers]


def test_check_server_waits_for_election_and_follows_a_leader_change(etcd, monkeypatch):
    _, handlers = etcd
    views = iter([_response({}), _view("10.0.0.5:50051"), _view("10.0.0.6:50051")])
    handlers["http://h:2379"] = lambda: next(views)
    probed = []

    def get(url, timeout=None):
        probed.append(url)
        if "10.0.0.5" in url:
            raise mc.requests.ConnectionError("old leader gone")
        return _response(text="segment")
    monkeypatch.setattr(mc.requests, "get", get)
    monkeypatch.setattr(mc.time, "sleep", lambda _: None)
    _client("etcd://h:2379", global_segment_size=0).check_server()
    assert probed == [f"http://10.0.0.{i}:9003/get_all_segments" for i in (5, 6)]

    handlers["http://h:2379"] = _response({})
    monkeypatch.setattr(mc, "SETUP_TIMEOUT", 0)
    with pytest.raises(ValueError, match="timeout"):
        _client("etcd://h:2379").check_server()


def test_readiness_skips_http_errors_and_empty_segment_lists(monkeypatch):
    responses = iter([_response(text="unavailable", error=mc.requests.HTTPError("503")),
                      _response(text="  "), _response(text="segment")])
    monkeypatch.setattr(mc.requests, "get", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(mc.time, "sleep", lambda _: None)
    _client("10.0.0.1:50051", global_segment_size=0).check_server()
    assert next(responses, None) is None


def test_a_stalled_readiness_probe_times_out_and_keeps_its_slot(monkeypatch):
    entered, release, slots, attempts = Event(), Event(), BoundedSemaphore(1), []

    def stalled(*args, **kwargs):
        attempts.append(1)
        entered.set()
        release.wait(timeout=5)
        return _response(text="segment")
    monkeypatch.setattr(mc, "_readiness_probe_slots", slots)
    monkeypatch.setattr(mc, "SETUP_TIMEOUT", 0.2)
    monkeypatch.setattr(mc.requests, "get", stalled)
    client = _client("10.0.0.1:50051", global_segment_size=0)
    try:
        for _ in range(2):
            with pytest.raises(ValueError, match="timeout"):
                client.check_server()
        assert entered.is_set() and attempts == [1]
    finally:
        release.set()
        assert slots.acquire(timeout=2)  # the probe hands its slot back once it returns
        slots.release()
