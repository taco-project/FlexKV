"""CPU-probe negotiation, response validation and leader/follower manifests."""

from contextlib import nullcontext
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.block import SequenceMeta
from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.server.client import KVDPClient
from flexkv.server.request import (
    CpuPrefixProbeRequest,
    CpuPrefixProbeResponse,
    CpuPrefixProbeSpec,
    PrefetchControlRequest,
)
from flexkv.server.server import KVServer

pytestmark = pytest.mark.unit


def client(response=None):
    c = KVDPClient.__new__(KVDPClient)
    c._rpc_lock = nullcontext()
    c.dp_client_id = 0
    c.send_to_server = Mock()
    c.recv_from_server = Mock()
    c.recv_from_server.recv_pyobj.return_value = response or CpuPrefixProbeResponse([64], [None])
    c.prefetch_control = Mock(return_value={"protocol_version": 1, "supported": True})
    return c


def query():
    return CpuPrefixProbeSpec(np.array([1], dtype=np.int64), 0, 1, 64)


def test_older_server_is_negotiated_once_without_sending_unknown_request_class():
    c = client()
    c.prefetch_control.side_effect = RuntimeError("ValueError: unknown prefetch control action")
    for _ in range(2):
        with pytest.raises(NotImplementedError, match="does not support"):
            c.peek_cpu_prefix_batch([query()])
    c.prefetch_control.assert_called_once_with("cpu_prefix_probe_capabilities")
    c.send_to_server.send_pyobj.assert_not_called()
    c.recv_from_server.recv_pyobj.assert_not_called()


def test_supported_server_uses_one_discovery_then_persistent_batch_rpc():
    c = client()
    for _ in range(2):
        assert c.peek_cpu_prefix_batch([query()]) == ([64], [None])
    c.prefetch_control.assert_called_once()
    assert c.send_to_server.send_pyobj.call_count == 2
    assert isinstance(c.send_to_server.send_pyobj.call_args.args[0], CpuPrefixProbeRequest)


@pytest.mark.parametrize("response", [
    CpuPrefixProbeResponse([True], [None]),
    CpuPrefixProbeResponse([-1], [None]),
    CpuPrefixProbeResponse([], []),
    CpuPrefixProbeResponse([None], [42]),
    CpuPrefixProbeResponse(error_msg="unavailable"),
    object(),
])
def test_bad_response_is_rejected(response):
    with pytest.raises(RuntimeError):
        client(response).peek_cpu_prefix_batch([query()])


def test_empty_batch_does_not_create_control_or_probe_rpc():
    c = client()
    assert c.peek_cpu_prefix_batch([]) == ([], [])
    c.prefetch_control.assert_not_called()
    c.send_to_server.send_pyobj.assert_not_called()


def test_server_capability_does_not_require_chunked_prefetch():
    cache = NS(index_accel=True, tokens_per_block=64,
               cache_config=NS(enable_cpu=True, enable_p2p_cpu=False))
    server = NS(client_manager=NS(client_dict={0: object()}),
                kv_task_engine=NS(cache_engine=cache), _reply_prefetch_control=Mock())
    req = PrefetchControlRequest(0, "ipc:///tmp/flexkv-prefetch-" + "0" * 32,
                                "cpu_prefix_probe_capabilities")
    KVServer._handle_prefetch_control(server, req)
    payload = server._reply_prefetch_control.call_args.args
    assert payload[1] == {"protocol_version": 1, "tokens_per_block": 64, "supported": True}
    assert payload[2] is None


def test_server_rejects_unknown_probe_version_before_reading_index():
    reply, engine = Mock(), Mock()
    server = NS(kv_task_engine=engine, client_manager=NS(get_zmq=lambda _: reply))
    KVServer._handle_cpu_prefix_probe_request(server, CpuPrefixProbeRequest(0, [query()], protocol_version=2))
    engine.peek_cpu_prefix_batch.assert_not_called()
    assert "protocol version" in reply.send_pyobj.call_args.args[0].error_msg


def sync_context(leader, messages):
    c = NS(is_sync_leader=leader, needs_sync=True, world_rank=0 if leader else 1,
           pp_size=1, _cp_leader_ranks=[0, 1], _tp_group_ranks=[], is_cp_leader=leader,
           _TAG_CP=100, _TAG_TP=200)
    c._normalize_scatter_channel = FlexKVComm._normalize_scatter_channel
    c._scatter_tag = FlexKVComm._scatter_tag
    c._validate_scatter_payload = MethodType(FlexKVComm._validate_scatter_payload, c)

    def transport(data, ranks, is_leader, tag, blocking):
        if is_leader:
            messages.append(data)
            return data
        return messages.pop(0)

    c._scatter_group = transport
    c.scatter = MethodType(FlexKVComm.scatter, c)
    return c


def connector(manager, sync=None):
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.page_size = 64
    c._swa_kv_pool = None
    c.kv_manager = manager
    c._sync_ctx = sync or NS(is_sync_leader=True, needs_sync=False)
    c._pending_lookups = {"live": 99}
    c._pending_lookup_contexts = {"live": "unchanged"}
    c._prefetch_result_sessions = {"live": "unchanged"}
    return c


def test_one_host_batch_one_manifest_and_namespace_hashes_without_ownership_changes():
    manager = Mock()
    manager.peek_cpu_prefix_batch.return_value = ([64, 128], [None, None])
    manager.get_match.side_effect = AssertionError("observation must never prepare a GET")
    messages = []
    lead = connector(manager, sync_context(True, messages))
    follow = connector(None, sync_context(False, messages))
    ids = np.arange(256, dtype=np.int64)
    queries = [(ids, 0, 256, ["alpha"]), (ids, 64, 256, ["beta"])]
    assert lead.peek_cpu_prefix_batch(queries) == [64, 128]
    assert follow.peek_cpu_prefix_batch(queries) == [64, 128]
    assert messages == []
    manager.peek_cpu_prefix_batch.assert_called_once()
    manager.get_match.assert_not_called()
    specs = manager.peek_cpu_prefix_batch.call_args.args[0]
    assert specs[0].tokens_per_block == specs[1].tokens_per_block == 64
    for namespace, item in zip((["alpha"], ["beta"]), specs):
        expected = SequenceMeta(ids, 64, namespace).block_hashes.astype(np.int64)
        np.testing.assert_array_equal(item.block_hashes, expected)
    assert lead._pending_lookups == follow._pending_lookups == {"live": 99}
    assert lead._pending_lookup_contexts == {"live": "unchanged"}
    assert lead._prefetch_result_sessions == {"live": "unchanged"}


def test_bad_local_item_is_unknown_while_valid_item_still_probes():
    manager = Mock()
    manager.peek_cpu_prefix_batch.return_value = ([64], [None])
    c = connector(manager)
    ids = np.arange(256, dtype=np.int64)
    assert c.peek_cpu_prefix_batch([(ids, 1, 256, None), (ids, 0, 256, None)]) == [None, 64]
    assert len(manager.peek_cpu_prefix_batch.call_args.args[0]) == 1


def test_window_batches_runtime_reads_but_scatters_once_per_admitted_query():
    manager = Mock()
    manager.peek_cpu_prefix_batch.return_value = ([64, 128], [None, None])
    messages = []
    leader = connector(manager, sync_context(True, messages))
    follower = connector(None, sync_context(False, messages))
    ids = np.arange(256, dtype=np.int64)
    first, second = (ids, 0, 256, ["x"]), (ids, 64, 256, ["y"])
    predict = Mock(return_value=[("second", second)])
    follow_predict = Mock(side_effect=AssertionError("leader-only observation"))
    a = leader.new_admission_probe_window(predict)
    b = follower.new_admission_probe_window(follow_predict)
    for handle, spec, expected in (("first", first, 64), ("second", second, 128)):
        assert a.peek(handle, spec) == expected
        assert len(messages) == 1
        assert b.peek(handle, spec) == expected
        assert not messages
    predict.assert_called_once_with("first")
    follow_predict.assert_not_called()
    manager.peek_cpu_prefix_batch.assert_called_once()
    assert len(manager.peek_cpu_prefix_batch.call_args.args[0]) == 2
    manager.get_match.assert_not_called()


@pytest.mark.parametrize(
    "changed", ["attempt", "begin", "end", "namespace", "null_namespace", "content", "zero", "unknown"]
)
def test_window_rechecks_stale_negative_or_unknown_observations(changed):
    ids = np.arange(256, dtype=np.int64)
    query = (ids, 0, 256, None)
    handle = ("test", 1)
    hit = {"zero": 0, "unknown": None}.get(changed, 128)
    manager = Mock()
    manager.peek_cpu_prefix_batch.side_effect = [
        ([64, hit], [None, "unknown" if hit is None else None]),
        ([64], [None]),
    ]
    c = connector(manager)
    window = c.new_admission_probe_window(lambda anchor: [(handle, query)] if anchor == ("first", 1) else [])
    assert window.peek(("first", 1), query) == 64
    next_query = list(query)
    if changed == "attempt":
        handle = ("test", 2)
    elif changed == "begin":
        next_query[1] = 64
    elif changed == "end":
        next_query[2] = 192
    elif changed == "namespace":
        next_query[3] = ["different"]
    elif changed == "null_namespace":
        next_query[3] = []
    elif changed == "content":
        ids[-1] += 1
    assert window.peek(handle, tuple(next_query)) == 64
    assert [len(c.args[0]) for c in manager.peek_cpu_prefix_batch.call_args_list] == [2, 1]
    assert c._pending_lookups == {"live": 99}


def test_window_recovers_actual_request_from_failed_prediction_or_batch():
    ids = np.arange(256, dtype=np.int64)
    query = (ids, 0, 256, None)
    manager = Mock()
    manager.peek_cpu_prefix_batch.return_value = ([64], [None])
    c = connector(manager)
    window = c.new_admission_probe_window(Mock(side_effect=ValueError("invalid candidate")))
    assert window.peek("real", query) == 64
    manager.peek_cpu_prefix_batch.side_effect = [RuntimeError("batch failed"), ([128], [None])]
    window = c.new_admission_probe_window(lambda _: [("other", query)])
    assert window.peek("real", query) == 128
    assert [len(c.args[0]) for c in manager.peek_cpu_prefix_batch.call_args_list] == [1, 2, 1]


def test_admission_observation_renews_in_bounded_groups_over_long_scans():
    manager = Mock()
    manager.peek_cpu_prefix_batch.side_effect = lambda specs: ([64] * len(specs), [None] * len(specs))
    c = connector(manager)
    ids = np.arange(256, dtype=np.int64)
    query = (ids, 0, 256, None)
    window = c.new_admission_probe_window(lambda first: [(i, query) for i in range(first + 1, min(first + 4, 19))])
    for i in range(19):
        assert window.peek(i, query) == 64
        assert len(window.hints) <= 3
    assert [len(call.args[0]) for call in manager.peek_cpu_prefix_batch.call_args_list] == [4, 4, 4, 4, 3]
