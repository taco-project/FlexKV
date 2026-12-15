from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.flexkv_cpu_test_support import load_control_plane

# Gloo rank processes use spawn and do not inherit the pytest plugin.
load_control_plane()

from flexkv.integration.sglang.async_store import StoreLedger
from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.common.request import KVResponseStatus
from flexkv.common.type import MatchResultAccel

pytestmark = pytest.mark.unit


def test_device_prefix_agreement_avoids_collective_for_one_rank():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(needs_sync=False, all_reduce_minmax=MagicMock())
    assert connector.agree_device_prefix_length(97280, rid="r") == 97280
    connector._sync_ctx.all_reduce_minmax.assert_not_called()


def test_device_prefix_agreement_requires_identical_swa_boundary():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(needs_sync=True, all_reduce_minmax=MagicMock(return_value=(97280,97280)))
    assert connector.agree_device_prefix_length(97280, rid="r") == 97280
    connector._sync_ctx.all_reduce_minmax.return_value = (0,97280)
    assert connector.agree_device_prefix_length(97280, rid="r") == 0
    assert connector.agree_device_prefix_length(0, rid="r") == 0
    assert connector._device_prefix_mismatch_count == 2


def test_store_checkpoint_one_vote_preserves_lengths_and_unanimous_reuse():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    reduce = MagicMock()
    connector._sync_ctx = SimpleNamespace(needs_sync=False, all_reduce_minmax=reduce)
    assert connector.agree_store_checkpoint(256, True, rid="r") == (256, True)
    assert connector.agree_store_checkpoint(0, True, rid="r") == (0, False)
    reduce.assert_not_called()
    connector._sync_ctx.needs_sync = True
    # The low bit tracks duplicate agreement for an identical page boundary.
    for local, duplicate, result, expected in (
        (256, True, (513, 513), (256, True)),
        (256, True, (512, 513), (256, False)),
        (256, False, (512, 512), (256, False)),
        (512, False, (513, 1024), (0, False)),
        (0, False, (0, 513), (0, False)),
        (0, False, (0, 0), (0, False)),
    ):
        reduce.reset_mock()
        reduce.return_value = result
        assert connector.agree_store_checkpoint(local, duplicate, rid="r") == expected
        reduce.assert_called_once_with(2 * local + int(duplicate))
    assert connector._device_prefix_mismatch_count == 2


def _compare_store_votes(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank)
    try:
        comm = FlexKVComm.__new__(FlexKVComm)
        comm.needs_sync = True
        comm.attn_cp_cpu_group = comm.attn_tp_cpu_group = dist.group.WORLD
        comm.pp_size = 1
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector._sync_ctx = comm
        cases = (
            ([0] * 4, [False] * 4, (0, False)),
            ([256] * 4, [True] * 4, (256, True)),
            ([256] * 4, [False, True, True, True], (256, False)),
            ([256, 256, 512, 512], [True, True, False, False], (0, False)),
            ([0, 98304, 98304, 98304], [False] * 4, (0, False)),
            ([147456] * 4, [False] * 4, (147456, False)),
        )
        for comm.attn_tp_size, comm.attn_cp_size in ((1, 4), (4, 1)):
            for lengths, duplicates, expected in cases:
                local = lengths[rank]
                duplicate = duplicates[rank]
                combined = connector.agree_store_checkpoint(local, duplicate, rid="vote")
                length = connector.agree_device_prefix_length(local, rid="vote")
                separate = (length, bool(length and connector.sync_load_ready(duplicate)))
                assert combined == separate == expected
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_store_vote_matches_two_collectives_on_tp4_and_cp4(tmp_path):
    torch.multiprocessing.spawn(
        _compare_store_votes, args=((tmp_path / "store-checkpoint").as_uri(),), nprocs=4, join=True
    )


def _follower_connector(payload):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector.kv_manager = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        should_send_slot_mapping_to_remote=False,
        scatter=MagicMock(return_value=payload),
    )
    connector._inflight_stores = {}
    connector._inflight_store_contexts = {}
    connector._async_store_ledger = None
    connector._new_op_context = MagicMock(
        return_value=SimpleNamespace(task_id=-1)
    )
    connector._log_cache_op = MagicMock()
    return connector


def test_async_store_slot_mapping_support_is_topology_driven():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(is_pp_active=False)
    connector._swa_kv_pool = None

    assert connector.supports_async_store_slot_mapping is True

    connector._sync_ctx.is_pp_active = True
    assert connector.supports_async_store_slot_mapping is False

    connector._sync_ctx.is_pp_active = False
    connector._swa_kv_pool = object()
    assert connector.supports_async_store_slot_mapping is False


@pytest.mark.parametrize("token_ids", [[1, 2, 3, 4], array("q", [1, 2, 3, 4])], ids=["list", "array"])
def test_store_start_tracks_task_on_nonleader_rank(token_ids):
    payload = {
        "rid": "request",
        "task_id": 17,
        "active": True,
        "slot_count": 4,
        "unmatched_count": 2,
        "unmatched_mask": [],
        "error": "",
    }
    connector = _follower_connector(payload)

    task_id = connector.store_kv(
        "request", token_ids, torch.arange(4, dtype=torch.int64)
    )

    assert task_id == 17
    assert connector._inflight_stores == {"request": 17}
    connector._sync_ctx.scatter.assert_called_once_with(
        {
            "rid": "request",
            "task_id": -1,
            "active": False,
            "slot_count": 4,
            "unmatched_count": 0,
            "unmatched_mask": [],
            "error": "",
        },
        channel=FlexKVScatterChannel.STORE_START,
    )


@pytest.mark.parametrize("match", [None, MatchResultAccel(num_matched_blocks=2)], ids=["ordinary", "prepared"])
@pytest.mark.parametrize("use_ledger", [False, True], ids=["direct", "ledger"])
@pytest.mark.parametrize(
    "token_ids",
    [
        [1, 2, 3, 4],
        array("q", [1, 2, 3, 4]),
        array("q", [(1 << 32) | 2, (2 << 32) | 3, (3 << 32) | 4, (4 << 32) | 5]),
    ],
    ids=["list", "array", "bigram-array"],
)
def test_store_leader_accepts_pinned_sideband_cpu_mapping(match, use_ledger, token_ids):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector._swa_kv_pool = None
    connector._profile_store_stages = False
    connector.kv_manager = MagicMock()
    connector.kv_manager.put_match.return_value = (
        17,
        np.asarray([True, False, True, False], dtype=np.bool_),
    )
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
        should_send_slot_mapping_to_remote=False,
        is_cross_node_pp=False,
    )
    connector._inflight_stores = {}
    connector._inflight_store_contexts = {}
    connector._new_op_context = MagicMock(
        return_value=SimpleNamespace(task_id=-1)
    )
    connector._log_cache_op = MagicMock()
    cpu_mapping = torch.tensor([4, 5, 8, 9], dtype=torch.int64)

    if use_ledger:
        ledger = StoreLedger(
            connector, type(connector).store_kv, type(connector)._check_completed_stores
        )
        pending = SimpleNamespace(
            store_key="request",
            token_ids=token_ids,
            cpu_indices=cpu_mapping,
            swa_indices=None,
            sglang_req_id="request",
            namespace=["tenant"],
        )
        assert ledger._execute(pending, prepared_remote_match=match) == 17
        owner = ledger.shadow
        assert pending.token_ids is token_ids
    else:
        assert connector.store_kv(
            "request", token_ids, cpu_mapping, namespace=["tenant"], prepared_remote_match=match
        ) == 17
        owner = connector
    assert owner._inflight_stores == {"request": 17}
    match_args = connector.kv_manager.put_match.call_args.kwargs
    assert match_args["namespace"] == ["tenant"]
    assert match_args["token_ids"].dtype == np.int64
    np.testing.assert_array_equal(match_args["token_ids"], np.asarray(token_ids, dtype=np.int64))
    if match is None:
        assert "prepared_remote_match" not in match_args
    else:
        assert match_args["prepared_remote_match"] is match
    launch = connector.kv_manager.launch.call_args.kwargs
    assert launch["slot_mappings"][0].tolist() == [4, 8]
    assert launch["swa_slot_mappings"] == [None]


def test_lookup_accepts_sglang_array_token_ids():
    connector = _follower_connector(torch.tensor([-1, 0], dtype=torch.int64))
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    token_ids = array("q", [1, 2, 3, 4])

    assert connector.lookup_kv(
        token_ids,
        torch.ones(len(token_ids), dtype=torch.bool),
        rid="request",
    ) == (-1, 0)
    connector._log_cache_op.assert_called_once()


def test_prefetch_start_accepts_legacy_manager_result_with_planned_tokens():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._prefetch_enabled = True
    connector.kv_manager = MagicMock()
    connector.kv_manager.prefetch_async.return_value = (23, 256)
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
    )
    connector._ongoing_prefetches = {}
    connector._prefetch_contexts = {}
    connector._prefetch_planned_tokens = {}
    connector._prefetch_loaded_tokens = {}
    context = SimpleNamespace(task_id=-1)
    connector._new_op_context = MagicMock(return_value=context)
    connector._log_cache_op = MagicMock()

    task_id = connector.prefetch_async("request", [1, 2, 3], namespace=["tenant"])

    assert connector.kv_manager.prefetch_async.call_args.kwargs["namespace"] == ["tenant"]
    assert task_id == 23
    assert context.task_id == 23
    assert connector._ongoing_prefetches == {"request": 23}
    assert connector._prefetch_contexts == {"request": context}
    assert connector._prefetch_planned_tokens == {"request": 256}


def test_prefetch_completion_reports_loaded_tokens_once():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._prefetch_enabled = True
    connector.kv_manager = MagicMock()
    connector.kv_manager.try_wait.return_value = {
        23: SimpleNamespace(
            status=KVResponseStatus.SUCCESS,
            return_mask=np.ones(256, dtype=np.bool_),
        )
    }
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
    )
    connector._ongoing_prefetches = {"request": 23}
    connector._prefetch_contexts = {
        "request": SimpleNamespace(task_id=23)
    }
    connector._prefetch_planned_tokens = {"request": 0}
    connector._prefetch_loaded_tokens = {}
    connector._new_op_context = MagicMock()
    connector._pop_context = MagicMock(
        return_value=SimpleNamespace(task_id=23)
    )
    connector._log_cache_op = MagicMock()

    assert connector.check_prefetch_progress("request") is True
    assert connector.pop_prefetch_loaded_tokens("request") == 256
    assert connector.pop_prefetch_loaded_tokens("request") == 0


def test_prefetch_completion_reports_partial_remote_prefix():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._prefetch_enabled = True
    connector.kv_manager = MagicMock()
    connector.kv_manager.try_wait.return_value = {
        23: SimpleNamespace(
            status=KVResponseStatus.SUCCESS,
            return_mask=np.asarray([True] * 192 + [False] * 64),
        )
    }
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
    )
    connector._ongoing_prefetches = {"request": 23}
    connector._prefetch_contexts = {
        "request": SimpleNamespace(task_id=23)
    }
    connector._prefetch_planned_tokens = {"request": 0}
    connector._prefetch_loaded_tokens = {}
    connector._new_op_context = MagicMock()
    connector._pop_context = MagicMock(
        return_value=SimpleNamespace(task_id=23)
    )
    connector._log_cache_op = MagicMock()

    assert connector.check_prefetch_progress("request") is True
    assert connector.pop_prefetch_loaded_tokens("request") == 192


def test_duplicate_lookup_cancels_replaced_held_task():
    """A repeated SGLang match for one rid must not orphan the first lock."""
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector._swa_kv_pool = None
    connector.kv_manager = MagicMock()
    connector.kv_manager.get_match.side_effect = [
        (41, np.ones(4, dtype=np.bool_)),
        (42, np.ones(4, dtype=np.bool_)),
    ]
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=False,
    )
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    contexts = [
        SimpleNamespace(task_id=-1, operation="lookup"),
        SimpleNamespace(task_id=-1, operation="lookup"),
    ]
    connector._new_op_context = MagicMock(side_effect=contexts)
    connector._log_cache_op = MagicMock()

    mask = torch.ones(4, dtype=torch.bool)
    assert connector.lookup_kv([1, 2, 3, 4], mask, rid="same", namespace=["tenant"]) == (41, 4)
    assert connector.lookup_kv([1, 2, 3, 4], mask, rid="same", namespace=["tenant"]) == (42, 4)

    assert connector.kv_manager.get_match.call_args.kwargs["namespace"] == ["tenant"]
    connector.kv_manager.cancel.assert_called_once_with([41])
    assert connector._pending_lookups == {"same": 42}
    assert connector._pending_lookup_contexts == {"same": contexts[1]}
    assert contexts[0].operation == "load"
    assert any(
        call.args[1:3] == ("complete", "cancelled")
        and call.kwargs.get("reason") == "lookup_replaced"
        for call in connector._log_cache_op.call_args_list
    )

    connector.release_pending("same")
    assert connector.kv_manager.cancel.call_args_list == [
        (([41],), {}),
        (([42],), {}),
    ]
    assert connector._pending_lookups == {}
    assert connector._pending_lookup_contexts == {}


def test_store_completion_clears_nonleader_tracking():
    connector = _follower_connector(["request"])
    connector._sync_ctx.is_sync_leader = False
    connector._inflight_stores = {"request": 17}
    connector._inflight_store_contexts = {"request": object()}

    assert connector.check_completed_stores() == ["request"]
    assert connector._inflight_stores == {}
    assert connector._inflight_store_contexts == {}
    connector._sync_ctx.scatter.assert_called_once_with(
        [], channel=FlexKVScatterChannel.STORE_COMPLETION
    )


@pytest.mark.parametrize(
    "local_ready, minimum", [([], 0), (["first"], 1), (["first", "second"], 1)]
)
def test_combined_store_events_uses_one_frame_and_all_rank_ready_prefix(
    local_ready, minimum
):
    frame = {
        "completed_rids": ["request"],
        "ready_rids": ["first", "second"],
    }
    connector = _follower_connector(frame)
    connector._inflight_stores = {"request": 17}
    connector._inflight_store_contexts = {"request": object()}
    connector._sync_ctx.all_reduce_min = MagicMock(return_value=minimum)

    assert connector.poll_store_events(local_ready) == (
        ["request"], ["first", "second"][:minimum]
    )
    assert connector._inflight_stores == {}
    assert connector._inflight_store_contexts == {}
    connector._sync_ctx.scatter.assert_called_once_with(
        {"completed_rids": [], "ready_rids": []},
        channel=FlexKVScatterChannel.STORE_EVENTS,
    )
    connector._sync_ctx.all_reduce_min.assert_called_once_with(len(local_ready))


@pytest.mark.parametrize("completed, ready", [([], []), (["request"], [])])
def test_combined_store_events_without_ready_does_not_vote(completed, ready):
    connector = _follower_connector(
        {"completed_rids": completed, "ready_rids": ready}
    )
    connector._inflight_stores = {"request": 17}
    connector._inflight_store_contexts = {"request": object()}
    connector._sync_ctx.all_reduce_min = MagicMock()
    assert connector.poll_store_events([]) == (completed, ready)
    connector._sync_ctx.scatter.assert_called_once()
    connector._sync_ctx.all_reduce_min.assert_not_called()
    assert bool(connector._inflight_stores) is (not completed)


@pytest.mark.parametrize("needs_sync", [False, True])
def test_combined_store_events_leader_preserves_source_completion_and_tails(needs_sync):
    connector = _follower_connector(None)
    connector._sync_ctx.is_sync_leader = True
    connector._sync_ctx.needs_sync = needs_sync
    connector._sync_ctx.scatter.side_effect = lambda frame, **_: frame
    connector._sync_ctx.all_reduce_min = MagicMock(return_value=1)
    connector.kv_manager = MagicMock()
    response = SimpleNamespace(status=KVResponseStatus.SUCCESS)
    connector.kv_manager.wait.return_value = {17: response}
    connector._inflight_stores = {"request": 17, "running": 18}
    connector._inflight_store_contexts = {
        "request": SimpleNamespace(task_id=17), "running": SimpleNamespace(task_id=18)
    }
    connector._track_store_tail = MagicMock()

    assert connector.poll_store_events(["first"]) == (
        ["request"], ["first"]
    )
    connector.kv_manager.wait.assert_called_once_with(
        [17, 18], timeout=0.0, completely=False
    )
    assert connector._inflight_stores == {"running": 18}
    connector._track_store_tail.assert_called_once()
    assert connector._track_store_tail.call_args.args[0] == 17
    assert connector._sync_ctx.scatter.call_count == int(needs_sync)
    assert connector._sync_ctx.all_reduce_min.call_count == int(needs_sync)


def test_combined_store_events_keeps_empty_completion_skip_and_ready_protocol(monkeypatch):
    monkeypatch.setenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", "1")
    connector = _follower_connector(["request"])
    connector._sync_ctx.is_pp_active = False
    connector._sync_ctx.all_reduce_min = MagicMock(return_value=0)
    assert connector.poll_store_events([]) == ([], [])
    connector._sync_ctx.scatter.assert_called_once_with(
        [], channel=FlexKVScatterChannel.STORE_READY
    )
    connector._sync_ctx.all_reduce_min.assert_called_once_with(0)


def test_combined_store_events_rejects_existing_async_ledger():
    connector = _follower_connector(None)
    connector._async_store_ledger = SimpleNamespace(poll=MagicMock())
    with pytest.raises(RuntimeError, match="Async store ledger"):
        connector.poll_store_events([])
    connector._sync_ctx.scatter.assert_not_called()
    connector._async_store_ledger.poll.assert_not_called()


@pytest.mark.parametrize("source", ["local", "received"])
@pytest.mark.parametrize(
    "frame",
    [
        {},
        {"completed_rids": []},
        {"ready_rids": []},
        {"completed_rids": "request", "ready_rids": []},
        {"completed_rids": [], "ready_rids": "request"},
    ],
)
def test_combined_store_event_frame_rejects_malformed_payload(frame, source):
    comm = FlexKVComm.__new__(FlexKVComm)
    comm.world_rank = 0
    with pytest.raises(TypeError, match="invalid store event frame"):
        comm._validate_scatter_payload(
            frame, FlexKVScatterChannel.STORE_EVENTS, source=source
        )


def test_combined_store_event_frame_accepts_valid_payload_and_isolates_tags():
    comm = FlexKVComm.__new__(FlexKVComm)
    comm.world_rank = 0
    frame = {"completed_rids": ["done"], "ready_rids": ["ready"]}
    comm._validate_scatter_payload(frame, FlexKVScatterChannel.STORE_EVENTS, source="local")
    tags = {comm._scatter_tag(comm._TAG_TP, channel) for channel in FlexKVScatterChannel}
    assert len(tags) == len(FlexKVScatterChannel)


def test_combined_store_event_validation_does_not_scan_ids():
    class UnscannableList(list):
        def __iter__(self):
            raise AssertionError("validation must not scan IDs")

    comm = FlexKVComm.__new__(FlexKVComm)
    comm.world_rank = 0
    frame = {
        "completed_rids": UnscannableList(["done"]),
        "ready_rids": UnscannableList(["ready"]),
        "unused": True,
    }
    comm._validate_scatter_payload(frame, FlexKVScatterChannel.STORE_EVENTS, source="local")


def test_store_ready_uses_leader_payload_and_dedicated_channel():
    connector = _follower_connector(["request"])

    assert connector.sync_ready_store_rids(["ignored-on-follower"]) == ["request"]
    connector._sync_ctx.scatter.assert_called_once_with(
        [], channel=FlexKVScatterChannel.STORE_READY
    )


def test_store_reset_waits_for_leader_drain_on_follower():
    connector = _follower_connector(None)
    connector._sync_ctx.scatter.side_effect = [
        {"ok": True, "error": ""},
        {"ok": True, "error": ""},
    ]
    connector._launched_load_tids = []
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    connector._prefetch_contexts = {}
    connector._ongoing_prefetches = {}
    connector._inflight_loads = {}
    connector._completed_layerwise = {}
    connector._launched_load_contexts = {}
    connector._inflight_stores = {"request": 17}
    connector._inflight_store_contexts = {"request": object()}
    connector.layer_done_counter = None

    connector.reset()

    assert connector._sync_ctx.scatter.call_args_list[1].kwargs == {
        "channel": FlexKVScatterChannel.STORE_RESET,
        "blocking": True,
        "skip_pp": True,
    }
    assert connector._inflight_stores == {}


def test_empty_completion_poll_skips_frames_but_retains_active_ownership(monkeypatch):
    monkeypatch.setenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", "1")
    connector = _follower_connector([])
    connector._sync_ctx.is_pp_active = False
    for _ in range(7):
        assert connector.check_completed_stores() == []
    connector._sync_ctx.scatter.assert_not_called()
    connector._inflight_stores = {"request": 17}
    connector._inflight_store_contexts = {"request": object()}
    assert connector.check_completed_stores() == []
    assert connector._inflight_stores == {"request": 17}
    connector._sync_ctx.scatter.return_value = ["request"]
    assert connector.check_completed_stores() == ["request"]
    assert not connector._inflight_stores
    calls = connector._sync_ctx.scatter.call_count
    for _ in range(13):
        assert connector.check_completed_stores() == []
    assert connector._sync_ctx.scatter.call_count == calls


def test_empty_completion_optimization_keeps_pp_and_unknown_protocol(monkeypatch):
    monkeypatch.setenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", "1")
    for topology in (True, None):
        connector = _follower_connector([])
        if topology is not None:
            connector._sync_ctx.is_pp_active = topology
        assert connector.skip_empty_store_polls is False
        assert connector.check_completed_stores() == []
        connector._sync_ctx.scatter.assert_called_once()


def test_dsv41_default_skips_only_replicated_empty_nonpp_ledger(monkeypatch):
    monkeypatch.delenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", raising=False)
    for profile, expected in [("dsv41", True), ("glm52", False), ("", False)]:
        monkeypatch.setenv("FLEXKV_L2_PROFILE", profile)
        connector = _follower_connector([])
        connector._sync_ctx.is_pp_active = False
        assert connector.skip_empty_store_completion_polls is expected
        # Local preparations still participate in distributed STORE_READY.
        assert connector.skip_empty_store_polls is False
        connector._sync_ctx.is_pp_active = True
        assert connector.skip_empty_store_completion_polls is False


def test_preparation_skip_requires_no_collective_participation(monkeypatch):
    monkeypatch.setenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", "1")
    for needs_sync in (True, False, None):
        connector = _follower_connector([])
        connector._sync_ctx.is_pp_active = False
        if needs_sync is not None:
            connector._sync_ctx.needs_sync = needs_sync
        else:
            del connector._sync_ctx.needs_sync
        assert connector.skip_empty_store_completion_polls is True
        assert connector.skip_empty_store_polls is (needs_sync is False)


def test_disabling_idle_capability_keeps_both_protocol_paths(monkeypatch):
    monkeypatch.setenv("FLEXKV_SKIP_EMPTY_STORE_POLLS", "0")
    connector = _follower_connector([])
    connector._sync_ctx.is_pp_active = False
    connector._sync_ctx.needs_sync = False
    assert connector.skip_empty_store_completion_polls is False
    assert connector.skip_empty_store_polls is False
