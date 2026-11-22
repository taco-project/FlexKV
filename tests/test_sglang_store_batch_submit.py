from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_sglang_store_sync_prepare import leader

from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import StoreKVRequest


def members():
    return [
        StoreKVRequest(rid, [i] * n, torch.arange(100 + i, 100 + i + n), namespace=[rid])
        for i, (rid, n) in enumerate([("first", 5), ("partial", 1), ("cached", 4), ("last", 4)])
    ]


def manager():
    sdk = MagicMock()

    def put_match(*, token_ids, namespace, token_mask):
        assert token_mask is None and len(token_ids) == 4
        rid = namespace[0]
        masks = {"first": [1, 0, 1, 0], "cached": [0] * 4, "last": [1] * 4}
        return {"first": 17, "cached": 18, "last": 19}[rid], np.array(masks[rid], dtype=bool)

    sdk.put_match.side_effect = put_match
    return sdk


def test_bulk_dispatch_preserves_skips_masks_and_independent_task_ids():
    conn = leader()
    conn.page_size = 4
    conn.kv_manager = manager()
    items = members()
    items[0].swa_indices = torch.arange(4, 9)
    conn._mapped_swa_tail = lambda tensor: tensor
    conn._build_swa_slot_mapping = lambda tensor: None
    assert conn.store_kv_many(items) == [17, -1, -1, 19]
    assert conn._inflight_stores == {"first": 17, "last": 19}
    assert conn.kv_manager.put_match.call_count == 3
    conn.kv_manager.launch.assert_called_once()
    kwargs = conn.kv_manager.launch.call_args.kwargs
    assert kwargs["task_ids"] == [17, 19] and kwargs["as_batch"] is False
    assert [x.tolist() for x in kwargs["slot_mappings"]] == [[100, 102], [103, 104, 105, 106]]
    assert kwargs["swa_slot_mappings"][0].tolist() == [4, 6]
    # A vector launch keeps both child IDs visible to the ordinary completion
    # sweep. Finishing the second D2H first must retain the first source.
    conn._track_store_tail = MagicMock()
    done = SimpleNamespace(status=SimpleNamespace(value="success"))
    conn.kv_manager.wait.return_value = {19: done}
    assert conn.check_completed_stores() == ["last"]
    assert conn._inflight_stores == {"first": 17}
    conn.kv_manager.wait.return_value = {17: done}
    assert conn.check_completed_stores() == ["first"]
    assert not conn._inflight_stores


@pytest.mark.parametrize("mode", ["launch_error", "rid_order", "member_status", "duplicate"])
def test_failed_batch_never_publishes_a_partial_ownership_map(mode):
    conn = leader()
    conn.page_size = 4
    conn.kv_manager = manager()
    conn._build_swa_slot_mapping = lambda tensor: None
    conn._sync_ctx.needs_sync = True
    conn._sync_ctx.all_reduce_min = lambda value: value

    def scatter(frame, *, channel):
        assert channel == FlexKVScatterChannel.STORE_START
        if mode == "rid_order":
            frame["starts"].reverse()
        if mode == "member_status":
            frame["starts"][-1].pop("active")
        return frame

    conn._sync_ctx.scatter = MagicMock(side_effect=scatter)
    if mode == "launch_error":
        conn.kv_manager.launch.side_effect = RuntimeError("partial dispatch")
    items = members()
    if mode == "duplicate":
        items[-1] = items[0]
    with pytest.raises(RuntimeError, match="ownership unresolved"):
        conn.store_kv_many(items)
    assert conn._inflight_stores == {} and conn._inflight_store_contexts == {}
    with pytest.raises(RuntimeError, match="ownership unresolved"):
        conn.store_kv_many(items)
    with pytest.raises(RuntimeError, match="ownership unresolved"):
        conn.store_kv("retry", [1, 2, 3, 4], torch.arange(4))
    with pytest.raises(RuntimeError, match="ownership unresolved"):
        conn.reset()
    conn._sync_ctx.scatter.assert_called_once()


def _distributed(rank, world, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=world, timeout=timedelta(seconds=30))
    try:
        conn = leader()
        info = SimpleNamespace(
            model_config=SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=world),
            pp_rank=0,
            attn_tp_rank=0,
            attn_cp_rank=rank,
            pp_size_per_node=1,
        )
        comm = FlexKVComm(info, rank, attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD)
        original = comm.scatter
        calls = []

        def scatter(frame, *, channel):
            calls.append(channel)
            return original(frame, channel=channel)

        comm.scatter = scatter
        conn._sync_ctx = comm
        conn._build_swa_slot_mapping = lambda tensor: None
        conn.page_size = 4
        conn.kv_manager = manager() if rank == 0 else None
        assert conn.store_kv_many(members()) == [17, -1, -1, 19]
        assert calls == [FlexKVScatterChannel.STORE_START]
        assert conn._inflight_stores == {"first": 17, "last": 19}
        # Only the last follower observes a local preparation error. Everybody
        # participates in the same frame and vote and keeps their old owners.
        items = members()
        for member in items:
            member.rid += "-next"
        if rank == world - 1:
            items[-1].kv_indices = torch.zeros(2)
        with pytest.raises(RuntimeError, match="ownership unresolved"):
            conn.store_kv_many(items)
        assert conn._inflight_stores == {"first": 17, "last": 19}
        assert calls == [FlexKVScatterChannel.STORE_START] * 2
    finally:
        dist.destroy_process_group()


def test_control_frame_and_asymmetric_rejection_on_four_gloo_ranks(tmp_path):
    mp.spawn(_distributed, args=(4, (tmp_path / "gloo").as_uri()), nprocs=4, join=True)
