"""Checkpoint-time SWA sidebands must follow the exact FULL unmatched mask."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from test_sglang_store_sync_prepare import leader
from flexkv.integration.sglang.connector import FlexKVConnector

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "mask,expected",
    [
        ([True] * 8, [40, 41, 42, 43]),
        ([False] * 4 + [True] * 4, [40, 41, 42, 43]),
        ([True] * 4 + [False] * 4, None),
    ],
)
def test_store_uses_snapshot_with_full_mask_without_late_gpu_translation(mask, expected):
    connector = leader()
    connector.page_size = 4
    connector.kv_manager.put_match.return_value = (17, np.asarray(mask))
    connector._build_swa_slot_mapping = MagicMock(side_effect=AssertionError("late translation"))
    indices = torch.arange(8, 16)
    snapshot = torch.tensor([0, 0, 0, 0, 40, 41, 42, 43])
    assert connector.store_kv("request", list(range(8)), indices, swa_indices=snapshot) == 17
    launch = connector.kv_manager.launch.call_args.kwargs
    torch.testing.assert_close(launch["slot_mappings"][0], indices[np.asarray(mask)])
    actual = launch["swa_slot_mappings"][0]
    if expected is None:
        assert actual is None
    else:
        assert actual.tolist() == expected
    connector._build_swa_slot_mapping.assert_not_called()
    assert connector._inflight_stores == {"request": 17}


@pytest.mark.parametrize(
    "snapshot", [torch.arange(7), torch.arange(8, dtype=torch.int32), torch.arange(8).reshape(2, 4)]
)
def test_invalid_snapshot_is_rejected_before_host_allocation(snapshot):
    connector = leader()
    with pytest.raises(ValueError, match="FULL-length snapshot"):
        connector.store_kv("request", list(range(8)), torch.arange(8), swa_indices=snapshot)
    connector.kv_manager.put_match.assert_not_called()


def test_swa_snapshot_capability_requires_local_mapping_and_no_pp():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(is_pp_active=False)
    connector._swa_kv_pool = object()
    connector._kvcache = SimpleNamespace(translate_loc_from_full_to_swa=lambda x: x)
    assert connector.supports_async_swa_store_slot_mapping
    connector._sync_ctx.is_pp_active = True
    assert not connector.supports_async_swa_store_slot_mapping
    connector._sync_ctx.is_pp_active = False
    connector._kvcache = object()
    assert not connector.supports_async_swa_store_slot_mapping


def test_async_ready_requires_every_rank_producer_not_only_leader_mapping():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        scatter=MagicMock(return_value=["first", "second"]),
        all_reduce_min=MagicMock(return_value=1),
    )
    assert connector.sync_ready_store_rids(["first"], require_all_ranks=True) == ["first"]
    connector._sync_ctx.all_reduce_min.assert_called_once_with(1)
