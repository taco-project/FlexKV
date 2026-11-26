from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from flexkv.integration.sglang.comm import FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector


def test_draft_swa_registration_keeps_native_dtype_and_state_page_rows():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    target = [torch.zeros(4, 32, dtype=torch.uint8) for _ in range(2)]
    draft = [torch.zeros(4, 32, dtype=torch.bfloat16)]
    state = [torch.zeros(16, 8, dtype=torch.float32)]
    connector._draft_cache_plan = SimpleNamespace(
        transfer_layers=3,
        swa_groups=[
            dict(buffers=target, sub_page_size=4, layer_ids=[0, 1], ratio=1),
            dict(buffers=draft, sub_page_size=4, layer_ids=[2], ratio=1),
        ],
    )
    connector._dsv4_state_groups = [
        dict(buffers=state, sub_page_size=4, head_size=8, layer_ids=[1], ratio=4)
    ]
    buffers, primary, specs, layouts, handles = connector._build_draft_swa_registration()
    assert primary.num_layer == 3
    assert [spec.dtype for spec in specs] == [torch.uint8, torch.bfloat16, torch.float32]
    assert [spec.layer_indices for spec in specs] == [[0, 1], [2], [1]]
    assert [(layout.num_block, layout.tokens_per_block, layout.head_size) for layout in layouts] == [
        (4, 4, 8), (4, 4, 8), (4, 4, 8)
    ]
    assert [[tensor.data_ptr() for tensor in group] for group in handles] == [
        [tensor.data_ptr() for tensor in target],
        [tensor.data_ptr() for tensor in draft],
        [tensor.data_ptr() for tensor in state],
    ]
    assert [tensor.data_ptr() for tensor in buffers] == [
        tensor.data_ptr() for tensor in target + draft + state
    ]


def test_lookup_accepts_sglang_array_token_ids():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector.kv_manager = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        scatter=MagicMock(return_value=torch.tensor([-1, 0], dtype=torch.int64)),
    )
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    connector._new_op_context = MagicMock(
        return_value=SimpleNamespace(task_id=-1)
    )
    connector._log_cache_op = MagicMock()
    token_ids = array("q", [1, 2, 3, 4])

    assert connector.lookup_kv(
        token_ids,
        torch.ones(len(token_ids), dtype=torch.bool),
        rid="request",
    ) == (-1, 0)
    connector._log_cache_op.assert_called_once()


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("cpu_only", [False, True])
def test_local_probe_preserves_lookup_policy_and_releases_task(chunked, cpu_only):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 4
    connector._chunked_prefetch = chunked
    connector._swa_kv_pool = None
    connector.kv_manager = MagicMock()
    connector.kv_manager.get_match.return_value = (
        23, np.array([False] * 4 + [True] * 8)
    )
    connector._sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    connector._new_op_context = MagicMock(return_value=SimpleNamespace(task_id=-1))
    connector._log_cache_op = MagicMock()
    connector._release_prefetch_result = MagicMock()
    namespace = ["sglang:radix:v1", '["tenant","salt"]']
    token_mask = torch.tensor([False] * 4 + [True] * 8)
    kwargs = {"cpu_only": True} if cpu_only else {}

    assert connector.lookup_kv(
        list(range(12)), token_mask, namespace=namespace, **kwargs
    ) == (23, 8)

    options = connector.kv_manager.get_match.call_args.kwargs
    assert options["cpu_only"] is (cpu_only or chunked)
    assert options["namespace"] == namespace
    np.testing.assert_array_equal(options["token_mask"], token_mask.numpy())
    connector.kv_manager.cancel.assert_called_once_with([23])
    connector.kv_manager.launch.assert_not_called()
    assert connector._pending_lookups == {}
    assert connector._pending_lookup_contexts == {}
    connector._release_prefetch_result.assert_not_called()


@pytest.mark.parametrize("hit", [8, 11])
def test_local_probe_broadcasts_hit_to_follower(hit):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 4
    connector.kv_manager = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        scatter=MagicMock(return_value=torch.tensor([23, hit], dtype=torch.int64)),
    )
    connector._new_op_context = MagicMock(return_value=SimpleNamespace(task_id=-1))
    connector._log_cache_op = MagicMock()

    assert connector.lookup_kv(
        list(range(12)), torch.ones(12, dtype=torch.bool), cpu_only=True
    ) == (23, 8)
    assert connector._sync_ctx.scatter.call_args.kwargs == {
        "channel": FlexKVScatterChannel.LOOKUP_RESULT
    }
    payload = connector._sync_ctx.scatter.call_args.args[0]
    assert payload.dtype == torch.int64
    assert payload.device.type == "cpu"
    assert payload.tolist() == [-1, 0]


@pytest.mark.parametrize("local_ready", [False, True])
@pytest.mark.parametrize("needs_sync", [False, True])
def test_restore_allocation_ready_requires_all_ranks(local_ready, needs_sync):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = SimpleNamespace(
        needs_sync=needs_sync, all_reduce_min=MagicMock(return_value=0)
    )
    assert connector.sync_load_ready(local_ready) is (local_ready and not needs_sync)
    if needs_sync:
        connector._sync_ctx.all_reduce_min.assert_called_once_with(int(local_ready))
    else:
        connector._sync_ctx.all_reduce_min.assert_not_called()
