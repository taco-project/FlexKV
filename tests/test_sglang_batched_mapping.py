"""CPU protocol/failure contracts using real Linux eventfd counters, no GPU."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import flexkv.integration.sglang.connector as owning
from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter

pytestmark = pytest.mark.linux_only


def make_connector():
    class Candidate(owning.FlexKVConnector):
        pass

    switch = [True]
    c = Candidate.__new__(Candidate)
    c._batch_mapping_snapshots = True
    c.enable_layerwise = True
    c.layer_done_counter = FlexKVLayerDoneCounter(3)
    c.layer_done_counter.wait_timeout_s = 0.1
    c._sync_ctx = SimpleNamespace(
        is_sync_leader=True, needs_sync=False, should_send_slot_mapping_to_remote=False, world_rank=0
    )
    c.kv_manager = MagicMock()
    c.kv_manager.launch.return_value = [900]
    c._swa_kv_pool = None
    c._pending_lookups = {}
    c._pending_lookup_contexts = {}
    c._prepared_layerwise_loads = {}
    c._layerwise_batch_launch_error = None
    c._launched_load_tids = []
    c._launched_load_contexts = {}
    c._prefetch_contexts = {}
    c._ongoing_prefetches = {}
    c._inflight_loads = {}
    c._completed_layerwise = []
    c._inflight_stores = {}
    c._log_cache_op = MagicMock()
    return c, switch


@pytest.fixture
def candidate():
    c, switch = make_connector()
    yield c, switch
    for e in c.layer_done_counter.events:
        e.close()


def prepare(c, rid, tid, size=4):
    c._pending_lookups[rid] = tid
    return c.start_load_kv_layerwise(rid, torch.arange(size), defer_launch=True)


def consume(c):
    pid = c.layer_done_counter.consumer_index
    for layer, fd in enumerate(c.layer_done_counter.events[pid].load_event_fds):
        os.eventfd_write(fd, 1)
        c.layer_done_counter.wait_until(layer)
    assert c.layer_done_counter.consumer_index == -1


def test_preparation_never_selects_counter_or_launches_dma(candidate):
    c, _ = candidate
    for i in range(1, 4):
        assert prepare(c, str(i), i) == (4, -1)
    assert c.layer_done_counter.producer_index == -1
    assert c.layer_done_counter.consumer_index == -1
    assert all(e._finished for e in c.layer_done_counter.events)
    c.kv_manager.launch.assert_not_called()


def test_five_batches_rotate_ring_and_consume_one_signal_per_layer(candidate):
    c, _ = candidate
    for epoch in range(5):
        ids = [epoch * 10 + i for i in range(1, 4)]
        rids = list(map(str, ids))
        for rid, tid in zip(rids, ids, strict=True):
            prepare(c, rid, tid)
        c.flush_layerwise_loads(["gpu-only", *rids])
        assert c.kv_manager.launch.call_count == epoch + 1
        call = c.kv_manager.launch.call_args.kwargs
        assert call["task_ids"] == ids and call["as_batch"] and call["layerwise_transfer"]
        assert c.layer_done_counter.events[call["counter_id"]].wait_remaining == [1] * 3
        assert not c._prepared_layerwise_loads
        consume(c)
    assert c._layerwise_generation == 15


def test_unregistered_cancellation_keeps_other_destination_lease(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.release_pending("a")
    c.kv_manager.cancel.assert_called_once_with([1])
    assert list(c._prepared_layerwise_loads) == ["b"]
    assert c.layer_done_counter.consumer_index == -1
    c.flush_layerwise_loads(["b"])
    consume(c)


def test_reset_cancels_every_unregistered_get_without_touching_eventfds(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.reset()
    assert c.kv_manager.cancel.call_count == 2
    assert not c._prepared_layerwise_loads
    c.kv_manager.launch.assert_not_called()
    assert all(e._finished for e in c.layer_done_counter.events)


@pytest.mark.parametrize(
    "kind", ["duplicate_rid", "unadmitted", "duplicate_task", "invalid_task", "empty_mapping", "none_mapping"]
)
def test_invalid_members_never_launch_and_counter_is_rolled_back(candidate, kind):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    request_ids = ["a", "b"]
    if kind == "duplicate_rid":
        request_ids = ["a", "a", "b"]
    if kind == "unadmitted":
        request_ids = ["a"]
    if kind == "duplicate_task":
        c._prepared_layerwise_loads["b"].task_id = 1
    if kind == "invalid_task":
        c._prepared_layerwise_loads["b"].task_id = -1
    if kind == "empty_mapping":
        c._prepared_layerwise_loads["b"].slot_mapping = torch.empty(0)
    if kind == "none_mapping":
        c._prepared_layerwise_loads["b"].slot_mapping = None
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(request_ids)
    c.kv_manager.launch.assert_not_called()
    assert c.layer_done_counter.consumer_index == -1
    assert all(e._finished for e in c.layer_done_counter.events)
    assert len(c._prepared_layerwise_loads) == 2


def test_registration_failure_rolls_back_all_local_receipts(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    counter = c.layer_done_counter
    old = counter.set_consumer

    def fail_after_mutation(tid):
        old(tid)
        if tid == 2:
            raise RuntimeError("injected post-registration failure")

    counter.set_consumer = fail_after_mutation
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(["a", "b"])
    c.kv_manager.launch.assert_not_called()
    assert counter.consumer_index == -1 and not counter._consumer_task_ids
    assert all(e._finished for e in counter.events)


def test_unknown_launch_holds_destinations_and_rejects_cancel_and_reset(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.kv_manager.launch.side_effect = RuntimeError("injected lost launch acknowledgement")
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(["a", "b"])
    assert set(c._prepared_layerwise_loads) == {"a", "b"}
    assert c._layerwise_batch_launch_error
    with pytest.raises(RuntimeError):
        c.release_pending("a")
    with pytest.raises(RuntimeError):
        c.reset()
    c.kv_manager.cancel.assert_not_called()


def test_failure_after_register_task_mutation_removes_task_receipt(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    counter = c.layer_done_counter
    old = counter.register_task

    def fail(tid, pid):
        old(tid, pid)
        raise RuntimeError("injected registration map failure")

    counter.register_task = fail
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(["a"])
    assert not counter._task_to_producer and counter.consumer_index == -1
    assert all(e._finished for e in counter.events)
    c.kv_manager.launch.assert_not_called()


def test_unreconciled_partial_registration_blocks_reset_and_holds_lease(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    counter = c.layer_done_counter

    def partial(tid):
        pid = counter._task_to_producer.pop(tid)
        counter.consumer_index = pid
        counter.events[pid].add_transfer()
        raise RuntimeError("injected failure before consumer receipt is recorded")

    counter.set_consumer = partial
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(["a"])
    assert c._layerwise_batch_launch_error
    assert "a" in c._prepared_layerwise_loads
    with pytest.raises(RuntimeError):
        c.release_pending("a")
    with pytest.raises(RuntimeError):
        c.reset()
    c.kv_manager.launch.assert_not_called()


def test_remote_cancel_failure_releases_only_the_unregistered_destination(candidate, caplog):
    c, _ = candidate
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.kv_manager.cancel.side_effect = RuntimeError("injected cancel failure")

    c.release_pending("a")
    c.release_pending("a")

    c.kv_manager.cancel.assert_called_once_with([1])
    assert "injected cancel failure" in caplog.text
    assert set(c._prepared_layerwise_loads) == {"b"}
    assert c.layer_done_counter.consumer_index == -1
    c.kv_manager.launch.assert_not_called()

    c.flush_layerwise_loads(["a", "b"])
    assert c.kv_manager.launch.call_args.kwargs["task_ids"] == [2]
    consume(c)


def test_policy_toggle_does_not_mix_registered_and_unregistered_modes(candidate):
    c, _ = candidate
    prepare(c, "a", 1)
    c._batch_mapping_snapshots = False
    c._pending_lookups["b"] = 2
    with pytest.raises(RuntimeError):
        c.start_load_kv_layerwise("b", torch.arange(4), defer_launch=True)
    c.kv_manager.launch.assert_not_called()


def test_empty_batch_has_no_counter_selection_or_dma(candidate):
    c, _ = candidate
    c.flush_layerwise_loads(["gpu-only"])
    assert c.layer_done_counter.producer_index == -1
    c.kv_manager.launch.assert_not_called()


def test_pp_mapping_path_is_explicitly_rejected_before_preparation(candidate):
    c, _ = candidate
    c._sync_ctx.should_send_slot_mapping_to_remote = True
    c._pending_lookups["a"] = 1
    with pytest.raises(RuntimeError):
        c.start_load_kv_layerwise("a", torch.arange(4), defer_launch=True)
    assert c._pending_lookups["a"] == 1 and not c._prepared_layerwise_loads


def test_batched_mapping_source_has_no_negative_subscripts():
    """Release wheels cythonize with wraparound=False: seq[-1] becomes OOB C indexing."""
    source = (
        Path(__file__).resolve().parents[1]
        / "flexkv/integration/sglang/batch_restore.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    negative = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.UnaryOp)
        and isinstance(node.slice.op, ast.USub)
        and isinstance(node.slice.operand, ast.Constant)
        and type(node.slice.operand.value) is int
    ]
    assert negative == [], f"Cython-unsafe negative subscripts at lines {negative}"
