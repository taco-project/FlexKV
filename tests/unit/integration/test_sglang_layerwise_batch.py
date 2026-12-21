"""Batched layer-wise loads in SGLang's connector, on real Linux eventfd
counters (no GPU DMA): one launch per admitted batch, one signal per layer, and
no DMA destination freed while a launch may still be in flight."""
import copy
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter


@pytest.fixture
def layerwise(make_connector):
    made = []

    def make(**attrs):
        c = make_connector(enable_layerwise=True, layer_done_counter=FlexKVLayerDoneCounter(3),
                           **attrs)
        c.layer_done_counter.wait_timeout_s = 0.1
        c.kv_manager.launch.return_value = [900]
        made.append(c)
        return c
    yield make
    for c in made:
        for event in c.layer_done_counter.events:
            event.close()


@pytest.fixture
def connector(layerwise):
    return layerwise()


def prepare(c, rid, tid, size=4, defer=True):
    c._pending_lookups[rid] = tid
    return c.start_load_kv_layerwise(rid, torch.arange(tid * 10, tid * 10 + size),
                                     defer_launch=defer)[1]


def consume(c, producer, per_layer=1):
    for layer, fd in enumerate(c.layer_done_counter.events[producer].load_event_fds):
        os.eventfd_write(fd, per_layer)
        c.layer_done_counter.wait_until(layer)
    assert c.layer_done_counter.consumer_index == -1


def test_admitted_batch_launches_once_and_signals_once_per_layer(connector):
    c = connector
    for round_id in range(5):  # rotates through the counter ring more than once
        tids = [round_id * 10 + i for i in range(1, 4)]
        rids = [f"r{tid}" for tid in tids]
        producers = {prepare(c, rid, tid, size=i + 2)
                     for i, (rid, tid) in enumerate(zip(rids, tids, strict=True))}
        assert len(producers) == 1
        producer = producers.pop()
        assert c.kv_manager.launch.call_count == round_id
        c.flush_layerwise_loads(["gpu-hit", *rids, "uncached"])
        call = c.kv_manager.launch.call_args.kwargs
        assert call["task_ids"] == tids and call["counter_id"] == producer
        assert [m.numel() for m in call["slot_mappings"]] == [2, 3, 4]
        assert call["as_batch"] and call["layerwise_transfer"]
        assert c.layer_done_counter.events[producer].wait_remaining == [1] * 3
        assert not c._prepared_layerwise_loads
        consume(c, producer)
    c.flush_layerwise_loads(["gpu-hit"])  # an empty batch is no RPC
    assert c.kv_manager.launch.call_count == 5


def test_immediate_api_keeps_one_signal_per_request(connector):
    producer = prepare(connector, "a", 1, defer=False)
    prepare(connector, "b", 2, defer=False)
    assert connector.kv_manager.launch.call_count == 2
    connector.flush_layerwise_loads(["a", "b"])
    consume(connector, producer, per_layer=2)


def test_cancel_or_reset_before_launch_keeps_the_counter_usable(connector):
    c = connector
    producer = prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.release_pending("a")
    c.kv_manager.cancel.assert_called_once_with([1])
    c.flush_layerwise_loads(["b"])
    assert c.kv_manager.launch.call_args.kwargs["task_ids"] == [2]
    consume(c, producer)

    prepare(c, "c", 3)
    prepare(c, "d", 4)
    c.kv_manager.wait.return_value = {900: KVResponse(KVResponseStatus.SUCCESS, 900, None)}
    c.reset()
    assert c.kv_manager.cancel.call_count == 3 and c.kv_manager.launch.call_count == 1
    producer = prepare(c, "e", 5)
    c.flush_layerwise_loads(["e"])
    consume(c, producer)


@pytest.mark.parametrize("rids", [["a"], ["a", "a", "b"], ["b", "a"], "other-rank"])
def test_rejected_admission_never_submits_dma(connector, rids):
    c = connector
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    if rids == "other-rank":
        c._sync_ctx.needs_sync = True
        c._sync_ctx.scatter = lambda payload, **kw: payload
        rids = ["a", "b"]
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(rids)
    c.kv_manager.launch.assert_not_called()
    assert len(c._prepared_layerwise_loads) == 2


def test_lost_launch_reply_cannot_free_potential_dma_targets(connector):
    c = connector
    prepare(c, "a", 1)
    c.kv_manager.launch.side_effect = OSError("reply lost")
    with pytest.raises(RuntimeError, match="reply lost"):
        c.flush_layerwise_loads(["a"])
    for action in (lambda: c.release_pending("a"), c.reset,
                   lambda: c.flush_layerwise_loads(["a"])):
        with pytest.raises(RuntimeError):
            action()
    assert "a" in c._prepared_layerwise_loads
    c.kv_manager.cancel.assert_not_called()


@pytest.mark.parametrize("mismatch", [False, True])
def test_four_ranks_agree_before_the_single_leader_launch(layerwise, mismatch):
    barrier, slots = threading.Barrier(4, timeout=5), [None] * 4

    def collective(rank, value, combine):  # synchronous collectives across 4 threads
        slots[rank] = value
        barrier.wait()
        result = combine(slots)
        barrier.wait()
        return result

    def sync_ctx(rank):
        return SimpleNamespace(
            is_sync_leader=rank == 0, needs_sync=True, world_rank=rank,
            should_send_slot_mapping_to_remote=False,
            scatter=lambda value, **kw: collective(rank, value, lambda s: copy.deepcopy(s[0])),
            all_reduce_min=lambda value: collective(rank, value, min))

    ranks = [layerwise(_sync_ctx=sync_ctx(rank)) for rank in range(4)]

    def run(rank):
        c = ranks[rank]
        producer = [prepare(c, rid, tid) for rid, tid in [("a", 1), ("b", 2), ("c", 3)]][-1]
        if mismatch:
            with pytest.raises(RuntimeError):
                c.flush_layerwise_loads(["a", "b"] if rank == 2 else ["a", "b", "c"])
        else:
            c.flush_layerwise_loads(["a", "b", "c"])
            consume(c, producer)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert [c.kv_manager.launch.call_count for c in ranks] == [int(not mismatch), 0, 0, 0]
