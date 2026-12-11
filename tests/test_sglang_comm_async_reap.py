"""Async send ownership and error propagation, without a GPU or live peer."""
import pickle

import pytest
import torch

from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel

pytestmark = pytest.mark.unit


class Work:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def wait(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        # A timeout is a transport operation, not a harmless readiness probe.
        assert not args and not kwargs, 'reaper must use the process-group timeout'
        if self.error is not None:
            raise self.error
        return True

    def is_completed(self):
        raise AssertionError('Gloo completion must be driven by wait()')


def comm(works, high=4, drain=2):
    obj = FlexKVComm.__new__(FlexKVComm)
    obj.world_rank = 0
    obj._async_works = list(works)
    obj._reap_high = high
    obj._REAP_MAX_DRAIN = drain
    obj._reap_calls = 0
    obj._reap_drained_total = 0
    obj._reap_stuck_total = 0
    return obj


def test_below_watermark_retains_ownership_without_waiting():
    works = [Work() for _ in range(4)]
    obj = comm(works)
    obj._reap_completed_async_works()
    assert obj._async_works == works
    assert all(not item.calls for item in works)


def test_backpressure_waits_without_short_timeout_and_drains_fifo():
    works = [Work() for _ in range(7)]
    obj = comm(works)
    obj._reap_completed_async_works()
    assert obj._async_works == works[2:]
    assert [len(item.calls) for item in works] == [1, 1, 0, 0, 0, 0, 0]
    assert obj._reap_high == 4
    assert obj._reap_drained_total == 2


def test_real_communication_error_propagates_and_retains_failed_work():
    error = RuntimeError('peer disconnected')
    works = [Work(), Work(error), Work(), Work(), Work()]
    obj = comm(works, drain=5)
    with pytest.raises(RuntimeError, match='peer disconnected') as caught:
        obj._reap_completed_async_works()
    assert caught.value is error
    assert obj._async_works == works[1:]
    assert all(not item.calls for item in works[2:])


def test_empty_queue_is_a_noop():
    obj = comm([])
    obj._reap_completed_async_works()
    assert obj._reap_calls == obj._reap_drained_total == 0


def lookup_comm(rank, pp_size, cp_size, tp_size):
    obj = comm([], high=1024)
    obj.world_rank = rank
    obj._world_cpu_group = None
    obj.pp_size = pp_size
    stride = cp_size * tp_size
    pp_rank, stage_rank = divmod(rank, stride)
    cp_rank, tp_rank = divmod(stage_rank, tp_size)
    obj.is_pp_stage_leader = cp_rank == tp_rank == 0
    obj.is_pp_leader = pp_rank == 0 and obj.is_pp_stage_leader
    obj.is_cp_leader = cp_rank == 0
    obj.is_tp_leader = tp_rank == 0
    obj._pp_stage_leader_ranks = [stage * stride for stage in range(pp_size)]
    obj._cp_leader_ranks = (
        [pp_rank * stride + cp * tp_size for cp in range(cp_size)]
        if cp_size > 1 else []
    )
    tp_start = pp_rank * stride + cp_rank * tp_size
    obj._tp_group_ranks = list(range(tp_start, tp_start + tp_size)) if tp_size > 1 else []
    return obj


@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.parametrize("topology", [
    (1, 1, 1), (1, 1, 4), (1, 4, 1), (4, 1, 1),
    (2, 1, 2), (1, 2, 2), (2, 2, 2),
])
def test_lookup_tensor_fanout_skips_pickle(monkeypatch, topology, blocking):
    def no_pickle(*args, **kwargs):
        raise AssertionError("lookup results must not use pickle")

    monkeypatch.setattr(pickle, "dumps", no_pickle)
    monkeypatch.setattr(pickle, "loads", no_pickle)
    world = topology[0] * topology[1] * topology[2]
    contexts = [lookup_comm(rank, *topology) for rank in range(world)]
    messages, sends, receives = {}, [], []
    active_rank = 0

    def isend(buffer, dst, tag, group):
        assert buffer.dtype == torch.int64 and buffer.device.type == "cpu"
        assert buffer.numel() * buffer.element_size() == 16
        key = (active_rank, dst, tag)
        assert key not in messages
        messages[key] = buffer.clone()
        work = Work()
        sends.append((work, buffer, buffer.clone()))
        return work

    def irecv(buffer, src, tag, group):
        buffer.copy_(messages.pop((src, active_rank, tag)))
        work = Work()
        receives.append(work)
        return work

    monkeypatch.setattr(torch.distributed, "isend", isend)
    monkeypatch.setattr(torch.distributed, "irecv", irecv)
    for expected in [(-1, 0), (0, 8), ((1 << 63) - 1, 97280)]:
        for active_rank, obj in enumerate(contexts):
            value = torch.tensor(expected if active_rank == 0 else (-1, 0), dtype=torch.int64)
            result = obj.scatter(value, channel=FlexKVScatterChannel.LOOKUP_RESULT, blocking=blocking)
            assert result is value
            assert result.tolist() == list(expected)
        assert not messages

    assert len(sends) == len(receives) == 3 * (world - 1)
    assert sum(len(obj._async_works) for obj in contexts) == (0 if blocking else len(sends))
    for work, buffer, snapshot in sends:
        assert len(work.calls) == int(blocking)
        torch.testing.assert_close(buffer, snapshot)
    assert all(len(work.calls) == 1 for work in receives)
    for obj in contexts:
        for work in obj._async_works:
            work.wait()
        obj._async_works.clear()
        assert not obj._async_works
    assert all(len(work.calls) == 1 for work, _, _ in sends)


@pytest.mark.parametrize("value", [
    {"task_id": -1, "hit": 0},
    torch.zeros(2, dtype=torch.int32),
    torch.zeros(3, dtype=torch.int64),
    torch.zeros((1, 2), dtype=torch.int64),
    torch.arange(4, dtype=torch.int64)[::2],
    torch.empty(2, dtype=torch.int64, device="meta"),
])
def test_lookup_tensor_protocol_rejects_invalid_payload_before_transport(monkeypatch, value):
    def no_transport(*args, **kwargs):
        raise AssertionError("invalid lookup payload must not be sent")

    monkeypatch.setattr(torch.distributed, "isend", no_transport)
    monkeypatch.setattr(torch.distributed, "irecv", no_transport)
    obj = lookup_comm(0, 1, 1, 2)
    with pytest.raises(TypeError, match="scatter protocol mismatch"):
        obj.scatter(value, channel=FlexKVScatterChannel.LOOKUP_RESULT)


def test_lookup_tensor_tags_do_not_overlap_object_channels():
    for base in [FlexKVComm._TAG_PP, FlexKVComm._TAG_CP, FlexKVComm._TAG_TP]:
        tags = [FlexKVComm._scatter_tag(base, channel) for channel in FlexKVScatterChannel]
        assert len(tags) == len(set(tags))
