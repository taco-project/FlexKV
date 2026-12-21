"""Per-op transfer durations are neither lost nor faked (#297): PP replicas and
multi-handle completions keep the slowest; untimed ops are not observed as zero."""
import importlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from flexkv.common.pool import PoolId
from flexkv.common.transfer import CompletedOp, TransferOp, TransferType
from flexkv.kvtask import KVTaskManager
from flexkv.metrics.collector import FlexKVMetricsCollector
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker


@pytest.fixture
def trace():
    import flexkv.transfer.trace as module
    yield importlib.reload(module)
    importlib.reload(module)


def test_metrics_enable_timing_without_trace_lines(trace):
    assert trace.timing_enabled() is False
    trace.set_submit_ns(1, 123)
    assert trace.consume_submit_ns(1) == 0.0  # off: nothing retained
    trace.configure_timing(True)
    assert trace.timing_enabled() is True and trace._TRACE_ON is False
    trace.set_submit_ns(7, 1)
    assert trace.consume_submit_ns(7) > 0.0


def _op():
    empty = np.empty(0, dtype=np.int64)
    return TransferOp(graph_id=0, transfer_type=TransferType.H2D,
                      src_block_ids=empty, dst_block_ids=empty)


@pytest.mark.parametrize("replicas,expected", [
    ([None], None),
    ([(1.0, 2.0, 3.0), None], (1.0, 2.0, 3.0)),
    ([(5.0, 1.0, 9.0), (2.0, 8.0, 4.0)], (5.0, 8.0, 9.0)),
    ([(0.0, 0.0, 1.0), (0.0, 0.0, 100.0)], (0.0, 0.0, 100.0)),
    ([(0.0, 0.0, 100.0), (0.0, 0.0, 1.0)], (0.0, 0.0, 100.0)),
])
def test_pp_parent_keeps_slowest_replica_per_component(replicas, expected):
    op = _op()
    for timing in replicas:
        TransferEngine._accumulate_timing(op, timing)
    assert op.timing_ms == expected


def _completed(wait, xfer, e2e):
    return CompletedOp(graph_id=0, op_id=1, transfer_type="H2D", num_blocks=2, num_bytes=64,
                       wait_ms=wait, xfer_ms=xfer, e2e_ms=e2e)


def test_multi_handle_merge_keeps_slowest_in_any_order():
    a, b = _completed(1.0, 10.0, 12.0), _completed(5.0, 2.0, 30.0)
    for merged in (KVTaskManager._merge_completed_op(a, b),
                   KVTaskManager._merge_completed_op(b, a)):
        assert (merged.wait_ms, merged.xfer_ms, merged.e2e_ms) == (5.0, 10.0, 30.0)
    only = KVTaskManager._merge_completed_op(None, _completed(1.5, 2.5, 4.0))
    assert (only.wait_ms, only.xfer_ms, only.e2e_ms) == (1.5, 2.5, 4.0)


class _Histogram(list):
    def labels(self, **kwargs):
        return self

    def observe(self, value):
        self.append(value)


class _Collector:  # real method, without registering global prometheus metrics
    record_transfer_duration = FlexKVMetricsCollector.record_transfer_duration

    def __init__(self, enabled=True):
        self.enabled = enabled
        self._duration_children = {}
        self.transfer_wait_duration_seconds = _Histogram()
        self.transfer_xfer_duration_seconds = _Histogram()
        self.transfer_e2e_duration_seconds = _Histogram()


def test_record_transfer_duration_converts_and_skips_untimed():
    c = _Collector()
    c.record_transfer_duration("H2D", wait_ms=1.0, xfer_ms=20.0, e2e_ms=500.0)
    c.record_transfer_duration("H2D", 0.0, 0.0, 0.0)    # never timed, not zero time
    c.record_transfer_duration("D2H", 1.0, 1.0, -1.0)
    assert c.transfer_wait_duration_seconds == [0.001]
    assert c.transfer_xfer_duration_seconds == [0.02]
    assert c.transfer_e2e_duration_seconds == [0.5]
    disabled = _Collector(enabled=False)
    disabled.record_transfer_duration("H2D", 1.0, 1.0, 1.0)
    assert disabled.transfer_e2e_duration_seconds == []


def test_layerwise_bytes_count_actual_rank_copies_and_partial_layers(trace, monkeypatch):
    # (#372) per-rank chunk sizes x kv_dim over the layers actually copied
    worker = GPUCPUTransferWorker.__new__(GPUCPUTransferWorker)
    worker.num_layers = 3
    worker._pools = {
        PoolId.FULL_KV: NS(pool_id=PoolId.FULL_KV, layer_members=[[(0, 0)], [(0, 1), (1, 0)], []],
                           regions=[NS(kv_dim=1, gpu_chunk_sizes=[16, 16]),
                                    NS(kv_dim=2, gpu_chunk_sizes=[8, 8])]),
        PoolId.SWA: NS(pool_id=PoolId.SWA, layer_members=[[], [(0, 0)], [(0, 1)]],
                       regions=[NS(kv_dim=1, gpu_chunk_sizes=[4, 4])]),
    }
    worker._layerwise_byte_offsets = worker._build_layerwise_byte_offsets()
    assert worker._layerwise_payload_bytes(0, -1, 2, 3) == 240
    assert worker._layerwise_payload_bytes(1, 1, 2, 3) == 152
    assert worker._layerwise_payload_bytes(2, 1, 0, 3) == 24
    monkeypatch.setattr(trace, "_TIMING_ON", True)
    op = NS(transfer_type=TransferType.LAYERWISE, transferred_bytes=152)
    assert trace.build_worker_metrics(op, 0, 10, 20, 30, 0, 100, 1, True)["bytes"] == 152
