"""A PUT must not rewrite an SSD prefix that an earlier PUT is still writing.

SSD blocks are mounted only after their H2DISK completes, so while it runs the
prefix is an SSD miss. A follow-up PUT of a longer sequence (the next turn of
the same conversation) used to plan the whole prefix again; the copy that
landed second was recycled at mount time.
"""
import numpy as np
import pytest

from flexkv import c_ext
from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV
from flexkv.common.transfer import TransferType

pytestmark = pytest.mark.unit

TPB = 16

_HAS_REAL_C_EXT = getattr(c_ext, "__file__", None) is not None

INDEX_ACCEL_MODES = [
    pytest.param(False, id="python-index"),
    pytest.param(True, id="accel-index",
                 marks=pytest.mark.skipif(not _HAS_REAL_C_EXT,
                                          reason="requires compiled c_ext")),
]


def _tokens(num_blocks: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 50000, num_blocks * TPB, dtype=np.int64)


def _seq(tokens: np.ndarray) -> SequenceMeta:
    return SequenceMeta(token_ids=tokens, tokens_per_block=TPB)


def _make_engine(monkeypatch, tmp_path, index_accel, dedup=True, max_inflight=0):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", index_accel)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "ssd_inflight_dedup", dedup)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "ssd_max_inflight_blocks", max_inflight)
    model_config = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    cache_config = CacheConfig(tokens_per_block=TPB, enable_cpu=True, enable_ssd=True,
                               num_cpu_blocks=128, num_ssd_blocks=1024,
                               ssd_cache_dir=str(tmp_path / "ssd"))
    return GlobalCacheEngine(cache_config, model_config)


def _plan_put(engine, tokens, request_id):
    mask = np.ones_like(tokens, dtype=bool)
    slot_mapping = np.arange(tokens.size, dtype=np.int64)
    graph, _mask, callback, op_callbacks, _end = engine.put(
        request_id, tokens, mask, slot_mapping, dp_client_id=0)
    return graph, callback, op_callbacks


def _ops(graph, transfer_type):
    return [op for op in graph._op_map.values()
            if op.transfer_type == transfer_type and not getattr(op, "is_swa", False)]


def _fire(graph, op_callbacks, transfer_type):
    for op in _ops(graph, transfer_type):
        if op.op_id in op_callbacks:
            op_callbacks[op.op_id]()


def _finish(graph, callback, op_callbacks):
    for cb in op_callbacks.values():
        cb()
    callback()


def _two_turns(engine):
    turn1 = _tokens(6, seed=1)
    turn2 = np.concatenate([turn1, _tokens(2, seed=2)])
    p1 = _plan_put(engine, turn1, 1)
    _fire(p1[0], p1[2], TransferType.D2H)       # CPU mounted, H2DISK still running
    p2 = _plan_put(engine, turn2, 2)
    return turn1, turn2, p1, p2


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_inflight_prefix_is_not_written_twice(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel)
    cpu, ssd = engine.cpu_cache_engine, engine.ssd_cache_engine
    turn1, turn2, p1, p2 = _two_turns(engine)
    assert [len(op.dst_block_ids) for op in _ops(p1[0], TransferType.H2DISK)] == [6]
    # Only the suffix goes to SSD; the in-flight prefix is not rewritten.
    assert [len(op.dst_block_ids) for op in _ops(p2[0], TransferType.H2DISK)] == [2]
    assert engine._ssd_inflight_blocks == 8

    _finish(*p1)                                  # writes land in submission order
    _finish(*p2)
    assert cpu.match(_seq(turn2)).num_matched_blocks == 8
    assert ssd.match(_seq(turn2)).num_matched_blocks == 8
    assert ssd.mempool.num_used_blocks == 8
    assert engine._ssd_inflight == {} and engine._ssd_inflight_blocks == 0


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_suffix_landing_first_is_discarded(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel)
    ssd = engine.ssd_cache_engine
    turn1, turn2, p1, p2 = _two_turns(engine)
    _finish(*p2)            # suffix completes before its prefix is mounted
    _finish(*p1)
    assert ssd.match(_seq(turn2)).num_matched_blocks == 6
    assert ssd.mempool.num_used_blocks == 6     # suffix staging was recycled

    # The next turn fills the gap from the CPU copy.
    turn3 = np.concatenate([turn2, _tokens(1, seed=3)])
    g3, cb3, ops3 = _plan_put(engine, turn3, 3)
    assert [len(op.dst_block_ids) for op in _ops(g3, TransferType.H2DISK)] == [3]
    _finish(g3, cb3, ops3)
    assert ssd.match(_seq(turn3)).num_matched_blocks == 9
    assert ssd.mempool.num_used_blocks == 9


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_failed_prefix_drops_suffix(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel)
    cpu, ssd = engine.cpu_cache_engine, engine.ssd_cache_engine
    turn1, turn2, p1, p2 = _two_turns(engine)
    p1[1].abort()           # the earlier PUT's graph fails before its SSD write
    _finish(*p2)
    assert ssd.match(_seq(turn2)).num_matched_blocks == 0
    assert ssd.mempool.num_used_blocks == 0
    assert cpu.match(_seq(turn2)).num_matched_blocks == 8
    assert engine._ssd_inflight == {} and engine._ssd_inflight_blocks == 0


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_without_dedup_prefix_is_rewritten(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel, dedup=False)
    turn1 = _tokens(6, seed=1)
    turn2 = np.concatenate([turn1, _tokens(2, seed=2)])
    g1, _cb1, ops1 = _plan_put(engine, turn1, 1)
    _fire(g1, ops1, TransferType.D2H)
    g2, _cb2, _ops2 = _plan_put(engine, turn2, 2)
    assert [len(op.dst_block_ids) for op in _ops(g2, TransferType.H2DISK)] == [8]


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_abort_drops_inflight_registration(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel)
    turn1 = _tokens(4, seed=1)
    _g1, cb1, _ops1 = _plan_put(engine, turn1, 1)
    assert engine._ssd_inflight_blocks == 4
    cb1.abort()
    assert engine._ssd_inflight == {} and engine._ssd_inflight_blocks == 0

    g2, cb2, ops2 = _plan_put(engine, turn1, 2)
    assert [len(op.dst_block_ids) for op in _ops(g2, TransferType.H2DISK)] == [4]
    _finish(g2, cb2, ops2)


@pytest.mark.parametrize("index_accel", INDEX_ACCEL_MODES)
def test_inflight_cap_skips_ssd_write(monkeypatch, tmp_path, index_accel):
    engine = _make_engine(monkeypatch, tmp_path, index_accel, max_inflight=6)
    a, b = _tokens(5, seed=1), _tokens(3, seed=2)
    g1, cb1, ops1 = _plan_put(engine, a, 1)       # nothing in flight: admitted
    assert len(_ops(g1, TransferType.H2DISK)) == 1
    g2, cb2, ops2 = _plan_put(engine, b, 2)       # 5 + 3 > 6: CPU only
    assert _ops(g2, TransferType.H2DISK) == []
    _finish(g2, cb2, ops2)
    _finish(g1, cb1, ops1)
    assert engine._ssd_inflight_blocks == 0
    g3, cb3, ops3 = _plan_put(engine, np.concatenate([b, _tokens(1, seed=3)]), 3)
    assert [len(op.dst_block_ids) for op in _ops(g3, TransferType.H2DISK)] == [4]
    _finish(g3, cb3, ops3)
