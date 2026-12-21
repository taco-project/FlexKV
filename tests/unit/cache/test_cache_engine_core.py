"""CacheEngine (Python radix) and CacheEngineAccel (C++ radix) must agree on
validation, insert/match, take/lock and every eviction policy."""
import itertools
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import CacheEngine, CacheEngineAccel, GlobalCacheEngine
from flexkv.cache.mempool import Mempool
from flexkv.common.block import SequenceMeta
from flexkv.common.transfer import DeviceType
from flexkv.kvtask import KVTaskEngine, TaskStatus


@pytest.fixture(params=[CacheEngine, CacheEngineAccel], ids=lambda c: c.__name__)
def engine_cls(request):
    return request.param


def _engine(cls, num_blocks=16, tpb=1, **kwargs):
    kwargs.setdefault("evict_ratio", 0.05)
    kwargs.setdefault("device_type", DeviceType.CPU)
    return cls(num_total_blocks=num_blocks, tokens_per_block=tpb, **kwargs)


def _seq(tokens, tpb=1):
    return SequenceMeta(token_ids=np.asarray(tokens, dtype=np.int64), tokens_per_block=tpb)


@pytest.mark.parametrize("kwargs, ok", [
    ({}, True),
    ({"eviction_policy": "filo"}, True),
    ({"tpb": 128, "device_type": DeviceType.SSD}, True),
    ({"num_blocks": 0, "device_type": DeviceType.GPU}, False),
    ({"tpb": 6}, False),
    ({"device_type": "Unknown"}, False),
    ({"protected_threshold": 1.5}, False),
])
def test_config_validation(engine_cls, kwargs, ok):
    kwargs = {"num_blocks": 64, "tpb": 4, **kwargs}
    if ok:
        _engine(engine_cls, **kwargs)
    else:
        with pytest.raises(ValueError):
            _engine(engine_cls, **kwargs)


@pytest.mark.parametrize("bad", ["random", "LRU", ""])
def test_invalid_eviction_policy(engine_cls, bad):
    with pytest.raises((ValueError, RuntimeError)):
        _engine(engine_cls, eviction_policy=bad)


def test_mempool():
    pool = Mempool(num_total_blocks=64)
    blocks = np.concatenate([pool.allocate_blocks(16) for _ in range(4)])
    assert blocks.dtype == np.int64 and pool.num_free_blocks == 0
    with pytest.raises(ValueError):
        pool.allocate_blocks(1)
    pool.recycle_blocks(blocks)
    assert pool.num_free_blocks == 64
    assert pool.allocate_blocks(0).shape == (0,)
    pool.recycle_blocks(np.array([], dtype=np.int64))
    for bad in (np.array([1], dtype=np.int32), np.array([1], dtype=np.int64),
                np.array([[1]], dtype=np.int64)):
        with pytest.raises(ValueError):
            pool.recycle_blocks(bad)
    with pytest.raises(ValueError):
        pool.allocate_blocks(-1)
    assert pool.num_free_blocks == 64


@pytest.mark.parametrize("tpb, seq_len", [(1, 1), (1, 32), (16, 16), (16, 1000)])
def test_match_and_insert(engine_cls, tpb, seq_len):
    eng = _engine(engine_cls, num_blocks=100_000, tpb=tpb)
    rng = np.random.default_rng(seq_len)
    base = rng.integers(0, 10000, seq_len)
    eng.insert(_seq(base, tpb), np.arange(seq_len // tpb, dtype=np.int64))
    cached = seq_len // tpb
    eng.reset()
    assert eng.index.is_empty() and eng.mempool.num_used_blocks == 0
    eng.insert(_seq(base, tpb), np.arange(seq_len // tpb, dtype=np.int64))
    for i in range(10):
        prefix_len = int(seq_len * rng.random())
        fresh = rng.integers(10000 * (i + 2), 10000 * (i + 3), seq_len - prefix_len)
        tokens = np.concatenate([base[:prefix_len], fresh])
        seq = _seq(tokens, tpb)
        match = eng.match(seq)
        assert match.num_matched_blocks == prefix_len // tpb
        assert match.physical_blocks.shape == (prefix_len // tpb,)
        new = seq.num_blocks - match.num_matched_blocks
        eng.insert(seq, np.arange(new, dtype=np.int64), match_result=match)
        cached += new
        assert eng.index.total_cached_blocks() == cached
        assert eng.match(seq).num_matched_blocks == seq.num_blocks


# 738ddc1: a stale match must not overwrite a child another caller inserted.
@pytest.mark.parametrize("second_tokens, second_match", [([1, 2], 2), ([1, 30], 1)])
def test_stale_insert_conflict_keeps_blocks_with_caller(engine_cls, second_tokens, second_match):
    eng = _engine(engine_cls)
    first, second = _seq([1, 2]), _seq(second_tokens)
    first_match, stale = eng.match(first), eng.match(second)
    first_blocks, second_blocks = eng.take(2), eng.take(2)
    before = second_blocks.copy()
    eng.insert(first, first_blocks, match_result=first_match)
    with pytest.raises(RuntimeError, match="radix insert conflict"):
        eng.insert(second, second_blocks, match_result=stale)
    assert eng.index.total_cached_blocks() == 2
    assert eng.mempool.num_used_blocks == 4
    np.testing.assert_array_equal(second_blocks, before)
    assert eng.match(second).num_matched_blocks == second_match
    eng.recycle(second_blocks)
    assert eng.mempool.num_used_blocks == 2


def test_stale_partial_match_rejected_after_concurrent_split(engine_cls):
    eng = _engine(engine_cls)
    cached, stale_seq, other = _seq([1, 2, 3, 4]), _seq([1, 2, 30, 40]), _seq([1, 2, 30, 50])
    eng.insert(cached, eng.take(4))
    stale, other_match = eng.match(stale_seq), eng.match(other)
    eng.insert(other, eng.take(2), match_result=other_match)
    rejected = eng.take(2)
    with pytest.raises(RuntimeError, match="radix insert conflict"):
        eng.insert(stale_seq, rejected, match_result=stale)
    assert eng.index.total_cached_blocks() == 6
    assert eng.match(stale_seq).num_matched_blocks == 3
    eng.recycle(rejected)
    assert eng.mempool.num_used_blocks == 6


def test_take_and_recycle(engine_cls):
    eng = _engine(engine_cls, num_blocks=100, tpb=16)
    seq = _seq(np.arange(160) + 7, tpb=16)
    node = eng.insert(seq, eng.take(10))
    assert eng.take(0).shape == (0,)
    with pytest.raises(ValueError):
        eng.take(-1)
    with pytest.raises(RuntimeError):
        eng.take(100, protected_node=node, strict=True)
    rest = eng.take(100, protected_node=node, strict=False)
    assert rest.shape == (90,)
    eng.recycle(rest)
    eng.lock_node(node)
    with pytest.raises(RuntimeError):
        eng.take(100, strict=True)
    eng.unlock(node)
    assert eng.take(100, strict=True).shape == (100,)
    assert eng.index.total_cached_blocks() == 0 and node.parent is None


def test_locked_branches_block_eviction_until_all_unlocked(engine_cls):
    eng = _engine(engine_cls, num_blocks=100)
    nodes = []
    for tokens in ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 17, 15, 19, 20], [0, 23, 22, 21]):
        seq = _seq(tokens)
        match = eng.match(seq)
        node = eng.insert(seq, eng.take(seq.num_blocks - match.num_matched_blocks),
                          match_result=match)
        eng.lock_node(node)
        nodes.append(node)
    for node in reversed(nodes):
        with pytest.raises(RuntimeError):
            eng.take(100, strict=True)
        eng.unlock(node)
    assert eng.take(100, strict=True).shape == (100,)


# Four one-block nodes A-D fill the cache; inserting E evicts floor(4*ratio) of them.
_PATTERN = "B" * 4 + "|" + "C" * 3 + "|" + "D" * 2 + "|" + "A" * 5
_ORDER = {"lru": "BCD", "lfu": "DCB", "slru": "BCD", "fifo": "ABC", "mru": "ADC", "filo": "DCB"}


def _evicted(cls, policy, pattern, ratio=0.25, threshold=2):
    eng = _engine(cls, num_blocks=4, evict_ratio=ratio, eviction_policy=policy,
                  protected_threshold=threshold)
    seqs = {c: _seq([i]) for i, c in enumerate("ABCDE")}
    for c in "ABCD":
        eng.insert(seqs[c], eng.take(1))
        time.sleep(0.002)
    for group in pattern.split("|"):
        for c in group:
            eng.match(seqs[c])
        time.sleep(0.002)
    eng.insert(seqs["E"], eng.take(1))
    return "".join(c for c in "ABCDE" if eng.match(seqs[c]).num_matched_blocks == 0)


@pytest.mark.parametrize("policy", sorted(_ORDER))
@pytest.mark.parametrize("num_evicted", [1, 2, 3])
def test_eviction_order(engine_cls, policy, num_evicted):
    got = _evicted(engine_cls, policy, _PATTERN, ratio=num_evicted / 4)
    assert sorted(got) == sorted(_ORDER[policy][:num_evicted])


@pytest.mark.parametrize("policy, threshold, ratio, pattern, expected", [
    ("lfu", 2, 0.25, "AA|BB|CC|DD", "A"),          # equal hits -> LRU tie-break
    ("fifo", 2, 0.25, "A" * 100 + "|B|C|D", "A"),
    ("slru", 5, 0.25, "A" * 10 + "|B|C|D", "B"),    # protected A survives
    ("slru", 3, 0.25, "AAAAA|BBB|D|CC", "D"),
    ("slru", 3, 0.5, "AB" * 5 + "|C|D", "CD"),
    ("slru", 1, 0.25, "A|B|C", "D"),
    ("slru", 1, 0.25, "A|B|C|D|A|C|D", "B"),       # all protected -> LRU
])
def test_eviction_edge_cases(engine_cls, policy, threshold, ratio, pattern, expected):
    assert _evicted(engine_cls, policy, pattern, ratio, threshold) == expected


# e216461 (#364): the block range and slot count come from any mask view without
# materializing dense indices: sparse, reversed, strided and integer masks.
@pytest.mark.parametrize("tpb", [1, 3, 8])
def test_block_range_and_slot_count_accept_any_mask_view(tpb):
    eng = SimpleNamespace(tokens_per_block=tpb)
    for length in range(9):
        for bits in itertools.product((False, True), repeat=length):
            mask = np.array(bits, dtype=np.bool_)
            for view in (mask, mask[::-1], mask[::2], mask.astype(np.int64)):
                idx = np.flatnonzero(view)
                want = (idx[0] // tpb, idx[-1] // tpb + 1) if idx.size else (0, 0)
                assert GlobalCacheEngine._get_block_range(eng, view) == want
    tokens = np.arange(3, dtype=np.int64)
    for mask, n in ((np.array([True, False, True]), 2), (np.array([2, 0, 1]), 3)):
        GlobalCacheEngine._check_input(None, tokens, mask, tokens[:n])
        with pytest.raises(AssertionError, match="slot_mapping.size"):
            GlobalCacheEngine._check_input(None, tokens, mask, tokens[:n - 1])


# c80b808 (#368): put_match plans with a shared zero-stride placeholder instead of a
# token-sized slot array; binding the real slots at launch replaces it.
@pytest.mark.parametrize("length", [0, 14, 131072])
def test_put_match_plans_with_a_shared_zero_placeholder(length):
    tokens = np.arange(length, dtype=np.int64)
    eng = SimpleNamespace(_runtime=None, _update_tasks=Mock(), tracer=Mock(),
                          _put_match_impl=Mock(return_value=(23, np.ones(length, np.bool_))))
    assert KVTaskEngine.put_match(eng, tokens)[0] == 23
    slots = eng._put_match_impl.call_args.args[1]
    assert slots.shape == tokens.shape and slots.strides == (0,) and slots.base.nbytes == 8
    assert not np.any(slots)
    blocks = GlobalCacheEngine.slot_mapping_to_block_ids(slots, tokens_per_block=4)
    assert blocks.flags.writeable and not np.any(blocks)


def test_binding_slots_replaces_the_read_only_placeholder():
    graph = Mock()
    task = SimpleNamespace(status=TaskStatus.UNREADY, graph=graph, swa_slot_mapping=None)

    def plan(tokens, slot_mapping, **kwargs):
        task.slot_mapping = slot_mapping
        return 23, np.ones(8, dtype=np.bool_)

    eng = SimpleNamespace(_runtime=None, _update_tasks=Mock(), _put_match_impl=plan,
                          tracer=Mock(), tasks={23: task}, cache_engine=GlobalCacheEngine,
                          cache_config=SimpleNamespace(tokens_per_block=4))
    KVTaskEngine.put_match(eng, np.arange(8, dtype=np.int64))
    assert not task.slot_mapping.flags.writeable
    slots = np.arange(20, 28, dtype=np.int64)
    KVTaskEngine._set_slot_mapping_impl(eng, 23, slots, np.arange(40, 48))
    assert task.status == TaskStatus.READY and task.slot_mapping is slots
    assert [b.tolist() for b in graph.set_gpu_blocks.call_args.args] == [[5, 6], [10, 11]]
