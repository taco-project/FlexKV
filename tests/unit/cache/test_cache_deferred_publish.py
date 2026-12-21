"""Insert-after publication (#254/#266/#332): staged blocks reach the radix
tree only when their writers complete, exactly one concurrent writer owns a
prefix, losers are recycled, and pinned anchors are released."""
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import (
    CacheStrategy, DeferredCacheInsert, DeferredPublishResult, GlobalCacheEngine,
    MooncakeLoadResult,
)
from flexkv.common.block import SequenceMeta
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig
from flexkv.common.transfer import DeviceType, TransferType as T
from flexkv.common.type import MatchResultAccel

CPU, SSD, REMOTE = DeviceType.CPU, DeviceType.SSD, DeviceType.REMOTE
_CONFLICT = RuntimeError("radix insert conflict: target child already exists")


def _seq(tokens, tpb=1):
    return SequenceMeta(token_ids=np.asarray(tokens, dtype=np.int64), tokens_per_block=tpb)


def _gce(monkeypatch, tpb=1, ssd=False, accel=False, num_remote=32, num_cpu=32, num_ssd=32):
    """Real GlobalCacheEngine with CPU (+SSD) and a plain block-addressed remote tier."""
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", accel)
    cc = CacheConfig(tokens_per_block=tpb, enable_cpu=True, enable_ssd=ssd, num_cpu_blocks=num_cpu,
                     num_ssd_blocks=num_ssd, num_remote_blocks=num_remote, ssd_cache_dir="./unused")
    cc.enable_remote = True  # post_init would route remote to another engine class
    return GlobalCacheEngine(cc, ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1))


def _mooncake_stub(hit):
    """Key-addressed remote tier: matches `hit` blocks, allocates nothing."""
    def match(seq):
        n = min(hit, seq.num_blocks)
        return MatchResultAccel(num_matched_blocks=n, kv_matched_blocks=n, matched_pos="global",
                                physical_blocks=np.arange(n, dtype=np.int64))
    return SimpleNamespace(match=match, recycle=lambda blocks: None,
                           take=lambda num_required_blocks, **kw: np.zeros(num_required_blocks,
                                                                           dtype=np.int64))


def _mooncake(monkeypatch, ssd=False, hit=0):
    eng = _gce(monkeypatch, ssd=ssd)
    eng.use_mooncake_store_backend = True
    eng.remote_cache_engine = eng.cache_engines[REMOTE] = _mooncake_stub(hit)
    return eng


def _plan(eng, req, seq):
    return eng._put_impl_with_remote(
        request_id=req, sequence_meta=seq, block_mask_start=0, block_mask_end=seq.num_blocks,
        gpu_block_ids=np.arange(seq.num_blocks, dtype=np.int64) + 100,
        temp_cache_strategy=CacheStrategy(ignore_ssd=True), dp_client_id=0)


def _staged(plan, device=CPU):
    pendings = list(plan.deferred_inserts) + [t.pending for t in plan.tier_commits]
    return next(p for p in pendings if p.device_type == device)


def _op(plan_or_graph, ttype):
    graph = getattr(plan_or_graph, "transfer_graph", plan_or_graph)
    return next(op for op in graph._op_map.values() if op.transfer_type == ttype and not op.is_swa)


def _put(eng, req, tokens):
    tokens = np.asarray(tokens, dtype=np.int64)
    slots = np.arange(tokens.size, dtype=np.int64) + 100 * req
    graph, mask, cb, op_cb, _ = eng.put(request_id=req, token_ids=tokens.copy(),
                                        token_mask=np.ones_like(tokens), slot_mapping=slots,
                                        dp_client_id=0)

    def finish():
        for callback in op_cb.values():
            callback()
        cb()
    return graph, mask, cb, finish


def _pending(engine, seq, results, staged, end, remote=None, **kwargs):
    return DeferredCacheInsert(
        device_type=CPU, sequence_meta=seq, physical_blocks=engine.take(end - staged),
        staged_start_block=staged, remote_start_block=staged if remote is None else remote,
        requested_end_block=end, load_result=MooncakeLoadResult(block_results=results), **kwargs)


@pytest.mark.parametrize("results, published", [((True,) * 4, 4), ((True, False, True, True), 1)])
def test_commit_publishes_the_successful_prefix(monkeypatch, results, published):
    eng = _gce(monkeypatch)
    cpu, seq, outcome = eng.cpu_cache_engine, _seq([1, 2, 3, 4]), DeferredPublishResult()
    eng._commit_deferred_insert(_pending(cpu, seq, results, 0, 4, publish_result=outcome))
    assert cpu.match(seq).num_matched_blocks == published == cpu.mempool.num_used_blocks
    if published == 4:
        assert (outcome.published_remote_blocks, outcome.failed, outcome.reason) == (4, False, "ok")


@pytest.mark.parametrize("results, ready", [((True, False), 3), ((False, True), 2)])
def test_commit_keeps_local_staging_before_a_remote_failure(monkeypatch, results, ready):
    eng = _gce(monkeypatch)
    cpu, seq = eng.cpu_cache_engine, _seq([1, 2, 3, 4])
    cpu.insert(seq, cpu.take(1), num_insert_blocks=1)
    eng._commit_deferred_insert(_pending(cpu, seq, results, staged=1, end=4, remote=2))
    assert cpu.match(seq).num_matched_blocks == ready == cpu.mempool.num_used_blocks


def test_commit_rematches_after_a_concurrent_split(monkeypatch):
    eng = _gce(monkeypatch)
    cpu = eng.cpu_cache_engine
    cached, loading, save = _seq([1, 2, 3, 4]), _seq([1, 2, 30, 40]), _seq([1, 2, 30, 50])
    cpu.insert(cached, cpu.take(4))
    pending = _pending(cpu, loading, (True, True), 2, 4)
    cpu.insert(save, cpu.take(2), match_result=cpu.match(save))
    eng._commit_deferred_insert(pending)
    got, saved = cpu.match(loading), cpu.match(save)
    assert got.num_matched_blocks == saved.num_matched_blocks == 4
    assert got.physical_blocks[2] == saved.physical_blocks[2]
    assert got.physical_blocks[3] == pending.physical_blocks[1]
    assert cpu.index.total_cached_blocks() == cpu.mempool.num_used_blocks == 7


def test_commit_recycles_staging_rejected_by_the_radix_guard(monkeypatch):
    eng = _gce(monkeypatch)
    cpu, outcome = eng.cpu_cache_engine, DeferredPublishResult()
    pending = _pending(cpu, _seq([1, 2, 3]), (True,) * 3, 0, 3, publish_result=outcome)
    cpu.insert = Mock(side_effect=_CONFLICT)
    assert eng._commit_deferred_insert(pending) is None
    assert cpu.mempool._free_mask[pending.physical_blocks].all()
    assert (outcome.published_remote_blocks, outcome.reason) == (0, "insert_conflict")


def test_callback_releases_anchor_and_buffer_when_commit_raises():
    eng = object.__new__(GlobalCacheEngine)
    eng._cache_tree_lock = threading.RLock()
    eng._commit_deferred_insert = Mock(side_effect=RuntimeError("boom"))
    eng.cpu_cache_engine = SimpleNamespace(unlock=Mock(), recycle=Mock())
    eng.cache_engines = {CPU: eng.cpu_cache_engine}
    anchor, buffer, outcome = object(), np.array([7, 8]), DeferredPublishResult()
    eng._transfer_callback(node_to_unlock={CPU: anchor}, buffer_to_free={CPU: buffer},
                           deferred_inserts=[SimpleNamespace(device_type=CPU,
                                                             publish_result=outcome)])
    eng.cpu_cache_engine.unlock.assert_called_once_with(anchor)
    np.testing.assert_array_equal(eng.cpu_cache_engine.recycle.call_args.args[0], buffer)
    assert (outcome.published_remote_blocks, outcome.failed, outcome.reason) == (
        0, True, "callback_error")


def test_duplicate_cpu_ssd_puts_split_existing_branch_and_recycle_loser(monkeypatch):
    eng = _mooncake(monkeypatch, ssd=True)
    target, branch = [1, 2, 3, 4], _seq([1, 2, 9])
    tiers = {}
    for dev, cache in ((CPU, eng.cpu_cache_engine), (SSD, eng.ssd_cache_engine)):
        seed = cache.take(3)
        tiers[dev] = (cache, seed, cache.insert(branch, seed))
    locks = {dev: anchor.lock_cnt for dev, (_, _, anchor) in tiers.items()}
    puts = [_put(eng, req, target) for req in (1, 2)]
    staged = [{CPU: _op(g, T.D2H).dst_block_ids.copy(), SSD: _op(g, T.H2DISK).dst_block_ids.copy()}
              for g, _, _, _ in puts]
    assert all(a.lock_cnt == locks[d] + 2 for d, (_, _, a) in tiers.items())
    for _, _, cb, _ in puts:
        assert {d: cb.keywords["node_to_unlock"][d] for d in tiers} == {
            d: tiers[d][2] for d in tiers}
        assert {t.pending.device_type for t in cb.keywords["tier_commits"]} == {CPU, SSD}
    puts[1][3]()  # the second PUT finishes first and owns the tail
    puts[0][3]()
    for dev, (cache, seed, anchor) in tiers.items():
        assert anchor.lock_cnt == locks[dev] and anchor.size() == 1
        np.testing.assert_array_equal(cache.match(_seq(target)).physical_blocks,
                                      np.concatenate((seed[:2], staged[1][dev])))
        np.testing.assert_array_equal(cache.match(branch).physical_blocks, seed)
        assert cache.mempool._free_mask[staged[0][dev]].all()
        assert cache.mempool.num_used_blocks == cache.index.total_cached_blocks()


@pytest.mark.parametrize("second_first", [False, True])
@pytest.mark.parametrize("tokens", [([1, 2, 3], [1, 2, 3]), ([1, 2], [1, 3])])
def test_concurrent_puts_publish_one_owner_per_block(monkeypatch, second_first, tokens):
    eng = _mooncake(monkeypatch)
    cpu = eng.cpu_cache_engine
    pendings = [_staged(_plan(eng, req, _seq(t))) for req, t in enumerate(tokens)]
    blocks = [p.physical_blocks.copy() for p in pendings]
    order = (1, 0) if second_first else (0, 1)
    for i in order:
        eng._commit_deferred_insert(pendings[i])
    winner, loser = order
    for i, t in enumerate(tokens):
        got = cpu.match(_seq(t)).physical_blocks.tolist()
        assert got[0] == blocks[winner][0]
        assert got[1:] == (blocks[winner] if t == tokens[winner] else blocks[i])[1:].tolist()
    assert cpu.mempool.num_used_blocks == cpu.index.total_cached_blocks() == 3
    if tokens[0] == tokens[1]:
        assert cpu.mempool._free_mask[blocks[loser]].all()


def test_cpu_hit_retries_missing_mooncake_upload_without_d2h(monkeypatch):
    eng = _mooncake(monkeypatch)
    seq = _seq([1, 2, 3])
    eng._commit_deferred_insert(_staged(_plan(eng, 1, seq)))
    cached = eng.cpu_cache_engine.match(seq).physical_blocks.copy()
    retry = _plan(eng, 2, seq)
    types = {op.transfer_type for op in retry.transfer_graph._op_map.values()}
    assert T.D2H not in types and T.H2REMOTE in types
    np.testing.assert_array_equal(_op(retry, T.H2REMOTE).src_block_ids, cached)
    assert retry.deferred_inserts == [] and retry.tier_commits == []
    assert retry.node_to_unlock[CPU] is not None


def test_duplicate_commit_frees_its_swa_slot_and_publishes_to_peers_once(monkeypatch):
    eng = _mooncake(monkeypatch)
    cpu, seq, freed = eng.cpu_cache_engine, _seq([1, 2]), []
    cpu.swa_pool = SimpleNamespace(free=lambda slot: freed.append(int(slot)))
    cpu.local_index = SimpleNamespace(insert_and_publish=Mock())
    first, second = (replace(_staged(_plan(eng, req, seq)), swa_slot=slot, publish_to_peer=True)
                     for req, slot in ((1, 7), (2, 8)))
    winner = eng._commit_deferred_insert(first)
    eng._commit_deferred_insert(second)
    assert winner.has_swa() and winner.swa_host_slot == 7 and freed == [8]
    cpu.local_index.insert_and_publish.assert_called_once_with(winner)


@pytest.mark.parametrize("finish", ["complete", "abort", "concurrent_take"])
def test_put_pins_the_ordinary_remote_prefix_until_done(monkeypatch, accel, finish):
    tpb = 16
    eng = _gce(monkeypatch, tpb=tpb, accel=accel, num_remote=4)
    remote = eng.remote_cache_engine
    full = np.random.default_rng(7).integers(0, 50000, 4 * tpb)
    anchor = remote.insert(_seq(full[:2 * tpb], tpb), remote.take(2))
    locks = (lambda: anchor.get_lock_cnt()) if accel else (lambda: anchor.lock_cnt)
    before = locks()
    _, _, cb, done = _put(eng, 1, full)
    assert locks() == before + 1 and remote.mempool.num_free_blocks == 0
    if finish == "abort":
        cb.abort()
        assert remote.mempool.num_free_blocks == 2
    else:
        if finish == "concurrent_take":
            assert len(remote.take(2, strict=False)) == 0
        done()
    assert locks() == before
    want = 2 if finish == "abort" else 4
    assert remote.match(_seq(full, tpb)).num_matched_blocks == want
    assert remote.index.total_cached_blocks() == want


class _FakeCPU:
    def __init__(self, capacity):
        self.capacity, self.takes, self.inserted = capacity, [], []

    def take(self, num_required_blocks, protected_node=None, strict=False):
        self.takes.append(num_required_blocks)
        return np.arange(1000, 1000 + min(num_required_blocks, self.capacity), dtype=np.int64)

    def insert(self, seq, blocks, num_insert_blocks=None, match_result=None):
        self.inserted.append(blocks)
        return SimpleNamespace(size=lambda: len(blocks))


def _hit(ids):
    return MatchResultAccel(num_matched_blocks=len(ids), physical_blocks=np.array(ids, np.int64),
                            last_node=SimpleNamespace(size=lambda: len(ids)) if ids else None,
                            matched_pos="local")


# 0f8acc2: a GDS GET reads SSD straight to GPU and must not reserve CPU staging.
@pytest.mark.parametrize("gds, cpu_hit, ssd_hit, capacity, ops", [
    (True, [], [40, 41], 0, {T.DISK2D: ([40, 41], [100, 101])}),
    (True, [10], [30, 40, 41], 0, {T.H2D: ([10], [100]), T.DISK2D: ([40, 41], [101, 102])}),
    (False, [], [40, 41], 2, {T.DISK2H: ([40, 41], [1000, 1001]),
                              T.H2D: ([1000, 1001], [100, 101])}),
])
def test_cpu_ssd_get_plan_reserves_cpu_staging_only_without_gds(gds, cpu_hit, ssd_hit, capacity,
                                                                 ops):
    eng = object.__new__(GlobalCacheEngine)
    eng.cache_config = SimpleNamespace(enable_cpu=True, enable_ssd=True, enable_gds=gds,
                                       enable_p2p_cpu=False)
    eng.cpu_cache_engine, eng.index_accel, eng._metrics_collector = _FakeCPU(capacity), False, None
    eng.match_cpu_ssd = lambda seq, strategy: (_hit(cpu_hit), _hit(ssd_hit))
    gpu = np.arange(100, 100 + len(ssd_hit), dtype=np.int64)
    plan = eng._get_impl_cpu_ssd(request_id=1, sequence_meta=object(), block_mask_start=0,
                                 block_mask_end=len(gpu), gpu_block_ids=gpu,
                                 temp_cache_strategy=CacheStrategy(), dp_client_id=0)
    got = {op.transfer_type: (op.src_block_ids.tolist(), op.dst_block_ids.tolist())
           for op in plan.transfer_graph._op_map.values() if op.src_block_ids.size}
    assert got == ops
    assert eng.cpu_cache_engine.takes == ([] if gds else [2])
    if not gds:
        assert _op(plan, T.DISK2H).op_id in _op(plan, T.H2D).predecessors


# 336b2ae (#376): a PUT checks every required tier's capacity before evicting anything.
TPB = 16


@pytest.fixture(params=[False, True], ids=["py-index", "accel-index"])
def accel(request):
    return request.param


def _toks(n_blocks, seed):
    return np.random.default_rng(seed).integers(0, 50000, n_blocks * TPB)


def _capacity_gce(monkeypatch, accel, remote=False, **kwargs):
    eng = _gce(monkeypatch, tpb=TPB, ssd=True, accel=accel, num_cpu=16,
               **{"num_ssd": 64, "num_remote": 4, **kwargs})
    eng.cache_config.enable_remote = remote
    return eng


def _run(eng, req, tokens, complete=True):
    graph, mask, cb, finish = _put(eng, req, tokens)
    if complete:
        finish()
    return graph, mask, cb


@pytest.mark.parametrize("remote", [False, True])
def test_full_cpu_hit_consults_no_lower_tier(monkeypatch, accel, remote):
    eng = _capacity_gce(monkeypatch, accel, remote, num_ssd=4)
    tokens = _toks(4, 1)
    eng.cpu_cache_engine.insert(_seq(tokens, TPB), eng.cpu_cache_engine.take(4))
    for tier in (eng.ssd_cache_engine, eng.remote_cache_engine):
        monkeypatch.setattr(tier, "match", lambda *a, **k: pytest.fail("lower tier matched"))
    graph, mask, _ = _run(eng, 1, tokens)
    assert not mask.any() and graph.num_ops == 0


@pytest.mark.parametrize("blocked", [SSD, REMOTE])
def test_put_skips_only_the_infeasible_optional_tier(monkeypatch, accel, blocked):
    eng = _capacity_gce(monkeypatch, accel, remote=True, num_ssd=4)
    tier, cached = eng.cache_engines[blocked], _seq(_toks(2, 1), TPB)
    tier.insert(cached, tier.take(2))
    reserved = tier.take(1)  # even evicting the cached blocks leaves the PUT one short
    tokens = _toks(4, 2)
    graph, mask, _ = _run(eng, 1, tokens)
    tier.recycle(reserved)
    assert mask.all() and tier.match(cached).num_matched_blocks == tier.mempool.num_used_blocks == 2
    for dev, ttype in ((CPU, T.D2H), (SSD, T.H2DISK), (REMOTE, T.H2REMOTE)):
        assert any(op.transfer_type == ttype for op in graph._op_map.values()) is (dev != blocked)
        hit = eng.cache_engines[dev].match(_seq(tokens, TPB)).num_matched_blocks
        assert hit == (0 if dev == blocked else 4)


@pytest.mark.parametrize("case", ["oversized", "oversized_remote", "ssd_full"])
def test_rejected_put_leaves_cached_tiers_untouched(monkeypatch, accel, case):
    eng = _capacity_gce(monkeypatch, accel, remote=case == "oversized_remote", num_remote=64)
    cpu, ssd, cached = eng.cpu_cache_engine, eng.ssd_cache_engine, _toks(4, 1)
    _run(eng, 1, cached)
    if case == "ssd_full":  # fits CPU after eviction, never fits SSD
        reserved, tokens = ssd.take(ssd.mempool.num_free_blocks), _toks(16, 2)
    else:
        tokens = _toks(17, 2)
        for name in ("match", "take"):
            monkeypatch.setattr(ssd, name, lambda *a, **k: pytest.fail("SSD touched"))
    graph, mask, _ = _run(eng, 2, tokens)
    monkeypatch.undo()
    assert not mask.any() and graph.num_ops == 0
    if case == "ssd_full":
        ssd.recycle(reserved)
    for tier in (cpu, ssd):
        assert tier.match(_seq(cached, TPB)).num_matched_blocks == 4
        assert tier.mempool.num_used_blocks == 4


def test_put_cannot_count_pinned_protected_or_staged_blocks(monkeypatch, accel):
    eng = _capacity_gce(monkeypatch, accel)
    cpu, pinned, prefix = eng.cpu_cache_engine, _toks(4, 1), _toks(4, 2)
    evictable = np.concatenate([pinned[:2 * TPB], _toks(4, 3)])  # 4 private blocks
    for req, tokens in enumerate((pinned, prefix, evictable)):
        _run(eng, req, tokens)
    # A pending extension pins `pinned` and holds four staged blocks off-tree.
    _, _, pending = _run(eng, 3, np.concatenate([pinned, _toks(4, 4)]), complete=False)
    request = np.concatenate([prefix, _toks(cpu.mempool.num_free_blocks + 5, 5)])
    assert not _run(eng, 4, request)[1].any()  # one block short even after eviction
    assert cpu.match(_seq(evictable, TPB)).num_matched_blocks == 6
    assert cpu.mempool.num_used_blocks == 16
    pending.abort()
    assert _run(eng, 5, request)[1][prefix.size:].all()


def test_put_can_evict_internal_nodes_for_exact_fit(monkeypatch, accel):
    eng = _capacity_gce(monkeypatch, accel)
    cpu, prefix, other = eng.cpu_cache_engine, _toks(4, 1), _toks(2, 2)
    for req, tokens in enumerate((prefix, other, np.concatenate([other, _toks(2, 3)]))):
        _run(eng, req, tokens)
    cpu.evict_ratio = 0.5  # the proactive extra target is best effort
    request = np.concatenate([prefix, _toks(12, 4)])
    mask = _run(eng, 4, request)[1]
    assert not mask[:prefix.size].any() and mask[prefix.size:].all()
    assert cpu.match(_seq(request, TPB)).num_matched_blocks == 16
    assert cpu.match(_seq(other, TPB)).num_matched_blocks == 0
