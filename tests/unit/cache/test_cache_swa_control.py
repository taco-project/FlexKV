"""SWA control plane through the real GlobalCacheEngine: the Full+SWA graphs
put()/get() build, when each tier publishes, late GPU-slot binding, and the
multi-tier source choice."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import CPUONLY_CACHE_STRATEGY, GlobalCacheEngine
from flexkv.cache.swa_cache_engine import SWAOpConstructor
from flexkv.cache.transfer_pattern import add_virtual_op_for_multiple_finished_ops
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.common.pool import PoolId
from flexkv.common.transfer import DeviceType, TransferOpGraph, TransferType as T
from flexkv.storage.storage_engine import StorageEngine, _resolve_pool

TPB = 16


def _engine(ssd=False, gate=True, **swa):
    cc = CacheConfig(tokens_per_block=TPB, enable_cpu=True, enable_ssd=ssd, enable_remote=False,
                     num_cpu_blocks=256, num_ssd_blocks=256, ssd_cache_dir="./unused_ssd")
    swa = {"num_slots": 256, "num_ssd_slots": 256 if ssd else 0, **swa}
    cc.swa = SWAPoolConfig(enabled=True, num_swa_layers=1, bytes_per_token_per_layer=64, **swa)
    cc.enable_swa_transfer = gate
    model = ModelConfig(num_layers=4, num_kv_heads=1, head_size=128, kv_dim=1,
                        dtype=torch.bfloat16, tp_size=1, dp_size=1)
    return GlobalCacheEngine(cc, model)


def _tokens(n_blocks, seed):
    return np.random.RandomState(seed).randint(0, 30000, n_blocks * TPB).astype(np.int64)


def _finish(out):
    for callback in out[3].values():
        callback()
    out[2]()


def _put(eng, tok, req=1, finish=True, **kwargs):
    out = eng.put(req, tok, np.ones_like(tok), np.arange(tok.size, dtype=np.int64),
                  dp_client_id=0, **kwargs)
    if finish:
        _finish(out)
    return out


def _get(eng, tok, req=2, swa_aware=True, slot_mapping=None):
    if slot_mapping is None:
        slot_mapping = np.arange(tok.size, dtype=np.int64)
    return eng.get(request_id=req, token_ids=tok, token_mask=np.ones_like(tok),
                   slot_mapping=slot_mapping, dp_client_id=0, swa_aware=swa_aware)


def _ops(graph, swa, ttype=None):
    return [op for op in graph._op_map.values()
            if op.is_swa == swa and op.transfer_type != T.VIRTUAL
            and (ttype is None or op.transfer_type == ttype)]


def _match(cache_engine, tok):
    return cache_engine.match(SequenceMeta(token_ids=tok, tokens_per_block=TPB))


def _hits(cache_engine, tok):
    m = _match(cache_engine, tok)
    return m.num_matched_blocks, m.swa_hit_blocks


@pytest.mark.parametrize("swa_lands_first", [False, True])
def test_put_publishes_full_after_both_writers_and_swa_after_drain(swa_lands_first):
    eng = _engine()
    tok = _tokens(4, 1)
    graph, _, cb, op_cb, end = _put(eng, tok, finish=False)
    (full,), (swa,) = _ops(graph, False, T.D2H), _ops(graph, True)
    assert swa.transfer_type == T.D2H and swa.op_id in graph._swa_gpu_transfer_op_id
    assert graph._op_map[end].predecessors == {full.op_id, swa.op_id}
    assert eng.cpu_cache_engine.swa_pool.num_used == 1
    first, second = (swa, full) if swa_lands_first else (full, swa)
    op_cb[first.op_id]()
    assert _hits(eng.cpu_cache_engine, tok) == (0, 0)
    op_cb[second.op_id]()
    assert _hits(eng.cpu_cache_engine, tok) == (4, 0)
    cb()
    assert _hits(eng.cpu_cache_engine, tok) == (4, 4)


def test_put_with_a_full_swa_pool_keeps_the_match_node_alive():
    eng = _engine(num_slots=1)
    prefix = _tokens(2, 26)
    extended = np.concatenate([prefix, _tokens(2, 27)])
    _put(eng, prefix)
    _, mask, _, _, _ = _put(eng, extended, req=2)
    assert mask[2 * TPB:].all()
    assert _hits(eng.cpu_cache_engine, extended) == (4, 4)
    assert eng.cpu_cache_engine.swa_pool.num_used == 1


def test_get_joins_swa_h2d_and_releases_its_load_pin():
    eng = _engine()
    tok = _tokens(4, 3)
    _put(eng, tok)
    out = _get(eng, tok)
    (swa,) = _ops(out[0], True)
    assert swa.transfer_type == T.H2D and swa.op_id in out[0]._op_map[out[4]].predecessors
    _finish(out)
    node = _match(eng.cpu_cache_engine, tok).last_swa_node
    assert node.swa_lock_ref == 0
    eng.cpu_cache_engine._pin_swa_node(node)
    assert node.swa_lock_ref == 1 and node.get_lock_cnt() >= 1
    eng._swa_release_load_lock(node, engine=eng.cpu_cache_engine)
    assert node.swa_lock_ref == 0


@pytest.mark.parametrize("ssd, no_slots", [(False, "num_slots"), (True, "num_ssd_slots")])
def test_put_fails_closed_without_a_swa_slot(ssd, no_slots):
    eng = _engine(ssd=ssd, **{no_slots: 0})
    graph, mask, cb, op_cb, end = _put(eng, _tokens(4, 5), finish=False)
    assert end == -1 and not mask.any() and not graph._op_map and not op_cb
    for cache in filter(None, (eng.cpu_cache_engine, eng.ssd_cache_engine)):
        assert cache.mempool.num_free_blocks == cache.mempool.num_total_blocks
        assert cache.index.total_cached_blocks() == 0
    assert eng.cpu_cache_engine.swa_pool.num_used == 0
    cb()


def test_launch_binds_swa_slots_separately_from_full_kv():
    eng = _engine()
    pages = np.arange(5 * TPB, 8 * TPB, dtype=np.int64)
    assert eng.swa_slot_mapping_to_slot_ids(pages).tolist() == [5, 6, 7]
    tok = _tokens(4, 11)
    graph, _, cb, op_cb, _ = _put(eng, tok, finish=False)
    (d2h,) = _ops(graph, True)
    assert d2h.src_block_ids.tolist() == [0]
    graph.set_gpu_blocks(np.arange(50, 54, dtype=np.int64))
    assert d2h.src_block_ids.tolist() == [0]  # full-KV bind leaves the SWA placeholder
    graph.set_swa_gpu_blocks(eng.swa_slot_mapping_to_slot_ids(np.arange(4 * TPB, 5 * TPB)))
    assert d2h.src_block_ids.tolist() == [4]
    _finish((graph, None, cb, op_cb, None))
    out = _get(eng, tok, slot_mapping=np.zeros_like(tok))
    (full,), (h2d,) = _ops(out[0], False, T.H2D), _ops(out[0], True)
    assert h2d.op_id in out[0]._swa_gpu_transfer_op_id and h2d.op_id in out[0]._gpu_transfer_op_id
    out[0].set_gpu_blocks(np.arange(100, 104, dtype=np.int64))
    out[0].set_swa_gpu_blocks(eng.swa_slot_mapping_to_slot_ids(np.arange(9 * TPB, 10 * TPB)))
    assert full.dst_block_ids.tolist() == list(range(100, 100 + full.dst_block_ids.size))
    assert h2d.dst_block_ids.tolist() == [9]
    _finish(out)


def test_multi_page_slots_move_every_page():
    eng = _engine(pages_per_slot=3)
    tok = _tokens(4, 14)
    graph, _, cb, op_cb, _ = _put(eng, tok, finish=False)
    (d2h,) = _ops(graph, True)
    first = d2h.dst_block_ids[0]
    assert first % 3 == 0 and d2h.dst_block_ids.tolist() == [first, first + 1, first + 2]
    graph.set_swa_gpu_blocks(np.array([7, 8, 9]))
    assert d2h.src_block_ids.tolist() == [7, 8, 9]
    _finish((graph, None, cb, op_cb, None))
    out = _get(eng, tok)
    (h2d,) = _ops(out[0], True)
    assert h2d.src_block_ids.tolist() == d2h.dst_block_ids.tolist()
    _finish(out)


def test_put_writes_swa_through_to_ssd_outside_the_task_barrier():
    eng = _engine(ssd=True)
    tok = _tokens(4, 21)
    graph, _, cb, op_cb, end = _put(eng, tok, finish=False)
    (full_d2h,), (full_disk,) = _ops(graph, False, T.D2H), _ops(graph, False, T.H2DISK)
    (swa_d2h,), (swa_disk,) = _ops(graph, True, T.D2H), _ops(graph, True, T.H2DISK)
    assert swa_d2h.op_id in swa_disk.predecessors
    assert graph._op_map[end].predecessors == {full_d2h.op_id, swa_d2h.op_id}
    assert eng.ssd_cache_engine.swa_pool.num_used == 1
    for op in (full_d2h, full_disk):
        op_cb.pop(op.op_id)()
    assert _hits(eng.ssd_cache_engine, tok) == (0, 0)
    op_cb.pop(swa_d2h.op_id)()
    assert _hits(eng.cpu_cache_engine, tok) == (4, 0)
    op_cb.pop(swa_disk.op_id)()
    assert _hits(eng.ssd_cache_engine, tok) == (4, 0)
    _finish((graph, None, cb, op_cb, None))
    assert _hits(eng.ssd_cache_engine, tok) == (4, 4)


@pytest.mark.parametrize("drop_cpu_swa", [True, False])
def test_get_sources_swa_from_cpu_first_else_stages_from_ssd(drop_cpu_swa):
    eng = _engine(ssd=True)
    tok = _tokens(4, 22)
    _put(eng, tok)
    if drop_cpu_swa:
        eng.cpu_cache_engine._evict_swa_slots(eng.cpu_cache_engine.swa_pool.num_used)
        assert _hits(eng.cpu_cache_engine, tok)[1] == 0
    out = _get(eng, tok)
    kinds = {op.transfer_type: op for op in _ops(out[0], True)}
    assert (T.DISK2H in kinds) is drop_cpu_swa
    if drop_cpu_swa:
        assert kinds[T.DISK2H].op_id in kinds[T.H2D].predecessors
    _finish(out)


def _long_ssd_short_cpu(eng, tok):
    """SSD holds 4 blocks + SWA; CPU holds only the 2-block prefix + SWA (a leaf)."""
    _put(eng, tok)
    eng.cpu_cache_engine.reset()
    _put(eng, tok[:2 * TPB], req=2, temp_cache_strategy=CPUONLY_CACHE_STRATEGY)
    assert _hits(eng.cpu_cache_engine, tok) == (2, 2)
    assert _hits(eng.ssd_cache_engine, tok) == (4, 4)
    return _match(eng.cpu_cache_engine, tok).physical_blocks[:2].copy()


def test_get_fails_closed_when_swa_staging_slot_is_unavailable(monkeypatch):
    eng = _engine(ssd=True)
    tok = _tokens(4, 42)
    cpu_blocks = _long_ssd_short_cpu(eng, tok)
    ssd_node = _match(eng.ssd_cache_engine, tok).last_swa_node
    monkeypatch.setattr(eng.cpu_cache_engine, "_alloc_swa_slot", lambda protected_node=None: -1)
    graph, mask, cb, op_cb, end = _get(eng, tok, req=3)
    assert end == -1 and not mask.any() and graph.num_ops == 0 and op_cb == {}
    assert ssd_node.swa_lock_ref == 0
    assert _hits(eng.cpu_cache_engine, tok) == (2, 2)
    np.testing.assert_array_equal(_match(eng.cpu_cache_engine, tok).physical_blocks, cpu_blocks)
    cb()


def test_swa_staging_does_not_recycle_cpu_full_kv_the_get_reads(monkeypatch):
    eng = _engine(ssd=True, num_slots=1)
    tok = _tokens(4, 44)
    cpu_blocks = _long_ssd_short_cpu(eng, tok)
    seen, alloc = [], eng.cpu_cache_engine._alloc_swa_slot
    monkeypatch.setattr(eng.cpu_cache_engine, "_alloc_swa_slot",
                        lambda protected_node=None: seen.append(protected_node) or alloc(
                            protected_node=protected_node))
    out = _get(eng, tok, req=3)
    assert out[1].all() and len(seen) == 1 and seen[0].size() == 2
    assert {op.transfer_type for op in _ops(out[0], True)} == {T.DISK2H, T.H2D}
    np.testing.assert_array_equal(_ops(out[0], False, T.H2D)[0].src_block_ids[:2], cpu_blocks)
    np.testing.assert_array_equal(_match(eng.cpu_cache_engine, tok).physical_blocks, cpu_blocks)
    _finish(out)


def test_shorter_cpu_swa_hit_does_not_shadow_longer_ssd_source():
    eng = _engine(ssd=True)
    tok = _tokens(4, 24)
    _put(eng, tok)
    eng.cpu_cache_engine._evict_swa_slots(eng.cpu_cache_engine.swa_pool.num_used)
    eng.cache_config.enable_ssd = False
    _put(eng, np.concatenate([tok[:2 * TPB], _tokens(2, 25)]), req=2)
    eng.cache_config.enable_ssd = True
    prefix_node = _match(eng.cpu_cache_engine, tok[:2 * TPB]).last_node
    eng.cpu_cache_engine.index.set_swa(prefix_node, int(eng.cpu_cache_engine._alloc_swa_slot()))
    out = _get(eng, tok, req=3)
    assert out[1].all()
    assert {op.transfer_type for op in _ops(out[0], True)} == {T.DISK2H, T.H2D}
    _finish(out)


def test_swa_source_selection_skips_hits_past_request_end():
    eng = _engine(ssd=True)
    hit = lambda blocks, slot: SimpleNamespace(  # noqa: E731
        swa_hit_blocks=blocks, last_swa_node=SimpleNamespace(swa_host_slot=slot))
    end, source = eng._select_swa_read_source(
        block_mask_start=0, block_mask_end=2,
        tier_match_results={DeviceType.CPU: hit(4, 3), DeviceType.SSD: hit(2, 7)})
    assert (end, source.found, source.device_type, source.host_slot) == (
        2, True, DeviceType.SSD, 7)


def _swa_constructor(enabled=True):
    tiers = (DeviceType.CPU, DeviceType.SSD, DeviceType.REMOTE)
    return SWAOpConstructor(SimpleNamespace(
        cache_engines={t: SimpleNamespace(swa_enabled=True) for t in tiers},
        cache_config=SimpleNamespace(enable_swa_transfer=enabled, swa=SWAPoolConfig())))


_SLOTS = {k: np.array(v, dtype=np.int64) for k, v in (
    ("gpu_slot_ids", [1, 2]), ("cpu_slot_ids", [11, 12]),
    ("ssd_slot_ids", [21, 22]), ("remote_slot_ids", [31, 32]))}


def test_swa_get_chain_waits_on_both_ssd_and_remote_staging():
    graph = TransferOpGraph()
    h2d = graph._op_map[_swa_constructor().build_get_chain(graph, **_SLOTS)]
    assert h2d.is_swa and h2d.dst_block_ids.tolist() == [1, 2]
    deps = [graph._op_map[p] for p in h2d.predecessors]
    assert {d.transfer_type for d in deps} == {T.DISK2H, T.REMOTE2H} and all(d.is_swa for d in deps)
    assert _swa_constructor(enabled=False).build_get_chain(TransferOpGraph(), **_SLOTS) is None
    empty = np.array([], dtype=np.int64)
    assert _swa_constructor().build_get_chain(TransferOpGraph(), empty, empty) is None


def test_swa_put_write_through_stays_outside_the_task_barrier():
    graph = TransferOpGraph()
    d2h_id = _swa_constructor().build_put_chain(graph, **_SLOTS)
    graph, end = add_virtual_op_for_multiple_finished_ops(graph, [d2h_id], 0)
    through = [op for op in graph._op_map.values() if op.op_id != d2h_id]
    assert {op.transfer_type for op in through} == {T.H2DISK, T.H2REMOTE}
    assert all(d2h_id in op.predecessors for op in through)
    assert end == d2h_id


@pytest.mark.parametrize("ssd_slots, remote_slots", [(5, 7), (0, 0)])
def test_storage_engine_sizes_swa_layout_per_tier(monkeypatch, tmp_path, ssd_slots, remote_slots):
    layouts = {}

    def fake_allocate(self, device_type, layout, dtype, device_id=0, raw_data=None, **kw):
        if _resolve_pool(kw.get("pool_id"), bool(kw.get("is_swa", False))) is PoolId.SWA:
            layouts[device_type] = layout
        return True

    monkeypatch.setattr(StorageEngine, "allocate", fake_allocate)
    cc = CacheConfig(
        tokens_per_block=16, enable_cpu=True, enable_ssd=True, enable_3rd_remote=True,
        num_cpu_blocks=64, num_ssd_blocks=64, num_remote_blocks=64,
        ssd_cache_dir=str(tmp_path / "ssd"), remote_cache_path=str(tmp_path / "remote"),
        remote_config_custom={"test": True},
        swa=SWAPoolConfig(enabled=True, num_slots=3, num_ssd_slots=ssd_slots,
                          num_remote_slots=remote_slots, num_swa_layers=2,
                          bytes_per_token_per_layer=8, pin_memory=False))
    model = ModelConfig(num_layers=2, num_kv_heads=1, head_size=8, kv_dim=1, dtype=torch.uint8,
                        tp_size=1, pp_size=1, dp_size=1, cp_size=1)
    StorageEngine(model, cc, num_layers_per_pp_stage=2)
    got = {t: layouts[t].num_block for t in layouts}
    want = {DeviceType.CPU: 3, DeviceType.SSD: ssd_slots, DeviceType.REMOTE: remote_slots}
    assert got == {t: n for t, n in want.items() if n}
    assert all(layout.tokens_per_block == 16 for layout in layouts.values())
