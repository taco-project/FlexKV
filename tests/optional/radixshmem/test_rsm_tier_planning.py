"""RadixShmemCacheEngine on real in-process radix-servers: what PUT / GET /
PREFETCH plan and publish across the CPU tier and the index-only SSD tier."""
import copy
from unittest.mock import Mock

import numpy as np
import pytest

radixshmem = pytest.importorskip("radixshmem", reason="radixshmem not on PYTHONPATH")
pytest.importorskip("flexkv.c_ext", reason="needs flexkv.c_ext (build FlexKV)")
import torch  # noqa: E402

from flexkv.cache.cache_engine import DEFAULT_CACHE_STRATEGY  # noqa: E402
from flexkv.cache.radix_shmem_engine import ShmRadixMatch  # noqa: E402
from flexkv.cache.radix_shmem_planner import RadixShmemCacheEngine  # noqa: E402
from flexkv.common.block import SequenceMeta  # noqa: E402
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig  # noqa: E402
from flexkv.common.pool import PoolId  # noqa: E402
from flexkv.common.transfer import CompletedOp, TransferType as T  # noqa: E402

TPB, CPU_BLOCKS, SWA_W = 4, 64, 4
FULL, SWA = PoolId.FULL_KV, PoolId.SWA


@pytest.fixture
def swa_pages():
    return 0


@pytest.fixture
def engine(rsm_servers, swa_pages):
    cache_config = CacheConfig(tokens_per_block=TPB, enable_cpu=True, enable_ssd=True,
                               num_cpu_blocks=CPU_BLOCKS, num_ssd_blocks=256)
    if swa_pages:
        cache_config.swa = SWAPoolConfig(
            enabled=True, num_slots=16, num_ssd_slots=64, num_swa_layers=1,
            bytes_per_token_per_layer=64, window_blocks=SWA_W, pages_per_slot=swa_pages)
        cache_config.enable_swa_transfer = True
    model_config = ModelConfig(num_layers=2, num_kv_heads=4, head_size=64, dtype=torch.float16)
    rsm_servers(model_config, cache_config)
    engine = RadixShmemCacheEngine(cache_config, model_config)
    yield engine
    engine.cpu_cache_engine.close()
    engine.ssd_cache_engine.close()


def _req(blocks, base=0):
    n = blocks * TPB
    return np.arange(base, base + n), np.ones(n, dtype=np.bool_), np.arange(4000, 4000 + n)


def _ops(graph):
    out = {}
    for op in graph._op_map.values():
        out.setdefault((op.transfer_type, op.pool_id), []).append(op)
    return out


def _finish(op_cbs, cb):
    for op_id in sorted(op_cbs):
        op_cbs[op_id]()
    cb()


def _put(engine, blocks, rid=1, complete=True, base=0):
    graph, ret, cb, op_cbs, _ = engine.put(rid, *_req(blocks, base), dp_client_id=0)
    if complete:
        _finish(op_cbs, cb)
    return graph, cb, op_cbs


def _get(engine, blocks, prefetch=False, swa_aware=False):
    strategy = copy.deepcopy(DEFAULT_CACHE_STRATEGY)
    strategy.ignore_gpu = strategy.ignore_gds = prefetch
    graph, ret, cb, _, _ = engine.get(2, *_req(blocks), dp_client_id=0,
                                      temp_cache_strategy=strategy, swa_aware=swa_aware)
    return _ops(graph), int(ret.sum()) // TPB, cb


def _hit(tier, blocks, swa=False, base=0):
    mask = int(radixshmem.COMPONENT_MASK_FULL) | (int(radixshmem.COMPONENT_MASK_SWA) if swa else 0)
    m = tier.match(SequenceMeta(token_ids=_req(blocks, base)[0], tokens_per_block=TPB),
                   component_mask=mask)
    m.release()
    return m.num_matched_blocks


@pytest.mark.parametrize("swa_pages", [0, 3])
def test_put_writes_through_and_each_tier_publishes_at_its_writer(engine, swa_pages):
    cpu, ssd = engine.cpu_cache_engine, engine.ssd_cache_engine
    graph, cb, op_cbs = _put(engine, 12, complete=False)
    (d2h,), h2disk = _ops(graph)[(T.D2H, FULL)], _ops(graph)[(T.H2DISK, FULL)]
    assert sum(len(op.dst_block_ids) for op in h2disk) == 12
    assert all(d2h.op_id in op.predecessors for op in h2disk)
    if swa_pages:   # the window rides along, in slots of 3 pages
        assert len(_ops(graph)[(T.H2DISK, SWA)][0].dst_block_ids) == SWA_W * swa_pages
    assert (_hit(cpu, 12), _hit(ssd, 12)) == (0, 0)
    d2hs = {op.op_id for (kind, _), ops in _ops(graph).items() if kind == T.D2H for op in ops}
    for op_id in sorted(d2hs):
        op_cbs[op_id]()
    assert (_hit(cpu, 12), _hit(ssd, 12)) == (12, 0)
    for op_id in sorted(set(op_cbs) - d2hs):
        op_cbs[op_id]()
    assert _hit(ssd, 12, swa=bool(swa_pages)) == 12
    cb()
    assert len(cpu.take(CPU_BLOCKS)) == CPU_BLOCKS          # no pin left


@pytest.mark.parametrize("abort", [False, True])
def test_prefetch_stages_the_local_and_the_peer_ssd_runs_into_cpu(engine, abort):
    """A cluster-wide SSD match: [0,6) on this node (DISK2H), [6,10) on peer 3 (PEERSSD2H)."""
    cpu, ssd = engine.cpu_cache_engine, engine.ssd_cache_engine
    _put(engine, 10)
    cpu.reset()
    local = ssd.match(SequenceMeta(token_ids=_req(10)[0], tokens_per_block=TPB))
    released = []
    ssd.match = lambda seq, **kw: ShmRadixMatch(
        num_matched_blocks=10, local_slots=local.local_slots[:6].copy(), remote_rank=3,
        remote_slots=np.arange(500, 504), finalize=lambda: (released.append(1), local.release()))
    ops, hit, cb = _get(engine, 10, prefetch=True)
    (peer,) = ops[(T.PEERSSD2H, FULL)]
    assert (T.H2D, FULL) not in ops and hit == 10 and not released
    assert sum(len(op.src_block_ids) for op in ops[(T.DISK2H, FULL)][:1]) == 6
    assert peer.src_block_ids.tolist() == [500, 501, 502, 503]
    assert peer.src_block_node_ids.tolist() == [3] * 4
    if abort:
        cb.abort()
        assert _hit(cpu, 10) == 0 and len(cpu.take(CPU_BLOCKS)) == CPU_BLOCKS
    else:
        cb()
        assert released == [1] and _hit(cpu, 10) == 10 and cb.prefetch_ssd_end() == 10


@pytest.mark.parametrize("ok", [True, False])
def test_global_dedup_writes_the_tail_to_the_peer_holding_the_prefix(engine, ok):
    """[0,6) on peer 3: [6,10) is written to and published on peer 3, or handed back."""
    ssd = engine.ssd_cache_engine
    engine._ssd_global_dedup = ssd.peer_enabled = True
    local_match = ssd.match

    def match(seq, local_only=True, **kw):
        if local_only:
            return local_match(seq, local_only=True, **kw)
        return ShmRadixMatch(num_matched_blocks=6, local_slots=np.arange(0), remote_rank=3,
                             remote_slots=np.arange(900, 906))
    ssd.match = match
    ssd.remote_take = Mock(side_effect=lambda rank, n, n_swa: (np.arange(500, 500 + n), None, ""))
    ssd.remote_insert, ssd.remote_recycle = Mock(return_value=4), Mock(return_value=True)
    graph, cb, op_cbs = _put(engine, 10, complete=False)
    ops = _ops(graph)
    (peer_op,), (d2h,) = ops[(T.H2PEERSSD, FULL)], ops[(T.D2H, FULL)]
    assert (T.H2DISK, FULL) not in ops and ssd.remote_take.call_args[0][:2] == (3, 4)
    assert peer_op.dst_block_ids.tolist() == [500, 501, 502, 503]
    np.testing.assert_array_equal(peer_op.src_block_ids, d2h.dst_block_ids[6:])
    op_cbs[d2h.op_id]()
    op_cbs[peer_op.op_id](CompletedOp(graph_id=graph.graph_id, op_id=peer_op.op_id,
                                      block_results=(ok,) * 4))
    cb()
    published, returned = ssd.remote_insert.call_args, ssd.remote_recycle.call_args
    if ok:
        rank, _, end, full = published[0][:4]
        assert (rank, end, full.tolist(), returned) == (3, 10, [500, 501, 502, 503], None)
    else:
        assert published is None and returned[0][0] == 3
        assert list(returned[0][1]) == [500, 501, 502, 503]
    assert len(engine.cpu_cache_engine.take(CPU_BLOCKS)) == CPU_BLOCKS


def test_ssd_write_keeps_cpu_slots_a_concurrent_put_published_first(engine):
    cpu = engine.cpu_cache_engine
    _, cb1, cbs1 = _put(engine, 8, rid=1, complete=False)
    g2, cb2, cbs2 = _put(engine, 8, rid=2, complete=False)
    _finish(cbs1, cb1)
    free = cpu.num_free_blocks
    (d2h,) = _ops(g2)[(T.D2H, FULL)]
    cbs2[d2h.op_id]()                       # all 8 already published by PUT 1
    assert cpu.num_free_blocks == free      # still read by PUT 2's SSD write
    for op_id in sorted(set(cbs2) - {d2h.op_id}):
        cbs2[op_id]()
    assert cpu.num_free_blocks == free + 8
    cb2()
