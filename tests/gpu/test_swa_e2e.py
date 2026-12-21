"""SWA data plane entered from the engine's control-plane API, no stubs.

``GlobalCacheEngine.put``/``get`` build the graphs (SWA peer ops appended
inside ``_put_impl_*``/``_get_impl_*``), the GPU sides are bound late via
``set_gpu_blocks``/``set_swa_gpu_blocks`` as ``KVTaskEngine.launch`` does, and
a real ``TransferEngine`` moves the bytes.  This is KVManager's
get_match(swa_aware=True) + launch minus the TP client process.
"""
import time

import numpy as np
import pytest
import torch

from _support.env import requires_c_ext, requires_cuda
from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType, WorkerKey
from flexkv.storage.storage_engine import StorageEngine
from flexkv.transfer.transfer_engine import TransferEngine

pytestmark = [requires_cuda(), requires_c_ext]

LAYERS, TPB, WIDTH, SLOTS = 4, 16, 64, 32
PUT_GPU, GET_GPU, SWA_GPU = 0, 3, 9


def _pool(blocks):
    return torch.randint(0, 256, (LAYERS, blocks, TPB, WIDTH), dtype=torch.uint8,
                         device="cuda:0")


def _layout(blocks):
    return KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=LAYERS,
                         num_block=blocks, tokens_per_block=TPB, num_head=1,
                         head_size=WIDTH, kv_dim=1, num_kv_heads=1)


def _run_graph(te, graph, op_cb, cb, gpu_block, wait_for):
    graph.set_gpu_blocks(np.asarray([gpu_block], dtype=np.int64))
    if graph._swa_gpu_transfer_op_id:
        graph.set_swa_gpu_blocks(np.asarray([SWA_GPU], dtype=np.int64))
    te.submit_transfer_graph(graph)
    pending, deadline = set(wait_for), time.monotonic() + 30
    while pending and time.monotonic() < deadline:
        for done in te.get_completed_graphs_and_ops(timeout=1.0):
            pending.discard(done.op_id)
    assert not pending, f"ops {pending} did not complete"
    torch.cuda.synchronize()
    for callback in op_cb.values():
        callback()
    cb()


def _swa_ops(graph, kind=None):
    return [o for o in graph._op_map.values()
            if o.is_swa and (kind is None or o.transfer_type.name == kind)]


@pytest.mark.parametrize("tier", ["cpu", "ssd"])
def test_swa_window_roundtrip(tmp_path, tier):
    """PUT main KV + SWA window, GET it back byte-exact into fresh GPU blocks.

    ``ssd``: the PUT writes the window through to SSD, the CPU SWA slot is then
    evicted, so the GET must stage DISK2H -> H2D through a transient CPU slot,
    which has to be freed when the H2D completes (56c71a7)."""
    ssd = tier == "ssd"
    model_config = ModelConfig(num_layers=LAYERS, num_kv_heads=1, head_size=WIDTH, kv_dim=1,
                               dtype=torch.uint8, tp_size=1, pp_size=1, dp_size=1, cp_size=1)
    cache_config = CacheConfig(
        tokens_per_block=TPB, enable_cpu=True, enable_ssd=ssd, enable_remote=False,
        num_cpu_blocks=64, num_ssd_blocks=128, ssd_cache_dir=str(tmp_path),
        swa=SWAPoolConfig(enabled=True, num_slots=SLOTS, num_swa_layers=LAYERS,
                          bytes_per_token_per_layer=WIDTH, pin_memory=True,
                          **({"num_ssd_slots": SLOTS} if ssd else {})))
    cache_config.enable_swa_transfer = True
    main_pool, swa_pool = _pool(64), _pool(SLOTS)
    expected_main = main_pool[:, PUT_GPU].clone()
    expected_swa = swa_pool[:, SWA_GPU].clone()

    se = StorageEngine(model_config, cache_config, num_layers_per_pp_stage=LAYERS)
    se.register_gpu_blocks([TensorSharedHandle(main_pool[l], 0) for l in range(LAYERS)],
                           _layout(64), device_id=0, dtype=torch.uint8)
    se.register_swa_gpu_blocks([TensorSharedHandle(swa_pool[l], 0) for l in range(LAYERS)],
                               _layout(SLOTS), device_id=0, dtype=torch.uint8)
    ssd_kw = {}
    if ssd:
        ssd_kw = dict(ssd_handle=se.get_storage_handle(DeviceType.SSD),
                      swa_ssd_handle=se.get_storage_handle(DeviceType.SSD, device_id=0,
                                                           is_swa=True))
    key = WorkerKey(dp_client_id=0, pp_rank=0)
    te = TransferEngine(
        gpu_handles={key: [se.get_storage_handle(DeviceType.GPU, device_id=0)]},
        model_config=model_config, cache_config=cache_config,
        cpu_handle=se.get_storage_handle(DeviceType.CPU),
        swa_gpu_handles={key: [se.get_swa_storage_handle(0)]},
        swa_cpu_handle=se.get_storage_handle(DeviceType.CPU, device_id=0, is_swa=True),
        **ssd_kw)
    te.start()
    try:
        engine = GlobalCacheEngine(cache_config, model_config)
        tokens = np.arange(1, TPB + 1, dtype=np.int64)
        mask = np.ones_like(tokens)

        def slots(block):
            return np.arange(block * TPB, (block + 1) * TPB, dtype=np.int64)

        graph, _, cb, op_cb, end = engine.put(request_id=1, token_ids=tokens, token_mask=mask,
                                              slot_mapping=slots(PUT_GPU), dp_client_id=0)
        kinds = sorted(o.transfer_type.name for o in _swa_ops(graph))
        assert kinds == (["D2H", "H2DISK"] if ssd else ["D2H"])
        _run_graph(te, graph, op_cb, cb, PUT_GPU,
                   {end} | set(op_cb) | {o.op_id for o in _swa_ops(graph)})

        seq = SequenceMeta(token_ids=tokens, tokens_per_block=TPB)
        seq.gen_hashes()
        if ssd:
            engine.cpu_cache_engine._evict_swa_slots(engine.cpu_cache_engine.swa_pool.num_used)
            assert engine.cpu_cache_engine.match(seq).swa_hit_blocks == 0
            assert engine.ssd_cache_engine.match(seq).swa_hit_blocks > 0
        main_pool.zero_()
        swa_pool.zero_()
        torch.cuda.synchronize()

        graph, _, cb, op_cb, end = engine.get(request_id=2, token_ids=tokens, token_mask=mask,
                                              slot_mapping=slots(GET_GPU), dp_client_id=0,
                                              swa_aware=True)
        (swa_h2d,) = _swa_ops(graph, "H2D")
        if ssd:
            (disk2h,) = _swa_ops(graph, "DISK2H")
            assert disk2h.op_id in swa_h2d.predecessors
        _run_graph(te, graph, op_cb, cb, GET_GPU,
                   {swa_h2d.op_id} | set(graph._op_map[end].predecessors))

        assert torch.equal(swa_pool[:, SWA_GPU], expected_swa)
        assert torch.equal(main_pool[:, GET_GPU], expected_main)
        if ssd:
            assert engine.cpu_cache_engine.swa_pool.num_used == 0, "staging slot leaked"
        else:
            # The GET's load lock is released: a fresh probe is the only holder.
            match = engine.cpu_cache_engine.match(seq)
            assert match.swa_hit_blocks == 1
            node = match.last_swa_node
            engine.cpu_cache_engine._pin_swa_node(node)
            assert node.swa_lock_ref == 1
            engine._swa_release_load_lock(node, engine=engine.cpu_cache_engine)
    finally:
        te.shutdown()
