"""MooncakeChunkPlanner on real Python/C++ radix trees and CPU slots; only the Mooncake
query client and the transfer worker are substituted."""
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from _support.env import has_c_ext
from flexkv.cache.cache_engine import CacheEngine, CacheEngineAccel, GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, LayerGroupSpec, ModelConfig
from flexkv.common.transfer import CompletedOp, DeviceType
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.planner import MooncakeChunkPlanner
from flexkv.prefetch.types import PrefetchOptions

if not has_c_ext():
    pytest.skip("needs flexkv.c_ext", allow_module_level=True)


@pytest.fixture(params=[CacheEngine, CacheEngineAccel], ids=["python_radix", "cpp_radix"])
def env(request):
    cpu = request.param(DeviceType.CPU, 64, 4, 0.1)
    tokens = np.arange(40, dtype=np.int64)
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache.cache_engines = {DeviceType.CPU: cpu}
    cache.cpu_cache_engine = cpu
    cache._cache_tree_lock = threading.RLock()
    cache.remote_cache_engine = NS(_build_pool_key=lambda h, kind: h)
    sent = []
    engine = NS(cache_engine=cache, cache_config=CacheConfig(tokens_per_block=4),
                model_config=ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
                transfer_handles=[NS(submit_batch=sent.extend)])
    planner = MooncakeChunkPlanner(engine, 1 << 20)
    planner._query_client = NS(batch_exists=len)
    engine._prefetch = c = PrefetchCoordinator(planner, max_reserved_bytes=1 << 20)
    result = NS(cpu=cpu, engine=engine, planner=planner, c=c, sent=sent,
                tokens=tokens, seq=SequenceMeta(tokens, 4),
                data=np.zeros((64, 16), dtype=np.uint8))
    yield result
    for h in list(c.sessions):
        c.release(h)
    for graph in sent:  # releasing before drain must still return everything
        if graph.graph_id in c.graphs:
            finish(result, graph)
    c.tick()
    planner.shutdown()
    assert planner.pinned_bytes == 0 and c.reserved_bytes == 0


def start(env, chunk_max_blocks=2, **options):
    h = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=chunk_max_blocks, **options))
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    return h


def first_op(graph):
    return next(iter(graph._op_map.values()))


def finish(env, graph, bitmap=None, failed=False, missing=False):
    op = first_op(graph)
    bitmap = bitmap if bitmap is not None else (True,) * len(op.dst_block_ids)
    for h, dst, ok in zip(op.mooncake_store_block_hashes, op.dst_block_ids, bitmap):
        if ok:  # remote value is keyed by the full prefix hash
            env.data[dst] = int(h) & 255
    if not missing:
        env.c.on_completion(CompletedOp(graph.graph_id, op.op_id, num_blocks=len(bitmap),
                                        block_results=bitmap))
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


@pytest.mark.parametrize("block_bytes,reserved_blocks,pinned_blocks,expected", [
    (8 << 20, 128, 128, 8),  # a large model must not shrink 8 blocks to 32 MiB
    (16, 3, 64, 3),
    (16, 64, 2, 2),
])
def test_chunks_are_block_sized_and_bounded_by_byte_budgets(
        env, block_bytes, reserved_blocks, pinned_blocks, expected):
    env.planner.block_bytes = block_bytes
    env.c.max_reserved_bytes = reserved_blocks * block_bytes
    env.planner.max_pinned_bytes = pinned_blocks * block_bytes
    h = start(env, chunk_max_blocks=8)
    chunk = next(iter(env.c.sessions[h].chunks.values()))
    assert chunk.end - chunk.begin == expected * env.planner.block_size
    assert chunk.nbytes == env.c.reserved_bytes == expected * block_bytes


@pytest.mark.parametrize("bitmap,missing,failed,expected", [
    ((True, False), False, False, 4),
    ((False, True), False, False, 0),
    ((True,), False, False, 0),
    ((True, True), True, False, 0),
    ((True, True), False, True, 0),
])
def test_partial_result_and_out_of_order_tail_recycle(env, bitmap, missing, failed, expected):
    h = start(env)
    env.c.tick()
    finish(env, env.sent[1])
    finish(env, env.sent[0], bitmap, failed, missing)
    env.c.tick()
    s = env.c.snapshot(h)
    assert s.terminal and s.loaded_tokens == expected
    assert env.cpu.mempool.num_used_blocks == expected // 4
    assert env.cpu.match(env.seq).num_matched_blocks == expected // 4


def test_initial_prefix_waits_for_peer_io_but_not_for_retained_leases(env):
    bb = env.planner.block_bytes
    env.cpu.insert(env.seq, env.cpu.take(10), num_insert_blocks=10)
    env.planner.max_pinned_bytes = 12 * bb
    env.c.reserved_bytes = 4 * bb  # peer chunks in flight hold credit (#326)
    first = start(env)
    assert not env.c.snapshot(first).terminal and env.planner.pinned_bytes == 0
    env.c.reserved_bytes = 0  # the peer IO drained
    env.c.tick()
    assert env.c.snapshot(first).terminal
    assert env.planner.pinned_bytes == 10 * bb
    # A retained result lease cannot drain by waiting: fail fast instead.
    second = start(env)
    assert env.c.snapshot(second).stop_reason == "capacity"
    assert env.planner.pinned_bytes == 10 * bb


def test_namespace_changes_full_chain(env):
    hashes = []
    for ns in (["tenant-A"], ["tenant-B"]):
        h = env.c.start(env.tokens, PrefetchOptions(), namespace=ns)
        hashes.append(env.c.sessions[h].context.future.result(timeout=2)[0].block_hashes)
    assert not np.any(hashes[0] == hashes[1])


def test_compressed_group_reservations_use_exact_block_bytes(env):
    import torch

    env.engine.model_config = ModelConfig(
        num_layers=1, num_kv_heads=2, kv_dim=1, dtype=torch.uint8,
        layer_groups=[LayerGroupSpec(1, 1, 3, [0], dtype=torch.uint8, compress_ratio=4)])
    planner = MooncakeChunkPlanner(env.engine, 1024)
    try:  # 3 bytes per 4-token block; rounded per-token size is zero
        assert env.engine.model_config.token_size_in_bytes == 0
        assert planner.block_bytes == 3
    finally:
        planner.shutdown()


def _cpu_pipe_worker(command, result, shared, allow):
    """Independent CPU byte worker speaking the unchanged graph/result wire format."""
    data = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)
    while (message := command.recv())["type"] != "shutdown":
        for graph in message["transfer_graphs"]:
            assert allow.wait(10)
            op = first_op(graph)
            for h, dst in zip(op.mooncake_store_block_hashes, op.dst_block_ids):
                data[dst] = int(h) & 255
            n = len(op.dst_block_ids)
            result.send([CompletedOp(graph.graph_id, op.op_id, num_blocks=n,
                                     block_results=(True,) * n),
                         CompletedOp.completed_graph(graph.graph_id)])
    command.close()
    result.close()


def test_graph_ipc_runtime_drains_and_lands_cpu_bytes_without_polling(env, monkeypatch):
    import flexkv.kvtask as kvtask
    from flexkv.prefetch.runtime import QueuedTransferHandle, TaskRuntime
    from flexkv.transfer_manager import TransferManagerHandle, TransferManagerInterProcessHandle

    cfg = env.engine.cache_config
    ipc = TransferManagerInterProcessHandle(env.engine.model_config, cfg, gpu_register_port="")
    shared, allow = ipc.mp_ctx.RawArray("B", 64 * 16), ipc.mp_ctx.Event()
    ipc.process = ipc.mp_ctx.Process(target=_cpu_pipe_worker, args=(
        ipc.command_child_conn, ipc.result_child_conn, shared, allow))
    ipc.process.start()
    handle = TransferManagerHandle.__new__(TransferManagerHandle)
    handle._handle = ipc
    monkeypatch.setattr(kvtask, "GlobalCacheEngine", lambda *a: env.engine.cache_engine)
    monkeypatch.setattr(kvtask, "TransferManagerHandle", lambda *a, **k: handle)
    engine = kvtask.KVTaskEngine(env.engine.model_config, cfg)
    engine._prefetch, engine._prefetch_backend = env.c, env.planner
    engine._prefetch_options = PrefetchOptions()
    engine.transfer_handles = [QueuedTransferHandle(handle)]
    env.planner.engine = engine
    engine._runtime = TaskRuntime(engine)
    engine._runtime.start()
    try:
        h = engine.start_prefetch(env.tokens, PrefetchOptions(policy="best_effort",
                                                              chunk_max_blocks=2))
        deadline = time.monotonic() + 10
        while engine.progress_prefetch([h])[h].submitted_chunks < 2:
            assert time.monotonic() < deadline
            time.sleep(0.002)
        stopped = engine.progress_prefetch([h], demand_handles=[h])[h]
        assert not stopped.terminal and stopped.inflight_chunks == 2
        assert env.cpu.mempool.num_used_blocks == 4
        allow.set()
        # No request-side progress calls while bytes and completions flow.
        while not engine._runtime.call(lambda: env.c.snapshot(h).terminal):
            assert time.monotonic() < deadline
            with engine._runtime.changed:
                engine._runtime.changed.wait(0.02)
        s = engine.progress_prefetch([h])[h]
        assert s.loaded_tokens == 16 and s.submitted_chunks == 2
        match = engine._runtime.call(env.cpu.match, env.seq)
        actual = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)[match.physical_blocks]
        expected = (env.seq.block_hashes[:4].astype(np.uint64) & 255)[:, None]
        np.testing.assert_array_equal(actual, expected.repeat(16, axis=1))
        engine.release_prefetch(h)
        assert env.planner.pinned_bytes == 0
    finally:
        allow.set()
        engine.shutdown()
    assert ipc.process is None
    assert ipc.command_parent_conn.closed and ipc.result_parent_conn.closed
    assert not engine.transfer_handles[0].thread.is_alive()


@pytest.fixture
def swa_env(env):
    from flexkv.cache.swa_cache_engine import SWAOpConstructor
    from flexkv.common.config import SWAPoolConfig

    config = SWAPoolConfig(enabled=True, num_slots=8, num_swa_layers=1,
                           bytes_per_token_per_layer=16, pin_memory=False)
    env.cpu.init_swa(config)
    cache = env.engine.cache_engine
    env.engine.cache_config.swa = config
    env.engine.cache_config.enable_swa_transfer = True
    cache.cache_config = env.engine.cache_config
    cache.swa_op_constructor = SWAOpConstructor(cache)
    cache.remote_cache_engine._build_pool_key = lambda h, kind: f"{kind.name}:{h}"
    env.planner.swa_slot_bytes = 64
    checkpoints = {str(env.seq.block_hashes[i]) for i in (3, 7)}
    env.planner._query_client = NS(batch_exists_impl=lambda keys: [
        int(k.startswith("KV:") or k.split(":")[1] in checkpoints) for k in keys])
    return env


def finish_swa(env, graph, snapshot=True, failed=False, omit_snapshot=False):
    for op in graph._op_map.values():
        if op.is_swa and omit_snapshot:
            continue
        bitmap = (snapshot,) if op.is_swa else (True,) * len(op.dst_block_ids)
        env.c.on_completion(CompletedOp(graph.graph_id, op.op_id, num_blocks=len(bitmap),
                                        block_results=bitmap))
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


@pytest.mark.parametrize("env", [CacheEngineAccel], indirect=True)  # SWA needs the C++ radix
@pytest.mark.parametrize("how", ["release", "reset"])
def test_swa_abort_releases_snapshot_pins_after_drain(swa_env, how):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    if how == "release":
        env.c.release(h)
    else:
        env.c.stop_all("reset")
    for graph in env.sent:
        finish_swa(env, graph)
    env.c.tick()
    assert env.c.snapshot(h).terminal and env.planner.pinned_bytes == 0
    if how == "reset":
        assert env.cpu.mempool.num_used_blocks == 0
    else:  # aborted data may stay cached but must be evictable after drain
        env.cpu._evict_swa_slots(8)
    assert env.cpu.swa_pool.num_free == 8
