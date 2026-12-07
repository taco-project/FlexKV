"""Real Python/C++ radix, native hash, physical CPU slots and completion payloads.

Only the remote network/data worker is substituted by a deterministic byte store;
this suite does not claim a GPU/Mooncake end-to-end run.
"""

from concurrent.futures import Future
from array import array
from types import SimpleNamespace as NS
import threading
import time

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")
from flexkv.cache.cache_engine import CacheEngine, CacheEngineAccel, GlobalCacheEngine
from flexkv.common.block import PreparedPrefix, SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, LayerGroupSpec
from flexkv.common.transfer import CompletedOp, DeviceType, TransferType
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.coordinator import PrefetchCoordinator
from flexkv.prefetch.planner import MooncakeChunkPlanner
from flexkv.prefetch.queued import BootstrapQuery, QueuedPrefetch, QueuedPrefetchRequest
from flexkv.prefetch.types import PrefetchOptions


@pytest.fixture(
    params=[CacheEngine, CacheEngineAccel], ids=["python_radix", "cpp_radix"]
)
def env(request):
    cpu = request.param(DeviceType.CPU, 64, 4, 0.1)
    cache = GlobalCacheEngine.__new__(GlobalCacheEngine)
    cache.cache_engines = {DeviceType.CPU: cpu}
    cache.cpu_cache_engine = cpu
    cache._cache_tree_lock = threading.RLock()
    cache.remote_cache_engine = NS(_build_pool_key=lambda h, kind: h)
    submitted = []
    engine = NS(
        cache_engine=cache,
        cache_config=CacheConfig(tokens_per_block=4),
        model_config=ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
        transfer_handles=[NS(submit_batch=lambda graphs: submitted.extend(graphs))],
    )
    planner = MooncakeChunkPlanner(engine)
    planner._query_client = NS(batch_exists=lambda keys: len(keys))
    coordinator = PrefetchCoordinator(planner, max_reserved_bytes=1 << 20)
    engine._prefetch = coordinator
    result = NS(
        cpu=cpu,
        engine=engine,
        planner=planner,
        c=coordinator,
        sent=submitted,
        tokens=np.arange(40, dtype=np.int64),
        data=np.zeros((64, 16), dtype=np.uint8),
    )
    yield result
    for h in list(coordinator.sessions):
        coordinator.release(h)
    # Complete outstanding operations to exercise release after abort.
    for graph in submitted:
        if graph.graph_id in coordinator.graphs:
            finish(result, graph)
    coordinator.tick()
    planner.shutdown()
    assert planner.pinned_bytes == 0
    assert coordinator.reserved_bytes == 0


@pytest.mark.parametrize("source_kind", ["readonly", "prefix", "strided", "writable", "list", "array"])
def test_token_snapshot_is_shared_only_when_immutable_and_contiguous(env, source_kind):
    source = np.arange(40, dtype=np.int64)
    if source_kind in {"readonly", "prefix", "strided"}:
        source.setflags(write=False)
    if source_kind == "prefix":
        source = source[:32]
    elif source_kind == "strided":
        source = source[::2]
    elif source_kind == "list":
        source = source.tolist()
    elif source_kind == "array":
        source = array("q", source)
    expected = np.array(source, dtype=np.int64, copy=True)

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._next_queued_prefetch_job_id = 0
    connector._chunked_prefetch_options = PrefetchOptions()
    connector._swa_kv_pool = None
    prefix = PreparedPrefix(source, 4, None)
    job = connector.make_queued_prefetch("request", source, 0)
    context = env.planner.begin(job.token_ids, None, 0, job.options)
    direct = env.planner.begin(source, None, 0, job.options)
    assert context.future.result(timeout=2)[1] == direct.future.result(timeout=2)[1]

    assert context.tokens is job.token_ids
    if source_kind in {"writable", "list", "array"}:
        source[0] = 999
    for snapshot in (prefix.tokens, job.token_ids, direct.tokens):
        assert snapshot.dtype == np.int64 and snapshot.flags.c_contiguous
        assert not snapshot.flags.writeable
        np.testing.assert_array_equal(snapshot, expected)
        if isinstance(source, np.ndarray):
            assert np.shares_memory(snapshot, source) == (source_kind in {"readonly", "prefix"})
        if source_kind in {"readonly", "prefix"}:
            assert snapshot is source


@pytest.mark.parametrize("invalid", [np.zeros((2, 2), dtype=np.int64), np.zeros(4, dtype=np.int32)])
def test_token_snapshot_preserves_planner_shape_and_dtype_validation(env, invalid):
    with pytest.raises(ValueError, match="one-dimensional int64"):
        env.planner.begin(invalid, None, 0, PrefetchOptions())


def start(env, **options):
    h = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=2, **options))
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    return h


def write_and_report(env, graph, bitmap=None, missing=False):
    op = next(iter(graph._op_map.values()))
    bitmap = bitmap if bitmap is not None else (True,) * len(op.dst_block_ids)
    # Remote values keyed by the full prefix hash; place in actual allocated slots.
    for hash_value, dst, ok in zip(
        op.mooncake_store_block_hashes, op.dst_block_ids, bitmap
    ):
        if ok:
            from flexkv.common.hash_utils import hash_row_to_int
            env.data[dst] = hash_row_to_int(hash_value) & 255
    if not missing:
        env.c.on_completion(
            CompletedOp(
                graph.graph_id, op.op_id, num_blocks=len(bitmap), block_results=bitmap
            )
        )


def finish(env, graph, bitmap=None, failed=False, missing=False):
    write_and_report(env, graph, bitmap, missing)
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


@pytest.mark.parametrize("occupied,expected", [
    (0, [32, 33, 34, 35]),
    (30, [62, 63, 0, 1]),
])
def test_chunk_reserve_prefers_client_local_remote2h_blocks(env, occupied, expected):
    cache = env.engine.cache_engine
    cache._cpu_numa_block_ranges = ()
    cache.confirm_cpu_numa_block_ranges(((0, 32, 0), (32, 64, 1)))
    cache._client_numa_nodes = {7: 1}
    held = env.cpu.mempool.allocate_blocks(occupied, preferred_node=1)
    try:
        handle = env.c.start(env.tokens[:16], PrefetchOptions(chunk_max_blocks=4), client_id=7)
        env.c.sessions[handle].context.future.result(timeout=2)
        env.c.tick()
        graph, = env.sent
        op, = graph._op_map.values()
        assert op.transfer_type == TransferType.REMOTE2H
        assert op.dp_client_id == 7
        assert op.dst_block_ids.tolist() == expected
        finish(env, graph)
        env.c.tick()
    finally:
        env.cpu.recycle(held)


def test_chunk_reserve_recycles_local_blocks_when_swa_slot_unavailable(env, monkeypatch):
    cache = env.engine.cache_engine
    cache._cpu_numa_block_ranges = ()
    cache.confirm_cpu_numa_block_ranges(((0, 32, 0), (32, 64, 1)))
    cache._client_numa_nodes = {7: 1}
    monkeypatch.setattr(env.cpu, "_alloc_swa_slot", lambda protected_node: -1)
    context = NS(node=None, client_id=7, checkpoints=[16], swa_aware=True)
    chunk = env.planner.reserve(context, 0, 16, PrefetchOptions(chunk_max_blocks=4), 1 << 20)
    assert chunk is None
    assert env.cpu.mempool.num_free_blocks == 64
    assert not env.sent


def test_bootstrap_receipt_and_automatic_get_with_busy_data_slot(env):
    # The ordinary request owns the only data slot until its DMA completes.
    env.c.max_data_sessions = 1
    holder = env.c.start(
        env.tokens, PrefetchOptions(chunk_max_blocks=10), namespace=["holder"]
    )
    env.c.sessions[holder].context.future.result(timeout=2)
    env.c.tick()
    first = env.sent[0]
    calls = []
    env.planner._bootstrap_query_client = NS(
        batch_exists=lambda keys: calls.append(len(keys)) or len(keys)
    )
    receipt = BootstrapQuery(read_budget_s=2)
    options = PrefetchOptions(policy="timeout", chunk_max_blocks=10)
    handle = env.c.start(env.tokens, options, bootstrap_query=receipt)
    env.c.sessions[handle].context.future.result(timeout=2)
    assert receipt.matched_tokens == len(env.tokens)
    env.c.tick()
    assert env.sent == [first] and not env.c.snapshot(handle).terminal
    finish(env, first)
    env.c.tick()
    assert len(env.sent) == 2
    finish(env, env.sent[1])
    env.c.tick()
    assert env.c.snapshot(handle).reusable_prefix_end_token == len(env.tokens)
    assert calls == [10]


def test_bootstrap_query_does_not_hold_foreground_worker_or_spend_read_timeout(env):
    entered, release = threading.Event(), threading.Event()

    def slow_exists(keys):
        entered.set()
        assert release.wait(3)
        return len(keys)

    env.planner._bootstrap_query_client = NS(batch_exists=slow_exists)
    now = [100.0]
    env.c.clock = lambda: now[0]
    receipt = BootstrapQuery(read_budget_s=5.0)
    opt = PrefetchOptions(policy="timeout", timeout_budget_s=2.0, chunk_max_blocks=2)
    early = env.c.start(env.tokens, opt, bootstrap_query=receipt)
    try:
        assert entered.wait(2) and receipt.matched_tokens is None
        formal = env.c.start(env.tokens, opt, namespace=["other"])
        env.c.sessions[formal].context.future.result(timeout=1)
        env.c.release(formal)
        now[0] = 101.9
    finally:
        release.set()
    env.c.sessions[early].context.future.result(timeout=2)
    env.c.tick()
    assert env.c.sessions[early].deadline == pytest.approx(106.9)
    assert receipt.matched_tokens == len(env.tokens)


def test_bootstrap_small_remote_match_retires_without_pin_or_retry(env):
    env.planner._bootstrap_query_client = NS(batch_exists=lambda keys: 2)
    queued = QueuedPrefetch(NS(stopping=False, error=None), env.c)
    receipt = BootstrapQuery(read_budget_s=5)
    job = QueuedPrefetchRequest(
        1, "attempt", env.tokens, PrefetchOptions(policy="timeout", min_load_tokens=16),
        bootstrap_query=receipt,
    )
    queued._apply([job], ())
    env.c.sessions[queued._handles[1][0]].context.future.result(timeout=2)
    env.c.tick()
    queued.publish()
    assert receipt.matched_tokens == 8 and receipt.no_load_needed
    assert not env.sent and env.planner.pinned_bytes == 0
    assert 1 not in queued.state.ready and 1 not in queued.state.pending


def test_bootstrap_full_inbox_and_cancel_do_not_publish_a_false_miss(env):
    from queue import Queue
    from flexkv.prefetch.runtime import TaskRuntime

    runtime = TaskRuntime(env.engine)
    runtime.commands = Queue(maxsize=1)
    queued = QueuedPrefetch(runtime, env.c)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def exists(keys):
        calls.append(len(keys))
        entered.set()
        assert release.wait(3)
        return 0

    env.planner._bootstrap_query_client = NS(batch_exists=exists)
    receipt = BootstrapQuery(read_budget_s=5)
    job = QueuedPrefetchRequest(1, "r", env.tokens, PrefetchOptions(), bootstrap_query=receipt)
    runtime.submit(lambda: None)
    assert queued.submit([job], ()) is None
    env.planner._bootstrap_executor.submit(lambda: None).result(timeout=2)
    assert not calls
    ctx = env.c.start(env.tokens, job.options, bootstrap_query=receipt)
    try:
        assert entered.wait(2)
        env.c.release(ctx)
    finally:
        release.set()
    env.planner._bootstrap_executor.submit(lambda: None).result(timeout=2)
    assert calls == [10] and receipt.matched_tokens is None and not env.sent


def test_bootstrap_swa_receipt_can_precede_durable_result(swa_env):
    env = swa_env
    env.planner._bootstrap_query_client = env.planner._query_client
    queued = QueuedPrefetch(NS(stopping=False, error=None), env.c)
    receipt = BootstrapQuery(read_budget_s=5)
    job = QueuedPrefetchRequest(
        1, "attempt", env.tokens,
        PrefetchOptions(policy="timeout", swa_aware=True, chunk_max_blocks=10),
        bootstrap_query=receipt,
    )
    assert queued._apply([job], ()) == {1}
    handle = queued._handles[1][0]
    env.c.sessions[handle].context.future.result(timeout=2)
    # Only eight of the ten FULL blocks have a usable SWA boundary.
    assert receipt.matched_tokens == 32
    assert 1 in queued.state.pending and 1 not in queued.state.ready
    env.c.tick()
    finish_swa(env, env.sent[0])
    env.c.tick()
    queued.publish()
    assert queued.state.ready[1].completed_prefix_end == 32


def test_bootstrap_receipt_precedes_owner_and_get_continues_without_scheduler_poll(env):
    from flexkv.prefetch.runtime import TaskRuntime

    engine = env.engine
    runtime = TaskRuntime(engine)
    queued = engine._queued_prefetch = QueuedPrefetch(runtime, env.c)
    engine._update_tasks = lambda timeout: None
    engine._reap_completed_tasks = lambda: None
    engine._next_runtime_wakeup = lambda poll_s: poll_s
    engine.transfer_handles[0].error = None
    entered, unblock, submitted = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def busy_owner():
        entered.set()
        assert unblock.wait(3)

    def submit(graphs):
        env.sent.extend(graphs)
        submitted.set()

    engine.transfer_handles[0].submit_batch = submit
    env.planner._bootstrap_query_client = NS(
        batch_exists=lambda keys: calls.append(len(keys)) or len(keys)
    )
    receipt = BootstrapQuery(read_budget_s=5)
    job = QueuedPrefetchRequest(
        1, "attempt", env.tokens, PrefetchOptions(policy="timeout", chunk_max_blocks=10),
        prepared_prefix=PreparedPrefix(env.tokens, 4, None), bootstrap_query=receipt,
    )
    runtime.start()
    try:
        busy = runtime.submit(busy_owner)
        assert entered.wait(2)
        ack = queued.submit([job], ())
        retry = queued.submit([job], ())
        # Drain only the independent metadata executor. The owner cannot adopt
        # a session, lock L2 or issue GET until the artificial L2 work returns.
        env.planner._bootstrap_executor.submit(lambda: None).result(timeout=2)
        assert receipt.matched_tokens == len(env.tokens)
        assert not ack.done() and not env.c.sessions and not env.sent
        unblock.set()
        busy.result(timeout=2)
        assert ack.result(timeout=2) == {1}
        assert retry.result(timeout=2) == {1}
        assert submitted.wait(2)
        runtime.call(finish, env, env.sent[0])
        with runtime.changed:
            assert runtime.changed.wait_for(lambda: 1 in queued.state.ready, timeout=2)
        assert queued.state.ready[1].completed_prefix_end == len(env.tokens)
        assert calls == [10] and len(env.sent) == 1
    finally:
        unblock.set()
        runtime.stop()


def test_bootstrap_multiwindow_swa_waits_for_final_exists_before_ready(swa_env):
    env = swa_env
    tokens = np.arange(258 * 4, dtype=np.int64)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def exists(keys):
        full = len(keys) // 2
        calls.append(full)
        if len(calls) == 2:
            entered.set()
            assert release.wait(3)
        # Only the first window has an SWA checkpoint, at token 16.
        return [1] * full + [int(len(calls) == 1 and i == 3) for i in range(full)]

    env.planner._bootstrap_query_client = NS(batch_exists_impl=exists)
    queued = QueuedPrefetch(NS(stopping=False, error=None), env.c)
    receipt = BootstrapQuery(read_budget_s=5)
    job = QueuedPrefetchRequest(
        1, "attempt", tokens, PrefetchOptions(policy="timeout", swa_aware=True),
        prepared_prefix=PreparedPrefix(tokens, 4, None), bootstrap_query=receipt,
    )
    queued._apply([job], ())
    ctx = env.c.sessions[queued._handles[1][0]].context
    try:
        assert entered.wait(2)
        env.c.tick()
        if hasattr(env.planner, "remote_match_tokens"):
            # With progressive exists, commit the entire first checkpoint
            # while the next RPC is deliberately held.
            assert len(env.sent) == 1
            finish_swa(env, env.sent[0])
            env.c.tick()
        else:
            assert not env.sent
        queued.publish()
        assert receipt.matched_tokens is None
        assert 1 in queued.state.pending and 1 not in queued.state.ready
    finally:
        release.set()
    ctx.future.result(timeout=2)
    env.c.tick()
    if env.sent[0].graph_id in env.c.graphs:
        finish_swa(env, env.sent[0])
        env.c.tick()
    queued.publish()
    assert receipt.matched_tokens == queued.state.ready[1].completed_prefix_end == 16
    assert calls == [256, 2] and len(env.sent) == 1


@pytest.mark.parametrize("block_bytes", [64, 8 * 1024 * 1024])
def test_chunk_size_uses_blocks_across_model_geometries(env, block_bytes):
    # A larger model must not silently shrink an eight-block chunk to 32 MiB.
    env.planner.block_bytes = block_bytes
    env.planner.max_pinned_bytes = env.c.max_reserved_bytes = 1 << 30
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=8))
    env.c.sessions[handle].context.future.result(timeout=2)
    env.c.tick()
    chunk = next(iter(env.c.sessions[handle].chunks.values()))
    assert chunk.end - chunk.begin == 8 * env.planner.block_size
    assert chunk.nbytes == 8 * block_bytes


@pytest.mark.parametrize(
    "reserved_blocks,pinned_blocks,expected", [(3, 64, 3), (64, 2, 2)]
)
def test_byte_budgets_still_bound_block_sized_chunks(
    env, reserved_blocks, pinned_blocks, expected
):
    env.c.max_reserved_bytes = reserved_blocks * env.planner.block_bytes
    env.planner.max_pinned_bytes = pinned_blocks * env.planner.block_bytes
    handle = env.c.start(env.tokens, PrefetchOptions(chunk_max_blocks=8))
    env.c.sessions[handle].context.future.result(timeout=2)
    env.c.tick()
    chunk = next(iter(env.c.sessions[handle].chunks.values()))
    assert chunk.end - chunk.begin == expected * env.planner.block_size
    assert env.c.reserved_bytes == expected * env.planner.block_bytes


def test_real_data_chunk_hash_offsets_and_invisible_staging(env):
    h = start(env)
    env.c.tick()
    assert len(env.sent) == 2
    seq = SequenceMeta(env.tokens, 4)
    assert env.cpu.match(seq).num_ready_matched_blocks == 0
    np.testing.assert_array_equal(
        next(iter(env.sent[1]._op_map.values())).mooncake_store_block_hashes,
        seq.block_hashes[2:4],
    )
    finish(env, env.sent[1])
    env.c.tick()
    assert env.cpu.match(seq).num_ready_matched_blocks == 0
    first = env.sent[0]
    write_and_report(env, first)
    env.c.tick()
    assert env.cpu.match(seq).num_ready_matched_blocks == 0
    env.c.on_completion(CompletedOp.completed_graph(first.graph_id))
    env.c.tick()
    assert not env.c.snapshot(h).terminal
    prefix = env.cpu.match(seq)
    assert prefix.num_ready_matched_blocks == 4
    expected_prefix = np.repeat(
        (seq.block_hashes[:4, 0].astype(np.uint64) & 255)[:, None], 16, axis=1
    )
    np.testing.assert_array_equal(env.data[prefix.physical_blocks[:4]], expected_prefix)
    for _ in range(20):
        env.c.tick()
        for graph in list(env.sent):
            if (
                graph.graph_id in env.c.graphs
                and not env.c.sessions[h].chunks[graph.graph_id].done
            ):
                finish(env, graph)
        if env.c.snapshot(h).terminal:
            break
    snapshot = env.c.snapshot(h)
    assert snapshot.terminal and snapshot.loaded_tokens == 40
    match = env.cpu.match(seq)
    assert match.num_ready_matched_blocks == 10
    expected = np.repeat(
        (seq.block_hashes[:, 0].astype(np.uint64) & 255)[:, None], 16, axis=1
    )
    np.testing.assert_array_equal(env.data[match.physical_blocks], expected)
    assert env.cpu.mempool.num_used_blocks == 10


@pytest.mark.parametrize(
    "bitmap,missing,failed,expected",
    [
        ((True, False), False, False, 4),
        ((False, True), False, False, 0),
        ((True,), False, False, 0),
        ((True, True), True, False, 0),
        ((True, True), False, True, 0),
    ],
)
def test_partial_result_and_out_of_order_tail_recycle(
    env, bitmap, missing, failed, expected
):
    h = start(env)
    env.c.tick()
    finish(env, env.sent[1])
    finish(env, env.sent[0], bitmap, failed, missing)
    env.c.tick()
    s = env.c.snapshot(h)
    assert s.terminal and s.loaded_tokens == expected
    assert env.cpu.mempool.num_used_blocks == expected // 4
    assert (
        env.cpu.match(SequenceMeta(env.tokens, 4)).num_ready_matched_blocks
        == expected // 4
    )


@pytest.mark.parametrize("policy", ["timeout", "best_effort"])
def test_stop_drains_claimed_chunks_without_issuing_next(env, policy):
    h = start(env, policy=policy, timeout_budget_s=10)
    env.c.tick()
    if policy == "timeout":
        env.c.clock = lambda: env.c.sessions[h].deadline + 1
    else:
        env.c.demand([h])
    env.c.tick()
    assert not env.c.snapshot(h).terminal
    assert len(env.sent) == 2
    finish(env, env.sent[0])
    env.c.tick()
    assert not env.c.snapshot(h).terminal
    finish(env, env.sent[1])
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 16
    assert len(env.sent) == 2


def test_initial_local_prefix_and_concurrent_publication(env):
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(2), num_insert_blocks=2)
    h = start(env)
    assert next(iter(env.sent[0]._op_map.values())).src_block_ids.tolist() == [2, 3]
    # A foreground writer publishes a longer prefix while REMOTE2H is inflight.
    env.cpu.insert(seq, env.cpu.take(8), num_insert_blocks=10)
    finish(env, env.sent[0])
    env.c.stop(h, "demand")
    env.c.tick()
    assert env.c.snapshot(h).l3_loaded_spans == ((8, 16),)
    assert env.cpu.mempool.num_used_blocks == 10  # duplicate detached slots recycled
    assert env.planner.pinned_bytes == 10 * env.planner.block_bytes
    env.c.release(h)
    assert env.planner.pinned_bytes == 0


def test_initial_prefix_pin_capacity_stops_without_poisoning_next_session(env):
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(10), num_insert_blocks=10)
    env.planner.max_pinned_bytes = 4 * env.planner.block_bytes
    handle = start(env)
    snapshot = env.c.snapshot(handle)
    assert snapshot.terminal and snapshot.stop_reason == "capacity"
    assert snapshot.error is None and snapshot.loaded_tokens == 0
    assert not env.sent and env.planner.pinned_bytes == 0
    assert env.cpu.mempool.num_used_blocks == 10

    env.c.release(handle)
    env.planner.max_pinned_bytes = 10 * env.planner.block_bytes
    retry = start(env)
    assert env.c.snapshot(retry).terminal
    assert env.c.snapshot(retry).reusable_prefix_end_token == len(env.tokens)
    assert env.planner.pinned_bytes == 10 * env.planner.block_bytes


def test_concurrent_long_node_does_not_overrun_pin_budget(env):
    h = start(env)
    env.planner.max_pinned_bytes = 4 * env.planner.block_bytes
    seq = SequenceMeta(env.tokens, 4)
    env.cpu.insert(seq, env.cpu.take(10), num_insert_blocks=10)
    finish(env, env.sent[0])
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 0
    assert env.planner.pinned_bytes <= env.planner.max_pinned_bytes
    assert env.cpu.mempool.num_used_blocks == 10


def test_reset_discards_inflight_without_publishing(env):
    h = start(env)
    env.c.stop_all("reset")
    assert env.cpu.mempool.num_used_blocks == 2
    finish(env, env.sent[0])
    env.c.tick()
    assert env.cpu.mempool.num_used_blocks == 0
    assert env.c.snapshot(h).outcome == "aborted"


def test_namespace_changes_full_chain(env):
    h1 = env.c.start(env.tokens, PrefetchOptions(), namespace=["tenant-A"])
    h2 = env.c.start(env.tokens, PrefetchOptions(), namespace=["tenant-B"])
    a = env.c.sessions[h1].context.future.result(timeout=2)[0]
    b = env.c.sessions[h2].context.future.result(timeout=2)[0]
    assert not np.any(a.block_hashes == b.block_hashes)


def test_confirmed_exists_window_starts_read_before_later_windows(env):
    """The first full exists window starts RDMA while the next window is still in flight."""
    first_done = threading.Event()
    release_second = threading.Event()
    calls = []

    def query(keys):
        calls.append(len(keys))
        if len(calls) == 1:
            first_done.set()
            return len(keys)
        assert release_second.wait(2)
        return 0

    env.planner._query_client = NS(batch_exists=query)
    handle = env.c.start(
        np.arange(3000, dtype=np.int64),
        PrefetchOptions(policy="wait_complete", chunk_max_blocks=4),
    )
    assert first_done.wait(2)
    deadline = time.time() + 2
    while not env.sent and time.time() < deadline:
        env.c.tick()
        time.sleep(0.01)
    assert env.sent
    assert not env.c.snapshot(handle).terminal
    release_second.set()
    env.c.sessions[handle].context.future.result(timeout=2)
    assert calls[0] == 256


def test_metadata_query_is_outside_cache_lock_and_stops_between_batches(env):
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def query(keys):
        assert not env.engine.cache_engine._cache_tree_lock._is_owned()
        calls.append(len(keys))
        entered.set()
        assert proceed.wait(2)
        return len(keys)

    env.planner._query_client = NS(batch_exists=query)
    h = env.c.start(
        np.arange(3000, dtype=np.int64), PrefetchOptions(policy="best_effort")
    )
    assert entered.wait(2)
    env.c.demand([h])
    env.c.tick()
    assert env.c.snapshot(h).terminal
    proceed.set()
    env.c.sessions[h].context.future.result(timeout=2)
    assert calls == [256]
    assert env.sent == []


def _cpu_pipe_worker(command, result, shared, allow):
    """Independent CPU byte worker using the unchanged graph/result wire format."""
    data = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)
    while True:
        message = command.recv()
        if message["type"] == "shutdown":
            break
        assert message["type"] == "submit_batch"
        for graph in message["transfer_graphs"]:
            assert allow.wait(10)
            op = next(iter(graph._op_map.values()))
            for h, dst in zip(op.mooncake_store_block_hashes, op.dst_block_ids):
                from flexkv.common.hash_utils import hash_row_to_int
                data[dst] = hash_row_to_int(h) & 255
            result.send(
                [
                    CompletedOp(
                        graph.graph_id,
                        op.op_id,
                        num_blocks=len(op.dst_block_ids),
                        block_results=(True,) * len(op.dst_block_ids),
                    ),
                    CompletedOp.completed_graph(graph.graph_id),
                ]
            )
    command.close()
    result.close()


def test_actual_graph_ipc_runtime_drain_and_cpu_bytes_without_polling(env):
    from collections import OrderedDict
    import multiprocessing as mp
    from flexkv.kvtask import KVTaskEngine
    from flexkv.transfer_manager import (
        TransferManagerInterProcessHandle,
        TransferManagerHandle,
    )
    from flexkv.prefetch.runtime import TaskRuntime, QueuedTransferHandle

    ctx = mp.get_context("spawn")
    commands, worker_commands = ctx.Pipe()
    results, worker_results = ctx.Pipe()
    shared = ctx.RawArray("B", 64 * 16)
    allow = ctx.Event()
    worker = ctx.Process(
        target=_cpu_pipe_worker, args=(worker_commands, worker_results, shared, allow)
    )
    worker.start()
    ipc = TransferManagerInterProcessHandle.__new__(TransferManagerInterProcessHandle)
    ipc.command_parent_conn, ipc.result_parent_conn, ipc.process = (
        commands,
        results,
        worker,
    )
    # The internal worker has a separate failure channel in addition to results.
    ipc.error_parent_conn, error_writer = ctx.Pipe(duplex=False)
    ipc._worker_error = None
    handle = TransferManagerHandle.__new__(TransferManagerHandle)
    handle._handle = ipc
    queued = QueuedTransferHandle(handle)
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config, engine.cache_config = (
        env.engine.model_config,
        env.engine.cache_config,
    )
    engine.cache_engine, engine._prefetch = env.engine.cache_engine, env.c
    engine._prefetch_backend, engine._prefetch_options = env.planner, PrefetchOptions()
    engine.tasks, engine.graph_to_task = {}, {}
    engine._terminal_tasks = OrderedDict()
    engine.uncompleted_ops, engine.uncompleted_op_results, engine.uncompleted_graphs = (
        {},
        {},
        {},
    )
    engine.required_completed_count, engine.transfer_handles = 1, [queued]
    env.planner.engine = engine
    engine._runtime = TaskRuntime(engine)
    engine._runtime.start()
    try:
        h = engine.start_prefetch(
            env.tokens, PrefetchOptions(policy="best_effort", chunk_max_blocks=2)
        )
        deadline = time.monotonic() + 10
        while engine.progress_prefetch([h])[h].submitted_chunks < 2:
            assert time.monotonic() < deadline
            time.sleep(0.002)
        stopped = engine.progress_prefetch([h], demand_handles=[h])[h]
        assert not stopped.terminal and stopped.inflight_chunks == 2
        assert env.cpu.mempool.num_used_blocks == 4
        allow.set()
        # No request-side progress calls while bytes and completion messages flow.
        # Use only the runtime's condition and a diagnostic owner snapshot.
        while not engine._runtime.call(lambda: env.c.snapshot(h).terminal):
            assert time.monotonic() < deadline
            with engine._runtime.changed:
                engine._runtime.changed.wait(0.02)
        snapshot = engine.progress_prefetch([h])[h]
        assert snapshot.loaded_tokens == 16 and snapshot.submitted_chunks == 2
        sequence = SequenceMeta(env.tokens, 4)
        match = engine._runtime.call(env.cpu.match, sequence)
        actual = np.frombuffer(shared, dtype=np.uint8).reshape(64, 16)[
            match.physical_blocks
        ]
        expected = np.repeat(
            (sequence.block_hashes[:4, 0].astype(np.uint64) & 255)[:, None], 16, axis=1
        )
        np.testing.assert_array_equal(actual, expected)
        engine.release_prefetch(h)
        assert env.planner.pinned_bytes == 0
    finally:
        allow.set()
        engine.shutdown()
        ipc.error_parent_conn.close()
        error_writer.close()
    assert worker.exitcode == 0
    assert not engine.transfer_handles[0].thread.is_alive()


def test_compressed_group_reservations_use_exact_block_bytes(env):
    import torch

    env.engine.model_config = ModelConfig(
        num_layers=1,
        num_kv_heads=2,
        kv_dim=1,
        dtype=torch.uint8,
        layer_groups=[
            LayerGroupSpec(1, 1, 3, [0], dtype=torch.uint8, compress_ratio=4)
        ],
    )
    planner = MooncakeChunkPlanner(env.engine)
    try:
        # 3 bytes per 4-token block. Rounded per-token metrics are zero.
        assert env.engine.model_config.token_size_in_bytes == 0
        assert planner.block_bytes == 3
    finally:
        planner.shutdown()


@pytest.fixture
def swa_env(env):
    from flexkv.cache.swa_cache_engine import SWAOpConstructor
    from flexkv.common.config import SWAPoolConfig

    if not isinstance(env.cpu, CacheEngineAccel):
        pytest.skip("SWA node-mounted snapshots require the C++ radix engine")
    config = SWAPoolConfig(
        enabled=True,
        num_slots=8,
        num_swa_layers=1,
        bytes_per_token_per_layer=16,
        pin_memory=False,
    )
    env.cpu.init_swa(config)
    env.engine.cache_config.swa = config
    env.engine.cache_config.enable_swa_transfer = True
    env.engine.cache_engine.cache_config = env.engine.cache_config
    env.engine.cache_engine.swa_op_constructor = SWAOpConstructor(
        env.engine.cache_engine
    )
    env.planner.swa_slot_bytes = 64
    env.engine.cache_engine.remote_cache_engine._build_pool_key = (
        lambda h, kind: f"{kind.name}:{h}"
    )
    seq = SequenceMeta(env.tokens, 4)
    from flexkv.external.mooncake_store_keys import format_hash_key
    env.checkpoints = {format_hash_key(seq.block_hashes[i]) for i in (3, 7)}
    env.planner._query_client = NS(
        batch_exists_impl=lambda keys: [
            int(key.startswith("KV:") or key.split(":")[1] in env.checkpoints)
            for key in keys
        ]
    )
    return env


def finish_swa(
    env, graph, *, full=None, snapshot=True, failed=False, omit_snapshot=False
):
    for op in graph._op_map.values():
        if op.is_swa and omit_snapshot:
            continue
        bitmap = (
            (snapshot,)
            if op.is_swa
            else full if full is not None else (True,) * len(op.dst_block_ids)
        )
        env.c.on_completion(
            CompletedOp(
                graph.graph_id, op.op_id, num_blocks=len(bitmap), block_results=bitmap
            )
        )
    env.c.on_completion(CompletedOp(graph.graph_id, -1, failed=failed))


def test_swa_requires_exact_resident_checkpoint(swa_env):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    assert env.c.sessions[h].target == 32  # Full KV exists to 40; last SWA is at 32.
    finish_swa(env, env.sent[0])
    env.c.tick()
    assert env.c.sessions[h].committed == 8
    assert env.c.snapshot(h).loaded_tokens == 0
    finish_swa(env, env.sent[1])
    env.c.tick()
    assert env.c.snapshot(h).loaded_tokens == 16
    while not env.c.snapshot(h).terminal:
        for graph in list(env.sent):
            if (
                graph.graph_id in env.c.graphs
                and not env.c.sessions[h].chunks[graph.graph_id].done
            ):
                finish_swa(env, graph)
        env.c.tick()
    assert env.c.snapshot(h).loaded_tokens == 32
    assert env.cpu.match(SequenceMeta(env.tokens, 4)).swa_hit_blocks == 8
    assert env.cpu.swa_pool.num_free == 6


@pytest.mark.parametrize(
    "snapshot,omit,failed",
    [(False, False, False), (True, True, False), (True, False, True)],
)
def test_swa_failed_snapshot_keeps_previous_checkpoint(swa_env, snapshot, omit, failed):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    finish_swa(env, env.sent[0])
    finish_swa(env, env.sent[1])
    env.c.tick()
    env.c.tick()
    env.c.stop(h, "demand")
    for graph in list(env.sent)[2:]:
        finish_swa(env, graph, snapshot=snapshot, omit_snapshot=omit, failed=failed)
    env.c.tick()
    s = env.c.snapshot(h)
    assert s.terminal and s.loaded_tokens == 16
    assert s.l3_loaded_spans == ((0, 16),)
    assert env.cpu.swa_pool.num_free == 7


def test_ordinary_prefetch_does_not_load_below_minimum(env):
    env.planner._query_client = NS(batch_exists=lambda keys: 2)

    handle = start(env, min_load_tokens=16)

    snapshot = env.c.snapshot(handle)
    assert snapshot.terminal and snapshot.loaded_tokens == 0
    assert not env.sent


def test_swa_stop_between_checkpoints_drains_full_but_reports_zero(swa_env):
    env = swa_env
    h = env.c.start(
        env.tokens,
        PrefetchOptions(swa_aware=True, chunk_max_blocks=2, max_inflight_chunks=1),
    )
    env.c.sessions[h].context.future.result(timeout=2)
    env.c.tick()
    env.c.stop(h, "demand")
    assert not env.c.snapshot(h).terminal
    finish_swa(env, env.sent[0])
    env.c.tick()
    assert env.c.snapshot(h).terminal and env.c.snapshot(h).loaded_tokens == 0
    assert env.cpu.mempool.num_used_blocks == 2
    assert env.cpu.swa_pool.num_free == 8


def test_swa_abort_releases_snapshot_pins_after_drain(swa_env):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    env.c.release(h)
    for graph in env.sent:
        finish_swa(env, graph)
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.planner.pinned_bytes == 0
    # Abort may retain completed cache data, but it must be evictable after drain.
    env.cpu._evict_swa_slots(8)
    assert env.cpu.swa_pool.num_free == 8


def test_swa_reset_discards_all_inflight_staging(swa_env):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    env.c.stop_all("reset")
    for graph in env.sent:
        finish_swa(env, graph)
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.cpu.swa_pool.num_free == 8
    assert env.cpu.mempool.num_used_blocks == 0
    assert env.planner.pinned_bytes == 0


@pytest.mark.parametrize("bitmap", [(), (True, True)])
def test_swa_malformed_completion_cannot_publish_checkpoint(swa_env, bitmap):
    env = swa_env
    h = start(env, swa_aware=True)
    env.c.tick()
    env.c.stop(h, "demand")
    finish_swa(env, env.sent[0])
    finish_swa(env, env.sent[1], snapshot=False)
    swa_op = next(op for op in env.sent[1]._op_map.values() if op.is_swa)
    env.c.on_completion(
        CompletedOp(
            swa_op.graph_id, swa_op.op_id, num_blocks=len(bitmap), block_results=bitmap
        )
    )
    env.c.tick()
    assert env.c.snapshot(h).terminal
    assert env.c.snapshot(h).loaded_tokens == 0
    assert env.cpu.swa_pool.num_free == 8


@pytest.mark.parametrize("remote_blocks", [0, 7, 260])
def test_tokenizer_remote_observation_survives_shorter_data_retry(env, monkeypatch, remote_blocks):
    from flexkv.common import block

    hashes, windows = [], []
    original = block.gen_hashes

    def counted(tokens, *args):
        hashes.append(len(tokens))
        return original(tokens, *args)

    def exists(keys):
        offset = sum(windows)
        windows.append(len(keys))
        return min(len(keys), max(0, remote_blocks - offset))

    monkeypatch.setattr(block, "gen_hashes", counted)
    env.planner._bootstrap_query_client = NS(batch_exists=exists)
    env.planner._query_client = NS(batch_exists=lambda _: pytest.fail("duplicate L3 lookup"))
    tokens = np.arange(260 * 4, dtype=np.int64)
    prefix = PreparedPrefix(tokens, 4, ["salt"], cache_remote=True)
    options = PrefetchOptions(policy="timeout")
    receipt = BootstrapQuery(2)
    early = env.planner.begin(tokens, ["salt"], 0, options, prepared_prefix=prefix, bootstrap_query=receipt)
    assert early.future.result(timeout=2)[1] == remote_blocks
    assert receipt.matched_tokens == remote_blocks * 4
    prefix.sequence()  # L2 peek uses the same native block hashes
    for size in (16, len(tokens)):
        later = env.planner.begin(tokens[:size], ["salt"], 0, options, prepared_prefix=prefix)
        assert later.future.result(timeout=2)[1] == min(remote_blocks, size // 4)
    assert hashes == [len(tokens)]
    assert windows == ([256, 4] if remote_blocks == 260 else [256])


def test_tokenizer_shorter_swa_retry_uses_last_covered_checkpoint(swa_env):
    env = swa_env
    env.planner._bootstrap_query_client = env.planner._query_client
    prefix = PreparedPrefix(env.tokens, 4, None, cache_remote=True)
    options = PrefetchOptions(policy="timeout", swa_aware=True)
    early = env.planner.begin(env.tokens, None, 0, options, prepared_prefix=prefix, bootstrap_query=BootstrapQuery(2))
    assert early.future.result(timeout=2)[1] == 8
    env.planner._query_client = NS(batch_exists_impl=lambda _: pytest.fail("duplicate SWA lookup"))
    for size, expected in ((12, 0), (24, 4), (40, 8)):
        retry = env.planner.begin(env.tokens[:size], None, 0, options, prepared_prefix=prefix)
        assert retry.future.result(timeout=2)[1] == expected
        assert all(end <= size for end in retry.checkpoints)


def test_closed_bootstrap_query_cannot_cache_a_zero_hit(env, monkeypatch):
    planner = env.planner
    prefix = PreparedPrefix(env.tokens, 4, None, cache_remote=True)
    query = planner._query

    def query_during_close(context):
        # A context may already carry checkpoints from an earlier observation.
        context.checkpoints = (4,)
        planner._queries_closing = True
        return query(context)

    monkeypatch.setattr(planner, "_query", query_during_close)
    context = planner.begin(env.tokens, None, 0, PrefetchOptions(),
                            prepared_prefix=prefix, bootstrap_query=BootstrapQuery(2))
    sequence, blocks = context.future.result(timeout=1)
    assert sequence is not None and blocks == 0
    assert context.confirmed_cover_tokens == 0 and context.checkpoints == ()
    assert prefix.remote_observation is None


def test_shutdown_during_fallback_setup_discards_and_closes_late_client(env, monkeypatch):
    from flexkv.external import mooncake_store_utils as mc

    entered, release = threading.Event(), threading.Event()
    client = NS()
    planner = env.planner
    planner._query_client = None
    planner.cache.remote_cache_engine._metadata_timeout_s = 0

    def setup(config, query_only):
        assert query_only
        entered.set()
        assert release.wait(5)
        return client

    monkeypatch.setattr(mc.MooncakeStoreConfig, "from_file", lambda *a, **kw: None)
    monkeypatch.setattr(mc, "MooncakeStoreClient", setup)
    prefix = PreparedPrefix(env.tokens, 4, None, cache_remote=True)
    context = planner.begin(env.tokens, None, 0, PrefetchOptions(),
                            prepared_prefix=prefix, bootstrap_query=BootstrapQuery(2))
    try:
        assert entered.wait(1)
        owner = next(iter(planner._bootstrap_lanes.values()))
        planner.shutdown()
        sequence, blocks = context.future.result(timeout=1)
        assert sequence is not None and blocks == 0
        assert context.confirmed_cover_tokens == 0 and context.checkpoints == ()
        assert prefix.remote_observation is None
    finally:
        release.set()
    owner._bounded_rpc_lane.thread.join(timeout=1)
    assert not owner._bounded_rpc_lane.thread.is_alive()
    assert planner._fallback_client is None
    assert client._bounded_rpc_lane.closing
