"""A failed transfer op must fail its graph, roll the plan back, and surface
FAILED -- not leak everything behind a TIMEOUT.

Before this change a worker that could not execute an op logged the error and
reported nothing (worker.py: "only put the op when transfer success"). The op
stayed RUNNING forever, its graph never completed, the task's wait() returned
a misleading TIMEOUT after 20s with no cleanup, and every resource the plan
held -- locked radix nodes, unready index nodes, CPU staging blocks -- leaked
permanently. One SSD read error was enough to poison the tree for good.

Now the worker reports (op_id, False); the engine loop stops dispatching the
graph, drains its in-flight ops (so late sibling completions still run their
callbacks against mounted nodes), then emits CompletedOp.failed_graph; the
task layer runs the plan's abort (TransferPlanHandle) and terminates the task
as FAILED.
"""
import numpy as np
import pytest

from flexkv import c_ext
from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.config import CacheConfig, ModelConfig, GLOBAL_CONFIG_FROM_ENV
from flexkv.common.pool import PoolId
from flexkv.common.request import KVResponseStatus
from flexkv.common.transfer import (
    CompletedOp,
    TransferOp,
    TransferOpGraph,
    TransferOpStatus,
    TransferType,
)
from flexkv.kvtask import KVTaskManager, TaskStatus, convert_to_response_status
from flexkv.transfer.scheduler import TransferScheduler
from flexkv.transfer.transfer_engine import TransferEngine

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


# --------------------------------------------------------------------------
# CompletedOp message shape
# --------------------------------------------------------------------------

def test_failed_graph_message_is_distinct_and_pickle_compatible():
    import pickle

    done = CompletedOp.completed_graph(7)
    failed = CompletedOp.failed_graph(7)

    assert done.is_graph_completed() and not done.is_graph_failed()
    assert failed.is_graph_failed() and not failed.is_graph_completed()

    roundtripped = pickle.loads(pickle.dumps(failed))
    assert roundtripped.is_graph_failed()
    # pre-change producers that never set `failed` keep their meaning
    legacy = CompletedOp(graph_id=1, op_id=-1)
    assert legacy.is_graph_completed() and not legacy.is_graph_failed()


# --------------------------------------------------------------------------
# Scheduler: fail_graph stops dispatch
# --------------------------------------------------------------------------

def _make_chain_graph(num_ops: int):
    graph = TransferOpGraph.create_empty_graph()
    ops = []
    for i in range(num_ops):
        op = TransferOp(graph_id=graph.graph_id,
                        transfer_type=TransferType.H2D if i % 2 else TransferType.D2H,
                        src_block_ids=np.arange(2, dtype=np.int64),
                        dst_block_ids=np.arange(2, dtype=np.int64))
        graph.add_transfer_op(op)
        ops.append(op)
    for i in range(1, num_ops):
        graph.add_dependency(ops[i].op_id, ops[i - 1].op_id)
    return graph, ops


def test_fail_graph_stops_dispatch_and_never_completes():
    scheduler = TransferScheduler()
    graph, ops = _make_chain_graph(3)
    scheduler.add_transfer_graph(graph)

    _done, dispatched = scheduler.schedule([])
    assert [o.op_id for o in dispatched] == [ops[0].op_id]

    scheduler.fail_graph(graph.graph_id)
    scheduler.fail_graph(graph.graph_id)  # idempotent

    # The in-flight op drains; its completion must neither dispatch the
    # successor nor report the graph completed.
    done, dispatched = scheduler.schedule([ops[0]])
    assert done == []
    assert dispatched == []
    assert ops[1].status == TransferOpStatus.PENDING


def test_fail_graph_leaves_other_graphs_alone():
    scheduler = TransferScheduler()
    doomed, doomed_ops = _make_chain_graph(2)
    healthy, healthy_ops = _make_chain_graph(2)
    scheduler.add_transfer_graph(doomed)
    scheduler.add_transfer_graph(healthy)
    scheduler.schedule([])

    scheduler.fail_graph(doomed.graph_id)

    done, dispatched = scheduler.schedule([healthy_ops[0]])
    assert [o.op_id for o in dispatched] == [healthy_ops[1].op_id]
    done, dispatched = scheduler.schedule([healthy_ops[1]])
    assert done == [healthy.graph_id]


# --------------------------------------------------------------------------
# Engine loop pieces, driven directly (the loop body is exercised through
# _handle_failed_op / _emit_drained_graph_failures without starting processes)
# --------------------------------------------------------------------------

class _EngineHarness:
    """The failure-path state of TransferEngine, minus workers and queues."""

    def __init__(self):
        from queue import Queue

        self.op_id_to_op = {}
        self.op_id_to_nvtx_range = {}
        self._child_id_to_child = {}
        self._child_to_parent_op_id = {}
        self._failed_graph_ids = set()
        self._failed_parent_op_ids = set()
        # The real engine's registry shape: pool -> transfer type -> handle.
        # Empty here because this harness never dispatches; _worker_entry_for
        # is only reached to answer "is this op's buffer registered with me".
        self._workers = {}
        self.pin_buffer = None
        self.completed_queue = Queue()
        self.scheduler = TransferScheduler()
        self._op_worker = {}
        self._dead_workers = set()

    _handle_failed_op = TransferEngine._handle_failed_op
    _submit_to = TransferEngine._submit_to
    _mark_worker_dead = TransferEngine._mark_worker_dead
    _fail_ops_of_dead_workers = TransferEngine._fail_ops_of_dead_workers
    _respawn_worker = TransferEngine._respawn_worker
    _swap_in_respawned_workers = TransferEngine._swap_in_respawned_workers
    _discard_failed_op = TransferEngine._discard_failed_op
    _finalize_or_discard = TransferEngine._finalize_or_discard
    _emit_drained_graph_failures = TransferEngine._emit_drained_graph_failures
    _op_buffer_registered_here = TransferEngine._op_buffer_registered_here
    # _op_buffer_registered_here routes through the same worker lookup the
    # dispatch path uses, so the harness needs it too.
    _worker_entry_for = TransferEngine._worker_entry_for


def test_dispatch_never_crosses_pools():
    """An SWA op must not land on the full-KV worker when SWA is unregistered.

    The two pools are two slot-id spaces, so serving one from the other's
    worker reads the right transfer type out of the wrong pool -- silently,
    and with nothing downstream able to notice. A missing (pool, type) is a
    registration bug, so the lookup raises instead of falling back.
    """
    engine = _EngineHarness()
    sentinel = object()
    engine._workers = {PoolId.FULL_KV: {TransferType.H2D: sentinel}}

    full_op = TransferOp(graph_id=0, transfer_type=TransferType.H2D,
                         src_block_ids=np.array([0]), dst_block_ids=np.array([0]))
    assert engine._worker_entry_for(full_op) is sentinel

    swa_op = TransferOp(graph_id=0, transfer_type=TransferType.H2D,
                        src_block_ids=np.array([0]), dst_block_ids=np.array([0]),
                        pool_id=PoolId.SWA)
    with pytest.raises(ValueError, match="SWA"):
        engine._worker_entry_for(swa_op)


def test_dispatch_finds_a_worker_shared_by_both_pools():
    """Where one worker does serve both pools (GPU<->CPU), that is expressed
    by registering the same handle twice -- so the SWA lookup hits directly."""
    engine = _EngineHarness()
    shared = object()
    engine._workers = {
        PoolId.FULL_KV: {TransferType.D2H: shared},
        PoolId.SWA: {TransferType.D2H: shared},
    }
    for pool in (PoolId.FULL_KV, PoolId.SWA):
        op = TransferOp(graph_id=0, transfer_type=TransferType.D2H,
                        src_block_ids=np.array([0]), dst_block_ids=np.array([0]),
                        pool_id=pool)
        assert engine._worker_entry_for(op) is shared


def test_failed_op_fails_graph_and_emits_after_drain():
    engine = _EngineHarness()
    graph, ops = _make_chain_graph(3)
    engine.scheduler.add_transfer_graph(graph)
    engine.scheduler.schedule([])

    # two ops of the same graph are in flight; one fails
    for op in ops[:2]:
        op.pending_count = 1
        engine.op_id_to_op[op.op_id] = op

    engine._handle_failed_op(ops[0].op_id)

    assert graph.graph_id in engine._failed_graph_ids
    assert ops[0].op_id not in engine.op_id_to_op
    # the sibling has not drained yet: no failure message may be emitted
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.empty()

    # sibling drains (as the loop's success path would on completion)
    del engine.op_id_to_op[ops[1].op_id]
    engine._emit_drained_graph_failures()
    message = engine.completed_queue.get_nowait()
    assert message.is_graph_failed()
    assert message.graph_id == graph.graph_id
    assert not engine._failed_graph_ids


class _Worker:
    def __init__(self, alive=True, broken=False):
        self.worker_id = 9
        self.process = type("P", (), {"is_alive": lambda _: alive, "join": lambda _, timeout=None: None,
                                      "pid": 1, "exitcode": None if alive else -11})()
        self.broken = broken
        self.sent = []

    def submit_transfer(self, op):
        if self.broken:
            raise BrokenPipeError(32, "Broken pipe")
        self.sent.append(op.op_id)


def test_a_gone_worker_fails_its_ops_instead_of_hanging_them():
    """A transfer worker process that died (a native crash leaves no Python
    trace) fails the ops sent to it and every later one, so their graphs
    fail and roll back instead of waiting forever."""
    engine = _EngineHarness()
    graph, ops = _make_chain_graph(3)
    engine.scheduler.add_transfer_graph(graph)
    engine.scheduler.schedule([])
    dying = _Worker()
    ops[0].pending_count = 1
    engine.op_id_to_op[ops[0].op_id] = ops[0]
    engine._submit_to(dying, ops[0])
    assert dying.sent == [ops[0].op_id]

    dying.process = _Worker(alive=False).process          # it crashes with the op in flight
    engine._fail_ops_of_dead_workers()
    assert graph.graph_id in engine._failed_graph_ids
    assert not engine._op_worker
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.get_nowait().is_graph_failed()

    broken = _Worker(broken=True)                         # the pipe to it is already closed
    graph2, ops2 = _make_chain_graph(2)
    engine.scheduler.add_transfer_graph(graph2)
    engine.scheduler.schedule([])
    for op in ops2:
        op.pending_count = 1
        engine.op_id_to_op[op.op_id] = op
        engine._submit_to(broken, op)
    assert graph2.graph_id in engine._failed_graph_ids
    assert id(broken) in engine._dead_workers and not engine._op_worker


def test_a_dead_peer_ssd_worker_is_started_again_in_place():
    """A worker with a factory (the peer-SSD worker) is restarted after its
    process died, and the new handle replaces the dead one for every key."""
    import queue
    import threading

    engine = _EngineHarness()
    dead = _Worker(alive=False)
    fresh = _Worker()
    fresh.ready_event = threading.Event()
    fresh.ready_event.set()
    engine._workers = {PoolId.FULL_KV: {TransferType.PEERSSD2H: dead, TransferType.H2PEERSSD: dead}}
    engine._respawn_factories = {id(dead): lambda: fresh}
    engine._respawned = queue.Queue()
    engine._respawns_pending = 0
    engine._respawns_left = 1
    engine._mark_worker_dead(dead, "process exited")
    for _ in range(100):
        if not engine._respawned.empty():
            break
        threading.Event().wait(0.05)
    engine._swap_in_respawned_workers()
    assert engine._workers[PoolId.FULL_KV] == {TransferType.PEERSSD2H: fresh,
                                               TransferType.H2PEERSSD: fresh}
    assert engine._respawns_pending == 0 and id(fresh) in engine._respawn_factories
    # The restart budget is spent: a second death leaves the worker down.
    engine._mark_worker_dead(fresh, "process exited")
    assert engine._respawns_pending == 0


def test_failed_replica_discards_parent_when_replicas_drain():
    engine = _EngineHarness()
    graph, ops = _make_chain_graph(1)
    parent = ops[0]
    parent.pending_count = 2  # two PP replicas
    engine.op_id_to_op[parent.op_id] = parent
    engine.scheduler.add_transfer_graph(graph)

    child_a = TransferOp(graph_id=graph.graph_id,
                         transfer_type=parent.transfer_type,
                         src_block_ids=np.arange(2, dtype=np.int64),
                         dst_block_ids=np.arange(2, dtype=np.int64))
    engine._child_to_parent_op_id[child_a.op_id] = parent.op_id
    engine._child_id_to_child[child_a.op_id] = child_a

    engine._handle_failed_op(child_a.op_id)

    # parent survives until its remaining replica drains, and is marked
    assert parent.op_id in engine.op_id_to_op
    assert parent.op_id in engine._failed_parent_op_ids
    assert graph.graph_id in engine._failed_graph_ids

    # remaining replica completes: the loop's routing helper must DISCARD the
    # parent, not finalize it (finalize would emit a completion message).
    parent.pending_count -= 1
    assert parent.pending_count == 0
    engine._finalize_or_discard(parent, finished_ops=[])
    assert parent.op_id not in engine.op_id_to_op
    assert parent.op_id not in engine._failed_parent_op_ids
    assert engine.completed_queue.empty(), \
        "a discarded op must not produce a completion message"

    engine._emit_drained_graph_failures()
    assert engine.completed_queue.get_nowait().is_graph_failed()


def test_failed_op_unknown_id_is_harmless():
    engine = _EngineHarness()
    engine._handle_failed_op(987654)
    assert not engine._failed_graph_ids
    engine._emit_drained_graph_failures()
    assert engine.completed_queue.empty()


# --------------------------------------------------------------------------
# Task layer: FAILED terminal state with full rollback
# --------------------------------------------------------------------------

NUM_CPU = 128
NUM_SSD = 1024


@pytest.fixture(params=INDEX_ACCEL_MODES)
def global_engine(request, tmp_path, monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", request.param)
    model_config = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8,
                               tp_size=1)
    cache_config = CacheConfig(tokens_per_block=TPB,
                               enable_cpu=True,
                               enable_ssd=True,
                               num_cpu_blocks=NUM_CPU,
                               num_ssd_blocks=NUM_SSD,
                               ssd_cache_dir=str(tmp_path / "ssd"))
    return GlobalCacheEngine(cache_config, model_config)


def _make_manager(engine) -> KVTaskManager:
    manager = KVTaskManager.__new__(KVTaskManager)  # no transfer subprocess
    manager.cache_engine = engine
    manager.tasks = {}
    manager.graph_to_task = {}
    manager._inherited_dependants = {}
    return manager


def test_failed_graph_rolls_back_task_and_reports_failed(global_engine):
    engine = global_engine
    manager = _make_manager(engine)
    cpu = engine.cpu_cache_engine
    free_before = cpu.mempool.num_free_blocks

    tokens = _tokens(TPB // 2, seed=21)
    manager.create_put_task(task_id=1, token_ids=tokens,
                            slot_mapping=np.arange(tokens.size, dtype=np.int64),
                            dp_client_id=0,
                            token_mask=np.ones_like(tokens, dtype=bool))
    task = manager.tasks[1]
    task.status = TaskStatus.RUNNING  # graph launched
    assert cpu.mempool.num_free_blocks < free_before

    manager._fail_task(1)

    assert task.status == TaskStatus.FAILED
    assert task.is_completed()
    assert convert_to_response_status(task.status) == KVResponseStatus.FAILED
    # every plan resource returned: pool restored, nothing published, no locks
    assert cpu.mempool.num_free_blocks == free_before
    assert cpu.index.total_cached_blocks() == 0
    # the same prefix is usable again afterwards
    mask = np.ones_like(tokens, dtype=bool)
    slot_mapping = np.arange(tokens.size, dtype=np.int64)
    _g, mask_out, callback, ops, _e = engine.put(
        2, tokens, mask, slot_mapping, dp_client_id=0)
    assert mask_out.any()
    for op_callback in ops.values():
        op_callback()
    callback()


def test_failed_task_with_partial_completion_keeps_completed_tier(global_engine):
    """Drain-then-abort semantics: op callbacks that already ran (their
    transfers completed) published valid data; the abort keeps those nodes
    and removes only the never-transferred ones."""
    engine = global_engine
    manager = _make_manager(engine)
    cpu = engine.cpu_cache_engine
    ssd = engine.ssd_cache_engine

    tokens = _tokens(TPB // 2, seed=22)
    manager.create_put_task(task_id=1, token_ids=tokens,
                            slot_mapping=np.arange(tokens.size, dtype=np.int64),
                            dp_client_id=0,
                            token_mask=np.ones_like(tokens, dtype=bool))
    task = manager.tasks[1]
    task.status = TaskStatus.RUNNING

    # the D2H op completed (its callback ran); the H2DISK op then failed
    d2h_op_ids = [op.op_id for op in task.graph._op_map.values()
                  if op.transfer_type == TransferType.D2H and not op.is_swa]
    assert len(d2h_op_ids) == 1
    task.op_callback_dict[d2h_op_ids[0]]()  # CPU tier published

    manager._fail_task(1)

    assert cpu.index.total_cached_blocks() > 0, \
        "tier whose transfer completed must keep its data"
    assert ssd.index.total_cached_blocks() == 0, \
        "tier whose transfer never ran must be rolled back"
    assert ssd.mempool.num_used_blocks == 0, \
        "its staging blocks must go back to the pool"


def test_update_tasks_routes_failed_message_to_fail_task(global_engine):
    engine = global_engine
    manager = _make_manager(engine)

    tokens = _tokens(TPB // 2, seed=23)
    manager.create_put_task(task_id=1, token_ids=tokens,
                            slot_mapping=np.arange(tokens.size, dtype=np.int64),
                            dp_client_id=0,
                            token_mask=np.ones_like(tokens, dtype=bool))
    task = manager.tasks[1]
    task.status = TaskStatus.RUNNING
    graph_id = task.graph.graph_id

    manager._get_completed_ops = \
        lambda timeout=None: [CompletedOp.failed_graph(graph_id)]
    manager._update_tasks()

    assert task.status == TaskStatus.FAILED


def test_fail_task_is_idempotent_and_mutex_with_completion(global_engine):
    engine = global_engine
    manager = _make_manager(engine)
    cpu = engine.cpu_cache_engine

    tokens = _tokens(TPB // 2, seed=24)
    manager.create_put_task(task_id=1, token_ids=tokens,
                            slot_mapping=np.arange(tokens.size, dtype=np.int64),
                            dp_client_id=0,
                            token_mask=np.ones_like(tokens, dtype=bool))
    task = manager.tasks[1]
    task.status = TaskStatus.RUNNING
    callback = task.callback

    manager._fail_task(1)
    free_after_fail = cpu.mempool.num_free_blocks
    manager._fail_task(1)          # duplicate failure message: no-op
    callback()                     # late completion racing the failure: no-op

    assert cpu.mempool.num_free_blocks == free_after_fail
    assert task.status == TaskStatus.FAILED


# --------------------------------------------------------------------------
# Multi-handle terminal aggregation (nnodes > 1 / trtllm-remote deployments)
# --------------------------------------------------------------------------

class _FakeHandle:
    def __init__(self):
        self.pending = []

    def wait(self, timeout=None):
        out, self.pending = self.pending, []
        return out

    def shutdown(self):
        # KVTaskManager.__del__ shuts handles down; without this the GC-time
        # AttributeError surfaces as a PytestUnraisableExceptionWarning.
        pass


def _make_multi_handle_manager(num_handles):
    manager = KVTaskManager.__new__(KVTaskManager)
    manager.transfer_handles = [_FakeHandle() for _ in range(num_handles)]
    manager.required_completed_count = num_handles
    manager.uncompleted_ops = {}
    manager.uncompleted_graphs = {}
    return manager


def test_multi_handle_failure_waits_for_every_handle():
    """The same graph is submitted to every handle; terminating on the first
    handle's failure would recycle plan blocks a sibling engine is still
    writing into. The graph may only terminate once ALL handles report a
    terminal state, and any failure among them fails the graph."""
    manager = _make_multi_handle_manager(2)
    handle_a, handle_b = manager.transfer_handles

    handle_a.pending = [CompletedOp.failed_graph(5)]
    assert manager._get_completed_ops() == []          # b still in flight
    assert manager.uncompleted_graphs == {5: (1, True)}

    handle_b.pending = [CompletedOp.completed_graph(5)]
    results = manager._get_completed_ops()
    assert len(results) == 1
    assert results[0].is_graph_failed()                # any failure fails it
    assert manager.uncompleted_graphs == {}


def test_multi_handle_failure_purges_stale_op_counters():
    """A failed handle never finalizes some of the graph's ops, so their
    N-way per-op counters could never complete; graph termination must purge
    them instead of leaking them forever."""
    manager = _make_multi_handle_manager(2)
    handle_a, handle_b = manager.transfer_handles

    # op 7 of graph 5 finalized on handle_a only; handle_a then fails.
    handle_a.pending = [CompletedOp(graph_id=5, op_id=7),
                        CompletedOp.failed_graph(5)]
    assert manager._get_completed_ops() == []
    assert manager.uncompleted_ops == {(5, 7): 1}

    handle_b.pending = [CompletedOp.failed_graph(5)]
    results = manager._get_completed_ops()
    assert len(results) == 1 and results[0].is_graph_failed()
    assert manager.uncompleted_ops == {}, "stale per-op counters must be purged"
    # an unrelated graph's op counter must survive the purge
    handle_a.pending = [CompletedOp(graph_id=6, op_id=9)]
    manager._get_completed_ops()
    assert manager.uncompleted_ops == {(6, 9): 1}


def test_single_handle_failure_terminates_immediately():
    """required_completed_count == 1 (the default deployment): a failure
    message terminates the graph in the same call, exactly as before."""
    manager = _make_multi_handle_manager(1)
    manager.transfer_handles[0].pending = [CompletedOp.failed_graph(3)]
    results = manager._get_completed_ops()
    assert len(results) == 1 and results[0].is_graph_failed()
    assert manager.uncompleted_graphs == {}
