"""TransferScheduler visits only graphs whose ops changed (#235) and stops
dispatching a failed graph (#237)."""
import random
from unittest.mock import Mock

import numpy as np
import pytest

from flexkv.common.transfer import TransferOp, TransferOpGraph, TransferOpStatus, TransferType
from flexkv.transfer.scheduler import TransferScheduler


def _graph(types, edges=()):  # edges: (successor, predecessor) indices
    graph = TransferOpGraph.create_empty_graph()
    ops = []
    for t in types:
        n = 0 if t == TransferType.VIRTUAL else 2
        op = TransferOp(graph_id=graph.graph_id, transfer_type=t,
                        src_block_ids=np.arange(n, dtype=np.int64),
                        dst_block_ids=np.arange(n, dtype=np.int64))
        graph.add_transfer_op(op)
        ops.append(op)
    for succ, pred in edges:
        graph.add_dependency(ops[succ].op_id, ops[pred].op_id)
    return graph, ops


def _chain(n, kinds=None):
    return _graph(kinds or [TransferType.H2D] * n, [(i, i - 1) for i in range(1, n)])


def _ids(ops):
    return [o.op_id for o in ops]


@pytest.mark.parametrize("tail", [False, True], ids=["terminal", "non-terminal"])
def test_virtual_op_completes_and_unblocks_in_the_same_tick(tail):
    # A successor of a virtual op used to wait for the next external event.
    kinds = [TransferType.H2D, TransferType.VIRTUAL] + ([TransferType.H2D] if tail else [])
    graph, ops = _chain(len(kinds), kinds)
    sched = TransferScheduler()
    sched.add_transfer_graph(graph)
    sched.schedule([])
    done, dispatched = sched.schedule([ops[0]])
    assert _ids(dispatched) == _ids(ops[1:])
    assert done == ([] if tail else [graph.graph_id])


def test_idle_graphs_are_not_revisited(monkeypatch):
    sched = TransferScheduler()
    graphs = [_chain(2) for _ in range(5)]
    for graph, _ in graphs:
        sched.add_transfer_graph(graph)
    sched.schedule([])
    calls = {}
    for graph, _ in graphs:
        original = graph.take_ready_ops
        monkeypatch.setattr(graph, "take_ready_ops",
                            lambda g=graph, f=original: calls.update({g.graph_id: 1}) or f())
    sched.schedule([graphs[0][1][0]])
    assert calls == {graphs[0][0].graph_id: 1}


def test_dirty_bit_survives_an_exception_mid_drain(monkeypatch):
    # The engine loop logs and retries; a graph whose dirty bit was dropped
    # before processing would never be revisited and its request would hang.
    sched = TransferScheduler()
    graphs = [_graph([TransferType.H2D])[0] for _ in range(3)]
    for graph in graphs:
        sched.add_transfer_graph(graph)
    with monkeypatch.context() as m:
        m.setattr(graphs[0], "take_ready_ops", Mock(side_effect=RuntimeError))
        with pytest.raises(RuntimeError):
            sched.schedule([])
    assert len(sched.schedule([])[1]) == 3


def test_failed_graph_stops_dispatch_and_leaves_others_alone():
    sched = TransferScheduler()
    (doomed, d_ops), (healthy, h_ops) = _chain(3), _chain(2)
    sched.add_transfer_graph(doomed)
    sched.add_transfer_graph(healthy)
    assert _ids(sched.schedule([])[1]) == _ids([d_ops[0], h_ops[0]])
    sched.fail_graph(doomed.graph_id)
    sched.fail_graph(doomed.graph_id)  # idempotent
    # the in-flight op drains without dispatching its successor or completing
    assert sched.schedule([d_ops[0], h_ops[0]]) == ([], h_ops[1:])
    assert d_ops[1].status == TransferOpStatus.PENDING
    assert sched.schedule([h_ops[1]]) == ([healthy.graph_id], [])


@pytest.mark.parametrize("seed", range(30))
def test_random_dags_dispatch_every_ready_op_promptly_and_complete(seed):
    """Equivalent to the old full sweep: after every tick, each op whose
    predecessors are all complete has been dispatched; nothing runs early or
    twice; graphs arriving mid-run are picked up; every graph completes once."""
    rng = random.Random(seed)
    sched, graphs, preds = TransferScheduler(), [], {}
    for _ in range(rng.randint(1, 6)):
        n = rng.randint(1, 8)
        kinds = [rng.choice([TransferType.H2D, TransferType.D2H]) for _ in range(n)]
        if rng.random() < 0.25:
            kinds[-1] = TransferType.VIRTUAL  # virtual ops are terminal sinks
        edges = [(i, j) for i in range(n) for j in range(i) if rng.random() < 0.35]
        graph, ops = _graph(kinds, edges)
        preds.update({op.op_id: {ops[j].op_id for i, j in edges if i == k}
                      for k, op in enumerate(ops)})
        graphs.append((graph, ops))
    pending = list(graphs)
    added, completed, dispatched, running, finished, done = [], set(), set(), [], [], []
    for tick in range(200):
        for _ in range(rng.randint(1, len(pending)) if tick == 0 else min(1, len(pending))):
            added.append(pending.pop(0))  # some graphs arrive while others drain
            sched.add_transfer_graph(added[-1][0])
        completed |= set(_ids(finished))
        done_now, next_ops = sched.schedule(finished)
        for op in next_ops:
            assert op.op_id not in dispatched and preds[op.op_id] <= completed
            dispatched.add(op.op_id)
            if op.transfer_type == TransferType.VIRTUAL:
                completed.add(op.op_id)
            else:
                running.append(op)
        done += done_now
        for graph, ops in added:
            assert (graph.graph_id in done) == all(o.op_id in completed for o in ops)
            assert all(o.op_id in dispatched or not preds[o.op_id] <= completed for o in ops)
        if not running and not pending:
            break
        rng.shuffle(running)
        cut = rng.randint(1, len(running)) if running else 0
        finished, running = running[:cut], running[cut:]
    assert sorted(done) == sorted(g.graph_id for g, _ in graphs) and not sched._transfer_graphs
    assert all(op.status == TransferOpStatus.COMPLETED for _, ops in graphs for op in ops)
