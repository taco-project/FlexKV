"""merge_to_batch_graph / TransferOpGraph GPU binding: lane split, hoisted
DISK2H, SWA lanes, mooncake hashes, callbacks and the batch-end sink."""
import numpy as np
import pytest

from flexkv.common.transfer import (
    CompletedOp,
    CompletionAwareCallback,
    LayerwiseTransferOp,
    TransferOp,
    TransferOpGraph,
    TransferType as T,
    _merge_ops,
    _merge_swa_ops,
    add_virtual_op_for_multiple_finished_ops,
    merge_to_batch_graph,
)

def _op(graph, ttype, src=(0,), dst=None, *, swa=False, kv=None, swa_kv=None, auto_hash=True,
        **kwargs):
    if auto_hash and ttype in (T.H2REMOTE, T.REMOTE2H) and kv is None and swa_kv is None:
        swa_kv, kv = (["t"], None) if swa else (None, ["h"])
    op = TransferOp(graph_id=graph.graph_id, transfer_type=ttype,
                    src_block_ids=np.array(src, dtype=np.int64),
                    dst_block_ids=np.array(src if dst is None else dst, dtype=np.int64),
                    is_swa=swa,
                    mooncake_store_block_hashes=np.array(kv) if kv else None,
                    mooncake_store_swa_block_hashes=swa_kv, **kwargs)
    graph.add_transfer_op(op)
    return op


def _find(graph, ttype, swa=False):
    return [op for op in graph._op_map.values()
            if op.transfer_type == ttype and getattr(op, "is_swa", False) == swa]


def _merge(graphs, ends=None, callbacks=None, layerwise=False):
    return merge_to_batch_graph(0, graphs, ends or [-1] * len(graphs), callbacks or {},
                                layerwise_transfer=layerwise)


def _split_graph():
    """Two CPU-resident blocks plus three blocks staged from SSD (eefda73)."""
    g = TransferOpGraph()
    disk2h = _op(g, T.DISK2H, [90, 91, 92], [12, 13, 14])
    _op(g, T.H2D, [10, 11], [0, 1], gpu_bind_offset=0, src_is_staged=False)
    staged = _op(g, T.H2D, [12, 13, 14], [2, 3, 4], gpu_bind_offset=2, src_is_staged=True)
    g.add_dependency(staged.op_id, disk2h.op_id)
    return g, staged.op_id


def test_set_gpu_blocks_binds_each_lane_to_its_own_window():
    g, _ = _split_graph()
    g.set_gpu_blocks(np.arange(100, 105, dtype=np.int64))
    resident, staged = _find(g, T.H2D)
    assert resident.dst_block_ids.tolist() == [100, 101]
    assert staged.dst_block_ids.tolist() == [102, 103, 104]


def test_batch_merge_keeps_resident_and_staged_lanes_apart():
    graphs, ends = zip(*[_split_graph() for _ in range(2)])
    merged, end_id, _ = _merge(list(graphs), list(ends))
    (resident,) = [op for op in _find(merged, T.H2D) if not op.src_is_staged]
    (staged,) = [op for op in _find(merged, T.H2D) if op.src_is_staged]
    assert not resident.predecessors and staged.predecessors
    assert (resident.src_block_ids.size, staged.src_block_ids.size) == (4, 6)
    assert merged._op_map[end_id].predecessors == {resident.op_id, staged.op_id}


def test_layerwise_get_hoists_each_disk2h_span_before_its_layerwise_op():
    g = TransferOpGraph()
    h2d = _op(g, T.H2D, [10, 11], [0, 1])
    for layer in (0, 3):
        d = _op(g, T.DISK2H, [90, 91], [10, 11], layer_id=layer, layer_granularity=3)
        g.add_dependency(h2d.op_id, d.op_id)
    merged, _, _ = _merge([g], [h2d.op_id], layerwise=True)
    hoisted = {(op.layer_id, op.layer_granularity): op.op_id for op in _find(merged, T.DISK2H)}
    assert sorted(hoisted) == [(0, 3), (3, 3)]
    layerwise_ops = _find(merged, T.LAYERWISE)
    assert len(layerwise_ops) == 2
    for lw in layerwise_ops:
        mine = hoisted[(lw.layer_id, lw.layer_granularity)]
        assert lw.predecessors & set(hoisted.values()) == {mine}
        # cpp must not re-read SSD blocks the hoisted DISK2H already wrote
        assert not hasattr(lw, "src_block_ids_disk2h") and lw.src_block_ids_h2d.tolist() == [10, 11]


def _get_graph_with_swa(fired):
    g, callbacks = TransferOpGraph(), {}
    for swa, name in ((False, "main"), (True, "swa")):
        disk2h = _op(g, T.DISK2H, [1], [10], swa=swa)
        h2d = _op(g, T.H2D, [10], [0], swa=swa)
        g.add_dependency(h2d.op_id, disk2h.op_id)
        callbacks[disk2h.op_id] = lambda n=name: fired.append(n + "_disk2h")
        callbacks[h2d.op_id] = lambda n=name: fired.append(n + "_h2d")
    return g, callbacks


def test_layerwise_keeps_every_callback_including_hoisted_disk2h():
    fired = []
    g, callbacks = _get_graph_with_swa(fired)
    merged, end_id, op_callbacks = _merge([g], callbacks=callbacks, layerwise=True)
    lw = merged._op_map[end_id]
    assert isinstance(lw, LayerwiseTransferOp) and merged.num_ops == 3
    hoisted = [op for op in merged._op_map.values() if op.transfer_type == T.DISK2H]
    assert len(hoisted) == 2 and all(op.op_id in lw.predecessors for op in hoisted)
    for op_id in [op.op_id for op in hoisted] + [lw.op_id]:
        op_callbacks[op_id]()
    assert sorted(fired) == ["main_disk2h", "main_h2d", "swa_disk2h", "swa_h2d"]


def test_non_layerwise_put_swa_callbacks_survive_merge():
    g, fired = TransferOpGraph(), []
    d2h = _op(g, T.D2H, [0], [10], swa=True)
    h2disk = _op(g, T.H2DISK, [10], [1], swa=True)
    g.add_dependency(h2disk.op_id, d2h.op_id)
    callbacks = {d2h.op_id: lambda: fired.append("d2h"),
                 h2disk.op_id: lambda: fired.append("h2disk")}
    merged, end_id, op_callbacks = _merge([g], [h2disk.op_id], callbacks)
    (m_d2h,), (m_h2disk,) = _find(merged, T.D2H, True), _find(merged, T.H2DISK, True)
    assert end_id == m_d2h.op_id
    op_callbacks[m_d2h.op_id]()
    op_callbacks[m_h2disk.op_id]()
    assert fired == ["d2h", "h2disk"]


@pytest.mark.parametrize("terminal", [T.H2D, T.D2H])
def test_full_and_swa_terminals_join_on_a_virtual_barrier(terminal):
    g, finished = TransferOpGraph(), []
    for swa in (False, True):
        finished.append(_op(g, terminal, swa=swa).op_id)
        if terminal == T.H2D:
            g.add_dependency(finished[-1], _op(g, T.DISK2H, swa=swa).op_id)
    g, end = add_virtual_op_for_multiple_finished_ops(g, finished, 0)
    merged, end_id, _ = _merge([g], [end])
    barrier = merged._op_map[end_id]
    assert barrier.transfer_type == T.VIRTUAL
    assert barrier.predecessors == {_find(merged, terminal, s)[0].op_id for s in (False, True)}


def test_batch_rejects_mixed_get_and_put():
    g = TransferOpGraph()
    h2d = _op(g, T.H2D)
    _op(g, T.D2H, [1], [20])
    with pytest.raises(ValueError, match="cannot mix GET and PUT"):
        _merge([g], [h2d.op_id])


def test_set_and_clear_gpu_blocks_leave_swa_ops_alone():
    g = TransferOpGraph()
    main_h2d = _op(g, T.H2D, [10, 11], [0, 0])
    swa_h2d = _op(g, T.H2D, [200], [42], swa=True)
    main_d2h = _op(g, T.D2H, [50, 51], [10, 11])
    swa_d2h = _op(g, T.D2H, [77], [200], swa=True)
    g.set_gpu_blocks(np.arange(100, 105, dtype=np.int64))
    assert main_h2d.dst_block_ids.tolist() == [100, 101]
    assert swa_h2d.dst_block_ids.tolist() == [42]
    g.clear_gpu_blocks()
    assert main_d2h.src_block_ids.size == 0 and main_d2h.dst_block_ids.size == 0
    assert swa_d2h.src_block_ids.tolist() == [77]


# c69d7ce: the SWA window is the trailing page(s); ops bind to the tail and consume in order.
@pytest.mark.parametrize("swa_types, swa_mapping, expected", [
    ([T.H2D], [900, 901, 902], [[901, 902]]),
    ([T.D2H], list(range(500, 517)), [[516]]),
    ([T.H2D, T.H2D], [900, 901], [[900], [901]]),
])
def test_set_gpu_blocks_binds_swa_to_the_mapping_tail(swa_types, swa_mapping, expected):
    g = TransferOpGraph()
    width = len(expected[0])
    ops = [_op(g, t, range(width), range(width), swa=True) for t in swa_types]
    g.set_gpu_blocks(np.array([], dtype=np.int64), np.array(swa_mapping, dtype=np.int64))
    got = [(op.dst_block_ids if op.transfer_type == T.H2D else op.src_block_ids).tolist()
           for op in ops]
    assert got == expected


def test_merge_ops_concatenates_ids_and_hashes_in_order():
    g = TransferOpGraph()
    ops = [_op(g, T.H2REMOTE, [0, 1], kv=["a0", "a1"]), _op(g, T.H2REMOTE, [2], kv=["b0"])]
    merged = _merge_ops(ops, T.H2REMOTE, TransferOpGraph(), [], {})
    assert merged.src_block_ids.tolist() == [0, 1, 2]
    assert list(merged.mooncake_store_block_hashes) == ["a0", "a1", "b0"]
    assert _merge_ops([_op(g, T.H2D)], T.H2D, g, [], {}).mooncake_store_block_hashes is None
    swa = [_op(g, T.H2REMOTE, [4], swa=True, swa_kv=["tx"]),
           _op(g, T.H2REMOTE, [9], swa=True, swa_kv=["ty"])]
    merged = _merge_swa_ops(swa, T.H2REMOTE, TransferOpGraph(), [], {})
    assert merged.is_swa and merged.mooncake_store_swa_block_hashes == ["tx", "ty"]
    local = _merge_swa_ops([_op(g, T.H2D, swa=True)], T.H2D, TransferOpGraph(), [], {})
    assert local.is_swa and local.mooncake_store_swa_block_hashes is None


@pytest.mark.parametrize("merge, specs, match", [
    (_merge_ops, [(T.H2REMOTE, False, ["a"], None), (T.H2REMOTE, False, None, None)],
     "cannot merge mooncake and non-mooncake"),
    (_merge_ops, [(T.H2D, True, None, None)], "must go through _merge_swa_ops"),
    (_merge_ops, [(T.H2REMOTE, False, None, ["x"])], "mooncake_store_swa_block_hashes"),
    (_merge_swa_ops, [(T.H2REMOTE, True, None, None)], "missing mooncake_store_swa_block_hashes"),
    (_merge_swa_ops, [(T.H2D, True, None, ["x"])], "only allowed on H2REMOTE / REMOTE2H"),
    (_merge_swa_ops, [(T.H2D, False, None, None)], "must have is_swa=True"),
    (_merge_swa_ops, [(T.H2REMOTE, True, ["k"], None)], "unexpected mooncake_store_block_hashes"),
])
def test_merge_rejects_inconsistent_lanes(merge, specs, match):
    g = TransferOpGraph()
    ops = [_op(g, t, swa=swa, kv=kv, swa_kv=skv, auto_hash=False) for t, swa, kv, skv in specs]
    with pytest.raises(ValueError, match=match):
        merge(ops, specs[0][0], g, [], {})


@pytest.mark.parametrize("before, after", [(T.REMOTE2H, T.H2D), (T.D2H, T.H2REMOTE)])
@pytest.mark.parametrize("swa", [False, True])
def test_mooncake_lane_dependency_edges(before, after, swa):
    g = TransferOpGraph()
    _op(g, before, swa=swa)
    _op(g, after, swa=swa)
    merged, _, _ = _merge([g])
    (first,), (second,) = _find(merged, before, swa), _find(merged, after, swa)
    assert first.op_id in second.predecessors


# 34ab141: a merged REMOTE2H result is split back per request, not broadcast.
def test_remote2h_completion_is_sliced_by_original_op_span():
    seen, graphs, callbacks = {}, [], {}
    for name, src in (("a", [0, 1]), ("b", [2, 3, 4])):
        g = TransferOpGraph()
        op = _op(g, T.REMOTE2H, src, src, kv=[f"{name}{i}" for i in src])
        graphs.append(g)
        callbacks[op.op_id] = CompletionAwareCallback(
            lambda done, n=name: seen.__setitem__(n, done.block_results))
    merged, _, op_callbacks = _merge(graphs, callbacks=callbacks)
    (r2h,) = _find(merged, T.REMOTE2H)
    op_callbacks[r2h.op_id](CompletedOp(graph_id=merged.graph_id, op_id=r2h.op_id, num_blocks=5,
                                        block_results=(True, False, True, True, True)))
    assert seen == {"a": (True, False), "b": (True, True, True)}


@pytest.mark.parametrize("specs, needs_sink", [
    ([(T.H2D, False)], False),
    ([(T.H2D, True)], False),
    ([(T.D2H, False)], False),
    ([(T.REMOTE2H, False)], False),
    ([(T.H2D, False), (T.H2D, True)], True),
    ([(T.D2H, False), (T.D2H, True)], True),
    ([(T.REMOTE2H, False), (T.REMOTE2H, True)], True),
    ([(T.H2DISK, False), (T.H2REMOTE, False)], True),
])
def test_batch_end_is_a_virtual_sink_only_for_multiple_leaves(specs, needs_sink):
    g = TransferOpGraph()
    for t, swa in specs:
        _op(g, t, swa=swa)
    merged, end_id, _ = _merge([g])
    leaves = {_find(merged, t, swa)[0].op_id for t, swa in specs}
    sinks = _find(merged, T.VIRTUAL)
    if needs_sink:
        assert [s.op_id for s in sinks] == [end_id] and leaves <= sinks[0].predecessors
    else:
        assert not sinks and leaves == {end_id}


@pytest.mark.parametrize("remote_swa", [None, False, True])
def test_layerwise_keeps_mooncake_remote2h_standalone(remote_swa):
    g = TransferOpGraph()
    if remote_swa is not None:
        _op(g, T.REMOTE2H, swa=remote_swa)
    _op(g, T.H2D, swa=bool(remote_swa))
    merged, end_id, _ = _merge([g], layerwise=True)
    (lw,) = _find(merged, T.LAYERWISE)
    assert end_id == lw.op_id and not _find(merged, T.VIRTUAL)
    if remote_swa is not None:
        (r2h,) = _find(merged, T.REMOTE2H, remote_swa)
        assert r2h.op_id in lw.predecessors
