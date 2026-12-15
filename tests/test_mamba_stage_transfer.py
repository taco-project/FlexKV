import numpy as np
import pytest
import torch
from types import SimpleNamespace
from unittest.mock import Mock

from flexkv.common.config import LayerGroupSpec
from flexkv.common.pool import PoolId
from flexkv.common.transfer import (
    TransferOp, TransferOpGraph, TransferType, WorkerKey,
    merge_to_batch_graph, remote_gpu_bindings,
)
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.worker import MooncakeStoreTransferWorker
from flexkv.transfer.worker_op import WorkerLayerwiseTransferOp
from flexkv.external.mooncake_store_keys import PoolKind

pytestmark = pytest.mark.unit


def ids(*values):
    return np.array(values, dtype=np.int64)


def make_graph(direction, full=0, state=0, rank=None):
    graph = TransferOpGraph()
    for pool, slot in ((PoolId.FULL_KV, full), (PoolId.MAMBA, state)):
        op = TransferOp(graph.graph_id, direction, ids(slot), ids(slot), pool_id=pool, target_pp_rank=rank)
        graph.add_transfer_op(op)
    return graph


def test_pp_stage_store_restore_preserves_independent_slots_and_pool_contents():
    # CPU memory emulates two stage-owned slices in each packed host block.
    engine = TransferEngine.__new__(TransferEngine)
    stage_keys = [WorkerKey(0, rank) for rank in range(2)]
    workers = {k: object() for k in stage_keys}
    engine._worker_map = engine._mamba_worker_map = {direction: workers for direction in
                                                     (TransferType.H2D, TransferType.D2H)}
    gpu = np.arange(64).reshape(2, 2, 16)
    original = gpu.copy()
    cpu = np.full((2, 2, 2), -1)

    def submit(replica, parent, worker, key):
        src, dst = replica.src_block_ids, replica.dst_block_ids
        pool = int(replica.pool_id == PoolId.MAMBA)
        if replica.transfer_type == TransferType.D2H:
            cpu[pool, key.pp_rank, dst] = gpu[pool, key.pp_rank, src]
        else:
            gpu[pool, key.pp_rank, dst] = cpu[pool, key.pp_rank, src]

    engine._submit_replica = submit
    store = make_graph(TransferType.D2H)
    store.set_gpu_blocks(ids(1), mamba_gpu_slots=ids(4), pp_gpu_blocks={0: ids(1), 1: ids(2)},
                         pp_mamba_gpu_slots={0: ids(4), 1: ids(7)})
    for op in store._op_map.values():
        engine._assign_op_to_worker(op)
    for rank, full_id, state_id in ((0, 9, 12), (1, 10, 13)):
        restore = make_graph(TransferType.H2D, rank=rank)
        restore.set_gpu_blocks(ids(full_id), mamba_gpu_slots=ids(state_id))
        for op in restore._op_map.values():
            engine._assign_op_to_worker(op)
    expected = original.copy()
    expected[0, 0, 9] = original[0, 0, 1]
    expected[0, 1, 10] = original[0, 1, 2]
    expected[1, 0, 12] = original[1, 0, 4]
    expected[1, 1, 13] = original[1, 1, 7]
    np.testing.assert_array_equal(gpu, expected)


def test_fused_state_mapping_and_batch_remote_operands():
    children = [make_graph(TransferType.H2D, state=3 + idx, rank=2) for idx in range(2)]
    ends = [max(g._op_map) for g in children]
    fused, sink, _ = merge_to_batch_graph(77, children, ends, {}, layerwise_transfer=True, counter_id=2)
    layerwise = fused._op_map[sink]
    assert layerwise.target_pp_rank == layerwise.counter_id == 2
    np.testing.assert_array_equal(layerwise.mamba_dst_block_ids_h2d, [3, 4])
    assert layerwise.swa_dst_block_ids_h2d.size == 0
    wire = WorkerLayerwiseTransferOp(layerwise)
    np.testing.assert_array_equal(wire.swa_dst_block_ids_h2d, [3, 4])
    bindings = remote_gpu_bindings(fused, [(11, children[0]), (12, children[1])])
    assert bindings[(sink, 'mamba_dst_block_ids_h2d')] == [
        (11, PoolId.MAMBA, slice(0, 1)), (12, PoolId.MAMBA, slice(0, 1))]
    batch, _, _ = merge_to_batch_graph(78, children, ends, {})
    bindings = remote_gpu_bindings(batch, [(11, children[0]), (12, children[1])])
    assert sorted((v[0][0], v[0][1]) for v in bindings.values()) == [
        (11, PoolId.FULL_KV), (11, PoolId.MAMBA), (12, PoolId.FULL_KV), (12, PoolId.MAMBA)]


def test_stage_host_offsets_account_for_dtype_compression_and_tp_order():
    full = [LayerGroupSpec(2, 1, 8, [0, 1], torch.float16),
            LayerGroupSpec(1, 1, 4, [1], torch.uint8, compress_ratio=2),
            LayerGroupSpec(1, 1, 32, [0], torch.bfloat16)]
    key = WorkerKey(0, 1)
    cfg = SimpleNamespace(layer_groups=full, has_pp_stage_layout=True, pp_stage_group_slice=lambda _: slice(2, 3))
    engine = TransferEngine.__new__(TransferEngine)
    engine.model_config = cfg
    from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType

    host = KVCacheLayout(KVCacheLayoutType.BLOCKFIRST, 3, 8, 4, 1, 8, kv_dim=1, layer_groups=full, tp_size=2)
    engine._cpu_handle = SimpleNamespace(kv_layout=host)
    engine._gpu_blocks_per_group = {key: [['a'], ['b']]}
    engine._gpu_layouts_per_group = {key: [['x'], ['y']]}
    kwargs = engine._get_multi_group_kwargs_tp(key)
    assert kwargs["stage_host_offset"] == 2 * 4 * 8 * 2 + 2 * 4
    assert kwargs["gpu_blocks_per_group"] == [['a', 'b']]
    assert kwargs["layer_groups"] == full[2:]
    # A shared indexer switches the physical layout to group-major packing.
    from dataclasses import replace

    shared = replace(full[1], tp_replicated=True)
    mixed = replace(host, _kv_shape=None, layer_groups=[full[0], shared, full[2]])
    engine._cpu_handle.kv_layout = mixed
    assert engine._get_multi_group_kwargs_tp(key)["stage_host_offset"] == 2 * 128 + 8
    assert mixed.group_region(full[0]) == (128, 256)
    assert mixed.group_region(shared) == (0, 8)
    assert mixed.get_block_stride() == 256 + 8 + 2 * 4 * 32 * 2


def test_mamba_mooncake_worker_uses_checkpoint_namespace_and_both_hash_words():
    worker = MooncakeStoreTransferWorker.__new__(MooncakeStoreTransferWorker)
    worker.pool_kind = PoolKind.MAMBA
    worker.pp_size = 4
    worker.pp_rank = 2
    worker.node_layer_start, worker.node_layer_end, worker.total_layers = 5, 8, 11
    worker.layout_version = "geometry"
    worker.block_size_bytes = 256
    worker._cpu_buffer = Mock()
    worker._cpu_buffer.data_ptr.return_value = 1000
    op = TransferOp(1, TransferType.H2REMOTE, ids(2), ids(0), pool_id=PoolId.MAMBA,
                    mooncake_store_block_hashes=np.array([[3, 7]], dtype=np.uint64))
    pointers, sizes, keys = worker._preprocess_kv(op)
    assert (pointers, sizes) == ([1512], [256])
    assert keys == ["00000000000000070000000000000003_FlexKV_mamba_lv_geometry_pp_rank_2_of_4"]


def test_layerwise_state_tables_address_each_stage_group_and_each_tp_shard():
    from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
    from flexkv.transfer.layerwise import LayerwiseTransferWorker

    group = LayerGroupSpec(1, 1, 4, [1], torch.float32)
    previous = LayerGroupSpec(2, 1, 4, [0, 2], torch.float16)
    common = dict(num_layer=3, num_block=4, tokens_per_block=1, num_head=1,
                  head_size=4, kv_dim=1, num_kv_heads=2)
    host = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, **common, layer_groups=[previous, group], tp_size=2)
    gpu = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, **common)
    worker = LayerwiseTransferWorker.__new__(LayerwiseTransferWorker)
    worker.dtype = torch.uint8
    worker.num_layers, worker.num_gpus, worker.kv_dim = 3, 2, 2
    worker._import_tensor_handles = list
    buffers = [[[torch.empty((4, 1, 4))], [torch.empty((4, 1, 4))]]]
    table = worker._compute_multi_group_tables(
        [group], buffers, [[gpu, gpu]], host, 2, host_offset=16, rank_sharded_state=True)
    assert table["group_cpu_offset_bytes"] == [16]
    assert table["group_cpu_block_strides"] == [64]
    assert table["group_cpu_tp_strides"] == [32]
    assert table["group_chunk_sizes"] == [16]
    assert table["layer_members"] == [[], [(0, 0)], []]
    buffers[0][1][0] = torch.empty((4, 1, 3))
    with pytest.raises(ValueError, match="geometry"):
        worker._compute_multi_group_tables(
            [group], buffers, [[gpu, gpu]], host, 2, host_offset=16, rank_sharded_state=True)


def test_draft_restore_precedes_layerwise_fence_and_preserves_kda_mapping():
    from flexkv.transfer.worker_op import WorkerTransferOp

    graph = make_graph(TransferType.H2D, full=1, state=3, rank=3)
    state = next(op for op in graph._op_map.values() if op.pool_id == PoolId.MAMBA)
    state.mamba_draft_range = (0, 0, 2)
    graph.set_gpu_blocks(ids(11), mamba_gpu_slots=ids(9), mamba_draft_gpu_blocks=ids(14, 6))
    batch, end, _ = merge_to_batch_graph(1, [graph], [state.op_id], {}, layerwise_transfer=True)
    first, = batch.take_ready_ops()
    draft = batch._op_map[first]
    assert draft.target_pp_rank == 3 and draft.pool_id == PoolId.MAMBA
    assert not draft.src_block_ids.size and not draft.dst_block_ids.size
    np.testing.assert_array_equal(WorkerTransferOp(draft).mamba_draft_pages, [[3, 0, 14], [3, 1, 6]])
    batch.mark_completed(first)
    assert batch.take_ready_ops() == [end]
    np.testing.assert_array_equal(batch._op_map[end].mamba_dst_block_ids_h2d, [9])
    np.testing.assert_array_equal(batch._op_map[end].dst_block_ids_h2d, [11])


def test_pp_draft_d2h_routes_only_to_last_stage_and_uses_tail_offset():
    graph = make_graph(TransferType.D2H, full=1, state=3)
    state = next(op for op in graph._op_map.values() if op.pool_id == PoolId.MAMBA)
    state.mamba_draft_range = (2, 0, 2)
    graph.set_gpu_blocks(ids(11), mamba_gpu_slots=ids(9), mamba_draft_gpu_blocks=ids(1, 5, 14, 6))
    engine = TransferEngine.__new__(TransferEngine)
    engine.model_config = SimpleNamespace(pp_size=4)
    engine.cache_config = SimpleNamespace(mamba=SimpleNamespace(draft_tail_pages=2))
    seen = {}
    engine._mamba_worker_map = {TransferType.D2H: {WorkerKey(0, i): object() for i in range(4)}}
    engine._submit_replica = lambda replica, parent, worker, key: seen.update({key.pp_rank: replica.mamba_draft_pages})
    engine._assign_op_to_worker(state)
    assert all(seen[i] is None for i in range(3))
    np.testing.assert_array_equal(seen[3], [[3, 0, 14], [3, 1, 6]])


def test_draft_worker_round_trip_and_zero_padding(monkeypatch):
    from flexkv.transfer.worker import tpGPUCPUTransferWorker, bind_draft_pages

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    worker = tpGPUCPUTransferWorker.__new__(tpGPUCPUTransferWorker)
    worker.use_ce_transfer_h2d = worker.use_ce_transfer_d2h = False
    worker.transfer_num_cta_h2d = worker.transfer_num_cta_d2h = 1
    worker.kv_shared_across_ranks_mode = "sharded"
    host = worker.cpu_tensor = torch.full((4, 48), 255, dtype=torch.uint8)
    gpu = torch.arange(3 * 16 * 8).reshape(3, 16, 8).to(torch.uint8)
    original = gpu.clone()

    def native(offset, lane):
        def copy(gpu_ids, cpu_ids, kv_stride, layer_stride, block_stride, tp_stride, cta, h2d, *args):
            if h2d:
                gpu[lane, gpu_ids] = host[cpu_ids, offset:offset + 8]
            else:
                host[cpu_ids, offset:offset + 8] = gpu[lane, gpu_ids]
        return SimpleNamespace(tp_group_transfer=copy)

    groups = worker.tp_group_transfer_groups = [
        dict(cpu_block_stride=48, cpu_offset_bytes=offset, chunk_size=8, num_layers=1,
             draft_capacity=16, draft_ordinal=(i - 1) // 2 if i else None, kv_dim=1,
             cpu_kv_stride=8, cpu_layer_stride=8, cpu_tp_stride=0, num_kv_heads=1,
             tp_thread_group=native(offset, 1 + (i - 1) % 2 if i else 0))
        for i, offset in enumerate([0, 16, 24, 32, 40])]
    pages = np.array([[3, 0, 14], [3, 1, 6], [2, 0, 1]], dtype=np.int64)
    worker._transfer_impl(torch.tensor([9, 7]), torch.tensor([3, 2]), TransferType.D2H,
                          mamba_draft_pages=pages)
    assert torch.equal(host[3, :8], original[0, 9])
    assert torch.all(host[2, 32:] == 0) and torch.all(host[:2] == 255)
    assert torch.all(host[:, 8:16] == 255)
    gpu.zero_()
    empty = torch.empty(0, dtype=torch.int64)
    pages[:, 2] = [2, 10, 4]
    worker._transfer_impl(empty, empty, TransferType.H2D, mamba_draft_pages=pages)
    assert not gpu[0].any()
    assert torch.equal(gpu[1:, [2, 10, 4]], original[1:, [14, 6, 1]])
    snapshot = host.clone()
    for bad in ([[2, 0, 16]], [[2, 2, 4]], [[4, 1, 2]], [[2, 0, 1], [2, 0, 4]]):
        with pytest.raises(ValueError):
            bind_draft_pages(np.array(bad), groups[1:], host, torch.tensor([2]))
        assert torch.equal(host, snapshot)


def test_pp_draft_only_child_drains_without_full_or_state_rows():
    from flexkv.cache.cache_engine import TransferPlanHandle
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = SimpleNamespace(pp_size=2)
    engine.cache_config = SimpleNamespace(tokens_per_block=2, mamba=SimpleNamespace(
        draft_ring=True, has_pp_stage_layout=False))
    engine.cache_engine = SimpleNamespace(slot_mapping_to_block_ids=lambda slots, stride: slots[::stride] // stride)
    submitted = []
    engine.transfer_handles = [SimpleNamespace(submit_batch=submitted.extend)]
    engine.graph_to_task = {}
    graph = TransferOpGraph()
    op = TransferOp(graph.graph_id, TransferType.H2D, ids(), ids(), pool_id=PoolId.MAMBA,
                    mamba_draft_only_slot=3, mamba_draft_range=(0, 0, 2))
    graph.add_transfer_op(op)
    done = Mock()
    parent = KVTask(11, TaskType.GET, op.op_id, False, TaskStatus.UNREADY, ids(1, 2, 3, 4),
                    ids(), np.zeros(4, dtype=bool), graph, np.zeros(4, dtype=bool),
                    TransferPlanHandle(done, Mock()), {})
    engine.tasks = {11: parent}
    child = engine.launch_pp_stage_load(11, 0, ids())
    assert not submitted and engine.tasks[child].is_completed()
    assert child not in engine.graph_to_task.values()
    done.assert_not_called()
    with pytest.raises(ValueError, match="distinct"):
        engine.launch_pp_stage_load(11, 1, ids(), mamba_draft_gpu_blocks=ids(5, 5))
    tail = engine.launch_pp_stage_load(11, 1, ids(), mamba_draft_gpu_blocks=ids(12, 5))
    transfer, = submitted[0]._op_map.values()
    np.testing.assert_array_equal(transfer.mamba_draft_pages, [[3, 0, 12], [3, 1, 5]])
    assert not transfer.src_block_ids.size and not transfer.dst_block_ids.size
    engine._mark_completed(tail)
    done.assert_called_once()


def test_pp_draft_report_is_immutable_and_rejects_conflicting_retry():
    from flexkv.kvtask import PPStageMappingCoordinator

    ready, abort = Mock(), Mock()
    coordinator = PPStageMappingCoordinator(2, ready, abort)
    pages = ids(9, 12)
    for tid in (41, 42):
        assert coordinator.report(tid, 1, ids(1), ids(2), mamba_draft_gpu_blocks=pages) == "pending"
    pages[0] = 3
    assert coordinator.report(41, 0, ids(7), ids(3)) == "launched"
    np.testing.assert_array_equal(ready.call_args.args[3], [9, 12])
    assert coordinator.report(42, 1, ids(1), ids(2), mamba_draft_gpu_blocks=pages) == "aborted"
    ready.assert_called_once()
    abort.assert_called_once()
