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
    engine._cpu_handle = SimpleNamespace(kv_layout=SimpleNamespace(layer_groups=full, kv_dim=1, tokens_per_block=4))
    engine._gpu_blocks_per_group = {key: [['a'], ['b']]}
    engine._gpu_layouts_per_group = {key: [['x'], ['y']]}
    kwargs = engine._get_multi_group_kwargs_tp(key)
    assert kwargs["stage_host_offset"] == 2 * 4 * 8 * 2 + 2 * 4
    assert kwargs["gpu_blocks_per_group"] == [['a', 'b']]
    assert kwargs["layer_groups"] == full[2:]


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
