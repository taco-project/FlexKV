"""Real GPU transfer with an unregistered SharedOpPool.

IPC transport is bypassed by lending this process's GPU tensors directly;
worker initialization, CPU registration, per-op pinned IDs and native H2D run.
"""
import numpy as np
import pytest
import torch

from flexkv.common.config import LayerGroupSpec
from test_layerwise_multi_group_swa import (
    _make_gpu_layout, _make_multi_group_cpu_layout, _make_group_gpu_tensors,
    _compute_multi_group_strides, _seed_main_cpu_layer,
)
from flexkv.common.transfer import LayerwiseTransferOp
from flexkv.transfer.layerwise import LayerwiseTransferWorker
from flexkv.transfer.worker_op import WorkerLayerwiseTransferOp


class LocalTensorWorker(LayerwiseTransferWorker):
    def _import_tensor_handles(self, tensors):
        self._cuda_device_ids.update(t.device.index for t in tensors)
        return list(tensors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("use_ce", [False, True])
def test_layerwise_pins_owned_ids_without_registering_shared_op_pool(use_ce):
    layers, blocks, tpb, head = 4, 8, 16, 32
    torch.cuda.set_device(0)
    groups = [LayerGroupSpec(num_layers=layers, num_kv_heads=1, head_size=h,
                             layer_indices=list(range(layers)), dtype=torch.uint8)
              for h in (head, head // 2)]
    cpu_layout = _make_multi_group_cpu_layout(groups, layers, blocks, tpb)
    layouts = [_make_gpu_layout(g, blocks, tpb) for g in groups]
    strides = _compute_multi_group_strides(groups, cpu_layout, layouts)
    cpu = torch.zeros((blocks, cpu_layout.get_block_stride()), dtype=torch.uint8)
    gpu = [_make_group_gpu_tensors(g, blocks, tpb, torch.device("cuda:0"))
           for g in groups]
    # Poison the shared IDs: the operation below must only use its own arrays.
    shared = torch.full((4, 512), -999, dtype=torch.int64).share_memory_()
    worker = LocalTensorWorker(
        worker_id=0, transfer_conn=None, finished_ops_queue=None,
        op_buffer_tensor=shared, gpu_blocks=[[t for tensors in gpu for t in tensors]], cpu_blocks=cpu,
        ssd_files={}, gpu_kv_layouts=[layouts[0]], cpu_kv_layout=cpu_layout,
        ssd_kv_layout=cpu_layout, dtype=torch.uint8, tp_group_size=1,
        layerwise_eventfd_socket="", num_blocks_per_file=0,
        use_ce_transfer_h2d=use_ce, enable_eventfd=False,
        layer_groups=groups, gpu_blocks_per_group=[[tensors] for tensors in gpu],
        gpu_layouts_per_group=[[layout] for layout in layouts],
    )
    try:
        assert not worker._op_buffer_pinned
        assert all(t is not shared for t, _ in worker._host_registered)
        for trial, (src, dst) in enumerate([(2, 5), (3, 6), (1, 4)]):
            expected = {}
            for gi, tensors in enumerate(gpu):
                for layer in range(layers):
                    expected[gi, layer] = _seed_main_cpu_layer(
                        cpu, src, layer, gi, layer, strides, groups, tpb)
                    tensors[layer].zero_()
            torch.cuda.synchronize()
            empty = np.empty(0, dtype=np.int64)
            op = WorkerLayerwiseTransferOp(LayerwiseTransferOp(
                graph_id=trial, src_block_ids_h2d=np.array([src], dtype=np.int64),
                dst_block_ids_h2d=np.array([dst], dtype=np.int64),
                src_block_ids_disk2h=empty, dst_block_ids_disk2h=empty,
            ))
            assert worker.launch_transfer(op)
            torch.cuda.synchronize()
            for gi, tensors in enumerate(gpu):
                for layer in range(layers):
                    assert torch.equal(tensors[layer][dst].cpu(), expected[gi, layer])
                    assert torch.count_nonzero(tensors[layer][0]).item() == 0
    finally:
        worker.shutdown()
