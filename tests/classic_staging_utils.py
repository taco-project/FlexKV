"""Real classic workers; bypass IPC transport by lending local GPU tensors."""
import importlib.util
import os
import types
import numpy as np
import torch
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferType
if os.getenv('FLEXKV_CLASSIC_WORKER_SOURCE'):
    spec = importlib.util.spec_from_file_location('classic_candidate', os.environ['FLEXKV_CLASSIC_WORKER_SOURCE'])
    worker_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_module)
else:
    from flexkv.transfer import worker as worker_module

class LocalSingle(worker_module.GPUCPUTransferWorker):
    def _import_tensor_handles(self, tensors):
        self._cuda_device_ids.update(t.device.index for t in tensors)
        return list(tensors)

class LocalTP(worker_module.tpGPUCPUTransferWorker):
    def _import_tensor_handles(self, tensors):
        self._cuda_device_ids.update(t.device.index for t in tensors)
        return list(tensors)

def make_fixture(kind='single', ngpu=1, layers=4, blocks=32, tpb=16,
                 head=32, use_ce=False, stage=None, op_mib=1,
                 layout_type=KVCacheLayoutType.LAYERFIRST):
    torch.cuda.set_device(0)
    layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
        num_layer=layers, num_block=blocks, tokens_per_block=tpb,
        num_head=1, head_size=head, kv_dim=1, num_kv_heads=1)
    cpu_layout = KVCacheLayout(type=layout_type, num_layer=layers,
        num_block=blocks, tokens_per_block=tpb, num_head=1,
        head_size=head, kv_dim=1, num_kv_heads=1)
    cpu = torch.zeros(tuple(cpu_layout.kv_shape), dtype=torch.uint8).share_memory_()
    gpu = [[torch.zeros(tuple(layout.kv_shape[1:]), dtype=torch.uint8,
             device='cuda:%d'%d) for _ in range(layers)] for d in range(ngpu)]
    # Preserve production-sized shared storage while touching only active rows.
    pitch = max(512, ((blocks+511)//512)*512)
    rows = max(2, int(op_mib*1024**2)//(pitch*8))
    shared = torch.empty((rows,pitch),dtype=torch.int64).share_memory_()
    cls = LocalSingle if kind=='single' else LocalTP
    if stage is not None:
        cls._stage_shared_block_ids = stage
    args=dict(worker_id=0,transfer_conn=None,finished_ops_queue=None,
        op_buffer_tensor=shared,cpu_blocks=cpu,cpu_kv_layout=cpu_layout,
        dtype=torch.uint8,use_ce_transfer_h2d=use_ce,use_ce_transfer_d2h=use_ce)
    if kind=='single':args.update(gpu_blocks=gpu[0],gpu_kv_layout=layout,gpu_device_id=0)
    else:args.update(gpu_blocks=gpu,gpu_kv_layouts=[layout]*ngpu,tp_group_size=ngpu)
    worker=cls(**args)
    # Performance logs do not include preparation; callers time launch_transfer.
    worker._log_transfer_performance=lambda *args,**kwargs:None
    return worker,cpu,gpu,shared

def make_op(shared,src,dst,direction=TransferType.H2D,slots=(0,1)):
    src=np.asarray(src,dtype=np.int64);dst=np.asarray(dst,dtype=np.int64)
    assert len(src)==len(dst)
    for slot,ids in zip(slots,(src,dst)):
        if slot>=0:shared[slot,:len(ids)]=torch.from_numpy(ids)
    return types.SimpleNamespace(src_slot_id=slots[0],dst_slot_id=slots[1],
        valid_block_num=len(src),src_block_ids=src,dst_block_ids=dst,
        transfer_type=direction,transfer_op_id=1,transfer_graph_id=1)
