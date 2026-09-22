"""Opt-in experimental layer-sharded L2 rectangles; unsupported ops use v4.

The existing worker owns registrations, IPC tensors, block IDs and request
lifetimes. This synchronous replacement returns only after every accepted HSA
copy has drained, but publishes each layer while later copies are in flight.
"""
import ctypes as C
import json
import os
from pathlib import Path
import time
import weakref

class Rect(C.Structure):
    _fields_ = [(x,C.c_uint64) for x in ('dst','src','dpitch','spitch','width','height')] + [('rank',C.c_int),('layer',C.c_int)]

def _reject(worker, reason, context):
    config=context.get('config')
    worker._task_hsa_reject={'reason':reason,
        'segments':len(context['segments']) if 'segments' in context else None,
        'segment_threshold':getattr(config,'ce_segment_threshold',None)}
    return False

class Engine:
    def __init__(self, devices):
        self.lib=C.CDLL(str(Path(__file__).with_name('libhsa_layerwise.so')))
        self.lib.layer_hsa_create.argtypes=[C.POINTER(C.c_int),C.c_int]
        self.lib.layer_hsa_create.restype=C.c_void_p
        self.lib.layer_hsa_destroy.argtypes=[C.c_void_p]
        self.lib.layer_hsa_run.argtypes=[C.c_void_p,C.POINTER(Rect),C.c_int,
            C.POINTER(C.c_int),C.c_int,C.c_int,C.POINTER(C.c_uint64),C.c_int]
        self.ptr=self.lib.layer_hsa_create((C.c_int*len(devices))(*devices),len(devices))
        if not self.ptr: raise RuntimeError('HSA layerwise agent initialization failed')
        self.finalizer=weakref.finalize(self,self.lib.layer_hsa_destroy,self.ptr)

def run(worker,src,dst,disk_src=None,disk_dst=None,counter_id=0,fail_index=-1,**kwargs):
    import torch
    from flexkv.transfer.host_buffer import _registered_chunk_bytes
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV as config
    if not (torch.version.hip and worker.has_multi_group and not worker.has_swa
            and not worker.enable_ssd and worker.use_ce_transfer_h2d
            and worker.kv_shared_across_ranks_mode=='layer_sharded'
            and worker.kv_dim==1 and worker.num_kv_heads==1
            and config.enable_ce_memcpy2d and config.ce_path_opt): return _reject(worker, "guard_line_37", locals())
    if any(v is not None and v.numel() for v in (disk_src,disk_dst,*kwargs.values())
           if hasattr(v,'numel') or v is None): return _reject(worker, "guard_line_39", locals())
    if not hasattr(worker,'_task_hsa_tables'): return _reject(worker, "guard_line_40", locals())
    if src.dtype!=torch.int64 or dst.dtype!=torch.int64 or src.device.type!='cpu' or dst.device.type!='cpu': return _reject(worker, "guard_line_41", locals())
    if src.ndim!=1 or dst.ndim!=1 or src.numel()!=dst.numel() or not src.numel(): return _reject(worker, "guard_line_42", locals())
    start=time.monotonic_ns()
    s,d=src.tolist(),dst.tolist()
    if min(s)<0 or min(d)<0 or len(set(d))!=len(d): return _reject(worker, "guard_line_45", locals())
    segments=[]; first=0
    for i in range(1,len(s)):
        if s[i]!=s[i-1]+1 or d[i]!=d[i-1]+1:
            segments.append((first,i-first)); first=i
    segments.append((first,len(s)-first))
    if len(segments)>config.ce_segment_threshold: return _reject(worker, "guard_line_51", locals())
    t=worker._task_hsa_tables; ranks=worker.num_gpus; layers=worker.num_layers
    fds=worker._task_hsa_fds.reshape(-1,ranks,layers)
    if not 0<=counter_id<fds.shape[0]: return _reject(worker, "guard_line_54", locals())
    base=worker.cpu_blocks.data_ptr(); total=worker.cpu_blocks.numel()*worker.cpu_blocks.element_size()
    reg=_registered_chunk_bytes.get(base)
    if reg is None: return _reject(worker, "guard_line_57", locals())
    reg=reg or total
    rects=[]
    for layer,members in enumerate(t['layer_members']):
        for gi,li in members:
            tensors=t['gpu_blocks_per_group_tensors'][gi]
            owners=[rank for rank in range(ranks) if len(tensors[rank])>li and tensors[rank][li].numel()]
            if len(owners)!=1: return _reject(worker, "guard_line_64", locals())
            rank=owners[0]; tensor=tensors[rank][li]
            if not tensor.is_contiguous(): return _reject(worker, "guard_line_66", locals())
            width=t['group_gpu_chunk_sizes'][gi*ranks+rank]
            pitch=t['group_gpu_block_strides'][gi*ranks+rank]
            stride=t['group_cpu_block_strides'][gi]
            offset=t['group_cpu_offset_bytes'][gi]+li*t['group_h2d_cpu_layer_strides'][gi]
            if width!=pitch or width<=0 or width>stride or width>2**32-1: return _reject(worker, "guard_line_71", locals())
            if (max(d)+1)*pitch>tensor.numel()*tensor.element_size(): return _reject(worker, "guard_line_72", locals())
            for first,count in segments:
                done=0
                while done<count:
                    idx=first+done; off=offset+s[idx]*stride
                    if off<0 or off+width>total: return _reject(worker, "guard_line_77", locals())
                    avail=min(reg-off%reg,total-off)
                    if avail<width: return _reject(worker, "guard_line_79", locals())
                    height=min(count-done,(avail-width)//stride+1)
                    rects.append(Rect(tensor.data_ptr()+d[idx]*pitch,base+off,pitch,stride,width,height,rank,layer))
                    done+=height
    if not rects: return _reject(worker, "guard_line_83", locals())
    if not hasattr(worker,'_task_hsa_engine'):
        devices=[next(x.device.index for x in row if x.numel()) for row in worker.gpu_blocks]
        worker._task_hsa_engine=Engine(devices)
    engine=worker._task_hsa_engine
    array=(Rect*len(rects))(*rects)
    fd_array=(C.c_int*(ranks*layers))(*fds[counter_id].reshape(-1).tolist())
    ready=(C.c_uint64*layers)()
    dispatch=time.monotonic_ns()
    status=engine.lib.layer_hsa_run(engine.ptr,array,len(rects),fd_array,ranks,layers,ready,fail_index)
    end=time.monotonic_ns()
    record={'pid':os.getpid(),'op_index':worker._task_op_index,'path':'hsa_layerwise','blocks':len(s),'segments':len(segments),'rectangles':len(rects),
            'bytes':sum(r.width*r.height for r in rects),'counter_id':counter_id,
            'start_ns':start,'dispatch_ns':dispatch,'end_ns':end,'ready_ns':list(ready),'status':status}
    worker._task_hsa_last=record
    log=os.getenv('TASK_HSA_LAYERWISE_LOG')
    if log:
        with open(log,'a') as f: f.write(json.dumps(record)+'\n')
    if status: raise RuntimeError(f'HSA layerwise operation failed after draining accepted copies: {status}')
    return True

def install():
    from flexkv.transfer.layerwise import LayerwiseTransferWorker as cls
    if getattr(cls,'_task_hsa_installed',False): return
    original_init=cls._init_multi_group
    original_tables=cls._compute_multi_group_tables
    original_transfer=cls._transfer_impl
    def tables(self,*args,**kwargs):
        result=original_tables(self,*args,**kwargs)
        self._task_hsa_tables=result
        return result
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self._task_hsa_fds=kwargs['layer_eventfds_tensor'].clone()
    def transfer(self,*args,**kwargs):
        self._task_op_index=getattr(self,'_task_op_index',0)+1
        begin=time.monotonic_ns()
        actual=os.getenv('TASK_HSA_ACTUAL','0')=='1'
        if actual and run(self,*args,**kwargs): return
        selected='v4_fallback' if actual else 'v4_selected'
        call=time.monotonic_ns()
        result=original_transfer(self,*args,**kwargs)
        record={'pid':os.getpid(),'op_index':self._task_op_index,'path':selected,
                'blocks':int(args[0].numel()),'counter_id':kwargs.get('counter_id',0),
                'start_ns':begin,'copy_call_ns':call,'end_ns':time.monotonic_ns(),'status':0}
        if actual:record['rejection']=self._task_hsa_reject
        log=os.getenv('TASK_HSA_LAYERWISE_LOG')
        if log:
            with open(log,'a') as f:f.write(json.dumps(record)+'\n')
        return result
    cls._compute_multi_group_tables=tables
    cls._init_multi_group=init
    cls._transfer_impl=transfer
    cls._task_hsa_installed=True
