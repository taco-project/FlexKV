"""TensorSharedHandle: how framework KV tensors reach FlexKV's processes.

Every export path is checked the same way: a spawned importer (its own CUDA
context, as in KVManager) must see the exporter's bytes and the exporter must
see the importer's write -- one shared allocation, not a copy.
"""
import ctypes
import multiprocessing as mp

import pytest
import torch

from _support.env import requires_cuda
from flexkv.common import memory_handle as mh
from flexkv.common.memory_handle import TensorSharedHandle

pytestmark = requires_cuda()

SENTINEL = 0x5A


def _importer(conn):
    try:
        handle, device, shape, dtype = conn.recv()
        tensor = handle.get_tensor()
        assert (tensor.device.index, tuple(tensor.shape), tensor.dtype) == (device, shape, dtype)
        seen = tensor.view(torch.uint8).flatten().tolist()
        tensor.view(torch.uint8).fill_(SENTINEL)
        torch.cuda.synchronize()
        conn.send(seen)
    except Exception as e:
        conn.send(repr(e))
        raise


def _share(handle, tensor):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_importer, args=(child,), daemon=True)
    proc.start()
    expected = tensor.view(torch.uint8).flatten().tolist()
    parent.send((handle, tensor.device.index, tuple(tensor.shape), tensor.dtype))
    assert parent.poll(60), "importer did not answer"
    seen = parent.recv()
    proc.join(30)
    assert seen == expected, seen
    torch.cuda.synchronize()
    assert bool((tensor.view(torch.uint8) == SENTINEL).all()), "importer write not visible"


def _tensor(dtype=torch.float32):
    return torch.arange(200, dtype=torch.float32).reshape(10, 20).to(dtype).cuda(0)


@pytest.mark.parametrize("how", [
    "torch_ipc", "direct_ipc", "from_bytes", "fp8_from_bytes",
    pytest.param("direct_ipc_suballocated", marks=pytest.mark.xfail(strict=True, reason=(
        "memory_handle._init_from_tensor: direct CUDA IPC exports the handle of the "
        "whole allocation but records offset=0, so a tensor that does not start "
        "its allocation is imported at the wrong address")))])
def test_handle_shares_memory_across_processes(how):
    torch.cuda.empty_cache()  # each tensor starts its own allocation
    tensor = _tensor(torch.float8_e4m3fn if how.startswith("fp8") else torch.float32)
    if how == "direct_ipc_suballocated":
        tensor = torch.cat([torch.zeros(1024, device="cuda:0"), tensor.flatten()])[1024:]
        tensor = tensor.view(10, 20)
    if how == "torch_ipc":
        handle = TensorSharedHandle(tensor, device_id=0)
        assert handle.handle_type == "torch_reduce" and handle.rebuild_func is not None
    else:
        handle = TensorSharedHandle(tensor, device_id=0, force_direct_ipc=True)
        assert handle.use_direct_ipc and len(handle.ipc_handle) == 64
        if how.endswith("from_bytes"):  # what crosses ZMQ: bytes + metadata
            handle = TensorSharedHandle(handle.ipc_handle, device_id=0,
                                        tensor_shape=(10, 20),
                                        tensor_dtype="fp8" if how.startswith("fp8")
                                        else torch.float32)
        assert handle.rebuild_func is None and handle.tensor_numel == 200
    _share(handle, tensor)


@pytest.mark.parametrize("name,dtype", [
    ("float32", torch.float32), ("fp32", torch.float32), ("float", torch.float32),
    ("float16", torch.float16), ("fp16", torch.float16), ("half", torch.float16),
    ("bfloat16", torch.bfloat16), ("bf16", torch.bfloat16), ("int8", torch.int8),
    ("uint8", torch.uint8), ("int32", torch.int32), ("int64", torch.int64),
    ("bool", torch.bool), ("float8", torch.float8_e4m3fn), ("fp8", torch.float8_e4m3fn),
    ("e4m3", torch.float8_e4m3fn)])
def test_dtype_names_from_the_wire(name, dtype):
    src = TensorSharedHandle(torch.zeros(10, dtype=dtype, device="cuda:0"), device_id=0,
                             force_direct_ipc=True)
    handle = TensorSharedHandle(src.ipc_handle, device_id=0, tensor_shape=(10,),
                                tensor_dtype=name)
    assert handle.tensor_dtype == dtype


@pytest.mark.parametrize("data,kw,match", [
    ("ipc", dict(device_id=-1), "device_id must be provided"),
    ("ipc", dict(tensor_shape=None), "tensor_shape is required"),
    ("ipc", dict(tensor_dtype=None), "tensor_dtype is required"),
    (None, {}, "Unsupported data type"),
    ("not a tensor or bytes", {}, "Unsupported data type"),
    ("cpu", {}, "Only support CUDA tensor sharing"),
])
def test_invalid_arguments(data, kw, match):
    if data == "ipc":
        data = TensorSharedHandle(_tensor(), device_id=0, force_direct_ipc=True).ipc_handle
        kw = dict(dict(device_id=0, tensor_shape=(10, 20), tensor_dtype=torch.float32), **kw)
    elif data == "cpu":
        data = torch.zeros(4)
    with pytest.raises(ValueError, match=match):
        TensorSharedHandle(data, **kw)


# ---- CUDA VMM (vLLM sleep mode: cuMemCreate + cuMemMap, no legacy IPC) ----

def _check(res):
    if res != mh.CUDA_SUCCESS:
        raise RuntimeError(f"driver call returned CUresult={res}")


def _vmm_alloc(size, handle_type):
    """A raw VMM range on device 0; returns (va, aligned size, allocation)."""
    cuda = mh.libcuda
    prop = mh.CUmemAllocationProp()
    prop.type = mh.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = mh.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = 0
    prop.requestedHandleTypes = handle_type
    gran = ctypes.c_size_t()
    _check(cuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop),
                                              ctypes.c_int(0)))
    size = -(-size // gran.value) * gran.value
    alloc, va = ctypes.c_void_p(), ctypes.c_ulonglong(0)
    _check(cuda.cuMemCreate(ctypes.byref(alloc), ctypes.c_size_t(size), ctypes.byref(prop),
                            ctypes.c_ulonglong(0)))
    _check(cuda.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(size),
                                    ctypes.c_size_t(gran.value), ctypes.c_ulonglong(0),
                                    ctypes.c_ulonglong(0)))
    _check(cuda.cuMemMap(va, ctypes.c_size_t(size), ctypes.c_ulonglong(0), alloc,
                         ctypes.c_ulonglong(0)))
    access = mh.CUmemAccessDesc()
    access.location.type = mh.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = 0
    access.flags = mh.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _check(cuda.cuMemSetAccess(va, ctypes.c_size_t(size), ctypes.byref(access),
                               ctypes.c_size_t(1)))
    return va.value, size, alloc


def _vmm_free(va, size, alloc):
    mh.libcuda.cuMemUnmap(ctypes.c_ulonglong(va), ctypes.c_size_t(size))
    mh.libcuda.cuMemAddressFree(ctypes.c_ulonglong(va), ctypes.c_size_t(size))
    mh.libcuda.cuMemRelease(alloc)


requires_libcuda = pytest.mark.skipif(mh.libcuda is None, reason="needs libcuda")


@requires_libcuda
def test_vmm_pointer_detection():
    assert not mh._is_vmm_pointer(torch.zeros(1024, dtype=torch.uint8, device="cuda:0")
                                  .data_ptr())
    va, size, alloc = _vmm_alloc(2 << 20, 0)
    try:
        assert mh._is_vmm_pointer(va)
    finally:
        _vmm_free(va, size, alloc)


@requires_libcuda
@pytest.mark.parametrize("handle_type,name", [
    (mh.CU_MEM_HANDLE_TYPE_FABRIC, "vmm_fabric"),
    (mh.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, "vmm_posix_fd")])
def test_vmm_tensor_shares_memory_across_processes(handle_type, name):
    try:
        va, size, alloc = _vmm_alloc(2 << 20, handle_type)
    except RuntimeError as e:
        # Fabric needs IMEX; without it cuMemCreate is NOT_PERMITTED (800) or
        # NOT_SUPPORTED (801) rather than the attribute query saying so.
        if handle_type == mh.CU_MEM_HANDLE_TYPE_FABRIC and ("=800" in str(e)
                                                           or "=801" in str(e)):
            pytest.skip(f"fabric handles unavailable here: {e}")
        raise
    try:
        tensor = TensorSharedHandle._create_tensor_from_cuda_ptr(
            va, shape=(size,), dtype=torch.uint8, device=torch.device("cuda:0"))
        tensor.copy_(torch.arange(size, device="cuda:0") % 251)
        handle = TensorSharedHandle(tensor)
        assert handle.handle_type == name
        assert handle.vmm_allocation_size == size and handle.offset == 0
        # Across the wire it is bytes plus the metadata to remap them.
        wire = TensorSharedHandle(handle.ipc_handle, device_id=0, tensor_shape=(size,),
                                  tensor_dtype="uint8", offset=0, handle_type=name,
                                  vmm_allocation_size=size,
                                  vmm_granularity=handle.vmm_granularity)
        _share_prefix(wire, tensor)
        # Only a POSIX FD export holds an exporter-side resource to close.
        assert handle.release_exported_vmm_handle() == (name == "vmm_posix_fd")
        assert handle.release_exported_vmm_handle() is False
    finally:
        _vmm_free(va, size, alloc)


def _share_prefix(handle, tensor):
    """``_share`` for a large buffer: compare a prefix, not the whole range."""
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_vmm_importer, args=(child,), daemon=True)
    proc.start()
    expected = tensor[:4096].tolist()
    parent.send(handle)
    assert parent.poll(60), "importer did not answer"
    seen = parent.recv()
    proc.join(30)
    assert seen == expected, seen
    torch.cuda.synchronize()
    assert bool((tensor == SENTINEL).all()), "importer write not visible"


def _vmm_importer(conn):
    try:
        tensor = conn.recv().get_tensor()
        seen = tensor[:4096].tolist()
        tensor.fill_(SENTINEL)
        torch.cuda.synchronize()
        assert mh.release_vmm_tensor(tensor) is True
        assert mh.release_vmm_tensor(tensor) is False
        conn.send(seen)
    except Exception as e:
        conn.send(repr(e))
        raise
