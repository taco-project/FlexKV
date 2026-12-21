"""HugePage host buffers: memfd-backed allocation, worker sharing, fallback."""
import errno
import os

import pytest
import torch

from flexkv.common.config import CacheConfig, ModelConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.storage import allocator
from flexkv.storage.allocator import (DEFAULT_HUGE_PAGE_SIZE as PAGE, HugePageAllocator,
                                      HugePageTensorHandle, alloc_hugepage_tensor,
                                      free_hugepage_tensor, get_worker_hugepage_handle,
                                      materialize_worker_tensor)
from flexkv.storage.storage_engine import StorageEngine


def _alloc(numel, shareable=False):
    try:
        return alloc_hugepage_tensor(numel, torch.bfloat16, PAGE, shareable=shareable)
    except Exception as e:  # no hugepages reserved on this host
        pytest.skip(f"hugepage allocation failed: {e}")


def _fail_memfd(*args, **kwargs):
    raise RuntimeError("HugePage: memfd_create(MFD_HUGETLB) failed: injected")


def test_alloc_and_free():
    tensor = _alloc(8 << 20)
    addr = tensor.data_ptr()
    assert tensor.numel() == 8 << 20 and tensor.device.type == "cpu"
    assert addr % PAGE == 0 and addr in allocator._live_hugepage_mappings
    tensor.view(torch.int16).fill_(0x5A5A)
    assert int(tensor.view(torch.int16)[-1]) == 0x5A5A
    free_hugepage_tensor(tensor)
    assert addr not in allocator._live_hugepage_mappings


@pytest.mark.parametrize("numel,page", [(0, PAGE), (1, PAGE + 1)])
def test_invalid_args(numel, page):
    with pytest.raises(ValueError):
        alloc_hugepage_tensor(numel, torch.float32, page_size_bytes=page)


def test_memfd_failure_is_reported(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError(errno.EINVAL, "Invalid argument")
    monkeypatch.setattr(allocator.os, "memfd_create", refuse)
    with pytest.raises(RuntimeError, match="memfd_create"):
        alloc_hugepage_tensor(1024, torch.float32, page_size_bytes=PAGE, shareable=True)


def test_worker_handle_maps_the_same_pages_and_leaves_no_file():
    """d4a37da: the shareable pool is an anonymous memfd -- no hugetlbfs file
    left behind -- and freeing it closes the owner fd workers reopen."""
    dirs = [d for d in ("/dev/hugepages", "/mnt/hugepages") if os.path.isdir(d)]
    before = {d: set(os.listdir(d)) for d in dirs}
    tensor = _alloc(1 << 20, shareable=True)
    handle = get_worker_hugepage_handle(tensor, tensor.numel(), tensor.dtype)
    assert isinstance(handle, HugePageTensorHandle)
    assert handle.path.startswith(f"/proc/{os.getpid()}/fd/")
    assert os.readlink(handle.path).startswith("/memfd:flexkv_hugepage")
    assert {d: set(os.listdir(d)) for d in dirs} == before
    rebuilt = materialize_worker_tensor(handle)
    rebuilt.view(torch.int16)[0] = 0x1234
    assert int(tensor.view(torch.int16)[0]) == 0x1234
    free_hugepage_tensor(rebuilt)
    owner_fd = int(handle.path.rsplit("/", 1)[1])
    free_hugepage_tensor(tensor)
    with pytest.raises(OSError):
        os.fstat(owner_fd)


def test_allocator_falls_back_to_regular_memory(monkeypatch):
    layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=2, num_block=64,
                           tokens_per_block=16, num_head=8, head_size=128, kv_dim=2,
                           num_kv_heads=8)
    monkeypatch.setattr(allocator, "_create_hugepage_memfd", _fail_memfd)
    handle = HugePageAllocator.allocate(layout=layout, dtype=torch.bfloat16,
                                        page_size_bytes=PAGE)
    tensor = handle.get_tensor()
    assert tensor.numel() == layout.get_total_elements()
    assert tensor.data_ptr() not in allocator._live_hugepage_mappings
    HugePageAllocator.free(handle)


@pytest.mark.parametrize("memfd_fails", [False, True])
def test_storage_engine_cpu_cache(monkeypatch, memfd_fails):
    if memfd_fails:
        monkeypatch.setattr(allocator, "_create_hugepage_memfd", _fail_memfd)
    model_config = ModelConfig(num_layers=1, num_kv_heads=1, head_size=128, kv_dim=2,
                               dtype=torch.bfloat16)
    cache_config = CacheConfig(enable_cpu=True, enable_ssd=False, num_cpu_blocks=8,
                               tokens_per_block=16, use_hugepage_cpu_buffer=True,
                               hugepage_size_bytes=PAGE)
    handle = StorageEngine(model_config, cache_config, 1).get_storage_handle(DeviceType.CPU)
    try:
        on_hugepages = handle.get_tensor().data_ptr() in allocator._live_hugepage_mappings
        if memfd_fails:
            assert not on_hugepages
        elif not on_hugepages:
            pytest.skip("no hugepages reserved on this host")
        else:
            assert isinstance(handle.get_worker_tensor(), HugePageTensorHandle)
    finally:
        HugePageAllocator.free(handle)
