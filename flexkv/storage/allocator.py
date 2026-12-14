import ctypes
import fcntl
import math
import mmap
import os
import weakref
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Tuple, List, Union, Dict, Any, Optional
try:
    from flexkv.c_ext import Pcfs
except ImportError:
    Pcfs = None

import numpy as np
import torch

from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import StorageHandle, AccessHandleType, KVCacheLayout, KVCacheLayoutType
from flexkv.common.debug import flexkv_logger
from flexkv.common import numa as flexkv_numa
import contextlib


def _numa_block_bytes(layout: KVCacheLayout, dtype: torch.dtype) -> int:
    """Bytes of one contiguous KV block, or 1 when blocks are not contiguous
    (only BLOCKFIRST keeps a whole block in one address range).

    Same derivation as the remote worker's ``HostSide.block_stride``, which
    the Mooncake backend plans its MRs with, so both split the pool at the
    same boundaries. Multi-group layouts already express the stride in bytes.
    """
    if layout.type != KVCacheLayoutType.BLOCKFIRST or layout.num_block <= 0:
        return 1
    stride = int(layout.get_block_stride())
    return stride if layout.layer_groups is not None else stride * dtype.itemsize


def _alloc_numa_spread_cpu_tensor(layout: KVCacheLayout,
                                  dtype: torch.dtype) -> "torch.Tensor | None":
    """Allocate the CPU pool as shared memory split into one mbind-ed region
    per NUMA node (see ``flexkv.common.numa``). Returns None to fall back to
    the legacy allocation.

    Shared up front is also what the legacy path ends up with: passing a
    private ``torch.empty`` tensor to a spawned worker makes torch copy it
    into /dev/shm. Here there is no copy.

    The pool is an empty memfd (shmem) whose per-region policy is set with
    mbind *before* any page exists (shmem keeps that policy on the object),
    then populated region by region with fallocate. ``_new_shared`` cannot be
    used: it fallocates every page under the caller's task policy, and mbind
    does not move existing pages. Populating here instead of leaving it to
    first touch keeps the later cudaHostRegister / ibv_reg_mr as fast as the
    legacy path (lazily faulting inside them measured ~3x slower).
    """
    nodes = flexkv_numa.get_spread_nodes()
    if not nodes:
        return None
    num_elements = layout.get_total_elements()
    nbytes = num_elements * dtype.itemsize
    regions = flexkv_numa.plan_cpu_pool_numa_regions(
        nbytes, _numa_block_bytes(layout, dtype), flexkv_numa.PAGE_SIZE, nodes)
    if not regions:
        return None
    if not hasattr(torch.UntypedStorage, "_new_shared_fd_cpu") or \
            not hasattr(os, "memfd_create"):
        flexkv_logger.warning(
            "[NUMA] torch/os lack fd-backed shared storage; CPU pool is NOT "
            "spread over NUMA nodes")
        return None

    fd = os.memfd_create("flexkv_cpu_kv_pool", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, nbytes)
        mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            tmp = (ctypes.c_char * 1).from_buffer(mm)
            ok = flexkv_numa.bind_cpu_pool(
                ctypes.addressof(tmp), regions, nbytes, "CPUAllocator")
            del tmp
        finally:
            mm.close()
        if not ok:
            return None
        populate_s = flexkv_numa.populate_shmem_fd(fd, regions, nbytes)
        # torch dups the fd; it owns the mapping from here on.
        storage = torch.UntypedStorage._new_shared_fd_cpu(fd, nbytes)
    except Exception as e:  # noqa: BLE001
        flexkv_logger.warning(
            f"[NUMA] NUMA-spread CPU pool allocation failed ({e}); falling back "
            "to the legacy (non-spread) allocation")
        return None
    finally:
        os.close(fd)
    base = storage.data_ptr()
    tensor = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (nbytes,), (1,))
    tensor = tensor.view(dtype)
    flexkv_logger.info(
        f"[NUMA] CPU pool {nbytes / 1024**3:.2f} GB spread over nodes "
        f"{list(nodes)} (populated in {populate_s:.1f}s): "
        f"{flexkv_numa.describe_cpu_pool_placement(base, regions)}")
    return tensor


class BaseStorageAllocator(ABC):
    @classmethod
    @abstractmethod
    def allocate(cls,
                 layout: KVCacheLayout,  # TODO: do we need to pass layout/dtype here?
                 dtype: torch.dtype,
                 **kwargs: Any
                 ) -> StorageHandle:
        pass

    @classmethod
    @abstractmethod
    def free(cls, accessible_handle: StorageHandle) -> None:
        pass

    @classmethod
    @abstractmethod
    def from_raw_data(cls,
        data: Any,
        layout: KVCacheLayout,
        dtype: torch.dtype,
        **kwargs: Any) -> StorageHandle:
        pass

class GPUAllocator(BaseStorageAllocator):
    @classmethod
    def allocate(cls,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 **kwargs: Any) -> StorageHandle:
        device_id = kwargs.get("device_id", torch.cuda.current_device())
        device = f"cuda:{device_id}"
        num_chunks = kwargs.get("num_chunks", 1)

        total_size = layout.get_total_elements()
        total_size_per_chunk = total_size // num_chunks
        physical_chunks = []
        for _ in range(num_chunks):
            physical_chunks.append(
                torch.empty(
                    size=(total_size_per_chunk,),
                    dtype=dtype,
                    device=device,
                )
            )
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR,
            data=physical_chunks,
            kv_layout=layout,
            dtype=dtype,
            gpu_device_id=device_id,
        )

    @classmethod
    def free(cls, accessible_handle: StorageHandle) -> None:
        pass

    @classmethod
    def from_raw_data(cls,
        data: Union[List[TensorSharedHandle], List[torch.Tensor]],  # type: ignore
        layout: KVCacheLayout,
        dtype: torch.dtype,
        **kwargs: Any) -> StorageHandle:
        device_id = kwargs.get("device_id")
        if device_id is None:
            raise ValueError("device_id is required for GPU allocator")
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR \
                if isinstance(data[0], torch.Tensor) else AccessHandleType.TENSOR_HANDLE,
            data=data,
            kv_layout=layout,
            dtype=dtype,
            gpu_device_id=device_id,
        )

class CPUAllocator(BaseStorageAllocator):
    @classmethod
    def allocate(cls,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 **kwargs: Any) -> StorageHandle:
        total_size = layout.get_total_elements()
        # although the kv layout may have multiple dimensions, we only have one-dim CPU tensor
        flexkv_logger.info(f"CPU allocate total_size: {dtype.itemsize * total_size/1024/1024/1024} GB")
        physical_tensor = _alloc_numa_spread_cpu_tensor(layout, dtype)
        if physical_tensor is None:
            physical_tensor = torch.empty(
                                size=(total_size,),
                                dtype=dtype,
                                device="cpu",
                                pin_memory=False,
                            )
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR,
            data=physical_tensor,
            kv_layout=layout,
            dtype=dtype,
        )

    @classmethod
    def free(cls, accessible_handle: StorageHandle) -> None:
        pass

    @classmethod
    def from_raw_data(cls,
                      data: torch.Tensor,  # type: ignore
                      layout: KVCacheLayout,
                      dtype: torch.dtype,
                      **kwargs: Any) -> StorageHandle:
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR,
            data=data,
            kv_layout=layout,
            dtype=dtype,
        )

# ---------------------------------------------------------------------------
# HugePage helpers (standalone, reusable outside of BaseStorageAllocator)
# ---------------------------------------------------------------------------
DEFAULT_HUGE_PAGE_SIZE = 2 * 1024 * 1024  # 2 MiB

_MFD_HUGETLB = getattr(os, "MFD_HUGETLB", 0x0004)
_MFD_HUGE_SHIFT = 26

_MAP_SHARED = 0x01
_MAP_PRIVATE = 0x02
_MAP_ANONYMOUS = 0x20
_MAP_HUGETLB = 0x40000
_MAP_HUGE_SHIFT = 26
_PROT_READ = 0x1
_PROT_WRITE = 0x2
_MAP_FAILED = ctypes.c_void_p(-1).value  # (void*)-1

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.restype = ctypes.c_int
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.close.restype = ctypes.c_int
_libc.close.argtypes = [ctypes.c_int]
_libc.fallocate.restype = ctypes.c_int
_libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]


@dataclass
class _HugePageMapping:
    finalizer: Any
    aligned: int
    # ``/proc/<owner pid>/fd/<memfd>`` of a shareable mapping, None otherwise.
    path: str | None = None


_live_hugepage_mappings: "Dict[int, _HugePageMapping]" = {}


@dataclass(frozen=True)
class HugePageTensorHandle:
    """Worker-side handle for a shareable HugePage pool.

    ``path`` is ``/proc/<owner pid>/fd/<memfd>``: opening it reopens the
    owner's anonymous hugetlb memfd, so the worker maps the same pages. The
    owner must still be alive (it is: workers attach during their startup,
    while the owning TransferManager holds the pool).
    """
    path: str
    num_elements: int
    dtype: torch.dtype
    aligned: int

    def get_tensor(self) -> torch.Tensor:
        return _materialize_shareable_hugepage_tensor(
            path=self.path,
            num_elements=self.num_elements,
            dtype=self.dtype,
            aligned=self.aligned,
        )


def _cleanup_hugepage_mapping(addr: int, aligned: int, fd: int, data_ptr: int) -> None:
    _munmap_huge(addr, aligned)
    if fd >= 0:
        _libc.close(fd)
    _live_hugepage_mappings.pop(data_ptr, None)


def _cleanup_hugepage_mmap(mm: mmap.mmap, owner_fd: int, data_ptr: int) -> None:
    try:
        mm.close()
    finally:
        if owner_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(owner_fd)
        _live_hugepage_mappings.pop(data_ptr, None)


def _create_hugepage_memfd(aligned: int, page_size_bytes: int) -> int:
    """Create an anonymous hugetlb memfd of ``aligned`` bytes.

    Nothing appears on any filesystem, so there is nothing to unlink: the
    pages return to the pool once the last fd and mapping go away, which the
    kernel does on any process exit, SIGKILL included.
    """
    if not hasattr(os, "memfd_create"):
        raise RuntimeError("HugePage: os.memfd_create is unavailable on this platform")
    if page_size_bytes <= 0 or (page_size_bytes & (page_size_bytes - 1)) != 0:
        raise ValueError(
            f"HugePage: page_size_bytes must be a power of two, got {page_size_bytes}"
        )
    page_shift = page_size_bytes.bit_length() - 1
    flags = os.MFD_CLOEXEC | _MFD_HUGETLB | (page_shift << _MFD_HUGE_SHIFT)
    try:
        fd = os.memfd_create("flexkv_hugepage", flags)
    except OSError as e:
        raise RuntimeError(
            f"HugePage: memfd_create(MFD_HUGETLB, page_size={page_size_bytes}) failed: "
            f"{e.strerror} (errno={e.errno}); is this page size configured?"
        ) from e
    try:
        os.ftruncate(fd, aligned)
    except OSError as e:
        os.close(fd)
        raise RuntimeError(
            f"HugePage: ftruncate(memfd, {aligned}) failed: {e.strerror} (errno={e.errno})"
        ) from e
    return fd


def _wrap_mmap_tensor(mm: mmap.mmap,
                      aligned: int,
                      num_elements: int,
                      dtype: torch.dtype,
                      owner_fd: int = -1,
                      share_path: str | None = None) -> torch.Tensor:
    num_bytes = num_elements * dtype.itemsize
    tensor = torch.frombuffer(mm, dtype=torch.uint8, count=num_bytes).view(dtype)[:num_elements]
    ptr = tensor.data_ptr()
    finalizer = weakref.finalize(tensor, _cleanup_hugepage_mmap, mm, owner_fd, ptr)
    _live_hugepage_mappings[ptr] = _HugePageMapping(
        finalizer=finalizer,
        aligned=aligned,
        path=share_path,
    )
    return tensor


def _materialize_shareable_hugepage_tensor(path: str,
                                           num_elements: int,
                                           dtype: torch.dtype,
                                           aligned: int) -> torch.Tensor:
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError as e:
        raise RuntimeError(
            f"HugePage: cannot reopen the owner's memfd through {path} ({e}); the "
            "owning process must be alive and share this process's PID namespace"
        ) from e
    try:
        mm = mmap.mmap(
            fd,
            aligned,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
    finally:
        os.close(fd)
    return _wrap_mmap_tensor(mm, aligned, num_elements, dtype)


@dataclass(frozen=True)
class SlotStoreTensorHandle:
    """Worker-side handle for one pool of a radixshmem SlotStore.

    The pool is a POSIX shm (or hugetlbfs) mapping owned by the radix-server;
    a transfer worker attaches it by name in its own process and views it as a
    tensor, the same way ``HugePageTensorHandle`` re-maps the owner's hugetlb memfd. A
    tensor built over the mapping cannot be pickled to the worker (that would
    copy the bytes), hence the handle.
    """
    data_name: str
    hugepage_path: str
    kind: int              # radixshmem.ComponentType value (0 = FULL, 1 = SWA)
    num_elements: int
    dtype: torch.dtype

    def get_tensor(self) -> torch.Tensor:
        from radixshmem import _data
        store = _data.SlotStore.attach(self.data_name, self.hugepage_path, 60000)
        return slot_store_pool_tensor(store, self.kind, self.dtype, self.num_elements)


def slot_store_pool_tensor(store: Any, kind: Any, dtype: torch.dtype,
                           num_elements: int) -> torch.Tensor:
    """A 1-D tensor over one whole SlotStore pool (``num_slots x stride`` bytes).

    The stride must equal FlexKV's block bytes (the bootstrap picks
    ``slot_align`` so), so the view has the layout of a plain CPU buffer. The
    store object is pinned on the tensor: dropping the mapping while the
    tensor is in use would leave dangling addresses.
    """
    view = store.pool_view(kind)
    tensor = torch.frombuffer(view, dtype=torch.uint8)
    if dtype != torch.uint8:
        if tensor.numel() % dtype.itemsize:
            raise ValueError(
                f"SlotStore pool of {tensor.numel()} bytes is not a multiple of "
                f"{dtype} ({dtype.itemsize} bytes)")
        tensor = tensor.view(dtype)
    if tensor.numel() < num_elements:
        raise ValueError(
            f"SlotStore pool holds {tensor.numel()} elements of {dtype}, the CPU "
            f"layout needs {num_elements}")
    tensor = tensor[:num_elements]
    tensor._flexkv_slot_store = store  # keep the mapping alive with the view
    return tensor


def materialize_worker_tensor(
        data: Union[torch.Tensor, HugePageTensorHandle, SlotStoreTensorHandle]) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data
    if isinstance(data, (HugePageTensorHandle, SlotStoreTensorHandle)):
        return data.get_tensor()
    raise TypeError(f"Unsupported worker tensor type: {type(data)}")


def get_worker_hugepage_handle(tensor: torch.Tensor,
                               num_elements: int,
                               dtype: torch.dtype) -> HugePageTensorHandle | None:
    mapping = _live_hugepage_mappings.get(tensor.data_ptr())
    if mapping is None or mapping.path is None:
        return None
    return HugePageTensorHandle(
        path=mapping.path,
        num_elements=num_elements,
        dtype=dtype,
        aligned=mapping.aligned,
    )


def _align_to_page(num_bytes: int, page_size_bytes: int) -> int:
    """Round *num_bytes* up to the next multiple of *page_size_bytes*."""
    return (num_bytes + page_size_bytes - 1) & ~(page_size_bytes - 1)


def _shareable_mapping_alignment(page_size_bytes: int) -> int:
    """Return the requested alignment for a shareable HugePage mapping.

    Some external-memory backends split one registered buffer into equal
    subregions. Padding the mapping to a larger opt-in boundary keeps each
    derived subregion HugePage-aligned without exposing the padding through
    the logical tensor length.
    """
    value = os.environ.get("FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES")
    if value is None:
        return page_size_bytes
    try:
        alignment = int(value)
    except ValueError as exc:
        raise ValueError(
            "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES must be an integer, "
            f"got {value!r}"
        ) from exc
    if alignment < page_size_bytes:
        raise ValueError(
            "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES must be at least the "
            f"HugePage size ({page_size_bytes}), got {alignment}"
        )
    if alignment & (alignment - 1):
        raise ValueError(
            "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES must be a power of two, "
            f"got {alignment}"
        )
    if alignment % page_size_bytes != 0:
        raise ValueError(
            "FLEXKV_HUGEPAGE_MAPPING_ALIGNMENT_BYTES must be a multiple of "
            f"the HugePage size ({page_size_bytes}), got {alignment}"
        )
    return alignment


def _read_hugepages_free(page_size_bytes: int) -> int:
    """Return the number of free huge pages for *page_size_bytes*."""
    try:
        size_kb = page_size_bytes // 1024
        cur_kb = 0
        free = 0
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("Hugepagesize:"):
                    cur_kb = int(line.split()[1])
                elif line.startswith("HugePages_Free:"):
                    free = int(line.split()[1])
        if cur_kb != size_kb:
            return 0  # wrong page size pool
        return free
    except Exception:
        return 0


def _mmap_huge(num_bytes: int, page_size_bytes: int) -> Tuple[int, int, int]:
    if num_bytes <= 0:
        raise ValueError(f"HugePage: num_bytes must be > 0, got {num_bytes}")
    if page_size_bytes <= 0 or (page_size_bytes & (page_size_bytes - 1)) != 0:
        raise ValueError(
            f"HugePage: page_size_bytes must be a power of two, got {page_size_bytes}"
        )

    aligned = _align_to_page(num_bytes, page_size_bytes)
    page_shift = page_size_bytes.bit_length() - 1

    # 1) Anonymous MAP_HUGETLB.
    free_pages = _read_hugepages_free(page_size_bytes)
    if free_pages and aligned > free_pages * page_size_bytes:
        flexkv_logger.warning(
            f"HugePage: requested {aligned // page_size_bytes} pages "
            f"({aligned / (1024**3):.3f} GiB) but only {free_pages} free "
            f"(page_size={page_size_bytes // (1024*1024)} MiB). "
            f"The kernel may fall back to regular pages or overcommit."
        )

    ctypes.set_errno(0)
    huge_flags = _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_HUGETLB | (page_shift << _MAP_HUGE_SHIFT)
    ret = _libc.mmap(None, aligned, _PROT_READ | _PROT_WRITE, huge_flags, -1, 0)
    if ret is not None and ret != _MAP_FAILED:
        return int(ret), aligned, -1

    # 2) Fallback: anonymous hugetlb memfd. MFD_HUGETLB either yields huge
    # pages of the requested size or fails, so this never silently succeeds
    # on regular 4 KiB pages.
    fd = -1
    try:
        fd = _create_hugepage_memfd(aligned, page_size_bytes)

        ctypes.set_errno(0)
        ret = _libc.mmap(
            None,
            aligned,
            _PROT_READ | _PROT_WRITE,
            _MAP_SHARED,
            fd,
            0,
        )
        if ret is None or ret == _MAP_FAILED:
            err = ctypes.get_errno()
            raise RuntimeError(
                f"HugePage: mmap(memfd, {aligned}) failed: "
                f"{os.strerror(err)} (errno={err})"
            )
        return int(ret), aligned, fd
    except Exception:  # noqa: BLE001
        if fd >= 0:
            os.close(fd)
        raise


def _munmap_huge(addr: int, length: int) -> None:
    if _libc.munmap(ctypes.c_void_p(addr), length) != 0:
        err = ctypes.get_errno()
        flexkv_logger.warning(
            f"HugePage: munmap({hex(addr)}, {length}) failed: "
            f"{os.strerror(err)} (errno={err})"
        )


def alloc_hugepage_tensor(num_elements: int,
                          dtype: torch.dtype,
                          page_size_bytes: int = DEFAULT_HUGE_PAGE_SIZE,
                          shareable: bool = False) -> torch.Tensor:
    """Allocate ``num_elements`` values of ``dtype`` on HugePage-backed memory.

    Returns a 1-D ``torch.Tensor`` that zero-copy wraps the mmap'd region.
    The tensor's ``data_ptr()`` can be passed to ``cudaHostRegister`` or to
    other RDMA-style registration APIs.

    Use ``free_hugepage_tensor(tensor)`` to explicitly release the mapping;
    otherwise it will be released when the tensor (and all references to it)
    are garbage-collected.

    Raises:
        RuntimeError: if the mmap fails or if the resulting VMA is not backed
            by huge pages of the requested size (i.e. no silent fallback).
    """
    num_bytes = num_elements * dtype.itemsize

    if shareable:
        mapping_alignment = _shareable_mapping_alignment(page_size_bytes)
        aligned = _align_to_page(num_bytes, mapping_alignment)
        if mapping_alignment != page_size_bytes:
            flexkv_logger.info(
                "HugePage shareable mapping: "
                f"logical_bytes={num_bytes}, mapped_bytes={aligned}, "
                f"mapping_alignment={mapping_alignment}"
            )
        fd = _create_hugepage_memfd(aligned, page_size_bytes)
        mm = None
        try:
            mm = mmap.mmap(
                fd,
                aligned,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            # Keep ``fd`` open for the pool's lifetime: workers reach the
            # memfd through this /proc path. The finalizer closes it.
            return _wrap_mmap_tensor(
                mm, aligned, num_elements, dtype,
                owner_fd=fd, share_path=f"/proc/{os.getpid()}/fd/{fd}",
            )
        except Exception:
            try:
                if mm is not None:
                    mm.close()
            finally:
                os.close(fd)
            raise

    addr, aligned, fd = _mmap_huge(num_bytes, page_size_bytes)

    # Zero-copy wrap: build a numpy uint8 array pointing at the raw memory,
    # then view it as the requested dtype via ``torch.frombuffer``. The numpy
    # array keeps a reference (``_base_keepalive``) so Python's GC cannot free
    # the underlying bytes while the tensor is still live.
    buf_type = (ctypes.c_uint8 * aligned)
    raw = buf_type.from_address(addr)
    np_arr = np.frombuffer(raw, dtype=np.uint8, count=num_bytes)
    tensor = torch.frombuffer(np_arr, dtype=torch.uint8, count=num_bytes) \
        .view(dtype)[:num_elements]

    ptr = tensor.data_ptr()
    finalizer = weakref.finalize(tensor, _cleanup_hugepage_mapping,
                                 addr, aligned, fd, ptr)
    _live_hugepage_mappings[ptr] = _HugePageMapping(
        finalizer=finalizer,
        aligned=aligned,
        path=None,
    )
    return tensor


def free_hugepage_tensor(tensor: torch.Tensor) -> None:
    """Release the HugePage mapping previously created by :func:`alloc_hugepage_tensor`.

    No-op if ``tensor`` is not known to be HugePage-backed.
    The caller must ensure no other references to the tensor's memory remain
    in active use (e.g. ``cudaHostUnregister`` should be called first, and
    any Python reference to ``tensor`` should be dropped after this call).
    """
    if not isinstance(tensor, torch.Tensor):
        return
    ptr = tensor.data_ptr()
    mapping = _live_hugepage_mappings.pop(ptr, None)
    if mapping is None:
        return
    mapping.finalizer()


def _free_hugepages_per_node(page_size_bytes: int, nodes) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for n in nodes:
        path = (f"/sys/devices/system/node/node{n}/hugepages/"
                f"hugepages-{page_size_bytes // 1024}kB/free_hugepages")
        try:
            with open(path) as f:
                out[n] = int(f.read().strip())
        except (OSError, ValueError):
            out[n] = -1
    return out


def _spread_hugepage_pool_over_numa(tensor: torch.Tensor,
                                    layout: KVCacheLayout,
                                    dtype: torch.dtype,
                                    page_size_bytes: int) -> None:
    """mbind a freshly mapped (still unpopulated) shareable HugePage pool per
    NUMA region and prefault it here, Mooncake-style.

    hugetlb keeps the mbind policy on this process's VMA only, so the pages
    must be faulted through it before any worker maps the memfd.
    """
    nodes = flexkv_numa.get_spread_nodes()
    if not nodes:
        return
    mapping = _live_hugepage_mappings.get(tensor.data_ptr())
    if mapping is None:
        return
    logical = tensor.numel() * tensor.element_size()
    page_align = math.lcm(page_size_bytes, _shareable_mapping_alignment(page_size_bytes))
    regions = flexkv_numa.plan_cpu_pool_numa_regions(
        logical, _numa_block_bytes(layout, dtype), page_align, nodes)
    if not regions:
        return
    base = tensor.data_ptr()
    free = _free_hugepages_per_node(page_size_bytes, nodes)
    for i, (off, length, node) in enumerate(regions):
        if i == len(regions) - 1:
            length = mapping.aligned - off
        need = (length + page_size_bytes - 1) // page_size_bytes
        if 0 <= free[node] < need:
            flexkv_logger.warning(
                f"[NUMA] node {node} has {free[node]} free HugePages but its "
                f"region needs {need}; the excess spills to other nodes")
    if not flexkv_numa.bind_cpu_pool(base, regions, mapping.aligned, "HugePageAllocator"):
        return
    flexkv_numa.prefault_cpu_pool(base, regions, mapping.aligned, page_size_bytes)
    flexkv_logger.info(
        f"[NUMA] HugePage CPU pool {mapping.aligned / 1024**3:.2f} GB spread over "
        f"nodes {list(nodes)}: {flexkv_numa.describe_cpu_pool_placement(base, regions)}")


class HugePageAllocator(BaseStorageAllocator):
    """CPU KV-cache allocator backed by hugetlb HugePages.

    Unlike :class:`CPUAllocator` (which relies on ``torch.empty`` on top of 4KiB
    pages), this allocator maps an anonymous hugetlb memfd (``MFD_HUGETLB``,
    no hugetlbfs mount or file needed) and wraps the resulting buffer
    into a 1-D ``torch.Tensor`` (zero-copy).

    Benefits:
        * Reduced TLB pressure for large KV caches (2MiB / 1GiB pages).
        * The returned tensor's ``data_ptr()`` can still be passed to
          ``cudaHostRegister`` for pinned H2D/D2H transfers.

    Prerequisites:
        * The kernel must have huge pages reserved, e.g. for 2MiB pages::

              echo N > /proc/sys/vm/nr_hugepages
              # or, per-size on recent kernels:
              echo N > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages

          For 1GiB pages the kernel usually needs ``hugepagesz=1G`` at boot
          and a corresponding ``hugepages=N`` reservation.

    kwargs:
        page_size_bytes (int): Huge page size in bytes. Supported values:
            ``2 * 1024 * 1024`` (default) or ``1024 * 1024 * 1024``.
    """

    @classmethod
    def allocate(cls,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 **kwargs: Any) -> StorageHandle:
        page_size_bytes = int(kwargs.get("page_size_bytes", DEFAULT_HUGE_PAGE_SIZE))
        total_elements = layout.get_total_elements()
        element_size = dtype.itemsize

        flexkv_logger.info(
            f"HugePage allocate total_size: "
            f"{total_elements * element_size / 1024 / 1024 / 1024:.4f} GB "
            f"(page_size={page_size_bytes // (1024 * 1024)}MiB)"
        )
        try:
            physical_tensor = alloc_hugepage_tensor(
                total_elements,
                dtype,
                page_size_bytes,
                shareable=True,
            )
        except Exception as e:  # noqa: BLE001
            flexkv_logger.warning(
                f"HugePage allocation failed ({e}); falling back to regular CPU memory."
            )
            return CPUAllocator.allocate(layout, dtype, **kwargs)
        _spread_hugepage_pool_over_numa(physical_tensor, layout, dtype, page_size_bytes)
        worker_data = get_worker_hugepage_handle(physical_tensor, total_elements, dtype)
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR,
            data=physical_tensor,
            kv_layout=layout,
            dtype=dtype,
            worker_data=worker_data,
        )

    @classmethod
    def free(cls, accessible_handle: StorageHandle) -> None:
        if accessible_handle.handle_type != AccessHandleType.TENSOR:
            return
        tensor = accessible_handle.data
        if isinstance(tensor, torch.Tensor):
            free_hugepage_tensor(tensor)

    @classmethod
    def from_raw_data(cls,
                      data: torch.Tensor,  # type: ignore
                      layout: KVCacheLayout,
                      dtype: torch.dtype,
                      **kwargs: Any) -> StorageHandle:
        # We assume the caller already backs ``data`` with huge pages (or does
        # not care). We do not take ownership of any mmap here.
        return StorageHandle(
            handle_type=AccessHandleType.TENSOR,
            data=data,
            kv_layout=layout,
            dtype=dtype,
        )


@contextlib.contextmanager
def shared_ssd_files_lock(marker: Optional[str]):
    """Serialize the FlexKVs of a node that create or claim the shared SSD files
    whose marker is ``marker`` (no lock when None)."""
    if marker is None:
        yield
        return
    fd = os.open(f"{marker}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class SSDAllocator(BaseStorageAllocator):
    @classmethod
    def allocate(cls,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 **kwargs: Any) -> StorageHandle:
        cache_dir = kwargs.get("cache_dir")
        file_prefix = kwargs.get("file_prefix", "flexkv_ssd_cache")
        cfg_max_file_size_gb = kwargs.get("max_file_size_gb", -1)
        # Files every FlexKV of the node maps (radixshmem SSD tier): the path of
        # the marker that says which SSD index describes them.
        marker = kwargs.get("marker")
        cfg_max_blocks_per_file = int(1e9)

        if cache_dir is None:
            raise ValueError("cache_dir is required for SSD allocator")
        if isinstance(cache_dir, str):
            cache_dir = [cache_dir]
        for dir in cache_dir:
            if not os.path.exists(dir):
                os.makedirs(dir)
            if not os.path.isdir(dir):
                raise ValueError("cache_dir must be a directory")
        if not isinstance(file_prefix, str):
            raise ValueError("file_prefix must be a string")

        num_ssd_devices = len(cache_dir)
        if layout.num_block % num_ssd_devices != 0:
            raise ValueError(f"num_ssd_blocks ({layout.num_block}) must be a multiple of "
                             f"num_ssd_devices ({num_ssd_devices})")

        total_blocks_per_device = layout.num_block // num_ssd_devices
        block_size = layout.get_elements_per_block() * dtype.itemsize

        if cfg_max_file_size_gb != -1:
            cfg_max_blocks_per_file = int(cfg_max_file_size_gb * 1024 * 1024 * 1024 // block_size)
        else:
            # when we don't set max_file_size_gb, we will create a file, size is exactly the required capacity
            cfg_max_blocks_per_file = total_blocks_per_device

        plan_only = kwargs.get("plan_only", False)
        with shared_ssd_files_lock(marker):
            if marker and not plan_only and os.path.exists(marker + ".meta"):
                raise RuntimeError("Persistent SSD files must be prepared before Configure")
            return cls._allocate_files(layout, dtype, cache_dir, file_prefix, block_size,
                                       total_blocks_per_device, cfg_max_blocks_per_file, marker,
                                       plan_only)

    @classmethod
    def _allocate_files(cls, layout: KVCacheLayout, dtype: torch.dtype, cache_dir: List[str],
                        file_prefix: str, block_size: int, total_blocks_per_device: int,
                        cfg_max_blocks_per_file: int, marker: Optional[str],
                        plan_only: bool = False) -> StorageHandle:
        num_ssd_devices = len(cache_dir)
        # Files from a previous run are reused, so the space they hold counts as free.
        free_bytes = cls.get_file_size_limit(cache_dir[0]) + cls._reusable_bytes(cache_dir[0], f"{file_prefix}_0_")
        if marker is not None:
            # Shared files are sized from the configuration alone, so every
            # FlexKV of the node lays them out the same way.
            num_blocks_per_file = min(cfg_max_blocks_per_file, total_blocks_per_device)
            need = -(-total_blocks_per_device // max(1, num_blocks_per_file)) * num_blocks_per_file * block_size
            if free_bytes < need:
                raise RuntimeError(
                    f"SSD directory {cache_dir[0]} has {free_bytes} bytes free (counting the "
                    f"files it reuses), {need} needed")
        else:
            fsys_max_blocks_per_file = free_bytes // block_size
            num_blocks_per_file = min(fsys_max_blocks_per_file, cfg_max_blocks_per_file, total_blocks_per_device)
        if num_blocks_per_file < 1:
            raise RuntimeError(
                f"SSD directory {cache_dir[0]} has {free_bytes} bytes free, "
                f"which cannot hold one {block_size}-byte block "
                f"({total_blocks_per_device} blocks requested)"
            )

        num_files_per_device = (total_blocks_per_device + num_blocks_per_file - 1) // num_blocks_per_file
        real_file_size = num_blocks_per_file * block_size

        ssd_files: Dict[int, List[str]] = {}
        total_num_files = num_files_per_device * num_ssd_devices
        real_total_size = total_num_files * real_file_size
        flexkv_logger.info(f"SSD allocator creating {total_num_files} files in {cache_dir}, "
                           f"each file {real_file_size/1024/1024/1024:.2f} GB, "
                           f"total {real_total_size/1024/1024/1024:.2f} GB")
        file_count = 0
        changed = False
        for i in range(num_ssd_devices):
            ssd_files[i] = []
            for j in range(num_files_per_device):
                file_path = os.path.join(cache_dir[i], f"{file_prefix}_{i}_{j}.bin")
                if not plan_only:
                    changed |= cls._create_file(file_path, real_file_size)
                ssd_files[i].append(file_path)
                file_count += 1
                if file_count % max(1, total_num_files // 10) == 0 or file_count == total_num_files:
                    flexkv_logger.info(
                        f"SSD allocator progress: {file_count}/{total_num_files} files created "
                        f"({file_count * 100 // total_num_files}%)"
                    )
        flexkv_logger.info(
            f"SSD allocator done: {total_num_files} files in {cache_dir}, "
            f"each file has {real_file_size/1024/1024/1024:.2f} GB, total size {real_total_size/1024/1024/1024:.2f} GB"
        )
        if changed and marker is not None:
            # What the SSD index names is no longer in these files.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(marker)
        return StorageHandle(
            handle_type=AccessHandleType.FILE,
            data=ssd_files,
            kv_layout=layout,
            dtype=dtype,
            num_blocks_per_file=num_blocks_per_file,
        )

    @classmethod
    def _create_file(cls, file_path: str, total_size_per_file: int) -> bool:
        """Returns whether the file was created or resized."""
        # Keep a file left by a previous run instead of truncating it: blocks already
        # written there are overwritten in place, while the first write into a hole (or
        # an unwritten extent) allocates under the inode lock and is serialized on ext4.
        # Its old contents are read only while the radixshmem SSD index still describes
        # them (see shm_radix_bootstrap.claim_ssd_files); otherwise the index starts empty.
        fd = os.open(file_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            changed = os.fstat(fd).st_size != total_size_per_file
            if changed:
                os.ftruncate(fd, total_size_per_file)
            # Reserve the blocks up front (a no-op for ranges a reused file already
            # holds). Without fallocate support or enough space, stay sparse.
            if _libc.fallocate(fd, 0, 0, total_size_per_file) != 0:
                err = ctypes.get_errno()
                flexkv_logger.warning(f"fallocate({file_path}) failed: {os.strerror(err)}, "
                                      f"the file stays sparse")
            os.fsync(fd)
        except OSError as e:
            raise RuntimeError(f"Failed to initialize file: {e}") from e
        finally:
            os.close(fd)
        return changed

    @staticmethod
    def _reusable_bytes(cache_dir: str, name_prefix: str) -> int:
        total = 0
        for entry in os.scandir(cache_dir):
            if entry.name.startswith(name_prefix) and entry.name.endswith(".bin") and entry.is_file():
                total += entry.stat().st_blocks * 512
        return total

    @classmethod
    def from_raw_data(cls,
                      data: Union[str, List[str]],  # type: ignore
                      layout: KVCacheLayout,
                      dtype: torch.dtype,
                      **kwargs: Any) -> StorageHandle:
        raise NotImplementedError

    @staticmethod
    def get_file_size_limit(file_path: str) -> int:
        st = os.statvfs(file_path)
        return st.f_frsize * st.f_bavail

class RemoteAllocator(BaseStorageAllocator):
    @classmethod
    def allocate(cls,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 **kwargs: Any) -> StorageHandle:
        file_path = kwargs.get("file_path")
        if file_path is None:
            raise ValueError("file_path is required for Remote allocator")
        remote_config_custom = kwargs.get("remote_config_custom")
        if remote_config_custom is None:
            raise ValueError("remote_config_custom is required for Remote allocator")
        if isinstance(file_path, str):
            file_path = [file_path]

        if not remote_config_custom:
            raise RuntimeError("remote_config_custom is not provided")
        pcfs_fsid = remote_config_custom.get("pcfs_fsid")
        pcfs_port = remote_config_custom.get("pcfs_port")
        pcfs_ip = remote_config_custom.get("pcfs_ip")
        pcfs_parent_nodeid = remote_config_custom.get("pcfs_parent_nodeid")
        if None in (pcfs_fsid, pcfs_port, pcfs_ip, pcfs_parent_nodeid):
            raise RuntimeError("Some required PCFS config fields are missing")
        if Pcfs is None:
            raise RuntimeError("Pcfs class not available. Please build with FLEXKV_ENABLE_CFS=1")
        pcfs = Pcfs(pcfs_fsid, pcfs_port, pcfs_ip, False, pcfs_parent_nodeid)
        if not pcfs.init():
            raise RuntimeError(f"PCFS init failed: fsid={pcfs_fsid}, ip={pcfs_ip}")
        for file in file_path:
            total_size = layout.get_total_elements() * dtype.itemsize
            file_size = total_size // len(file_path)
            need_create = True
            print(f"file_size in init:{file_size}")
            nodeid = pcfs.lookup_or_create_file(file, file_size, need_create)
            if nodeid == 0:
                raise RuntimeError(f"lookup or create file failed for file: {file}")

            # destroy pcfs & close file, not used
            close_res = pcfs.close(nodeid, 1000)
            if not close_res:
                raise RuntimeError(f"close file failed for file: {file}")
        return StorageHandle(
            handle_type=AccessHandleType.FILE,
            data=file_path,
            kv_layout=layout,
            dtype=dtype,
            remote_config_custom = remote_config_custom,
        )

    @classmethod
    def free(cls, accessible_handle: StorageHandle) -> None:
        pass

    @classmethod
    def from_raw_data(cls,
                      data: Union[str, List[str]],  # type: ignore
                      layout: KVCacheLayout,
                      dtype: torch.dtype,
                      **kwargs: Any) -> StorageHandle:
        remote_config_custom = kwargs.get("remote_config_custom")
        if remote_config_custom is None:
            raise ValueError("remote_config_custom is required for Remote allocator")
        if isinstance(data, str):
            data = [data]

        return StorageHandle(
            handle_type=AccessHandleType.FILE,
            data=data,
            kv_layout=layout,
            dtype=dtype,
            remote_config_custom = remote_config_custom,
        )
