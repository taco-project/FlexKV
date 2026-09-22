import ctypes
import math
import os
import time
import weakref
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import torch

from flexkv.common.debug import flexkv_logger
from flexkv.storage.allocator import (
    alloc_hugepage_tensor,
    free_hugepage_tensor,
)

_gpu_runtime = None
_gpu_runtime_load_error: Optional[OSError] = None


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _get_gpu_runtime():
    global _gpu_runtime
    global _gpu_runtime_load_error

    if _gpu_runtime is None and _gpu_runtime_load_error is None:
        library_names = ("libamdhip64.so", "libamdhip64.so.6") if _is_rocm() else ("libcudart.so",)
        for library_name in library_names:
            try:
                _gpu_runtime = ctypes.CDLL(library_name)
                break
            except OSError as exc:
                _gpu_runtime_load_error = exc

    if _gpu_runtime is None:
        runtime_name = "libamdhip64.so" if _is_rocm() else "libcudart.so"
        raise RuntimeError(f"{runtime_name} is unavailable: {_gpu_runtime_load_error}")
    return _gpu_runtime


def _runtime_symbol(cuda_name: str, hip_name: str):
    return getattr(_get_gpu_runtime(), hip_name if _is_rocm() else cuda_name)


def cuda_host_registration_available() -> bool:
    try:
        _get_gpu_runtime()
    except RuntimeError:
        return False
    return True


# Portable + Mapped is retained for CUDA compatibility. CE-only ROCm uses the
# same host-registration flags with HIP runtime entry points.
CUDA_HOST_REGISTER_PORTABLE = 0x01
CUDA_HOST_REGISTER_MAPPED = 0x02
CUDA_HOST_ALLOC_PORTABLE = 0x01
CUDA_HOST_ALLOC_MAPPED = 0x02


_FLEXKV_CUDAHOST_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable
_FLEXKV_CUDAHOST_CHUNK_SAFETY_MARGIN_BYTES = 4 * 1024  # 4 KiB cushion for CUDA internal alignment

# ptr -> effective register chunk bytes used at cudaHostRegister time (0 = whole buffer).
# Unregister must reuse the same geometry after align_bytes rounding.
_registered_chunk_bytes: dict[int, int] = {}


def registered_host_chunk_bytes(host_base: int) -> Optional[int]:
    """Registration geometry for transfer planners; None means unregistered."""
    return _registered_chunk_bytes.get(host_base)


def host_register_align_bytes(cpu_kv_layout, dtype: torch.dtype) -> int:
    """Return the byte quantum that keeps each CPU block inside one register chunk.

    Classic CTA addressing assumes a transfer never crosses a hipHostRegister
    boundary. Aligning register chunks to the CPU block stride guarantees that:
    every block occupies ``[i * stride, (i + 1) * stride)`` from the buffer base,
    so a stride-aligned chunk size cannot split a block.

    Multi-group BLOCKFIRST layouts already expose ``get_block_stride()`` in bytes;
    single-group layouts return an element count and need ``dtype.itemsize``.
    """
    stride = int(cpu_kv_layout.get_block_stride())
    if getattr(cpu_kv_layout, "layer_groups", None) is not None:
        return stride
    return stride * dtype.itemsize


def _align_cudahost_chunk_bytes(chunk_bytes: int, align_bytes: int) -> int:
    """Round ``chunk_bytes`` down to a multiple of ``lcm(align_bytes, page)``.

    ``align_bytes`` is the CPU block stride (may not be page-aligned, e.g. DSV4).
    Register chunk offsets/sizes must still be page-aligned for hipHostRegister, so
    the effective quantum is the LCM of the block stride and 4 KiB.
    """
    if chunk_bytes <= 0 or align_bytes <= 0:
        return chunk_bytes
    page = 4096
    quantum = align_bytes // math.gcd(align_bytes, page) * page
    aligned = (chunk_bytes // quantum) * quantum
    if aligned <= 0:
        raise ValueError(
            f"FLEXKV_CUDAHOST_CHUNK_SIZE_GB yields chunk_bytes={chunk_bytes} which is "
            f"smaller than register align quantum={quantum} "
            f"(align_bytes={align_bytes}); increase the chunk size or disable "
            f"chunking (FLEXKV_CUDAHOST_CHUNK_SIZE_GB=0)"
        )
    return aligned


def _get_cudahost_chunk_bytes(align_bytes: int = 0) -> int:
    # ROCm userptr invalidation pauses every queue in the process and rebuilds
    # each invalidated BO. A single migrating 4 KiB page in a whole-pool 128 GiB
    # registration can therefore stall otherwise millisecond transfers for
    # seconds. Bound the invalidated BO instead of weakening completion waits.
    default = "1" if _is_rocm() else "0"
    chunk_gb = float(os.getenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", default))
    if chunk_gb <= 0:
        return 0  # no chunking
    chunk = int(chunk_gb * (1024 ** 3)) - _FLEXKV_CUDAHOST_CHUNK_SAFETY_MARGIN_BYTES
    # Round down to 4 KiB page boundary
    chunk = chunk & ~0xFFF
    return _align_cudahost_chunk_bytes(chunk, align_bytes)


def _publish_host_buffer_chunks(
    ptr_base: int,
    total_size: int,
    chunk_size: int,
) -> None:
    """Publish per-chunk device VAs for classic CTA kernels.

    Only chunked registrations need this, and failures must propagate so the
    caller can roll back: a silent fallback would leave ROCm classic CTA on
    unsafe single-base linear addressing across chunks.
    """
    from flexkv import c_ext

    publish = getattr(c_ext, "register_host_buffer_chunks", None)
    if publish is None:
        raise RuntimeError(
            "chunked host registration needs c_ext.register_host_buffer_chunks; "
            "rebuild the extension or set FLEXKV_CUDAHOST_CHUNK_SIZE_GB=0"
        )
    publish(ptr_base, total_size, chunk_size)


def _unpublish_host_buffer_chunks(ptr_base: int) -> None:
    try:
        from flexkv import c_ext
    except Exception:
        return
    unpublish = getattr(c_ext, "unregister_host_buffer_chunks", None)
    if unpublish is None:
        return
    try:
        unpublish(ptr_base)
    except Exception as exc:
        flexkv_logger.warning(
            f"[host_buffer] unregister_host_buffer_chunks failed ({exc})"
        )


def cudaHostRegister(tensor: torch.Tensor, align_bytes: int = 0) -> None:
    """Register a CPU tensor with CUDA, optionally in chunks of FLEXKV_CUDAHOST_CHUNK_SIZE_GB.

    Chunked registration bounds the cost of ROCm userptr revalidation and avoids
    one-shot registration failures on very large buffers. The default is 1 GiB
    on ROCm and 0 on CUDA. An explicit 0 registers the whole tensor in one call.

    ``align_bytes`` (typically the CPU block stride; see ``host_register_align_bytes``)
    rounds the register chunk size down so each logical CPU block lies entirely in
    one register chunk. Classic CTA kernels rely on that invariant to translate a
    single device base per transfer without mid-copy segment splits. It only
    constrains registrations that actually get chunked.

    On ROCm, classic CTA kernels need a per-chunk device-VA table because chunked
    ``hipHostRegister`` mappings are not linearly contiguous in device address
    space. Successful chunked registration publishes that table via
    ``c_ext.register_host_buffer_chunks``.
    """
    runtime_register = _runtime_symbol("cudaHostRegister", "hipHostRegister")
    runtime_unregister = _runtime_symbol("cudaHostUnregister", "hipHostUnregister")
    ptr_base = tensor.data_ptr()
    total_size = tensor.numel() * tensor.element_size()
    flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED
    chunk_size = _get_cudahost_chunk_bytes()

    if chunk_size == 0 or total_size <= chunk_size:
        ret = runtime_register(
            ctypes.c_void_p(ptr_base), ctypes.c_size_t(total_size), ctypes.c_uint(flags)
        )
        if ret != 0:
            api = "hipHostRegister" if _is_rocm() else "cudaHostRegister"
            raise RuntimeError(f"{api} failed with error code {ret}")
        _registered_chunk_bytes[ptr_base] = 0
        # One mapping, so the classic path remaps the buffer base once and needs
        # no table. Drop any left by an earlier chunked registration of this base.
        _unpublish_host_buffer_chunks(ptr_base)
        return

    if _is_rocm() and "FLEXKV_CUDAHOST_CHUNK_SIZE_GB" not in os.environ:
        # Preserve block atomicity for unusually large strides: the automatic
        # limit must fit at least one complete block/page alignment quantum.
        # Explicit user limits retain their existing fail-fast validation.
        if align_bytes > 0:
            chunk_size = max(chunk_size, math.lcm(align_bytes, 4096))
    aligned_chunk_size = _align_cudahost_chunk_bytes(chunk_size, align_bytes)
    if aligned_chunk_size < chunk_size:
        flexkv_logger.info(
            f"[host_buffer] align register chunk {chunk_size} -> "
            f"{aligned_chunk_size} bytes (align_bytes={align_bytes})"
        )
    chunk_size = aligned_chunk_size

    for offset in range(0, total_size, chunk_size):
        size = min(chunk_size, total_size - offset)
        ret = runtime_register(
            ctypes.c_void_p(ptr_base + offset), ctypes.c_size_t(size), ctypes.c_uint(flags)
        )
        if ret != 0:
            # Roll back already-registered chunks so we don't leak registrations.
            for done in range(0, offset, chunk_size):
                runtime_unregister(ctypes.c_void_p(ptr_base + done))
            api = "hipHostRegister" if _is_rocm() else "cudaHostRegister"
            raise RuntimeError(
                f"{api} failed at offset={offset} bytes with error code {ret}"
            )
    try:
        # Multi-chunk ROCm mappings are non-linear; classic CTA requires the
        # published per-chunk device-VA table.
        _publish_host_buffer_chunks(ptr_base, total_size, chunk_size)
    except Exception:
        for done in range(0, total_size, chunk_size):
            runtime_unregister(ctypes.c_void_p(ptr_base + done))
        raise
    _registered_chunk_bytes[ptr_base] = chunk_size


def cudaHostUnregister(tensor: torch.Tensor) -> None:
    """Unregister a CPU tensor from CUDA, matching the chunked register layout."""
    runtime_unregister = _runtime_symbol("cudaHostUnregister", "hipHostUnregister")
    ptr_base = tensor.data_ptr()
    total_size = tensor.numel() * tensor.element_size()
    chunk_size = _registered_chunk_bytes.pop(ptr_base, None)
    if chunk_size is None:
        # Legacy / best-effort path when register did not record geometry.
        chunk_size = _get_cudahost_chunk_bytes()
    _unpublish_host_buffer_chunks(ptr_base)

    if chunk_size == 0 or total_size <= chunk_size:
        runtime_unregister(ctypes.c_void_p(ptr_base))
        return

    for offset in range(0, total_size, chunk_size):
        ret = runtime_unregister(ctypes.c_void_p(ptr_base + offset))
        if ret != 0:
            api = "hipHostUnregister" if _is_rocm() else "cudaHostUnregister"
            flexkv_logger.warning(
                f"{api} failed at offset={offset} bytes, "
                f"error code {ret} (ignored)"
            )


def safe_cuda_host_unregister(tensor: torch.Tensor, label: str = "") -> None:
    """Best-effort unregister; never raises (idempotent shutdown helper)."""
    suffix = f" ({label})" if label else ""
    try:
        size_gb = tensor.numel() * tensor.element_size() / (1024 ** 3)
        ptr = int(tensor.data_ptr())
        # Print before/after so test.log still sees progress even if logger
        # handlers are torn down mid-unpin.
        flexkv_logger.info(
            f"[host_buffer] cudaHostUnregister begin {suffix}: "
            f"ptr=0x{ptr:x} size={size_gb:.3f} GiB",
        )
        cudaHostUnregister(tensor)
        msg = (
            f"[host_buffer] cudaHostUnregister ok {suffix}: "
            f"ptr=0x{ptr:x} size={size_gb:.3f} GiB"
        )
        flexkv_logger.info(msg)
    except Exception as e:
        msg = f"[host_buffer] cudaHostUnregister failed{suffix}: {e}"
        flexkv_logger.warning(msg)


@dataclass
class HostBufferHandle:
    tensor: torch.Tensor
    is_hugepage: bool = False
    is_cuda_registered: bool = False

    def __post_init__(self) -> None:
        if self.is_cuda_registered and not self.is_hugepage:
            raise ValueError("CUDA-registered host buffer must be HugePage-backed")

    @classmethod
    def pinned(cls, tensor: torch.Tensor) -> "HostBufferHandle":
        return cls(tensor=tensor)

    @classmethod
    def hugepage(cls, tensor: torch.Tensor) -> "HostBufferHandle":
        return cls(tensor=tensor, is_hugepage=True, is_cuda_registered=True)

    def release(self) -> None:
        if not self.is_hugepage:
            return

        if self.is_cuda_registered:
            try:
                cudaHostUnregister(self.tensor)
            except Exception as e:
                flexkv_logger.warning(
                    f"[host_buffer] release hugepage host buffer: cuda unregister failed ({e})"
                )
            self.is_cuda_registered = False

        free_hugepage_tensor(self.tensor)
        flexkv_logger.info("[host_buffer] release hugepage host buffer")
        self.is_hugepage = False


def alloc_mapped_host_tensor(num_elements: int, dtype: torch.dtype) -> torch.Tensor:
    """Allocate portable mapped host memory through CUDA or HIP runtime."""
    if num_elements <= 0:
        raise ValueError("num_elements must be positive")
    num_bytes = num_elements * dtype.itemsize
    host_ptr = ctypes.c_void_p()
    flags = CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED
    runtime_alloc = _runtime_symbol("cudaHostAlloc", "hipHostMalloc")
    runtime_free = _runtime_symbol("cudaFreeHost", "hipHostFree")
    err = runtime_alloc(
        ctypes.byref(host_ptr),
        ctypes.c_size_t(num_bytes),
        ctypes.c_uint(flags),
    )
    if err != 0 or not host_ptr.value:
        api = "hipHostMalloc" if _is_rocm() else "cudaHostAlloc"
        raise RuntimeError(f"{api}(mapped) failed with error code {err}")

    buf_type = ctypes.c_uint8 * num_bytes
    raw = buf_type.from_address(host_ptr.value)
    np_arr = np.frombuffer(raw, dtype=np.uint8, count=num_bytes)
    tensor = (
        torch.frombuffer(np_arr, dtype=torch.uint8, count=num_bytes)
        .view(dtype)[:num_elements]
    )
    weakref.finalize(tensor, runtime_free, host_ptr)
    return tensor


def _allocate_pinned_cpu_tensor(num_elements: int, dtype: torch.dtype) -> HostBufferHandle:
    return HostBufferHandle.pinned(alloc_mapped_host_tensor(num_elements, dtype))


def _fallback_to_pinned(
    num_elements: int,
    dtype: torch.dtype,
    reason: Exception,
) -> HostBufferHandle:
    flexkv_logger.warning(
        f"[host_buffer] fallback to pinned host buffer ({reason})"
    )
    return _allocate_pinned_cpu_tensor(num_elements, dtype)


def allocate_host_buffer(
    num_elements: int,
    dtype: torch.dtype,
    use_hugepage: bool,
    hugepage_size_bytes: int,
) -> HostBufferHandle:
    if not use_hugepage:
        return _allocate_pinned_cpu_tensor(num_elements, dtype)

    flexkv_logger.info("[host_buffer] attempt hugepage host buffer")

    hugepage_buf = None
    try:
        hugepage_buf = alloc_hugepage_tensor(
            num_elements=num_elements,
            dtype=dtype,
            page_size_bytes=hugepage_size_bytes,
        )
        cudaHostRegister(hugepage_buf)
    except Exception as e:
        if hugepage_buf is not None:
            free_hugepage_tensor(hugepage_buf)
        return _fallback_to_pinned(num_elements, dtype, e)

    flexkv_logger.info(
        f"[host_buffer] hugepage host buffer ready: "
        f"{hugepage_buf.numel() * hugepage_buf.element_size() / (1024 ** 3):.3f} GB"
    )
    return HostBufferHandle.hugepage(hugepage_buf)
