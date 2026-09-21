import os
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not bool(getattr(torch.version, "hip", None)), reason="requires ROCm PyTorch"
)


def test_rocm_backend_capabilities():
    from flexkv import c_ext
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV

    # Backend selection and per-direction overrides are covered in
    # test_transfer_backend_config.py, independently of the runner environment.
    assert GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d == bool(
        int(os.getenv('FLEXKV_ENABLE_CE_MEMCPY2D', '0')))
    assert not hasattr(c_ext, "GDSManager")
    assert not hasattr(c_ext, "ANSTransferContext")


def test_rocm_host_runtime_selection():
    from flexkv.transfer import host_buffer

    assert host_buffer._is_rocm()


def _classic_layout(num_layers=1, num_blocks=2, chunk_size=1024):
    """VLLM layout: one ptr per layer; K/V packed via kv_stride."""
    gpu_block_stride = chunk_size
    gpu_kv_stride = num_blocks * chunk_size
    gpu_layer_stride = 2 * gpu_kv_stride
    cpu_block_stride = chunk_size
    cpu_kv_stride = num_blocks * chunk_size
    cpu_layer_stride = 2 * cpu_kv_stride
    return {
        "num_layers": num_layers,
        "num_blocks": num_blocks,
        "chunk_size": chunk_size,
        "gpu_block_stride": gpu_block_stride,
        "gpu_kv_stride": gpu_kv_stride,
        "gpu_layer_stride": gpu_layer_stride,
        "cpu_block_stride": cpu_block_stride,
        "cpu_kv_stride": cpu_kv_stride,
        "cpu_layer_stride": cpu_layer_stride,
        "cpu_elems": cpu_layer_stride // 8,
    }


def _assert_classic_roundtrip(gpu_tensors, cpu_tensor, layout, is_h2d):
    n = layout["chunk_size"] // 8
    for block in range(layout["num_blocks"]):
        for kv in range(2):
            cpu_off = (
                kv * layout["cpu_kv_stride"] + block * layout["cpu_block_stride"]
            ) // 8
            gpu_off = (
                kv * layout["gpu_kv_stride"] + block * layout["gpu_block_stride"]
            ) // 8
            gpu_slice = gpu_tensors[0][gpu_off : gpu_off + n].cpu()
            cpu_slice = cpu_tensor[cpu_off : cpu_off + n]
            assert torch.equal(gpu_slice, cpu_slice), (
                f"mismatch block={block} kv={kv} h2d={is_h2d}"
            )


def test_rocm_classic_kernel_path_accepted():
    """use_ce_transfer=False must not raise; it launches the classic CTA kernel."""
    from flexkv.c_ext import transfer_kv_blocks

    layout = _classic_layout()
    # Classic kernel reads host metadata from device; pin_memory is UVA-safe.
    gpu_tensors = [
        torch.zeros(layout["gpu_layer_stride"] // 8, dtype=torch.int64, device="cuda")
        for _ in range(layout["num_layers"])
    ]
    gpu_tensor_ptrs = torch.tensor(
        [t.data_ptr() for t in gpu_tensors], dtype=torch.int64
    ).pin_memory()
    cpu_tensor = torch.arange(layout["cpu_elems"], dtype=torch.int64).pin_memory()
    gpu_block_ids = torch.arange(layout["num_blocks"], dtype=torch.int64).pin_memory()
    cpu_block_ids = torch.arange(layout["num_blocks"], dtype=torch.int64).pin_memory()

    transfer_kv_blocks(
        gpu_block_id_tensor=gpu_block_ids,
        gpu_tensor_ptrs_tensor=gpu_tensor_ptrs,
        gpu_kv_stride_in_bytes=layout["gpu_kv_stride"],
        gpu_block_stride_in_bytes=layout["gpu_block_stride"],
        gpu_layer_stride_in_bytes=layout["gpu_layer_stride"],
        cpu_block_id_tensor=cpu_block_ids,
        cpu_tensor=cpu_tensor,
        cpu_kv_stride_in_bytes=layout["cpu_kv_stride"],
        cpu_layer_stride_in_bytes=layout["cpu_layer_stride"],
        cpu_block_stride_in_bytes=layout["cpu_block_stride"],
        chunk_size_in_bytes=layout["chunk_size"],
        start_layer_id=0,
        num_layers=layout["num_layers"],
        transfer_num_cta=1,
        is_host_to_device=True,
        use_ce_transfer=False,
        kv_dim=2,
        num_kv_heads=2,
        gpu_block_type=0,
        sync=True,
    )
    torch.cuda.synchronize()
    _assert_classic_roundtrip(gpu_tensors, cpu_tensor, layout, is_h2d=True)


@pytest.mark.parametrize("is_h2d", [True, False], ids=["h2d", "d2h"])
def test_rocm_classic_kernel_hip_host_register(is_h2d):
    """Production path: pageable + hipHostRegister(Mapped) must work with classic.

    On MI3xx (xnack-), registered pageable host VA != mapped device VA. Classic
    must translate via hipHostGetDevicePointer before the CTA kernel launch.
    """
    from flexkv.c_ext import transfer_kv_blocks
    from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister

    layout = _classic_layout()
    gpu_tensors = [
        torch.zeros(layout["gpu_layer_stride"] // 8, dtype=torch.int64, device="cuda")
        for _ in range(layout["num_layers"])
    ]
    # Intentionally pageable (not pin_memory): matches SharedOpPool / CPUAllocator.
    gpu_tensor_ptrs = torch.tensor(
        [t.data_ptr() for t in gpu_tensors], dtype=torch.int64
    )
    cpu_tensor = torch.arange(layout["cpu_elems"], dtype=torch.int64)
    gpu_block_ids = torch.arange(layout["num_blocks"], dtype=torch.int64)
    cpu_block_ids = torch.arange(layout["num_blocks"], dtype=torch.int64)
    registered = [gpu_tensor_ptrs, cpu_tensor, gpu_block_ids, cpu_block_ids]
    for t in registered:
        cudaHostRegister(t)

    try:
        if is_h2d:
            for t in gpu_tensors:
                t.zero_()
        else:
            pattern = torch.arange(layout["cpu_elems"], dtype=torch.int64, device="cuda")
            # Seed device buffers so D2H has known payload.
            for block in range(layout["num_blocks"]):
                for kv in range(2):
                    gpu_off = (
                        kv * layout["gpu_kv_stride"]
                        + block * layout["gpu_block_stride"]
                    ) // 8
                    cpu_off = (
                        kv * layout["cpu_kv_stride"]
                        + block * layout["cpu_block_stride"]
                    ) // 8
                    n = layout["chunk_size"] // 8
                    gpu_tensors[0][gpu_off : gpu_off + n].copy_(
                        pattern[cpu_off : cpu_off + n]
                    )
            cpu_tensor.zero_()

        transfer_kv_blocks(
            gpu_block_id_tensor=gpu_block_ids,
            gpu_tensor_ptrs_tensor=gpu_tensor_ptrs,
            gpu_kv_stride_in_bytes=layout["gpu_kv_stride"],
            gpu_block_stride_in_bytes=layout["gpu_block_stride"],
            gpu_layer_stride_in_bytes=layout["gpu_layer_stride"],
            cpu_block_id_tensor=cpu_block_ids,
            cpu_tensor=cpu_tensor,
            cpu_kv_stride_in_bytes=layout["cpu_kv_stride"],
            cpu_layer_stride_in_bytes=layout["cpu_layer_stride"],
            cpu_block_stride_in_bytes=layout["cpu_block_stride"],
            chunk_size_in_bytes=layout["chunk_size"],
            start_layer_id=0,
            num_layers=layout["num_layers"],
            transfer_num_cta=1,
            is_host_to_device=is_h2d,
            use_ce_transfer=False,
            kv_dim=2,
            num_kv_heads=2,
            gpu_block_type=0,
            sync=True,
        )
        torch.cuda.synchronize()

        if is_h2d:
            _assert_classic_roundtrip(gpu_tensors, cpu_tensor, layout, is_h2d=True)
        else:
            expected = torch.arange(layout["cpu_elems"], dtype=torch.int64)
            assert torch.equal(cpu_tensor, expected)
    finally:
        for t in registered:
            try:
                cudaHostUnregister(t)
            except Exception:
                pass

def test_cudahost_chunk_aligns_to_block_stride(monkeypatch):
    """Register chunk size must round down to a multiple of CPU block stride."""
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "8")
    from flexkv.transfer.host_buffer import _get_cudahost_chunk_bytes

    raw = _get_cudahost_chunk_bytes(0)
    block_stride = 2283008  # DSV4-like BLOCKFIRST total_block_bytes
    aligned = _get_cudahost_chunk_bytes(block_stride)
    assert raw > 0
    assert aligned > 0
    assert aligned <= raw
    assert aligned % block_stride == 0
    assert raw % block_stride != 0  # otherwise the alignment would be a no-op


@pytest.mark.parametrize("is_h2d", [True, False], ids=["h2d", "d2h"])
def test_rocm_classic_kernel_chunked_host_register(is_h2d, monkeypatch):
    """Chunked hipHostRegister must remain usable with classic CTA kernels.

    Device VAs from separate hipHostRegister chunks are not linearly contiguous.
    Classic path must translate via the published per-chunk device-base table.
    Register chunks are aligned to the CPU block stride so transfers never
    straddle a register boundary.
    """
    # ~1 MiB chunks so a small test buffer spans multiple register regions.
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(1.0 / 1024.0))

    from flexkv.c_ext import transfer_kv_blocks
    from flexkv.transfer.host_buffer import (
        _get_cudahost_chunk_bytes,
        cudaHostRegister,
        cudaHostUnregister,
    )

    # Layout large enough that some blocks start past the first register chunk.
    chunk_size = 4096
    reg_chunk = _get_cudahost_chunk_bytes(align_bytes=chunk_size)
    assert reg_chunk > 0
    assert reg_chunk % chunk_size == 0
    num_blocks = max(4, (reg_chunk // chunk_size) + 2)
    layout = _classic_layout(num_layers=1, num_blocks=num_blocks, chunk_size=chunk_size)
    assert layout["cpu_elems"] * 8 > reg_chunk

    gpu_tensors = [
        torch.zeros(layout["gpu_layer_stride"] // 8, dtype=torch.int64, device="cuda")
        for _ in range(layout["num_layers"])
    ]
    gpu_tensor_ptrs = torch.tensor(
        [t.data_ptr() for t in gpu_tensors], dtype=torch.int64
    )
    cpu_tensor = torch.arange(layout["cpu_elems"], dtype=torch.int64)
    # Transfer only high block ids that live past the first register chunk.
    first_cross = reg_chunk // chunk_size
    cpu_block_ids = torch.tensor(
        [first_cross, first_cross + 1], dtype=torch.int64
    )
    gpu_block_ids = torch.arange(cpu_block_ids.numel(), dtype=torch.int64)

    # CPU KV buffer must be registered with block-stride alignment; metadata
    # tensors stay on the unaligned path (single-chunk for these sizes).
    cudaHostRegister(cpu_tensor, align_bytes=layout["cpu_block_stride"])
    registered = [gpu_tensor_ptrs, cpu_tensor, gpu_block_ids, cpu_block_ids]
    for t in (gpu_tensor_ptrs, gpu_block_ids, cpu_block_ids):
        cudaHostRegister(t)

    try:
        if is_h2d:
            for t in gpu_tensors:
                t.zero_()
        else:
            pattern = torch.arange(layout["cpu_elems"], dtype=torch.int64, device="cuda")
            for i, cpu_block in enumerate(cpu_block_ids.tolist()):
                for kv in range(2):
                    gpu_off = (
                        kv * layout["gpu_kv_stride"]
                        + i * layout["gpu_block_stride"]
                    ) // 8
                    cpu_off = (
                        kv * layout["cpu_kv_stride"]
                        + cpu_block * layout["cpu_block_stride"]
                    ) // 8
                    n = layout["chunk_size"] // 8
                    gpu_tensors[0][gpu_off : gpu_off + n].copy_(
                        pattern[cpu_off : cpu_off + n]
                    )
            cpu_tensor.zero_()

        transfer_kv_blocks(
            gpu_block_id_tensor=gpu_block_ids,
            gpu_tensor_ptrs_tensor=gpu_tensor_ptrs,
            gpu_kv_stride_in_bytes=layout["gpu_kv_stride"],
            gpu_block_stride_in_bytes=layout["gpu_block_stride"],
            gpu_layer_stride_in_bytes=layout["gpu_layer_stride"],
            cpu_block_id_tensor=cpu_block_ids,
            cpu_tensor=cpu_tensor,
            cpu_kv_stride_in_bytes=layout["cpu_kv_stride"],
            cpu_layer_stride_in_bytes=layout["cpu_layer_stride"],
            cpu_block_stride_in_bytes=layout["cpu_block_stride"],
            chunk_size_in_bytes=layout["chunk_size"],
            start_layer_id=0,
            num_layers=layout["num_layers"],
            transfer_num_cta=1,
            is_host_to_device=is_h2d,
            use_ce_transfer=False,
            kv_dim=2,
            num_kv_heads=2,
            gpu_block_type=0,
            sync=True,
        )
        torch.cuda.synchronize()

        n = layout["chunk_size"] // 8
        for i, cpu_block in enumerate(cpu_block_ids.tolist()):
            for kv in range(2):
                gpu_off = (
                    kv * layout["gpu_kv_stride"] + i * layout["gpu_block_stride"]
                ) // 8
                cpu_off = (
                    kv * layout["cpu_kv_stride"]
                    + cpu_block * layout["cpu_block_stride"]
                ) // 8
                expected = torch.arange(cpu_off, cpu_off + n, dtype=torch.int64)
                if is_h2d:
                    gpu_slice = gpu_tensors[0][gpu_off : gpu_off + n].cpu()
                    assert torch.equal(gpu_slice, expected), (
                        f"chunked classic H2D mismatch block={cpu_block} kv={kv}"
                    )
                else:
                    assert torch.equal(
                        cpu_tensor[cpu_off : cpu_off + n], expected
                    ), (
                        f"chunked classic D2H mismatch block={cpu_block} kv={kv}"
                    )
    finally:
        for t in registered:
            try:
                cudaHostUnregister(t)
            except Exception:
                pass


def test_op_buffer_register_chunk_keeps_rows_intact():
    """Block-id rows are mapped per view, so a row must not straddle a chunk."""
    from flexkv.common.ring_buffer import SharedOpPool
    from flexkv.transfer.host_buffer import _align_cudahost_chunk_bytes

    # An awkward block count must still give a page-aligned row pitch. Otherwise
    # the align quantum becomes lcm(pitch, page) -- up to 512x the pitch -- and
    # only an impractically large FLEXKV_CUDAHOST_CHUNK_SIZE_GB would be usable.
    pool = SharedOpPool(4, 4099)
    buffer = pool.get_buffer()
    row_bytes = buffer.stride(0) * buffer.element_size()
    assert pool.max_block_num >= 4099
    assert row_bytes % 4096 == 0

    requested = 256 * 1024 ** 2
    chunk = _align_cudahost_chunk_bytes(requested, row_bytes)
    assert chunk % row_bytes == 0
    assert chunk % 4096 == 0
    # Quantum equals the pitch, so rounding loses less than one row.
    assert requested - chunk < row_bytes


def test_chunked_classic_rejects_boundary_crossing_geometry(monkeypatch):
    """A layout whose layer stride escapes the block window must be refused.

    The kernel resolves a single device base per transfer, so it is only usable
    when every (layer, kv) offset stays inside one block-stride window. Violating
    that has to raise at launch rather than fault on the GPU.
    """
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(1.0 / 1024.0))

    from flexkv.c_ext import transfer_kv_blocks
    from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister

    chunk_size = 4096
    cpu_block_stride = 2 * chunk_size
    num_layers = 4  # layer 3 lands a full block past its own block window

    gpu_tensors = [
        torch.zeros(1 << 16, dtype=torch.int64, device="cuda")
        for _ in range(num_layers)
    ]
    gpu_tensor_ptrs = torch.tensor(
        [t.data_ptr() for t in gpu_tensors], dtype=torch.int64
    )
    # Large enough that the 1 MiB register chunk size actually splits it.
    cpu_tensor = torch.zeros(1 << 19, dtype=torch.int64)
    gpu_block_ids = torch.zeros(1, dtype=torch.int64)
    cpu_block_ids = torch.zeros(1, dtype=torch.int64)

    cudaHostRegister(cpu_tensor, align_bytes=cpu_block_stride)
    registered = [cpu_tensor, gpu_tensor_ptrs, gpu_block_ids, cpu_block_ids]
    for t in (gpu_tensor_ptrs, gpu_block_ids, cpu_block_ids):
        cudaHostRegister(t)

    try:
        with pytest.raises(RuntimeError, match="cross a register boundary"):
            transfer_kv_blocks(
                gpu_block_id_tensor=gpu_block_ids,
                gpu_tensor_ptrs_tensor=gpu_tensor_ptrs,
                gpu_kv_stride_in_bytes=chunk_size,
                gpu_block_stride_in_bytes=chunk_size,
                gpu_layer_stride_in_bytes=2 * chunk_size,
                cpu_block_id_tensor=cpu_block_ids,
                cpu_tensor=cpu_tensor,
                cpu_kv_stride_in_bytes=chunk_size,
                cpu_layer_stride_in_bytes=chunk_size,
                cpu_block_stride_in_bytes=cpu_block_stride,
                chunk_size_in_bytes=chunk_size,
                start_layer_id=0,
                num_layers=num_layers,
                transfer_num_cta=1,
                is_host_to_device=True,
                use_ce_transfer=False,
                kv_dim=2,
                num_kv_heads=2,
                gpu_block_type=0,
                sync=True,
            )
    finally:
        for t in registered:
            try:
                cudaHostUnregister(t)
            except Exception:
                pass
