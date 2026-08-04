import pytest
import torch


pytestmark = pytest.mark.skipif(
    not bool(getattr(torch.version, "hip", None)), reason="requires ROCm PyTorch"
)


def test_rocm_backend_defaults_to_ce():
    from flexkv import c_ext
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV

    # Product default remains CE (SDMA); classic kernel is opt-in via env=0.
    assert GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_h2d
    assert GLOBAL_CONFIG_FROM_ENV.use_ce_transfer_d2h
    assert not GLOBAL_CONFIG_FROM_ENV.enable_ce_memcpy2d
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
        is_mla=False,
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
            is_mla=False,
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
