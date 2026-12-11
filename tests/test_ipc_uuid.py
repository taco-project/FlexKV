"""Minimal IPC contracts: preserve allocation identity or fail closed."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flexkv.common import ipc_uuid, memory_handle, platform


def rebuild_stub(tensor_type, shape, stride, offset, storage_type, dtype,
                 storage_device, handle):
    return storage_device, handle


@pytest.fixture
def devices(monkeypatch):
    uuids = ["device-a", "device-b"]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(uuids))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(
        uuid=uuids[index.index if isinstance(index, torch.device) else index]))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return uuids


@pytest.mark.parametrize("kernel_built", [True, False])
def test_export_preserves_default_or_remaps_host_only_uuid(devices, monkeypatch, kernel_built):
    monkeypatch.setattr(platform, "kernel_transfer_built", lambda: kernel_built)
    args = (None,) * 6 + (0, b"shared-allocation")
    monkeypatch.setattr(memory_handle.reductions, "reduce_tensor",
                        lambda tensor: (rebuild_stub, args))
    tensor = SimpleNamespace(device=torch.device("cuda:0"), is_cuda=True,
                             _typed_storage=lambda: SimpleNamespace(_share_cuda_=lambda: None))
    rebuild, packed, device = memory_handle.TensorSharedHandle._export_tensor_handle(tensor)
    assert device == tensor.device
    if kernel_built:
        assert rebuild is rebuild_stub and packed is args
    else:
        assert rebuild is ipc_uuid.rebuild_by_uuid
        devices.reverse()
        assert rebuild(*packed) == (1, b"shared-allocation")
        assert args[6] == 0


def test_missing_uuid_fails_before_rebuild(devices):
    args = (None,) * 6 + (0, b"shared-allocation")
    rebuild, packed = ipc_uuid.wrap_rebuild(rebuild_stub, args, 0)
    devices[0] = "different-device"
    with pytest.raises(RuntimeError, match="not visible"):
        rebuild(*packed)


def test_strict_host_only_ipc_does_not_fallback_or_copy(monkeypatch):
    monkeypatch.setattr(platform, "kernel_transfer_built", lambda: False)
    monkeypatch.setenv("FLEXKV_DISABLE_VMM_PROBE", "1")
    monkeypatch.setenv("FLEXKV_FORCE_DIRECT_IPC", "0")
    monkeypatch.setenv("FLEXKV_STRICT_IPC_MODE", "1")
    driver = SimpleNamespace(cuPointerGetAttribute=Mock(return_value=0))
    monkeypatch.setattr(memory_handle, "libcuda", driver)
    tensor = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"),
                             data_ptr=lambda: 0x10000, shape=(4,), dtype=torch.uint8,
                             numel=lambda: 4)
    handle = SimpleNamespace(
        _export_tensor_handle=Mock(side_effect=RuntimeError("export failed")),
        _export_cuda_ipc_handle=Mock(), _export_vmm=Mock())
    with pytest.raises(RuntimeError, match="forbids the fallback"):
        memory_handle.TensorSharedHandle._init_from_tensor(handle, tensor, -1, False)
    handle._export_cuda_ipc_handle.assert_not_called()
    handle._export_vmm.assert_not_called()
    driver.cuPointerGetAttribute.assert_not_called()
    imported = torch.empty(1, device="cpu")
    with pytest.raises(RuntimeError, match="shared allocation alias"):
        memory_handle.TensorSharedHandle._import_tensor_handle(
            lambda: imported, (), torch.device("cuda:0"))
