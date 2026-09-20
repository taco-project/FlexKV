import pytest
import torch
from types import SimpleNamespace

from flexkv.transfer import worker


class RegistrationStopped(Exception):
    pass


def stop_at_first_host_registration(monkeypatch, events):
    monkeypatch.setattr(
        worker.torch.cuda,
        "set_device",
        lambda device: events.append(("set_device", device)),
    )

    def register(_self, _tensor, label="", align_bytes=0):
        events.append(("register", None))
        raise RegistrationStopped

    monkeypatch.setattr(worker.TransferWorkerBase, "_register_host_tensor", register)
    monkeypatch.setattr(worker, "host_register_align_bytes", lambda *args: 0)
    # IPC import follows the initial device bind. Keep this test GPU-free.
    monkeypatch.setattr(worker.TransferWorkerBase, "_import_tensor_handles",
                        lambda _self, handles: handles)


def test_gpu_cpu_worker_selects_device_before_host_registration(monkeypatch):
    events = []
    stop_at_first_host_registration(monkeypatch, events)

    with pytest.raises(RegistrationStopped):
        worker.GPUCPUTransferWorker(
            worker_id=0,
            transfer_conn=None,
            finished_ops_queue=None,
            op_buffer_tensor=torch.empty(0),
            gpu_blocks=[],
            cpu_blocks=torch.empty(0),
            gpu_kv_layout=None,
            cpu_kv_layout=None,
            dtype=torch.bfloat16,
            gpu_device_id=3,
        )

    assert events == [("set_device", 3), ("register", None)]


def test_tp_worker_selects_registered_device_before_host_registration(monkeypatch):
    events = []
    stop_at_first_host_registration(monkeypatch, events)
    handle = type("Handle", (), {"device": torch.device("cuda:4")})()

    with pytest.raises(RegistrationStopped):
        worker.tpGPUCPUTransferWorker(
            worker_id=0,
            transfer_conn=None,
            finished_ops_queue=None,
            op_buffer_tensor=torch.empty(0),
            gpu_blocks=[[handle], [handle]],
            cpu_blocks=torch.empty(0),
            gpu_kv_layouts=[SimpleNamespace(kv_dim=1, num_kv_heads=1)] * 2,
            cpu_kv_layout=None,
            dtype=torch.bfloat16,
            tp_group_size=2,
        )

    assert events == [
        ("set_device", 4),
        ("register", None),
    ]
