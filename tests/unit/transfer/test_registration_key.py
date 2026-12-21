"""TransferManager GPU registration is keyed by (dp_client_id, intra_client_id),
not CUDA device id; sleep/wake waits for every GPU (#258, #279, #293)."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq

from flexkv.common.config import LayerGroupSpec, ModelConfig
from flexkv.server.request import RegisterTPClientRequest
from flexkv.transfer_manager import TransferManager


def _request(dp_client_id, intra_client_id, device_id, handles=()):
    return RegisterTPClientRequest(dp_client_id=dp_client_id, pp_rank=0,
                                   intra_client_id=intra_client_id, device_id=device_id,
                                   handles=list(handles), gpu_layout=object())


def _manager() -> TransferManager:
    manager = TransferManager.__new__(TransferManager)
    for name in ("all_gpu_layouts", "all_gpu_blocks", "gpu_worker_key_mapping",
                 "gpu_device_id_mapping", "all_gpu_layouts_per_group",
                 "all_gpu_blocks_per_group", "all_swa_gpu_blocks", "all_swa_gpu_layouts",
                 "all_swa_gpu_layouts_per_group", "all_swa_gpu_blocks_per_group"):
        setattr(manager, name, {})
    manager.swa_layer_groups = None
    manager.model_config = ModelConfig()
    return manager


def test_sleep_wake_remaps_only_after_all_gpus_report():
    manager = _manager()
    manager.expected_gpus = 2
    manager._gpu_suspended = False
    manager._pending_suspend_registrations = set()
    manager._pending_resume_registrations = {}
    manager.all_gpu_blocks = {(0, 0): ["old0"], (0, 1): ["old1"]}
    manager.all_gpu_layouts = {(0, 0): "layout0", (0, 1): "layout1"}
    manager.gpu_worker_key_mapping = {(0, 0): "worker", (0, 1): "worker"}
    gpu = {d: SimpleNamespace(data=[f"old{d}"], kv_layout=f"layout{d}") for d in (0, 1)}
    manager.storage_engine = SimpleNamespace(get_storage_handle=lambda _t, d: gpu[d])
    calls = []
    manager.transfer_engine = SimpleNamespace(
        suspend_gpu_mappings=lambda: calls.append("suspend") or 4,
        resume_gpu_mappings=lambda groups: calls.append("resume") or 4)

    control = manager.handle_gpu_control
    first = control({"type": "suspend_gpu", "registration_key": (0, 0)})
    assert (first["ready"], first["registered"], calls) == (False, 1, [])
    assert control({"type": "suspend_gpu", "registration_key": (0, 1)}) == {
        "ok": True, "ready": True, "registered": 2, "released_mappings": 4}

    partial = control({"type": "resume_gpu", "registration": _request(0, 0, 0, ["new0"])})
    assert partial["ready"] is False and calls == ["suspend"]
    complete = control({"type": "resume_gpu", "registration": _request(0, 1, 1, ["new1"])})
    assert complete["ready"] is True and complete["imported_mappings"] == 4
    assert manager._gpu_suspended is False and calls == ["suspend", "resume"]
    assert (gpu[0].data, gpu[1].data) == (["new0"], ["new1"])


def test_gpu_control_drains_all_queued_requests():
    manager = _manager()
    socket = manager.gpu_control_socket = Mock()
    socket.recv_pyobj.side_effect = [{"worker": w} for w in range(8)] + [zmq.Again()]
    manager.handle_gpu_control = lambda request: {"ok": True, "worker": request["worker"]}
    assert manager.drain_gpu_control_requests() == 8
    assert [c.args[0]["worker"] for c in socket.send_pyobj.call_args_list] == list(range(8))


def test_registration_key_distinguishes_replicas_and_rejects_duplicates():
    manager = _manager()
    for request in (_request(0, 0, 0), _request(1, 0, 0), _request(2, 3, 4), _request(2, 3, 5)):
        manager._handle_gpu_blocks_registration(request)
    assert set(manager.all_gpu_blocks) == {(0, 0), (1, 0), (2, 3)}
    assert manager.gpu_device_id_mapping == {(0, 0): 0, (1, 0): 0, (2, 3): 4}


def test_compact_layer_groups_must_match_across_registrations():
    def group(indices):
        return LayerGroupSpec(num_layers=len(indices), num_kv_heads=1, head_size=8448,
                              layer_indices=indices, compress_ratio=64, dtype=torch.uint8)

    manager = _manager()
    manager.model_config.layer_groups = [group([0, 2])]
    mismatched = _request(0, 1, 1)
    mismatched.layer_groups = [group([0])]
    with pytest.raises(ValueError, match="differ across GPU registrations"):
        manager._handle_gpu_blocks_registration(mismatched)
    assert mismatched.registration_key not in manager.all_gpu_blocks
