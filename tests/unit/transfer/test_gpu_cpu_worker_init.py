"""GPUCPUTransferWorker construction on CPU: device binding order and which host
buffers get pinned. CUDA resources are mocked; the worker's own __init__ runs."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.pool import PoolId
from flexkv.transfer.completion import CompletionContract
from flexkv.transfer.workers import gpu_cpu, runtime
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker, _Pool


@pytest.mark.parametrize("devices,expected", [(["cuda:3"], 3), (["cuda:4", "cuda:4"], 4)])
def test_device_is_bound_before_first_host_registration(monkeypatch, devices, expected):
    # Pinning before set_device attributes the pages to the wrong context (#258, #294).
    events = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: events.append(("set_device", d)))

    def register(_tensor):
        events.append(("register", None))
        raise InterruptedError

    monkeypatch.setattr(runtime, "cudaHostRegister", register)
    handles = [[SimpleNamespace(device=torch.device(d))] for d in devices]
    with pytest.raises(InterruptedError):
        GPUCPUTransferWorker(
            worker_id=0, transfer_conn=None, finished_ops_queue=None,
            op_buffer_tensor=torch.empty(0), gpu_blocks=handles, cpu_blocks=torch.empty(0),
            gpu_kv_layouts=[], cpu_kv_layout=None, dtype=torch.bfloat16,
            tp_group_size=len(devices))
    assert events == [("set_device", expected), ("register", None)]


@pytest.fixture
def create_worker(monkeypatch):
    registrations = []
    W = GPUCPUTransferWorker
    monkeypatch.setattr(W, "_ensure_cuda_device", lambda *a: None)
    monkeypatch.setattr(W, "_import_tensor_handles", lambda self, handles: handles)
    monkeypatch.setattr(W, "_register_host_tensor",
                        lambda self, tensor, label: registrations.append(tensor))
    monkeypatch.setattr(W, "_init_uniform", lambda self, *a, pool_id, **kw:
                        _Pool(pool_id=pool_id, name=pool_id.name, layer_members=[[], []]))
    monkeypatch.setattr(W, "_build_region_batch",
                        lambda self, layout: setattr(self, "region_batch", Mock()))
    monkeypatch.setattr(W, "_materialize_thread_groups", lambda self: None)
    monkeypatch.setattr(gpu_cpu, "receive_layer_eventfds", lambda *a, **kw: torch.tensor([3, 4]))
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "layerwise_completion_contract",
                        CompletionContract.PER_LAYER)
    cpu, swa, shared = torch.empty(16), torch.empty(8), torch.zeros((2, 4), dtype=torch.int64)
    gpu = SimpleNamespace(device=torch.device("cuda:0"))
    layout = SimpleNamespace(kv_dim=1, num_kv_heads=1, num_layer=2, type=None)

    def create(completion=None, socket=None, with_swa=False):
        kwargs = dict(worker_id=1, transfer_conn=Mock(), finished_ops_queue=Mock(),
                      op_buffer_tensor=shared, gpu_blocks=[[gpu]], cpu_blocks=cpu,
                      gpu_kv_layouts=[layout], cpu_kv_layout=layout, dtype=torch.float32,
                      tp_group_size=1, compressor=Mock(), completion=completion,
                      layerwise_eventfd_socket=socket)
        if with_swa:
            kwargs.update(swa_cpu_blocks=swa, swa_gpu_blocks=[[gpu]],
                          swa_cpu_kv_layout=layout, swa_gpu_kv_layouts=[layout])
        return GPUCPUTransferWorker(**kwargs)
    return create, registrations, shared, cpu, swa


@pytest.mark.parametrize("completion,socket,with_swa,pinned", [
    (None, None, False, True),
    (CompletionContract.WHOLE, None, True, True),
    ("per_layer", "test.sock", True, False),
    (None, "test.sock", False, False),
])
def test_per_layer_worker_does_not_pin_shared_op_buffer(
        create_worker, completion, socket, with_swa, pinned):
    # A per-layer worker never reads the shared op buffer (#311).
    create, registrations, shared, cpu, swa = create_worker
    worker = create(completion, socket, with_swa)
    assert worker._op_buffer_pinned is pinned
    assert any(t is shared for t in registrations) is pinned
    assert any(t is cpu for t in registrations)
    assert any(t is swa for t in registrations) is with_swa
