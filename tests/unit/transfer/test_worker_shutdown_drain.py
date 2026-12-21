"""Shutdown drains exactly the CUDA devices a worker/engine bound, per device and
under a deadline, and never unpins host memory a live DMA may still touch (#292).
torch.cuda is mocked; the production worker and engine methods run unchanged."""
import os
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flexkv.transfer import cuda_sync
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.workers import runtime
from flexkv.transfer.workers.gpu_cpu import GPUCPUTransferWorker


@pytest.fixture
def cuda(monkeypatch):
    tls = threading.local()
    tls.device = 6
    calls = []

    def select(device):
        tls.device = device
        calls.append(("select", device, threading.current_thread()))

    def sync(device=None):
        assert device == getattr(tls, "device", 0)
        calls.append(("sync", device, threading.current_thread()))

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", select)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(tls, "device", 0))
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return SimpleNamespace(calls=calls, sync=sync,
                           synced=lambda: sorted(d for a, d, _ in calls if a == "sync"))


def _drain(devices, timeout=2.0):
    return cuda_sync.synchronize_cuda_devices(devices, timeout, name="test")


@pytest.mark.parametrize("devices", [[], [0], [3, 5, 3]])
def test_drain_selects_each_device_in_its_own_daemon_thread(cuda, devices):
    assert _drain(devices)
    assert cuda.synced() == sorted(set(devices))
    for device in set(devices):
        calls = [(a, t) for a, d, t in cuda.calls if d == device]
        assert [a for a, _ in calls] == ["select", "sync"]
        assert calls[0][1] is calls[1][1] is not threading.current_thread()
        assert calls[0][1].daemon
    assert torch.cuda.current_device() == 6


@pytest.mark.parametrize("fault", ["set_device", "synchronize", "negative", "thread"])
def test_incomplete_drain_is_reported_and_other_devices_still_drain(cuda, monkeypatch, fault):
    devices, expected = [3, 5], [5]
    if fault in ("set_device", "synchronize"):
        original = getattr(torch.cuda, fault)

        def fail_on_3(device):
            if device == 3:
                raise RuntimeError("injected device failure")
            return original(device)

        monkeypatch.setattr(torch.cuda, fault, fail_on_3)
    elif fault == "negative":  # must not silently sync the default device instead
        devices = [-1, 5]
    else:
        monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError))
        expected = []
    assert not _drain(devices)
    assert cuda.synced() == expected


def test_hung_device_neither_blocks_others_nor_extends_deadline(cuda, monkeypatch):
    release, healthy, hung = threading.Event(), threading.Event(), threading.Event()

    def sync(device=None):
        if device == 3:
            hung.set()
            release.wait()
        else:
            cuda.sync(device)
            healthy.set()

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    started = time.monotonic()
    try:
        assert not _drain([3, 5], 0.1)
        assert time.monotonic() - started < 2.0
        assert hung.is_set() and healthy.wait(1.0)
    finally:
        release.set()


def _worker():
    worker = GPUCPUTransferWorker.__new__(GPUCPUTransferWorker)
    worker.worker_id = 17
    return worker


def test_worker_records_every_bound_device_even_when_import_fails(cuda):
    worker = _worker()

    def handle(device, fails=False):
        def get_tensor():
            assert device in worker._cuda_device_ids
            if fails:
                raise RuntimeError("IPC import failed")
            return object()
        return SimpleNamespace(device=torch.device("cuda", device), get_tensor=get_tensor)

    worker._import_tensor_handles([handle(3), handle(4)])
    with pytest.raises(RuntimeError, match="IPC import failed"):
        worker._import_tensor_handles([handle(5, fails=True)])
    for device in (None, -1, torch.device("cpu")):
        worker._ensure_cuda_device(device)
    assert worker._cuda_device_ids == {3, 4, 5}
    cuda.calls.clear()
    assert worker._drain_cuda_bounded(worker_id=17, timeout_s=2.0)
    assert cuda.synced() == [3, 4, 5]


def test_cpu_only_worker_does_not_claim_default_device(cuda, monkeypatch):
    # Recording current_device() here would make CPU workers wait on (and then
    # keep pinned memory for) a GPU 0 wedged by an unrelated process.
    monkeypatch.setattr(runtime, "cudaHostRegister", lambda tensor, **kw: None)
    worker = _worker()
    worker.op_buffer_tensor = torch.empty(1)
    worker._pin_op_buffer()
    assert worker._host_registered == [(worker.op_buffer_tensor, "op_buffer")]
    assert worker._cuda_device_ids == set()
    assert worker._drain_cuda_bounded(17, 2.0) and cuda.calls == []


@pytest.mark.parametrize("drained", [True, False])
def test_worker_unpins_only_after_successful_drain(monkeypatch, drained):
    events = []
    monkeypatch.setattr(runtime, "_undrained_host_regions", [])
    monkeypatch.setattr(runtime, "safe_cuda_host_unregister", lambda t, label: events.append(label))
    monkeypatch.setattr(runtime, "close_all_cuda_ipc_handles", lambda: events.append("close_ipc"))
    worker = _worker()
    worker._host_registered.extend([(object(), "first"), (object(), "second")])
    worker._op_buffer_pinned = True
    regions = list(worker._host_registered)
    worker._drain_cuda_bounded = lambda *a, **kw: events.append("drain") or drained
    worker.shutdown()
    worker.shutdown()
    if drained:
        assert events == ["drain", "worker=17 second", "worker=17 first", "close_ipc"]
        assert worker._host_registered == [] and not worker._op_buffer_pinned
        assert runtime._undrained_host_regions == []
    else:  # neither unpin nor close IPC mappings under a possibly live DMA
        assert events == ["drain"]
        assert worker._host_registered == regions and worker._op_buffer_pinned
        assert runtime._undrained_host_regions == [regions]


@pytest.mark.parametrize("registered", [True, False], ids=["main+swa", "partial-init"])
def test_engine_shutdown_drains_registered_main_and_swa_devices(cuda, registered):
    engine = object.__new__(TransferEngine)
    engine._running = True
    engine.shutdown_read_fd, engine.shutdown_write_fd = os.pipe()
    engine._scheduler_thread = SimpleNamespace(join=lambda **kw: None)
    engine._collect_worker_handles = lambda: []
    engine._shutdown_worker_handles = lambda handles: None
    engine.finished_ops_queue = queue.Queue()
    if registered:
        engine.gpu_handle_groups = {"tp": [SimpleNamespace(gpu_device_id=d) for d in [3, 5]]}
        engine._swa_gpu_handles = {"swa": [SimpleNamespace(gpu_device_id=d)
                                           for d in [5, 7, None]]}
    engine.shutdown()
    assert cuda.synced() == ([3, 5, 7] if registered else [])
    assert torch.cuda.current_device() == 6
