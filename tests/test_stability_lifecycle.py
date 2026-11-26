"""Ported stability regressions: real task methods and subprocess error pipe.

The storage planner and GPU operations are mocked; no model or GPU is started.
"""
from collections import deque
import multiprocessing as mp
import os
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from flexkv.kvtask import KVTask, KVTaskEngine, KVTaskManager, TaskStatus, TaskType
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.transfer.transfer_engine import TransferEngine
from flexkv.transfer.worker import MooncakeStoreTransferWorker, TransferWorkerBase
import flexkv.storage.allocator as allocator
import flexkv.transfer_manager as tm


def test_prefetch_queue_replans_after_publish_and_retains_cancelled_dma():
    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.tasks = {}
    engine.prefetch_tasks = {}
    engine.graph_to_task = {}
    engine.max_inflight_prefetches = 1
    engine._prefetch_queue = deque()
    engine.task_id_lock = threading.Lock()
    engine.task_id_counter = 0
    engine._log_task_created = lambda task: None
    engine._log_task_terminal = lambda *args: None
    engine._finalize_prefetch_return_mask = lambda task: None
    allocations, published, aborted = [], set(), []

    class Plan:
        def __init__(self, key, tid):
            self.key, self.tid = key, tid

        def __call__(self):
            published.add(self.key)

        def abort(self):
            aborted.append(self.tid)

    def create(tid, tokens, dp_client_id, namespace, swa_aware):
        key = (tuple(tokens[:64]), tuple(namespace or []))
        need = key not in published
        if need:
            allocations.append(tid)
        graph = NS(graph_id=tid, num_ops=int(need))
        engine.tasks[tid] = KVTask(
            tid, TaskType.PREFETCH, -1, False, TaskStatus.READY, tokens,
            None, None, graph, np.full(len(tokens), need, dtype=bool),
            Plan(key, tid), {},
        )
        engine.graph_to_task[tid] = tid

    engine.create_prefetch_task = create
    engine._launch_task = lambda tid: (
        engine.check_task_ready(tid) if not engine.tasks[tid].is_completed() else None
    )
    engine._remove_graph_mapping = lambda gid, tid: engine.graph_to_task.pop(gid, None)
    tokens = np.arange(128)
    ids = [engine.prefetch_async(tokens, namespace=['a']) for _ in range(4)]
    assert len(allocations) == 1
    assert not engine.check_completed(ids[1])
    engine._cancel_task(ids[2])
    assert ids[2] not in engine.tasks
    engine._mark_completed(ids[0])
    engine._pump_prefetch_queue()
    assert len(allocations) == 1
    assert all(engine.tasks[i].is_completed() for i in (ids[0], ids[1], ids[3]))
    other = engine.prefetch_async(tokens, namespace=['b'])
    assert len(allocations) == 2
    engine._cancel_task(other)
    assert other in engine.tasks and other in engine.graph_to_task
    assert aborted == []
    assert engine.tasks[other].status == TaskStatus.RUNNING
    engine._mark_completed(other)
    assert other not in engine.tasks and other not in engine.graph_to_task
    assert aborted == [other]
    assert (tuple(tokens[:64]), ('b',)) not in published


def test_busy_reset_does_not_drop_owned_blocks():
    engine = KVTaskEngine.__new__(KVTaskEngine)
    task = NS(is_completed=lambda: False)
    engine.tasks = {1: task}
    engine.cache_engine = MagicMock()
    with pytest.raises(RuntimeError, match='requires drained transfers'):
        engine.reset_cache()
    assert engine.tasks == {1: task}
    assert not engine.cache_engine.mock_calls


def test_task_constructor_has_no_phantom_dictionary_entries():
    import flexkv.kvtask as module

    cfg = NS(enable_cpu=True, enable_remote=True, enable_gds=False,
             enable_kv_sharing=False, enable_nixl=False)
    model = NS(use_trtllm_subprocess=False, nnodes=1)
    with patch.object(module, 'GlobalCacheEngine', return_value=NS()), patch.object(
        module, 'TransferManagerHandle', return_value=NS(shutdown=lambda: None)
    ):
        manager = KVTaskManager(model, cfg)
    assert manager.tasks == {} and manager.prefetch_tasks == {}


def _initialization_failure(handle):
    def fail(*args, **kwargs):
        raise RuntimeError('injected initialization failure')

    tm.TransferManager = fail
    handle._process_worker(
        handle.model_config, handle.cache_config, handle.command_child_conn,
        handle.result_child_conn, handle.gpu_register_port, handle.ready_event,
        handle.start_event, handle.error_child_conn,
    )


@pytest.mark.skipif('fork' not in mp.get_all_start_methods(), reason='requires fork')
def test_initialization_error_reaches_parent_and_child_exits():
    handle = tm.TransferManagerInterProcessHandle(NS(tp_size=1, dp_size=1), NS(), '/tmp/unused')
    handle.process = mp.get_context('fork').Process(target=_initialization_failure, args=(handle,))
    handle.process.start()
    try:
        deadline = time.monotonic() + 5
        error = None
        while time.monotonic() < deadline:
            try:
                handle.is_ready()
            except RuntimeError as exc:
                error = str(exc)
                break
            time.sleep(0.01)
        assert error and 'injected initialization failure' in error
        handle.process.join(timeout=3)
        assert handle.process.exitcode not in (None, 0)
    finally:
        if handle.process.is_alive():
            handle.process.terminate()
            handle.process.join(timeout=3)
        handle.shutdown()


def test_start_wait_has_deadline(monkeypatch):
    handle = tm.TransferManagerInterProcessHandle.__new__(tm.TransferManagerInterProcessHandle)
    handle._start_process = lambda: None
    handle._check_worker_health = lambda: None
    handle.start_event = threading.Event()
    monkeypatch.setenv('FLEXKV_WORKER_SPAWN_TIMEOUT_S', '0.01')
    monkeypatch.setenv('MPI4PY_RC_INITIALIZE', 'true')
    with pytest.raises(TimeoutError, match='did not start'):
        handle.start()
    assert os.environ['MPI4PY_RC_INITIALIZE'] == 'true'


@pytest.mark.parametrize('fail_wrap', [False, True])
def test_hugepage_failure_removes_only_new_file_and_closes_fd(tmp_path, monkeypatch, fail_wrap):
    path = tmp_path / 'owned-hugepage'
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    path.unlink()
    mapping = MagicMock()
    monkeypatch.setattr(allocator, '_create_hugetlbfs_file', lambda size: fd)
    if fail_wrap:
        monkeypatch.setattr(allocator.mmap, 'mmap', lambda *a, **k: mapping)
        monkeypatch.setattr(allocator, '_wrap_mmap_tensor', MagicMock(side_effect=OSError('injected wrap')))
    else:
        monkeypatch.setattr(allocator.mmap, 'mmap', MagicMock(side_effect=OSError('injected mmap')))
    with pytest.raises(OSError, match='injected'):
        allocator.alloc_hugepage_tensor(4096, torch.uint8, shareable=True)
    assert not path.exists()
    with pytest.raises(OSError):
        os.fstat(fd)
    if fail_wrap:
        mapping.close.assert_called_once()


def test_shared_worker_has_one_shutdown_owner():
    process = object()
    first, alias = NS(process=process), NS(process=process)
    other = NS(process=object())
    engine = NS(_worker_map={'put': first, 'get': alias}, _swa_worker_map={'swa': other})
    assert TransferEngine._collect_worker_handles(engine) == [first, other]


def test_split_mrs_unregister_once_in_reverse_order():
    worker = MooncakeStoreTransferWorker.__new__(MooncakeStoreTransferWorker)
    calls = []
    worker.mooncake_client = NS(
        shutdown_get_workers=lambda: calls.append("drain"),
        unregister_buffer=lambda ptr: calls.append(ptr),
    )
    worker._mooncake_registered_regions = [(100, 32), (132, 32), (164, 32)]
    with patch.object(TransferWorkerBase, 'shutdown', lambda self: None):
        worker.shutdown()
        worker.shutdown()
    assert calls == ["drain", 164, 132, 100, "drain"]


def test_idle_connector_polls_detached_tasks():
    manager = NS(kv_task_engine=NS(_runtime=None), try_wait=MagicMock())
    connector = NS(_sync_ctx=NS(is_sync_leader=True), kv_manager=manager, _launched_load_tids={})
    FlexKVConnector.drain_launched_loads(connector)
    manager.try_wait.assert_called_once_with(task_ids=[])


def test_idle_connector_delegates_detached_poll_to_owner():
    runtime = NS(try_call=MagicMock())
    engine = NS(_runtime=runtime, graph_to_task={}, _prefetch_queue=deque())
    manager = NS(kv_task_engine=engine, try_wait=MagicMock())
    connector = NS(_sync_ctx=NS(is_sync_leader=True), kv_manager=manager, _launched_load_tids={})

    FlexKVConnector.drain_launched_loads(connector)

    runtime.try_call.assert_called_once()
    manager.try_wait.assert_not_called()
    poll, = runtime.try_call.call_args.args
    poll()
    manager.try_wait.assert_called_once_with(task_ids=[])
