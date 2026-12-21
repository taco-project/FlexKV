"""Transfer-manager subprocess startup: child init errors reach the parent and the
child is reaped; spawn deadlines are bounded (#306)."""
import multiprocessing as mp
import os
import signal
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import flexkv.transfer_manager as tm
from flexkv.integration.sglang.connector import FlexKVConnector

needs_fork = pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="needs fork")


def _handle():
    return tm.TransferManagerInterProcessHandle(NS(tp_size=1, dp_size=1), NS(), "/tmp/unused")


def _fail_in_child(handle):
    def fail(*args):
        assert signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL
        raise RuntimeError("injected initialization failure")

    tm.TransferManager = fail
    handle._process_worker(handle.model_config, handle.cache_config, handle.command_child_conn,
                           handle.result_child_conn, handle.gpu_register_port,
                           handle.ready_event, handle.start_event, handle.error_child_conn)


@needs_fork
def test_child_initialization_error_reaches_parent_and_is_reaped():
    handle = _handle()
    handle.process = mp.get_context("fork").Process(target=_fail_in_child, args=(handle,))
    handle.process.start()
    handle.error_child_conn.close()
    try:
        deadline, error = time.monotonic() + 5, None
        while error is None and time.monotonic() < deadline:
            try:
                handle.is_ready()
            except RuntimeError as exc:
                error = str(exc)
            time.sleep(0.01)
        assert error and "injected initialization failure" in error
        handle.process.join(timeout=3)
        assert handle.process.exitcode not in (None, 0)
    finally:
        handle.shutdown()
    assert handle.process is None
    assert handle.error_parent_conn.closed and handle.command_child_conn.closed


@needs_fork
def test_unbounded_wait_observes_child_exit():
    handle = _handle()
    handle.process = mp.get_context("fork").Process(target=time.sleep, args=(0.05,))
    handle.process.start()
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            handle.wait(timeout=None)
        assert time.monotonic() - start < 2
    finally:
        handle.shutdown()


def test_health_checked_after_ready_and_during_wait():
    handle = _handle()
    handle.ready_event.set()
    handle.error_child_conn.send("post-ready failure")
    with pytest.raises(RuntimeError, match="post-ready failure"):
        handle.is_ready()
    with pytest.raises(RuntimeError, match="post-ready failure"):
        handle.wait(timeout=0)


@pytest.mark.parametrize("previous", [None, "false"])
def test_spawn_deadline_restores_mpi_environment(monkeypatch, previous):
    handle = _handle()
    handle._start_process = lambda: None
    monkeypatch.setenv("FLEXKV_WORKER_SPAWN_TIMEOUT_S", "0.01")
    if previous is None:
        monkeypatch.delenv("MPI4PY_RC_INITIALIZE", raising=False)
    else:
        monkeypatch.setenv("MPI4PY_RC_INITIALIZE", previous)
    with pytest.raises(TimeoutError, match="did not start"):
        handle.start()
    assert os.environ.get("MPI4PY_RC_INITIALIZE") == previous


@pytest.mark.parametrize("timeout", ["0", "nan", "inf"])
def test_invalid_spawn_timeout_does_not_spawn(monkeypatch, timeout):
    handle = tm.TransferManagerInterProcessHandle.__new__(tm.TransferManagerInterProcessHandle)
    handle._start_process = Mock()
    monkeypatch.setenv("FLEXKV_WORKER_SPAWN_TIMEOUT_S", timeout)
    with pytest.raises(ValueError, match="finite and positive"):
        handle.start()
    handle._start_process.assert_not_called()


def test_connector_ready_wait_has_deadline(monkeypatch):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.kv_manager = Mock(**{"is_ready.return_value": False})
    connector._label = "test"
    monkeypatch.setenv("FLEXKV_READY_TIMEOUT_S", "0.01")
    with pytest.raises(TimeoutError, match="did not become ready"):
        connector._wait_kv_manager_ready(poll_interval=0.001)
