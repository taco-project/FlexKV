import os
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Lock

import pytest

from flexkv.common import memory_handle

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_vmm_socket_timeout_must_be_positive_and_finite(monkeypatch, value):
    monkeypatch.setenv("FLEXKV_VMM_FD_SOCKET_TIMEOUT_S", value)
    with pytest.raises(ValueError, match="positive and finite"):
        memory_handle._vmm_fd_timeout_s()


def test_import_has_a_timeout_when_exporter_does_not_reply(monkeypatch):

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="flexkv-fd-test-") as directory:
        path = directory + "/fd.sock"
        monkeypatch.setattr(memory_handle, "_vmm_fd_server_path", lambda pid: path)
        monkeypatch.setenv("FLEXKV_VMM_FD_SOCKET_TIMEOUT_S", "0.1")
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as listener:
            listener.bind(path)
            listener.listen()
            listener.settimeout(2)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(memory_handle._fetch_remote_fd, os.getpid(), 1)
                connection, _ = listener.accept()
                with connection:
                    assert connection.recv(4, socket.MSG_WAITALL) == bytes([1, 0, 0, 0])
                    with pytest.raises(TimeoutError):
                        pending.result(timeout=2)


def test_exporter_serves_next_client_after_partial_key_times_out(monkeypatch):

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="flexkv-fd-test-") as directory:
        path = directory + "/fd.sock"
        monkeypatch.setattr(memory_handle, "_vmm_fd_server_path", lambda pid: path)
        monkeypatch.setenv("FLEXKV_VMM_FD_SOCKET_TIMEOUT_S", "1")
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as listener:
            listener.bind(path)
            listener.listen()
            listener.settimeout(0.5)
            with open(os.devnull, "rb") as original:
                monkeypatch.setattr(memory_handle, "_VMM_FD_SERVER_STATE", {
                    "sock": listener, "lock": Lock(), "fd_by_key": {7: original.fileno()},
                })
                with ThreadPoolExecutor(max_workers=1) as pool, closing(
                    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                ) as stalled:
                    stalled.connect(path)
                    stalled.sendall(b"\\x07")
                    pending = pool.submit(memory_handle._vmm_fd_server_loop, 0.1)
                    fd = memory_handle._fetch_remote_fd(os.getpid(), 7)
                    try:
                        assert os.fstat(fd).st_ino == os.fstat(original.fileno()).st_ino
                    finally:
                        os.close(fd)
                    pending.result(timeout=2)
