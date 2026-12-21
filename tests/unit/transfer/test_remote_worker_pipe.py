"""WorkerHandle / OrderedPipeSender over real pipes and processes (#333): a blocked
remote pipe must not stall local ops, control stays FIFO with data, and every
unsent op is failed exactly once."""
import multiprocessing as mp
import os
import queue
import socket
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import flexkv.transfer.worker_sender as sender
from flexkv.common.transfer import TransferType
from flexkv.transfer.workers.handle import GLOBAL_CONFIG_FROM_ENV, SenderClosed, WorkerHandle


def _op(ident, n=4, kind=TransferType.H2REMOTE):
    ids = np.arange(n, dtype=np.int64)
    return SimpleNamespace(op_id=ident, graph_id=ident, transfer_type=kind, src_slot_id=0,
                           dst_slot_id=1, valid_block_num=n, src_block_ids=ids,
                           dst_block_ids=ids, src_block_node_ids=None,
                           mooncake_store_block_hashes=np.arange(n, dtype=np.uint64),
                           mooncake_store_swa_block_hashes=None)


def _small_pipe():
    a, b = mp.Pipe(duplex=True)
    with socket.socket(fileno=os.dup(a.fileno())) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)
    return a, b


def _recv_ids(conn):
    ids = []
    while (payload := conn.recv()) is not None:
        ids.append(payload.transfer_op_id)
    return ids


def _failures(q, n):
    failed = [q.get(timeout=3) for _ in range(n)]
    assert sorted(x[0] for x in failed) == list(range(n))
    assert all(x[1:] == (False, None) for x in failed) and q.empty()


def test_blocked_remote_pipe_does_not_block_local_h2d():
    a, b = _small_pipe()
    c, d = mp.Pipe(duplex=True)
    failed = queue.Queue()
    remote = WorkerHandle(1, a, None, None, failed, True)
    local = WorkerHandle(2, c, None, None)
    assert not remote._remote_sender._started
    for i in range(8):  # 8 x 1117 ids overflow the 8 KiB socket buffer
        remote.submit_transfer(_op(i, 1117))
    local.submit_transfer(_op(100, 4, TransferType.H2D))
    assert d.poll(1) and d.recv().transfer_op_id == 100
    assert failed.empty(), "no remote completion may be fabricated while blocked"
    remote._remote_sender.close()
    assert _recv_ids(b) == list(range(8))
    assert remote._remote_sender.join(3) and failed.empty()


def test_control_and_shutdown_preserve_data_fifo():
    a, b = mp.Pipe(duplex=True)
    failed = queue.Queue()
    handle = WorkerHandle(3, a, None, None, failed, True)
    seen = []

    def worker():
        while (x := b.recv()) is not None:
            if isinstance(x, dict):
                seen.append("control")
                b.send(dict(request_id=x["request_id"], result="barrier-ok"))
            else:
                seen.append(x.transfer_op_id)
        seen.append(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    for i in range(5):
        handle.submit_transfer(_op(i))
    assert handle.control("barrier", timeout=3) == "barrier-ok"
    for i in range(5, 10):
        handle.submit_transfer(_op(i))
    handle._remote_sender.close()
    handle._remote_sender.close()
    assert handle._remote_sender.join(3)
    thread.join(3)
    assert seen == list(range(5)) + ["control"] + list(range(5, 10)) + [None]
    assert failed.empty()


def test_full_queue_rejects_once_and_keeps_shutdown_slot():
    begun, release, seen = threading.Event(), threading.Event(), []

    class Blocked:
        def send(self, payload):
            begun.set()
            assert release.wait(3)
            seen.append(None if payload is None else payload.transfer_op_id)

    q = queue.Queue()
    handle = WorkerHandle(4, Blocked(), None, None, q, False)
    handle._remote_sender = sender.OrderedPipeSender(handle.transfer_conn,
                                                     handle._fail_unsent, capacity=2)
    handle.submit_transfer(_op(0))
    assert begun.wait(1)
    for i in [1, 2, 3]:
        handle.submit_transfer(_op(i))
    assert q.get(timeout=1) == (3, False, None) and q.empty()
    handle._remote_sender.close()
    release.set()
    assert handle._remote_sender.join(3)
    assert seen == [0, 1, 2, None] and q.empty()


def test_broken_pipe_fails_every_unsent_op_once():
    a, b = _small_pipe()
    b.close()
    q = queue.Queue()
    handle = WorkerHandle(5, a, None, None, q, True)
    for i in range(8):
        handle.submit_transfer(_op(i, 1117))
    _failures(q, 8)
    assert handle._remote_sender.join(3)
    with pytest.raises(SenderClosed):
        handle.control("barrier", timeout=0.1)
    a.close()


def _child(conn, parent_fd, ready, release, result):
    os.close(parent_fd)
    ready.set()
    release.wait(5)
    result.put(_recv_ids(conn))


@pytest.mark.parametrize("force", [False, True])
def test_shutdown_joins_child_and_accounts_for_unsent(force):
    ctx = mp.get_context("fork")
    a, b = _small_pipe()
    ready, release, result, failures = ctx.Event(), ctx.Event(), ctx.Queue(), queue.Queue()
    proc = ctx.Process(target=_child, args=(b, a.fileno(), ready, release, result))
    proc.start()
    b.close()
    assert ready.wait(2)
    handle = WorkerHandle(6, a, proc, ready, failures, True)
    for i in range(4):
        handle.submit_transfer(_op(i, 1117))
    if not force:
        release.set()
    with patch.object(GLOBAL_CONFIG_FROM_ENV, "worker_shutdown_timeout_s", 0.2):
        handle.shutdown()
    assert not proc.is_alive() and handle._remote_sender.join(1)
    if force:
        _failures(failures, 4)
        assert proc.exitcode != 0
    else:
        assert proc.exitcode == 0 and result.get(timeout=2) == list(range(4))
        assert failures.empty()
    result.close()
    result.join_thread()
