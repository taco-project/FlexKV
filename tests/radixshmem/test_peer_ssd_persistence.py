import fcntl
import os
import threading
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_ssd_persistence import cfg, planner, server, rsm
from flexkv.common.pool import PoolId
from flexkv.transfer.workers.peer_ssd import PeerSSDReadWorker
from flexkv.transfer.workers.peer_ssd_nixl import (
    NixlRemoteSSDReader, NixlSSDEndpoint, UnconfirmedWrite, _TransferFailed, ssd_block_location,
)


def reader(engine, pool):
    receiver = object.__new__(NixlRemoteSSDReader)
    receiver._client = engine.ssd_cache_engine.client
    receiver._pool = "swa" if pool is PoolId.SWA else "full"
    receiver._worker = SimpleNamespace(pool_id=pool, _ssd_storage=engine.cache_config._ssd_storage,
                                       ssd_pages_per_slot=2 if pool is PoolId.SWA else 1)
    return receiver


def test_restarted_peer_rejects_old_write_before_meta_or_data(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine:
        old = engine.ssd_cache_engine.client.info.index_id
    with server(cfg), planner(cfg, tmp_path) as engine:
        peer = reader(engine, PoolId.SWA)
        kind = rsm.ComponentType.SWA
        engine._slot_meta.publish(kind, 2, 111)
        req = dict(dst=[4, 5], hashes=[222], pool="swa", index_id=old)
        current = peer._client.info.index_id
        assert old != current
        for change in ({}, {"index_id": ""}, {"index_id": current, "hashes": [0]},
                       {"index_id": current, "dst": [4, 7]}, {"index_id": current, "pool": "full"}):
            with pytest.raises((RuntimeError, ValueError)):
                with peer._guard_write({**req, **change}):
                    pytest.fail("invalid peer write reached storage")
            assert engine._slot_meta.read(kind, 2) == 111
        engine.ssd_cache_engine.reset()
        with pytest.raises(RuntimeError, match="Stale"):
            with peer._guard_write({**req, "index_id": current}):
                pytest.fail("pre-reset allocation reached storage")
        assert engine._slot_meta.read(kind, 2) == 111


def test_peer_write_drains_after_error_under_both_locks(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine:
        peer = reader(engine, PoolId.SWA)
        kind = rsm.ComponentType.SWA
        ep = object.__new__(NixlSSDEndpoint)
        ep.name, ep.chunk_blocks, ep.block_bytes, ep.slot_bytes = "B", 1, 64, 64
        ep.ssd_location = lambda b: (1, b * 64)
        ep._write_guard = peer._guard_write
        ep._post = lambda op, local, *_: (op, local[0][0])
        engine._slot_meta.publish(kind, 2, 111)
        drained = []

        def done(handle):
            for ext in ("", ".lock"):
                with open("/dev/shm" + cfg.name + ext, "rb") as f:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert engine._slot_meta.read(kind, 2) == 0
            if handle == ("READ", 1):
                raise _TransferFailed("bad second page")
            if handle == ("WRITE", 0):
                drained.append(handle)
                return len(drained) > 1
            return True

        ep._done = done
        req = dict(src=[0, 1], dst=[4, 5], block=64, base=0, pool="swa",
                   hashes=[222], index_id=peer._client.info.index_id)
        with pytest.raises(RuntimeError, match="bad second page"):
            ep._serve_write("A", req, SimpleNamespace(count=2, ptr=int))
        assert len(drained) == 2
        assert engine._slot_meta.read(kind, 2) == 0


@pytest.mark.parametrize("reply", [None, (True,)])
def test_missing_peer_results_survive_completion_merge(reply):
    from flexkv.common.transfer import TransferType
    from flexkv.transfer.transfer_engine import TransferEngine

    op = SimpleNamespace(transfer_type=TransferType.H2PEERSSD, src_block_ids=[1, 2], block_results=None)
    TransferEngine._merge_block_results(op, reply)
    TransferEngine._merge_block_results(op, (True, True))
    assert op.block_results == ()


def test_sent_request_without_ack_is_uncertain():
    ep = object.__new__(NixlSSDEndpoint)
    ep._cpu_ptr, ep.block_bytes, ep.contact = 0, 64, ("localhost", 123)
    ep._waiters, ep._lock = {}, threading.Lock()
    ep.agent = SimpleNamespace(send_notif=lambda *_: None)
    ep.drop = lambda *_: None
    with pytest.raises(UnconfirmedWrite):
        ep.write("B", [0], [2], timeout_s=0, index_id="b.0", pool="full", hashes=[123])
    assert not ep._waiters


def test_uncertain_write_is_not_a_negative_ack():
    w = object.__new__(PeerSSDReadWorker)
    w.pool_id = PoolId.FULL_KV
    w.get_transfer_block_ids = lambda op: (torch.tensor([1]), torch.tensor([2]))

    def timeout(*args):
        raise UnconfirmedWrite("timeout")

    w._reader = SimpleNamespace(write_bound=timeout)
    op = SimpleNamespace(transfer_op_id=10, src_block_node_ids=[3], ssd_index_id="b.0",
                         ssd_block_hashes=[123])
    assert w._launch_write(op).block_results is None


@pytest.mark.parametrize("pool", [PoolId.FULL_KV, PoolId.SWA])
def test_nixl_peer_ack_includes_hash_and_all_pages(cfg, tmp_path, pool):
    pytest.importorskip("nixl._api")
    with server(cfg), planner(cfg, tmp_path) as engine:
        peer = reader(engine, pool)
        handle = peer._worker._ssd_storage.handles[pool]
        files = handle.get_file_list()
        size = handle.kv_layout.get_elements_per_block() * handle.dtype.itemsize
        pages = peer._worker.ssd_pages_per_slot
        kind = rsm.ComponentType.SWA if pool is PoolId.SWA else rsm.ComponentType.FULL
        data = np.random.default_rng(73).integers(256, size=pages * size, dtype=np.uint8)
        scratch = np.zeros_like(data)
        port = 32000 + os.getpid() % 6000 * 2 + pages * 2
        args = dict(block_bytes=size, cpu_bytes=data.nbytes, chunk_blocks=1, num_servers=1)
        with closing(NixlSSDEndpoint(f"peer-{port}", port=port, cpu_ptr=scratch.ctypes.data,
                                     ssd_files=files, write_guard=peer._guard_write, **args)) as b, \
                closing(NixlSSDEndpoint(f"src-{port}", port=port+1, cpu_ptr=data.ctypes.data,
                                        ssd_files={}, **args)) as a:
            a.connect(b.name, "127.0.0.1", port, 10)
            dst = list(range(pages * 2, pages * 3))
            args = (b.name, list(range(pages)), dst, 10)
            h = (1 << 64) - 12
            sender = reader(engine, pool)
            sender.endpoint, sender._timeout = a, 10
            sender._ready_peer = lambda rank, writing: (b.name, "", 0)
            sender.write_bound(1, pool, torch.arange(pages), torch.tensor(dst),
                               peer._client.info.index_id, np.array([h], dtype=np.uint64))
            assert engine._slot_meta.read(kind, 2) == h
            expected = data.tobytes()
            data.fill(0)
            with pytest.raises(RuntimeError, match="Stale"):
                a.write(*args, index_id="old.0", pool=peer._pool, hashes=[100])
            assert engine._slot_meta.read(kind, 2) == h
            for i, page in enumerate(dst):
                path, offset = ssd_block_location(files, page, size)
                with open(path, "rb") as f:
                    assert os.pread(f.fileno(), size, offset) == expected[i*size:(i+1)*size]
