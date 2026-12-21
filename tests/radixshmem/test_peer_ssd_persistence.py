import multiprocessing
import os
import threading
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from functools import partial
from itertools import chain, repeat
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from test_ssd_persistence import cfg, check_read, env, planner, put, server, rsm, slot_hashes, workers
from flexkv.common.pool import PoolId
from flexkv.transfer.workers import peer_ssd_nixl
from flexkv.transfer.workers.peer_ssd_nixl import NixlRemoteSSDReader, NixlSSDEndpoint, ssd_block_location


@pytest.mark.parametrize("pool", [PoolId.FULL_KV, PoolId.SWA])
def test_nixl_peer_write_updates_slot_meta(cfg, tmp_path, pool):
    pytest.importorskip("nixl._api")
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        worker = disk[pool]
        worker.pool_id = pool
        worker.ssd_server_name = cfg.name
        worker.ssd_pages_per_slot = engine.cache_config.swa.pages_per_slot if pool is PoolId.SWA else 1
        kind = rsm.ComponentType.SWA if pool is PoolId.SWA else rsm.ComponentType.FULL
        pages, size = worker.ssd_pages_per_slot, worker.block_stride_in_bytes
        data = np.random.default_rng(73).integers(256, size=pages * size, dtype=np.uint8)
        port = 32000 + os.getpid() % 6000 * 2 + pages * 2
        args = dict(block_bytes=size, chunk_blocks=1, num_servers=1)

        # Use two loopback endpoints in place of cluster discovery.
        with (patch.object(env, "peer_ssd_manifest_dir", str(tmp_path)),
              patch.object(NixlRemoteSSDReader, "_start", lambda self: self._ready.set()),
              closing(NixlRemoteSSDReader(worker, pool)) as peer,
              closing(NixlSSDEndpoint(f"peer-{port}", port=port, cpu_ptr=worker.cpu_blocks.data_ptr(),
                                      cpu_bytes=worker.cpu_blocks.nbytes, ssd_files=worker.ssd_files,
                                      write_guard=peer._guard_write, **args)) as target,
              closing(NixlSSDEndpoint(f"src-{port}", port=port+1, cpu_ptr=data.ctypes.data,
                                      cpu_bytes=data.nbytes, ssd_files={}, **args)) as source,
              patch.object(peer, "endpoint", source),
              patch.object(peer, "_ready_peer", return_value=(target.name, "127.0.0.1", port))):
            source.connect(target.name, "127.0.0.1", port, 10)
            src, dst = torch.arange(pages), torch.arange(2 * pages, 3 * pages)
            h = (1 << 64) - 12
            peer.write_bound(1, pool, src, dst, [h])
            assert slot_hashes(engine, kind)[2] == h

            expected = data.tobytes()
            data.fill(0)
            with pytest.raises(RuntimeError, match="Incompatible SSD write protocol"):
                source._request(target.name, "W", src.tolist(), dst.tolist(), 10, None,
                                dict(write_version=2, pool=peer._pool, hashes=[100]))
            assert slot_hashes(engine, kind)[2] == h
            for i, page in enumerate(dst.tolist()):
                path, offset = ssd_block_location(worker.ssd_files, page, size)
                with open(path, "rb") as f:
                    assert os.pread(f.fileno(), size, offset) == expected[i * size:(i + 1) * size]


def test_reset_rejects_inflight_peer_write(cfg, tmp_path):
    with server(cfg), planner(cfg, tmp_path) as engine, workers(engine) as disk:
        worker = disk[PoolId.FULL_KV]
        worker.ssd_server_name = cfg.name
        worker.ssd_pages_per_slot = 1
        with (patch.object(env, "peer_ssd_manifest_dir", str(tmp_path)),
              patch.object(NixlRemoteSSDReader, "_start", lambda self: self._ready.set()),
              closing(NixlRemoteSSDReader(worker, PoolId.FULL_KV)) as peer):
            req = dict(pool="full", dst=[5, 6, 2], hashes=[17, 18, 2**64 - 1])
            kind = rsm.ComponentType.FULL
            with peer._guard_write(req):
                with pytest.raises(RuntimeError, match="SSD reset busy"):
                    engine.reset()
            assert slot_hashes(engine, kind)[req["dst"]].tolist() == req["hashes"]
            with pytest.raises(OSError, match="transfer failed"):
                with peer._guard_write(dict(req, dst=[5, 6], hashes=[22, 23])):
                    raise OSError("transfer failed")
            assert slot_hashes(engine, kind)[req["dst"]].tolist() == [0, 0, 2**64 - 1]
            engine.reset()
            assert slot_hashes(engine, kind)[2] == 0


def _stuck_peer_write(fault, fatal):
    peer_ssd_nixl._WRITE_TIMEOUT_S = 0.1
    peer_ssd_nixl.flexkv_logger.critical = lambda *_: fatal.set()
    endpoint = Mock(block_bytes=1, slot_bytes=1, chunk_blocks=1)
    endpoint._done.return_value = False
    if fault == "disk":
        endpoint._done.side_effect = chain([True], repeat(OSError("cannot poll disk transfer")))
    args = (endpoint, "sender", dict(src=[0], base=0), peer_ssd_nixl._Staging(1, 1), [(0, 0)])
    thread = threading.Thread(target=NixlSSDEndpoint._write_chunks, args=args)
    thread.start()
    thread.join()


@pytest.mark.parametrize("fault", ["network", "disk"])
def test_stuck_peer_write_exits_worker(fault):
    ctx = multiprocessing.get_context("spawn")
    fatal = ctx.Event()
    child = ctx.Process(target=_stuck_peer_write, args=(fault, fatal))
    child.start()
    child.join(20)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 1 and fatal.is_set()


@contextmanager
def cluster_node(cfg, root, node, seed=False):
    directory = root / node
    config = replace(cfg, name=cfg.name + node, persist_dir=str(directory / "ckpt"),
                     cluster=replace(cfg.cluster, node_name=node))
    endpoint = partial(NixlSSDEndpoint, chunk_blocks=2, num_chunks=2, num_servers=1)
    with (patch.dict(os.environ, FLEXKV_NIXL_SSD_PORT=str(45000 + os.getpid() % 5000 * 2),
                     FLEXKV_NIXL_SSD_IP="127.0.0.1", FLEXKV_NIXL_POSIX_URING="false"),
          patch.multiple(env, peer_ssd_manifest_dir=str(root), ssd_dedup_local_fraction=0,
                         remote_ssd_reader="flexkv.transfer.workers.peer_ssd_nixl:make_reader"),
          patch("flexkv.transfer.workers.peer_ssd_nixl.NixlSSDEndpoint", endpoint),
          server(config), planner(config, directory, write_mode="global_dedup") as engine):
        assert engine.cache_config._ssd_storage.peer_enabled
        if seed:
            with workers(engine) as disk:
                put(engine, disk, 0)
        engine.ssd_cache_engine.client.flush()
        with workers(engine, peer=True) as peers:
            for worker in peers.values():
                assert worker._reader._ready.wait(20)
                assert not worker._reader._error
            yield engine, peers


def run_b(cfg, root, pipe, seed):
    with cluster_node(cfg, root, "b", seed) as (engine, _):
        pipe.send(engine.ssd_cache_engine.client.total_blocks())
        pipe.recv()


@contextmanager
def node_b(cfg, root, seed=False):
    ctx = multiprocessing.get_context("spawn")
    a, b = ctx.Pipe()
    child = ctx.Process(target=run_b, args=(cfg, root, b, seed))
    child.start()
    b.close()
    try:
        yield a
        a.send("stop")
        child.join(20)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        a.close()


def cluster_round(cfg, root, original=None):
    with ExitStack() as local, ExitStack() as remote:
        b = remote.enter_context(node_b(cfg, root, seed=original is None))
        engine, peers = local.enter_context(cluster_node(cfg, root, "a"))
        if original is None:
            assert b.poll(45) and b.recv() == 6
            original = put(engine, peers, 0, blocks=10, remote=True)
            remote.close()  # Restart B while A keeps its original index and NIXL endpoints.
            b = remote.enter_context(node_b(cfg, root))
        assert b.poll(45) and b.recv() == 10
        assert engine.ssd_cache_engine.client.total_blocks() == 0
        check_read(engine, peers, 0, original, remote=True)
        return original


def test_cluster_ssd_restart(cfg, tmp_path, monkeypatch):
    """Use a dedicated etcd and Redis Cluster to test rejoin and cold routing."""
    registry = os.getenv("FLEXKV_TEST_ETCD")
    if not registry or not os.getenv("RADIXSHMEM_REDIS_ADDRS"):
        pytest.skip("set FLEXKV_TEST_ETCD and RADIXSHMEM_REDIS_ADDRS to run cluster recovery")
    pytest.importorskip("nixl._api")
    monkeypatch.setenv("RADIXSHMEM_RHT_BACKEND", "redis")
    monkeypatch.setenv("RADIXSHMEM_PEER_INDEX_BACKEND", "grpc")
    cluster = rsm.ClusterConfig(expected_min_nodes=2, registry=registry, cluster_id=cfg.name[1:],
                                settle_ms=100, rpc_address="127.0.0.1", bootstrap_timeout_sec=20)
    cfg = replace(cfg, register_chunk_tokens=4, cluster=cluster)
    try:
        original = cluster_round(cfg, tmp_path)
        # A fresh cluster ID rules out a hit through the old Redis routes.
        cluster_round(replace(cfg, cluster=replace(cluster, cluster_id=cluster.cluster_id + "_cold")),
                      tmp_path, original)
    finally:
        for node in ("a", "b"):
            for suffix in (".lock", ".peer.lock"):
                Path(f"/dev/shm{cfg.name}{node}_{node}{suffix}").unlink(missing_ok=True)
