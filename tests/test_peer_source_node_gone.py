"""PEER2CPUTransferWorker when a source node of a peer read is gone.

A peer read (PEERH2H, PEERSSD2H) fills local CPU blocks that the GET then
copies to the GPU and the cache may mount. If one source node's meta is no
longer available (the node left the cluster), its blocks cannot be read, so the
op must fail instead of reporting blocks that were never written.
"""
import ctypes
import threading

import numpy as np
import pytest
import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import TransferOp, TransferType
from flexkv.transfer.worker_op import WorkerTransferOp
from flexkv.transfer.workers.peer import PEER2CPUTransferWorker

pytestmark = pytest.mark.unit

NUM_BLOCKS = 8
LAYOUT = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=2, num_block=NUM_BLOCKS,
                       tokens_per_block=4, num_head=1, head_size=8, kv_dim=2, num_kv_heads=1)
STALE = 99.0


class _Meta:
    """RedisMeta as the worker uses it: is_node_active, and get_node_meta with
    the field types RedisMeta.get_node_meta returns."""

    def __init__(self, buffers, active):
        self.buffers, self.active = buffers, active

    def is_node_active(self, node_id):
        return node_id in self.active

    def get_node_meta(self, node_id):
        return {"node_id": node_id, "addr": f"peer{node_id}:1234",
                "zmq_addr": f"tcp://peer{node_id}:5555",
                "cpu_buffer_ptr": self.buffers[node_id].data_ptr(), "ssd_buffer_ptr": 0}


class _Engine:
    """Mooncake's batch_transfer_sync_read: read peer memory into local buffers, 0 on success."""

    def __init__(self):
        self.reads = []

    def batch_transfer_sync_read(self, peer_addr, src_ptrs, dst_ptrs, lengths):
        self.reads.append(peer_addr)
        for src, dst, n in zip(src_ptrs, dst_ptrs, lengths):
            ctypes.memmove(dst, src, n)
        return 0

    def get_engine_addr(self):
        return "local:1234"


@pytest.fixture
def worker():
    local = torch.full(tuple(LAYOUT.kv_shape), STALE, dtype=torch.float16)
    peers = {node: torch.full(tuple(LAYOUT.kv_shape), float(node), dtype=torch.float16)
             for node in (1, 2)}
    w = PEER2CPUTransferWorker.__new__(PEER2CPUTransferWorker)
    w.worker_id = 0
    w.cpu_kv_layout = w.remote_kv_layout = LAYOUT
    w.dtype = torch.float16
    w.num_layers, w.kv_dim = LAYOUT.num_layer, LAYOUT.kv_dim
    w.dst_buffer_ptr = local.data_ptr()
    w.node_metas = {}
    w.mooncake_transfer_engine = _Engine()
    w.task_id_lock = threading.Lock()
    w.remote_ssd_task_id_counter = 0
    w.redis_meta_client = _Meta(peers, active={1, 2})
    w.local = local  # keep the buffers alive
    w.peers = peers
    return w


def _op(transfer_type, dst, nodes):
    return WorkerTransferOp(TransferOp(
        graph_id=0, transfer_type=transfer_type,
        src_block_ids=np.arange(len(dst), dtype=np.int64),
        dst_block_ids=np.array(dst, dtype=np.int64),
        src_block_node_ids=np.array(nodes, dtype=np.int64)))


def _block(worker, block_id):
    return float(worker.local[block_id].flatten()[0])


def test_peer_cpu_read_from_live_nodes_fills_every_block(worker):
    assert worker.launch_transfer(_op(TransferType.PEERH2H, [2, 3, 4, 5], [1, 1, 2, 2]))
    assert [_block(worker, b) for b in (2, 3, 4, 5)] == [1.0, 1.0, 2.0, 2.0]


def test_peer_cpu_read_fails_when_a_source_node_is_gone(worker):
    worker.redis_meta_client.active = {1}  # node 2 left the cluster after the match
    assert not worker.launch_transfer(_op(TransferType.PEERH2H, [2, 3, 4, 5], [1, 1, 2, 2]))
    assert worker.mooncake_transfer_engine.reads == []


def test_peer_ssd_read_fails_when_a_source_node_is_gone(worker):
    worker.redis_meta_client.active = {1}
    # The gone node comes first: in a --release (Cython) build, RDMATaskInfo
    # rejects the None src_ptrs that _dist_ssd_op_parser passes for a live node.
    assert not worker.launch_transfer(_op(TransferType.PEERSSD2H, [0, 1, 6, 7], [2, 2, 1, 1]))
