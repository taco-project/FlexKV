"""Multi-rank startup negotiation and runtime Gloo fallback for SGLang lookup transport."""
from datetime import timedelta
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flexkv.integration.sglang import local_lookup
from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector


def _check_startup(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=10),
    )
    info = SimpleNamespace(
        model_config=SimpleNamespace(pp_size=1, attn_cp_size=2, attn_tp_size=1),
        pp_rank=0, attn_cp_rank=rank, attn_tp_rank=0, pp_size_per_node=1,
    )
    groups = dict(attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD)
    try:
        with patch.object(dist, "all_gather_object") as gather:
            comm = FlexKVComm(info, rank, **groups, enable_collective_sync=False)
            assert not comm.needs_sync and comm.local_lookup is None
            gather.assert_not_called()

        for missing_binding, opted_out in [(1, None), (None, 0)]:
            binding = None if rank == missing_binding else lambda: 4096
            env = {"FLEXKV_LOCAL_LOOKUP": "0" if rank == opted_out else "1"}
            with patch.dict(os.environ, env), patch.object(local_lookup, "shm_ring_bytes", binding):
                with patch.object(local_lookup.tempfile, "mkstemp") as allocate:
                    comm = FlexKVComm(info, rank, **groups)
                    assert comm.local_lookup is None
                    allocate.assert_not_called()
            payload = torch.tensor([42, 16] if rank == 0 else [-1, 0])
            received = comm.scatter(payload, channel=FlexKVScatterChannel.LOOKUP_RESULT, blocking=True)
            assert received.tolist() == [42, 16]
    finally:
        dist.destroy_process_group()


def _make_minimal_connector(comm, rank, results_by_call):
    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 16
    conn._swa_kv_pool = None
    conn._chunked_prefetch = False
    conn._sync_ctx = comm
    conn._new_op_context = lambda *a, **k: SimpleNamespace(task_id=-1)
    conn._log_cache_op = lambda *a, **k: None
    conn._prepared_prefix_for = lambda rid: None
    conn._pending_tasks = {}
    if rank == 0:
        mgr = MagicMock()
        idx = {"n": 0}

        def _get_match(**kwargs):
            i = idx["n"]
            idx["n"] += 1
            delay, tid, hit = results_by_call[i]
            if delay > 0:
                time.sleep(delay)
            return tid, hit

        mgr.get_match.side_effect = _get_match
        conn.kv_manager = mgr
    else:
        conn.kv_manager = None
    return conn


def _check_runtime_fallback(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=3,
        timeout=timedelta(seconds=15),
    )
    info = SimpleNamespace(
        model_config=SimpleNamespace(pp_size=1, attn_cp_size=3, attn_tp_size=1),
        pp_rank=0, attn_cp_rank=rank, attn_tp_rank=0, pp_size_per_node=1,
    )
    groups = dict(attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD)
    try:
        # 1. Follower timeout while another follower lags behind at seq=2:
        #    lagging rank 2 must finish consuming seq=2 from SHM, then all 3 ranks
        #    align at seq=3, disable local_lookup, and complete seq=3 & seq=4 via Gloo.
        env = {
            "FLEXKV_LOCAL_LOOKUP": "1",
            "FLEXKV_LOCAL_LOOKUP_TIMEOUT_S": "0.09",
            "FLEXKV_LOCAL_LOOKUP_WARN_INTERVAL_S": "0.03",
        }
        with patch.dict(os.environ, env):
            comm = FlexKVComm(info, rank, **groups)
            assert comm.local_lookup is not None
            conn = _make_minimal_connector(
                comm,
                rank,
                [
                    (0.0, 101, 16),   # seq=1: normal SHM
                    (0.0, 102, 32),   # seq=2: rank 2 lags, still drains from SHM
                    (0.18, 103, 48),  # seq=3: leader slow -> rank 1 times out -> Gloo fallback!
                    (0.0, 104, 64),   # seq=4: pure Gloo scatter
                ],
            )
            mask = torch.ones(64, dtype=torch.bool)
            assert conn.lookup_kv([11] * 64, mask, rid=None) == (101, 16)
            if rank == 2:
                time.sleep(0.11)
            assert conn.lookup_kv([22] * 64, mask, rid=None) == (102, 32)
            assert conn.lookup_kv([33] * 64, mask, rid=None) == (103, 48)
            assert comm.local_lookup is None
            assert conn.lookup_kv([44] * 64, mask, rid=None) == (104, 64)

        # 2. check_tag divergence on rank 1 at seq=1 raises desync on rank 1 for seq=1,
        #    freezes published_seq=1, and recovers all 3 ranks onto Gloo at seq=2!
        with patch.dict(os.environ, {"FLEXKV_LOCAL_LOOKUP": "1", "FLEXKV_LOCAL_LOOKUP_TIMEOUT_S": "2.0"}):
            comm2 = FlexKVComm(info, rank, **groups)
            assert comm2.local_lookup is not None
            conn2 = _make_minimal_connector(
                comm2,
                rank,
                [
                    (0.0, 201, 16),
                    (0.0, 202, 32),
                    (0.0, 203, 48),
                ],
            )
            mask = torch.ones(64, dtype=torch.bool)
            if rank == 1:
                with pytest.raises(RuntimeError, match="check_tag mismatch"):
                    conn2.lookup_kv([99] * 64, mask, rid=None)
            else:
                assert conn2.lookup_kv([55] * 64, mask, rid=None) == (201, 16)
            assert conn2.lookup_kv([66] * 64, mask, rid=None) == (202, 32)
            assert comm2.local_lookup is None
            assert conn2.lookup_kv([77] * 64, mask, rid=None) == (203, 48)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_local_lookup_startup_agreement(tmp_path):
    mp.spawn(_check_startup, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


@pytest.mark.unit
@pytest.mark.skipif(
    not dist.is_gloo_available() or local_lookup.shm_ring_bytes is None,
    reason="requires Gloo and native shm_ring bindings",
)
def test_local_lookup_runtime_fallback_to_gloo(tmp_path):
    mp.spawn(_check_runtime_fallback, args=((tmp_path / "rdzv_fb").as_uri(),), nprocs=3)
