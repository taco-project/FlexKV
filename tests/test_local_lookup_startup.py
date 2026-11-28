"""Two-rank startup negotiation for the SGLang lookup transport."""
from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flexkv.integration.sglang import local_lookup
from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel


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


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_local_lookup_startup_agreement(tmp_path):
    mp.spawn(_check_startup, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)
