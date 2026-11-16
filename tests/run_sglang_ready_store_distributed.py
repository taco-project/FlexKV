"""CP4 regression: local preparations arrive on different scheduler ticks.

The native request broadcast shares a CPU group with readiness all-reduces.
Set FLEXKV_TEST_UNSAFE_SKIP_PREPARATIONS=1 only for the isolated negative control.
No GPU context, KV buffers or DMA are created by this test.
"""

import datetime
import json
import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector


def main():
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=int(os.getenv("FLEXKV_TEST_TIMEOUT_S", "45"))))
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 4
    config = SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=world)
    info = SimpleNamespace(model_config=config, pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank, pp_size_per_node=1)
    comm = FlexKVComm(info, rank, attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD)
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = comm
    assert connector.skip_empty_store_completion_polls is True
    assert connector.skip_empty_store_polls is False
    unsafe = os.getenv("FLEXKV_TEST_UNSAFE_SKIP_PREPARATIONS") == "1"
    generations = int(os.getenv("FLEXKV_TEST_READY_GENERATIONS", "256"))
    print(json.dumps(dict(rank=rank, starting=True, unsafe_legacy_path=unsafe)), flush=True)
    for generation in range(generations):
        rid = f"preparation-{generation}"
        for tick in range(world):
            # One shared scheduler step starts with a native request broadcast.
            marker = torch.tensor(generation * world + tick, dtype=torch.int64)
            dist.broadcast(marker, src=0)
            local_ready = [rid] if tick >= rank else []
            skip = unsafe or connector.skip_empty_store_polls
            ready = (
                [] if skip and not local_ready else connector.sync_ready_store_rids(local_ready, require_all_ranks=True)
            )
            assert ready == ([rid] if tick == world - 1 else [])
            # A skipped readiness call must not strand a peer in all_reduce.
            dist.broadcast(marker, src=0)
    print(
        json.dumps(dict(rank=rank, valid=True, generations=generations, scheduler_ticks=generations * world)),
        flush=True,
    )
    comm.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
