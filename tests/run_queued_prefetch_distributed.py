"""Exercise the prefetch status protocol on a four-rank CPU Gloo group."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist

from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.queued import QueuedPrefetchResult, QueuedPrefetchState


def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        config = SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=world)
        info = SimpleNamespace(
            model_config=config,
            pp_rank=0,
            attn_tp_rank=0,
            attn_cp_rank=rank,
            pp_size_per_node=1,
        )
        connector = FlexKVConnector.__new__(FlexKVConnector)
        connector._sync_ctx = FlexKVComm(
            info, rank, attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD
        )
        connector._queued_prefetch_enabled = True
        connector._queued_prefetch_epoch = None
        connector._queued_prefetch_pending = {}
        connector._queued_prefetch_ready = {}
        connector._prefetch_loaded_tokens = {}
        connector._prefetch_loaded_spans = {}

        for cycle in range(20):
            epoch = ("epoch", cycle)
            job_id = cycle + 1
            if rank == 0:
                connector.sync_queued_prefetch(
                    QueuedPrefetchState(epoch, 1, frozenset(), {}),
                    ((job_id, "request"),),
                    submitted={job_id},
                )
            else:
                connector.sync_queued_prefetch()
            for _ in range(rank + 1):
                assert not connector.check_prefetch_progress("request")
                assert connector.check_prefetch_progress("no-session")
                assert connector.queued_prefetch_prefix_end("request", 24) == 0

            if rank == 0:
                connector.sync_queued_prefetch(
                    QueuedPrefetchState(
                        epoch, 1, frozenset(),
                        {job_id: QueuedPrefetchResult(24, 16, ((8, 16),))},
                    ),
                    ((job_id, "request"),),
                )
            else:
                connector.sync_queued_prefetch()
            assert connector.check_prefetch_progress("request")
            assert connector.pop_prefetch_loaded_span("request") == (8, 8)
            assert connector.queued_prefetch_prefix_end("request", 24) == 16

        connector._sync_ctx.drain_profile_work()
        dist.barrier()
        if rank == 0:
            print(f"{world} ranks passed 20 pending/completion exchanges", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
