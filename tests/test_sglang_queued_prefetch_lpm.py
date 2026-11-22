"""Queued LPM reads must stay local even with a different queue on each rank."""
from datetime import timedelta
from types import SimpleNamespace

import torch.distributed as dist
import torch.multiprocessing as mp

from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.queued import QueuedPrefetchResult, QueuedPrefetchState


def _observe_on_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=30))
    try:
        ranks = SimpleNamespace(
            model_config=SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=4),
            pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank, pp_size_per_node=1,
        )
        conn = FlexKVConnector.__new__(FlexKVConnector)
        conn._sync_ctx = FlexKVComm(ranks, rank, attn_cp_group=dist.group.WORLD,
                                    world_group=dist.group.WORLD)
        conn._queued_prefetch_enabled = conn._chunked_prefetch = True
        conn._chunked_prefetch_options = SimpleNamespace(policy="timeout")
        conn._queued_prefetch_pending, conn._queued_prefetch_ready = {}, {}
        conn._queued_prefetch_epoch = None
        conn._prefetch_loaded_tokens, conn._prefetch_loaded_spans = {}, {}

        def exchange(state, visible):
            if rank == 0:
                conn.sync_queued_prefetch(state, visible)
            else:
                conn.sync_queued_prefetch()

        job = ((1, "r"),)
        epoch = ("epoch", 0)
        exchange(QueuedPrefetchState(epoch, 0, frozenset({1}), {}), job)
        assert conn.observe_ready_prefetch_prefixes(["r"]) == {}
        ready = QueuedPrefetchResult(24, 16, ((8, 16),))
        exchange(QueuedPrefetchState(epoch, 1, frozenset(), {1: ready}), job)
        for _ in range(rank + 1):
            assert conn.observe_ready_prefetch_prefixes(["unknown", "r"]) == {"r": 16}
            assert conn.observe_ready_prefetch_prefixes([]) == {}
        exchange(QueuedPrefetchState(epoch, 1, frozenset(), {}), ())
        assert conn.observe_ready_prefetch_prefixes(["r"]) == {}
        conn._sync_ctx.drain_profile_work()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_queued_lpm_agrees_after_partial_completion_and_retirement(tmp_path):
    mp.spawn(_observe_on_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
