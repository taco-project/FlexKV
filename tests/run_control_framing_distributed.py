"""Four-rank Gloo check for control framing and async send buffer lifetime.

Run: torchrun --standalone --nproc-per-node=4 tests/run_control_framing_distributed.py
No GPU, native extension, or Mooncake SDK is required.
"""

import gc
import time
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist

from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel


def check_lookup_results(comm, rank, world):
    for pp_size, cp_size, tp_size in [(1, 1, 4), (1, 4, 1), (4, 1, 1), (2, 1, 2), (1, 2, 2)]:
        comm.pp_size = pp_size
        stride = cp_size * tp_size
        pp_rank, stage_rank = divmod(rank, stride)
        cp_rank, tp_rank = divmod(stage_rank, tp_size)
        comm.is_pp_stage_leader = cp_rank == tp_rank == 0
        comm.is_pp_leader = pp_rank == 0 and comm.is_pp_stage_leader
        comm.is_cp_leader = cp_rank == 0
        comm.is_tp_leader = tp_rank == 0
        comm._pp_stage_leader_ranks = [stage * stride for stage in range(pp_size)]
        comm._cp_leader_ranks = (
            [pp_rank * stride + cp * tp_size for cp in range(cp_size)] if cp_size > 1 else []
        )
        tp_start = pp_rank * stride + cp_rank * tp_size
        comm._tp_group_ranks = list(range(tp_start, tp_start + tp_size)) if tp_size > 1 else []
        dist.barrier()
        if rank == world - 1:
            time.sleep(0.05)
        with patch("pickle.dumps", side_effect=AssertionError("unexpected pickle.dumps")), \
                patch("pickle.loads", side_effect=AssertionError("unexpected pickle.loads")):
            for iteration in range(80):
                expected = (-1, 0) if iteration % 3 == 0 else ((1 << 63) - 1 - iteration, 97280 + iteration)
                value = torch.tensor(expected if rank == 0 else (-1, 0), dtype=torch.int64)
                result = comm.scatter(value, channel=FlexKVScatterChannel.LOOKUP_RESULT, blocking=iteration % 7 == 0)
                assert result.tolist() == list(expected), (rank, iteration, result)
                if iteration % 20 == 0:
                    gc.collect()
            for work in comm._async_works:
                work.wait()
            comm._async_works.clear()
        dist.barrier()
        if rank == 0:
            print(f"lookup PP/CP/TP={pp_size}/{cp_size}/{tp_size}: 80 rounds passed without pickle", flush=True)


def payload(iteration, kind):
    if kind == 0:
        return []
    if kind == 1:
        return {"task_id": iteration, "hit": 97280, "rid": str(iteration)}
    return {"iteration": iteration, "data": list(range(1024)), "raw": bytes(range(256))}


def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == 4
        comm = FlexKVComm.__new__(FlexKVComm)
        comm.world_rank = rank
        comm._world_cpu_group = None
        comm._async_works = []
        comm._reap_high = 64
        comm._reap_calls = 0
        comm._reap_drained_total = 0
        for inline in [0, 256, 1024]:
            comm._control_inline_bytes = inline
            dist.barrier()
            checks = 0
            for iteration in range(200):
                for kind in range(3):
                    value = payload(iteration, kind)
                    actual = comm._scatter_group(
                        value if rank == 0 else None, list(range(world)), rank == 0, 100 + kind
                    )
                    if rank != 0:
                        assert actual == value, (rank, iteration, kind)
                        checks += 1
                if rank == 0 and iteration % 20 == 0:
                    gc.collect()
            for work in comm._async_works:
                work.wait()
            comm._async_works.clear()
            total = torch.tensor(checks, dtype=torch.int64)
            dist.all_reduce(total)
            assert total.item() == 1800
            if rank == 0:
                print(f"inline_bytes={inline}: {total.item()} receiver comparisons passed", flush=True)
            check_lookup_results(comm, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
