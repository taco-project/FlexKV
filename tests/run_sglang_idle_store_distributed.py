"""Real Gloo CP ranks with unequal idle ticks and repeated store lifetimes.

Run: FLEXKV_SKIP_EMPTY_STORE_POLLS=1 torchrun --standalone --nproc-per-node=4 \
    tests/run_sglang_idle_store_distributed.py
"""
import datetime
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector


class Manager:
    def __init__(self):
        self.task = 16
        self.polls = 0

    def put_match(self, *, token_ids, **kwargs):
        self.task += 1
        self.polls = 0
        return self.task, np.ones(len(token_ids), dtype=np.bool_)

    def launch(self, **kwargs):
        pass

    def wait(self, tasks, *, timeout, completely):
        assert tasks == [self.task]
        if not completely:
            self.polls += 1
            if self.polls < 4:
                return {}
        else:
            assert self.polls >= 4
        return {self.task: SimpleNamespace(status=SimpleNamespace(value='success'))}


def main():
    dist.init_process_group('gloo', timeout=datetime.timedelta(seconds=45))
    rank = dist.get_rank()
    world = dist.get_world_size()
    config = SimpleNamespace(pp_size=1, attn_tp_size=1, attn_cp_size=world)
    info = SimpleNamespace(model_config=config, pp_rank=0, attn_tp_rank=0,
                           attn_cp_rank=rank, pp_size_per_node=1)
    comm = FlexKVComm(info, rank, attn_cp_group=dist.group.WORLD,
                     world_group=dist.group.WORLD)
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = 1
    connector._sync_ctx = comm
    connector.kv_manager = Manager() if rank == 0 else None
    connector._inflight_stores = {}
    connector._inflight_store_contexts = {}
    connector._build_swa_slot_mapping = lambda indices: None
    connector._log_cache_op = lambda *args, **kwargs: None
    assert connector.skip_empty_store_completion_polls is True
    assert connector.skip_empty_store_polls is False
    for generation in range(12):
        # There is intentionally no synchronized number of idle scheduler ticks.
        # An empty completion frame here can be consumed by the next generation.
        for _ in range(rank * 7 + generation % 5):
            assert connector.check_completed_stores() == []
        rid = f'store-{generation}'
        task = connector.store_kv(rid, [1, 2, 3, 4], torch.arange(4))
        assert connector._inflight_stores == {rid: task}
        for poll in range(4):
            time.sleep(rank * .0002)
            completed = connector.check_completed_stores()
            assert completed == ([rid] if poll == 3 else [])
            assert connector._inflight_stores == ({} if poll == 3 else {rid: task})
        for _ in range((world - rank) * 3):
            assert connector.check_completed_stores() == []
    print(json.dumps(dict(rank=rank, generations=12, valid=True)), flush=True)
    comm.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
