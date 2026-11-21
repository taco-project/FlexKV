"""Real CP4 Gloo + Linux eventfd contracts. Fake manager, no GPU DMA."""

from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import uuid
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_sglang_batched_mapping import make_connector, prepare, consume


class Context:
    def __init__(self, rank, kind):
        self.is_sync_leader = rank == 0
        self.needs_sync = True
        self.world_rank = rank
        self.should_send_slot_mapping_to_remote = False
        self.kind = kind
        self.calls = 0

    def scatter(self, payload, channel=None, blocking=False):
        self.calls += 1
        box = [payload if self.is_sync_leader else None]
        dist.broadcast_object_list(box, src=0)
        value = box[0]
        if self.kind == "bad_pid" and self.world_rank == 3 and isinstance(value, dict) and "generation" in value:
            value = dict(value, producer_id=1000)
        return value

    def all_reduce_min(self, value):
        self.calls += 1
        t = torch.tensor(value, dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())


def worker(rank, init, path):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=4)
    results = []
    for kind in [
        "good_ring",
        "empty",
        "cancel",
        "missing_member",
        "stale_generation",
        "empty_rank",
        "mapping_failure",
        "different_full_page",
        "different_swa_page",
        "none_mapping",
        "bad_pid",
        "registration_failure",
        "broken_rollback",
        "unknown_launch",
    ]:
        c, _ = make_connector()
        ctx = Context(rank, kind)
        c._sync_ctx = ctx
        try:
            if kind == "empty":
                c.flush_layerwise_loads(["gpu-only"])
                c.kv_manager.launch.assert_not_called()
            elif kind == "good_ring":
                for epoch in range(6):
                    before = ctx.calls
                    ids = [epoch * 100 + i for i in range(1, 33)]
                    rids = [str(tid) for tid in ids]
                    for rid, tid in zip(rids, ids, strict=True):
                        prepare(c, rid, tid)
                    assert ctx.calls == before, "Preparation unexpectedly used a collective"
                    c.flush_layerwise_loads(rids)
                    assert ctx.calls - before == 3, (ctx.calls, before)
                    if rank == 0:
                        assert c.kv_manager.launch.call_args.kwargs["task_ids"] == ids
                    else:
                        c.kv_manager.launch.assert_not_called()
                    consume(c)
            else:
                prepare(c, "a", 1)
                prepare(c, "b", 2)
                if kind == "cancel":
                    c.release_pending("a")
                    c.flush_layerwise_loads(["b"])
                    consume(c)
                else:
                    if kind == "missing_member" and rank == 2:
                        c._prepared_layerwise_loads.pop("b")
                    if kind == "empty_rank" and rank == 2:
                        c._prepared_layerwise_loads.clear()
                    if kind in ("different_full_page", "different_swa_page"):
                        c.cache_config = SimpleNamespace(tokens_per_block=2, swa=SimpleNamespace(tokens_per_block=2))
                        member = c._prepared_layerwise_loads["b"]
                        member.swa_slot_mapping = torch.arange(4) + 8
                        if rank == 2:
                            slots = member.slot_mapping if kind == "different_full_page" else member.swa_slot_mapping
                            slots[2:] += 4
                    if kind == "mapping_failure" and rank == 2:
                        c._prepared_layerwise_loads["b"].slot_mapping = torch.ones(2, 2)
                    if kind == "none_mapping" and rank == 2:
                        c._prepared_layerwise_loads["b"].slot_mapping = None
                    if kind == "stale_generation" and rank == 1:
                        c._layerwise_generation = 10
                    if kind in ["registration_failure", "broken_rollback"] and rank == 2:
                        old = c.layer_done_counter.set_consumer

                        def fail(tid, old=old):
                            old(tid)
                            if tid == 2:
                                raise RuntimeError("injected registration failure")

                        c.layer_done_counter.set_consumer = fail
                    if kind == "broken_rollback" and rank == 1:

                        def fail_rollback(*args, **kwargs):
                            raise RuntimeError("injected rollback failure")

                        c.layer_done_counter.rollback_prepared_transfer = fail_rollback
                    if kind == "unknown_launch" and rank == 0:
                        c.kv_manager.launch.side_effect = RuntimeError("injected lost launch acknowledgement")
                    try:
                        c.flush_layerwise_loads(["a", "b"])
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("Negative case unexpectedly allowed DMA")
                    if kind not in ["unknown_launch"]:
                        c.kv_manager.launch.assert_not_called()
                    if kind in ["unknown_launch", "broken_rollback"]:
                        assert c._layerwise_batch_launch_error
                        try:
                            c.release_pending("a")
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("Unresolved ownership was released")
                    else:
                        assert c.layer_done_counter.consumer_index == -1
                        assert all(e._finished for e in c.layer_done_counter.events)
            results.append(dict(case=kind, passed=True, collectives=ctx.calls))
        finally:
            for event in c.layer_done_counter.events:
                event.close()
        dist.barrier()
    gathered = [None] * 4 if rank == 0 else None
    dist.gather_object(dict(rank=rank, results=results), gathered, dst=0)
    if rank == 0:
        Path(path).write_text(
            json.dumps(
                dict(status="passed", scope="Real CP4 Gloo and eventfd; fake manager; no GPU DMA", ranks=gathered),
                indent=2,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    output = Path(__file__).parent / "GLOO.json"
    marker = Path(tempfile.gettempdir()) / ("batch-counter-gloo-" + uuid.uuid4().hex)
    mp.spawn(worker, args=("file://" + str(marker), str(output)), nprocs=4, join=True)
    print(output.read_text())
