"""Real CP4 Gloo work wire and FlexKV P2P receipt lifecycle, fake DMA only."""

import datetime
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import weakref
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flexkv.integration.sglang.l2_runtime import async_store as probe
from flexkv.integration.sglang.l2_runtime import idle_store as idle
from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.l2_runtime.handoff_runtime import HandoffRuntime as TaskRuntime
from test_async_store import Connector, Engine, pending


def worker(rank, port, directory):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4, timeout=datetime.timedelta(seconds=60)
    )
    config = NS(pp_size=1, attn_tp_size=1, attn_cp_size=4)
    info = NS(model_config=config, pp_rank=0, attn_tp_rank=0, attn_cp_rank=rank, pp_size_per_node=1)
    comm = FlexKVComm(info, rank, attn_cp_group=dist.group.WORLD, world_group=dist.group.WORLD)
    value = Connector()
    idle.CACHE = weakref.ref(value)
    probe.FLAG = Path(directory) / f"async-rank{rank}"
    cases = []
    probe.COMPACT = Path(directory) / f"compact-rank{rank}"
    original = dist.broadcast
    calls = [0]

    def broadcast(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    dist.broadcast = broadcast
    for i in range(64):
        mode = bool(i % 2)
        local = mode if rank == 0 else not mode
        if local:
            probe.FLAG.touch()
        else:
            probe.FLAG.unlink(missing_ok=True)
        compact = bool(i % 5)
        local_compact = compact if rank == 0 else not compact
        if local_compact:
            probe.COMPACT.touch()
        else:
            probe.COMPACT.unlink(missing_ok=True)
        value._l2_async_ledger = NS(prepare_poll=lambda i=i: bool(i % 7))
        payload = ["request", "abort"] if i % 3 == 0 else []
        before = calls[0]
        (enabled, pending_value, answer) = probe.broadcast_work(
            payload if rank == 0 else None, enabled=True, pending=bool(i % 4), rank=rank, dist_group=dist.group.WORLD
        )
        assert value._l2_async_store_mode == mode and enabled
        assert pending_value == bool(i % 4) and answer == payload
        assert value._l2_async_poll_announced == (bool(i % 7) if compact else None)
        assert value._l2_compact_poll_mode == compact
        assert calls[0] - before == (2 if payload else 1)
    cases.append("64 oppositely staggered mode transitions; existing empty-work collective count preserved")
    del value._l2_async_ledger
    value._l2_async_poll_announced = None
    engine = Engine()
    engine._runtime = TaskRuntime(engine)
    engine._runtime.start()
    value._sync_ctx = comm
    value._swa_kv_pool = object()
    value.page_size = 1
    value.kv_manager = NS(server_client_mode=False, kv_task_engine=engine) if rank == 0 else None
    owner_threads = set()
    drained = threading.Event()
    fault = NS(value=False)

    def store(shadow, rid, tokens, full, **kwargs):
        assert engine._runtime.is_owner and (not shadow._sync_ctx.needs_sync)
        owner_threads.add(threading.get_ident())
        if fault.value:
            raise RuntimeError("injected uncertain launch")
        shadow._inflight_stores[rid] = 1
        return 1

    def completed(shadow):
        assert engine._runtime.is_owner
        if not drained.is_set():
            return []
        answer = list(shadow._inflight_stores)
        shadow._inflight_stores.clear()
        return answer

    ledger = probe.StoreLedger(value, store, completed, capacity=4)
    try:
        for epoch in range(12):
            drained.clear()
            rid = f"epoch-{epoch}"
            for _ in range(rank * 3 + epoch % 3):
                assert ledger.poll() == []
            assert ledger.enqueue(pending(rid))
            for _ in range(4):
                time.sleep(rank * 0.0002)
                assert ledger.poll() == [] and rid in ledger.jobs
            drained.set()
            for _ in range(200):
                done = ledger.poll()
                if done:
                    assert done == [rid]
                    break
                time.sleep(0.001)
            else:
                raise AssertionError("receipt did not drain")
            assert not ledger.jobs
            ledger.fence()
            assert ledger.generation == epoch + 1
        cases.append(
            "12 source lifetimes with unequal idle ticks; "
            "retirement only after complete graph status; fenced generations"
        )
        assert ledger.enqueued == ledger.retired == 12
        if rank == 0:
            assert owner_threads == {engine._runtime.thread.ident}
        cases.append("all planning and completion calls stay on one engine owner; no background rank I/O")
        value._l2_async_ledger = ledger
        if rank == 0:
            probe.COMPACT.touch()
            probe.FLAG.touch()
        else:
            probe.COMPACT.unlink(missing_ok=True)
            probe.FLAG.unlink(missing_ok=True)
        drained.clear()
        assert ledger.enqueue(pending("compact"))
        initial = ledger.polls
        for i in range(64):
            before = calls[0]
            probe.broadcast_work([], True, False, rank, dist.group.WORLD)
            assert value._l2_async_poll_announced is False
            assert ledger.poll() == [] and "compact" in ledger.jobs
            assert calls[0] - before == 1
            time.sleep(0.0005)
        assert ledger.polls == initial
        drained.set()
        for _ in range(200):
            probe.broadcast_work([], True, False, rank, dist.group.WORLD)
            done = ledger.poll()
            if done:
                assert done == ["compact"]
                break
            time.sleep(0.001)
        else:
            raise AssertionError("Compact result did not reach every rank")
        assert ledger.polls == initial + 1 and (not ledger.jobs)
        ledger.fence()
        value._l2_async_poll_announced = None
        cases.append(
            "64 empty completion checks add zero collectives; one real terminal frame retires all-rank source leases"
        )
        ledger.capacity = 1
        drained.clear()
        assert ledger.enqueue(pending("bounded-a")) and (not ledger.enqueue(pending("bounded-b")))
        assert list(ledger.jobs) == ["bounded-a"]
        drained.set()
        ledger.fence()
        cases.append("leader backpressure is replicated without fake task ids or premature source release")
        fault.value = True
        assert ledger.enqueue(pending("uncertain"))
        for _ in range(200):
            try:
                ledger.poll()
            except RuntimeError:
                break
            time.sleep(0.001)
        else:
            raise AssertionError("uncertain launch did not fail closed")
        assert ledger.error and "uncertain" in ledger.jobs
        cases.append("uncertain leader launch reaches all ranks and retains every source receipt")
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps(dict(rank=rank, passed=True, cases=cases)))
        comm.barrier()
    finally:
        engine._runtime.stop()
        dist.destroy_process_group()


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as directory:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(worker, args=(port, directory), nprocs=4, join=True)
        rows = [json.loads((Path(directory) / f"rank{i}.json").read_text()) for i in range(4)]
    report = dict(
        passed=True,
        ranks=rows,
        scope=(
            "Real CP4 Gloo + actual FlexKVComm P2P channels + single TaskRuntime thread; "
            "fake DMA, no GPU correctness claim"
        ),
    )
    (output / "gloo-result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
