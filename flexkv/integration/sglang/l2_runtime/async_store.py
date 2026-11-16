"""PP1 CPU planning; all GPU source leases remain cache-owned.

One TaskRuntime owns the engine. Its store worker uses the existing leader PUT
implementation with a local-only communication context and owned CPU mappings.
Only the scheduler thread sends rank frames or releases source receipts.
"""

from .config import Switch

from functools import wraps
import os
from pathlib import Path
import queue
import time
from types import SimpleNamespace

FRAME = "flexkv.async-store.probe.v1"
FLAG = Switch("FLEXKV_L2_ASYNC_STORE")
COMPACT = Switch("FLEXKV_L2_COMPACT_POLL")
CAPACITY = 128


def install_engine(module):
    from .handoff_runtime import HandoffRuntime
    from .runtime import QueuedTransferHandle, TaskRuntime

    original_start = module.KVTaskEngine.start
    original_shutdown = module.KVTaskEngine.shutdown
    original_wakeup = module.KVTaskEngine._next_runtime_wakeup

    @wraps(original_start)
    def start(self):
        config = getattr(self, "cache_config", None)
        if (
            os.environ.get("FLEXKV_L2_ASYNC_RUNTIME") == "1"
            and config is not None
            and any(
                getattr(config, name, False) for name in ["enable_remote", "enable_ssd", "use_mooncake_store_backend"]
            )
        ):
            raise RuntimeError("The Flash L2 runtime preset requires CPU-only L2; disable the preset for L3/SSD")
        original_start(self)
        if os.environ.get("FLEXKV_L2_ASYNC_RUNTIME") != "1":
            return
        if self._runtime is None:
            if os.environ.get("FLEXKV_L2_ASYNC_HANDOFF") == "1":
                self._runtime = HandoffRuntime(self)
            else:
                self.transfer_handles = [QueuedTransferHandle(h) for h in self.transfer_handles]
                self._runtime = TaskRuntime(self)
            self._runtime.start()
        self._l2_async_runtime = True

    def wakeup(self, poll_s):
        if hasattr(self, "_prefetch"):
            return original_wakeup(self, poll_s)
        if self.graph_to_task:
            from flexkv.kvtask import TaskStatus

            if any(self.tasks[tid].status == TaskStatus.RUNNING for tid in self.graph_to_task.values()):
                return poll_s
        terminal = getattr(self, "_terminal_tasks", {})
        if terminal:
            return min(1.0, max(0, next(iter(terminal.values())) + 1800 - time.monotonic()))
        return 1.0

    @wraps(original_shutdown)
    def shutdown(self):
        runtime = getattr(self, "_runtime", None)
        if not getattr(self, "_l2_async_runtime", False) or hasattr(self, "_prefetch"):
            return original_shutdown(self)
        if runtime is not None:
            if runtime.error:
                raise RuntimeError("Async runtime failed; registered buffers retained") from runtime.error
            from flexkv.kvtask import TaskStatus

            deadline = time.monotonic() + 30
            if hasattr(runtime, "flush"):
                runtime.flush(timeout=30)
            while not runtime.call(lambda: all(t.status != TaskStatus.RUNNING for t in self.tasks.values())):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Async shutdown drain timed out; buffers retained")
                runtime.call(self._update_tasks, timeout=0)
                with runtime.changed:
                    runtime.changed.wait(0.01)
            runtime.call(lambda: [self._cancel_task(tid) for tid in list(self.tasks)])
            runtime.stop()
            self._runtime = None
        return original_shutdown(self)

    module.KVTaskEngine.start = start
    module.KVTaskEngine.shutdown = shutdown
    module.KVTaskEngine._next_runtime_wakeup = wakeup


class StoreLedger:
    """Replicated scheduler receipt ledger, distinct from FlexKV task ids."""

    def __init__(self, connector, store, completed, capacity=CAPACITY):
        self.connector = connector
        self.store = store
        self.completed = completed
        self.capacity = capacity
        self.jobs = {}
        self.poll_future = None
        self.generation = 0
        self.error = None
        self.shadow = None
        self.enqueued = self.retired = self.polls = 0

    def _runtime(self):
        manager = self.connector.kv_manager
        if manager is None or manager.server_client_mode is not False:
            raise RuntimeError("Async store requires an in-process manager")
        runtime = manager.kv_task_engine._runtime
        if runtime is None:
            raise RuntimeError("Async store requires a single task owner")
        return runtime

    def _shadow(self):
        if self.shadow is None:
            value = object.__new__(type(self.connector))
            value.__dict__ = self.connector.__dict__.copy()
            value._sync_ctx = SimpleNamespace(
                is_sync_leader=True,
                needs_sync=False,
                is_pp_active=False,
                is_cross_node_pp=False,
                should_send_slot_mapping_to_remote=False,
            )
            value._inflight_stores = {}
            value._inflight_store_contexts = {}
            self.shadow = value
        return self.shadow

    def _execute(self, pending):
        (full, swa) = (pending.cpu_indices, pending.swa_indices)
        import torch

        if full is None or full.device.type != "cpu" or full.dtype != torch.int64:
            raise RuntimeError("Async store requires an owned CPU FULL snapshot")
        if self.connector._swa_kv_pool is not None and (
            swa is None or swa.device.type != "cpu" or swa.dtype != torch.int64
        ):
            raise RuntimeError("Async store requires an owned CPU SWA snapshot")
        page = self.connector.page_size
        if page > 1:
            reps = full[::page]
            if not bool((reps % page == 0).all()) or torch.unique(reps // page).numel() != reps.numel():
                raise RuntimeError("Async store received invalid GPU page mapping")
        return self.store(
            self._shadow(),
            pending.store_key,
            pending.token_ids,
            full,
            sglang_req_id=pending.sglang_req_id,
            namespace=pending.namespace,
            swa_indices=swa,
        )

    def _fanout(self, value, channel):
        sync = self.connector._sync_ctx
        return sync.scatter(value, channel=channel) if sync.needs_sync else value

    def enqueue(self, pending):
        from flexkv.integration.sglang.comm import FlexKVScatterChannel as Channel

        if self.error:
            raise RuntimeError(self.error)
        rid = pending.store_key
        if rid in self.jobs:
            raise RuntimeError("Duplicate async source receipt")
        future = None
        frame = dict(frame=FRAME, generation=self.generation, rid=rid, accepted=False, error="")
        if self.connector._sync_ctx.is_sync_leader:
            try:
                if len(self.jobs) < self.capacity:
                    future = self._runtime().submit(self._execute, pending)
                    frame["accepted"] = True
            except queue.Full:
                pass
            except Exception as exc:
                frame["error"] = repr(exc)
        try:
            frame = self._fanout(frame, Channel.STORE_START)
            if (
                frame.get("frame") != FRAME
                or frame.get("generation") != self.generation
                or frame.get("rid") != rid
                or (type(frame.get("accepted")) is not bool)
            ):
                raise RuntimeError("Invalid async store enqueue frame")
            if frame["error"]:
                raise RuntimeError(frame["error"])
            if not frame["accepted"]:
                return False
            self.jobs[rid] = future
            self.enqueued += 1
            return True
        except Exception as exc:
            self.error = repr(exc)
            raise

    def _query(self, snapshot):
        skipped = []
        for rid, future in snapshot:
            if future.done() and future.result() < 0:
                skipped.append(rid)
        done = self.completed(self._shadow())
        return list(dict.fromkeys(skipped + done))

    def prepare_poll(self):
        """Leader-only CPU observation; publish results on the scheduler wire."""
        if not self.jobs:
            return False
        if self.error:
            return True
        try:
            owner = self._runtime()
            if owner.error or owner.stopping:
                raise RuntimeError("Async owner failed; sources retained")
            if self.poll_future is not None and self.poll_future.done():
                if self.poll_future.result():
                    return True
                self.poll_future = None
            if self.poll_future is None:
                self.poll_future = owner.submit(self._query, tuple(self.jobs.items()))
        except Exception as exc:
            self.error = repr(exc)
            return True
        return False

    def poll(self, *, deadline=None):
        from flexkv.integration.sglang.comm import FlexKVScatterChannel as Channel

        if not self.jobs:
            return []
        if deadline is None and getattr(self.connector, "_l2_async_poll_announced", None) is False:
            self.compact_skips = getattr(self, "compact_skips", 0) + 1
            return []
        frame = dict(frame=FRAME, generation=self.generation, done=[], error=self.error or "")
        if self.connector._sync_ctx.is_sync_leader and (not frame["error"]):
            try:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Async store fence timed out; source slots retained")
                consumed = self.poll_future is not None and self.poll_future.done()
                if consumed:
                    frame["done"] = self.poll_future.result()
                    self.poll_future = None
                if self.poll_future is None and (not consumed):
                    self.poll_future = self._runtime().submit(self._query, tuple(self.jobs.items()))
            except Exception as exc:
                frame["error"] = repr(exc)
        try:
            frame = self._fanout([frame], Channel.STORE_COMPLETION)
            self.polls += 1
            if len(frame) != 1:
                raise RuntimeError("Invalid async completion frame length")
            frame = frame[0]
            if frame.get("frame") != FRAME or frame.get("generation") != self.generation:
                raise RuntimeError("Invalid async completion generation")
            if frame["error"]:
                raise RuntimeError(frame["error"])
            done = frame["done"]
            if len(set(done)) != len(done) or any(rid not in self.jobs for rid in done):
                raise RuntimeError("Unknown async completion receipt")
            for rid in done:
                del self.jobs[rid]
            self.retired += len(done)
            return done
        except Exception as exc:
            self.error = repr(exc)
            raise

    def fence(self):
        if self.connector._sync_ctx.is_sync_leader:
            try:
                runtime = self._runtime()
                if hasattr(runtime, "resume"):
                    runtime.resume()
            except Exception as exc:
                self.error = repr(exc)
        deadline = time.monotonic() + 30
        while self.jobs:
            self.poll(deadline=deadline)
            if self.jobs:
                time.sleep(0.001)
        if self.error:
            raise RuntimeError(self.error)
        if self.poll_future is not None:
            self.poll_future.result(timeout=30)
            self.poll_future = None
        self.generation += 1


def ledger(connector):
    value = getattr(connector, "_l2_async_ledger", None)
    if value is None:
        value = connector._l2_async_ledger = StoreLedger(
            connector, connector._l2_original_store, connector._l2_original_completed
        )
    return value


def install_connector(module):
    cls = module.FlexKVConnector
    (original_completed, original_reset) = (cls.check_completed_stores, cls.reset)
    original_drain = cls.drain_launched_loads
    cls._l2_original_store = staticmethod(cls.store_kv)
    cls._l2_original_completed = staticmethod(original_completed)

    @wraps(original_completed)
    def completed(self):
        extra = ledger(self).poll() if getattr(self, "_l2_async_ledger", None) is not None else []
        return extra + original_completed(self)

    @wraps(original_reset)
    def reset(self):
        if getattr(self, "_l2_async_ledger", None) is not None:
            ledger(self).fence()
        return original_reset(self)

    (cls.check_completed_stores, cls.reset) = (completed, reset)

    @wraps(original_drain)
    def drain(self, *args, **kwargs):
        manager = self.kv_manager
        runtime = getattr(getattr(manager, "kv_task_engine", None), "_runtime", None)
        if runtime is not None and (not self._launched_load_tids) and hasattr(runtime, "try_call"):

            def progress():
                engine = manager.kv_task_engine
                if not engine.graph_to_task and (not engine._prefetch_queue) and (not hasattr(engine, "_prefetch")):
                    now = time.monotonic()
                    last = getattr(self, "_l2_last_idle_owner_poll", None)
                    if last is not None and now - last < 1:
                        return
                    self._l2_last_idle_owner_poll = now
                manager.try_wait(task_ids=[])

            runtime.try_call(progress)
            return
        if runtime is not None and (not self._launched_load_tids) and getattr(runtime, "background_polling", True):
            if runtime.error or runtime.stopping:
                raise RuntimeError("Async task owner failed; source buffers retained") from runtime.error
            return
        return original_drain(self, *args, **kwargs)

    cls.drain_launched_loads = drain


def install_cache(module):
    cls = module.FlexKVHybridRadixCache
    original = cls._launch_ready_store_copies
    original_fence = cls._fence_store_preparations

    @wraps(original)
    def launch(self):
        if not getattr(self, "_l2_async_store_mode", False):
            return original(self)
        if getattr(self, "_l2_store_pending", None) is False and (not getattr(self, "_l2_force_store_fence", False)):
            return
        ready = []
        for rid, pending in self._pending_store_copies.items():
            if pending.ready_event is None or not pending.ready_event.query():
                break
            ready.append(rid)
        for rid in self.flexkv_connector.sync_ready_store_rids(ready, require_all_ranks=True):
            pending = self._pending_store_copies[rid]
            if not ledger(self.flexkv_connector).enqueue(pending):
                break
            del self._pending_store_copies[rid]

    cls._launch_ready_store_copies = launch

    @wraps(original_fence)
    def fence(self):
        original_fence(self)
        if getattr(self, "_l2_async_store_mode", False):
            ready = int(not self._pending_store_copies)
            sync = self.flexkv_connector._sync_ctx
            if sync.needs_sync:
                ready = sync.all_reduce_min(ready)
            if not ready:
                raise RuntimeError("Async store backpressure: reset must retry with source slots retained")

    cls._fence_store_preparations = fence


def broadcast_work(payload, enabled, pending, rank, dist_group=None, src=0, force_cpu_device=True):
    """One stable work wire; only the leader reads the async selector."""
    import pickle
    import torch
    import torch.distributed as dist
    from .idle_store import cache

    if not force_cpu_device:
        raise RuntimeError("Async probe requires a CPU work broadcast")
    leader = rank == src
    mode = FLAG.exists() if leader else False
    compact = COMPACT.exists() if leader else False
    value = cache()
    if value is None:
        raise RuntimeError("Missing async work cache")
    connector = value.flexkv_connector if hasattr(value, "flexkv_connector") else value
    state = getattr(connector, "_l2_async_ledger", None)
    ready = state.prepare_poll() if leader and compact and (state is not None) else False
    raw = None
    if leader:
        if not payload:
            code = -(int(enabled) | int(pending) << 1 | int(mode) << 2 | int(compact) << 3 | int(ready) << 4)
        else:
            raw = pickle.dumps((FRAME, payload, bool(enabled), bool(pending), bool(mode), bool(compact), bool(ready)))
            code = len(raw)
        header = torch.tensor([code], dtype=torch.long, device="cpu")
    else:
        header = torch.empty(1, dtype=torch.long, device="cpu")
    dist.broadcast(header, src=src, group=dist_group)
    code = int(header.item())
    if code <= 0:
        bits = -code
        if bits > 31:
            raise RuntimeError("Invalid async work header")
        (enabled, pending, mode, compact, ready, answer) = (
            bool(bits & 1),
            bool(bits & 2),
            bool(bits & 4),
            bool(bits & 8),
            bool(bits & 16),
            [],
        )
    else:
        data = (
            torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            if leader
            else torch.empty(code, dtype=torch.uint8, device="cpu")
        )
        dist.broadcast(data, src=src, group=dist_group)
        frame = (
            (FRAME, payload, bool(enabled), bool(pending), bool(mode), bool(compact), bool(ready))
            if leader
            else pickle.loads(bytes(data.numpy()))
        )
        if (
            type(frame) is not tuple
            or len(frame) != 7
            or frame[0] != FRAME
            or any(type(x) is not bool for x in frame[2:])
        ):
            raise RuntimeError("Invalid async work frame")
        (_, answer, enabled, pending, mode, compact, ready) = frame
    value = cache()
    if value is None:
        raise RuntimeError("Missing async work cache")
    value._l2_async_store_mode = mode
    connector._l2_async_poll_announced = ready if compact else None
    value._l2_compact_poll_mode = compact
    return (enabled, pending, answer)


def install_scheduler_phase(module):
    """Defer CPU PUT jobs until GET admission and model launch have finished."""
    selector = Switch("FLEXKV_L2_STORE_PRIORITY")

    def runtime(scheduler):
        value = getattr(scheduler, "tree_cache", None)
        connector = getattr(value, "flexkv_connector", None)
        manager = getattr(connector, "kv_manager", None)
        owner = getattr(getattr(manager, "kv_task_engine", None), "_runtime", None)
        if owner is None or not hasattr(owner, "pause"):
            return None
        if not selector.exists():
            if owner.paused:
                owner.resume()
            return None
        return owner

    cls = module.Scheduler
    original_next = cls.get_next_disagg_prefill_batch_to_run

    @wraps(original_next)
    def get_next(self, *args, **kwargs):
        owner = runtime(self)
        if owner is not None:
            owner.pause()
            self._l2_store_priority_pauses = getattr(self, "_l2_store_priority_pauses", 0) + 1
        try:
            result = original_next(self, *args, **kwargs)
        except BaseException:
            if owner is not None:
                owner.resume()
            raise
        if owner is not None and getattr(result, "batch_to_run", None) is None:
            owner.resume()
        return result

    original_run = cls.run_batch

    @wraps(original_run)
    def run(self, *args, **kwargs):
        owner = runtime(self)
        if owner is not None:
            owner.pause()
        try:
            return original_run(self, *args, **kwargs)
        finally:
            if owner is not None:
                owner.resume()
                self._l2_store_priority_resumes = getattr(self, "_l2_store_priority_resumes", 0) + 1

    original_idle = cls.on_idle

    @wraps(original_idle)
    def idle(self, *args, **kwargs):
        owner = runtime(self)
        if owner is not None:
            owner.resume()
        return original_idle(self, *args, **kwargs)

    cls.get_next_disagg_prefill_batch_to_run = get_next
    cls.run_batch = run
    cls.on_idle = idle


def install_poll_receiver(module):
    from .idle_store import cache

    cls = module.SchedulerRequestReceiver
    original = cls.recv_requests

    @wraps(original)
    def recv(self, *args, **kwargs):
        value = cache()
        connector = getattr(value, "flexkv_connector", None)
        if connector is not None:
            connector._l2_async_poll_announced = None
        return original(self, *args, **kwargs)

    cls.recv_requests = recv


def install_caller_priority(module):
    """Yield queued CPU jobs to demanded GET calls; allow GPU launch overlap."""
    selector = Switch("FLEXKV_L2_CALLER_PRIORITY")
    gil_selector = Switch("FLEXKV_L2_GIL_SLICE")
    import sys

    original_interval = sys.getswitchinterval()
    cls = module.Scheduler
    original = cls.get_next_disagg_prefill_batch_to_run

    @wraps(original)
    def get_next(self, *args, **kwargs):
        connector = getattr(getattr(self, "tree_cache", None), "flexkv_connector", None)
        manager = getattr(connector, "kv_manager", None)
        owner = getattr(getattr(manager, "kv_task_engine", None), "_runtime", None)
        if owner is not None and hasattr(owner, "set_caller_priority"):
            enabled = selector.exists()
            if owner.prefer_callers != enabled:
                owner.set_caller_priority(enabled)
            self._l2_caller_priority_mode = enabled
            interval = 0.0005 if gil_selector.exists() else original_interval
            if sys.getswitchinterval() != interval:
                sys.setswitchinterval(interval)
            self._l2_owner_gil_interval = interval
            self._l2_owner_gil_default = original_interval
        return original(self, *args, **kwargs)

    cls.get_next_disagg_prefill_batch_to_run = get_next
