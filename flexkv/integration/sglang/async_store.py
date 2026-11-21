"""Native async PUT ownership and replicated source receipts."""

import logging
import queue
import time
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

FRAME = "flexkv.async-store.probe.v1"
CAPACITY = 128
logger = logging.getLogger(__name__)


@dataclass
class _StoreLookup:
    pending: Any
    future: Future


class StoreLedger:
    """Replicated scheduler receipt ledger, distinct from FlexKV task ids."""

    def __init__(self, connector, store, completed, capacity=CAPACITY, *, lookup=None):
        self.connector = connector
        self.store = store
        self.completed = completed
        self.lookup = lookup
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

    def _execute(self, pending, prepared_remote_match=None):
        full, swa = (pending.cpu_indices, pending.swa_indices)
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
            if (
                not bool((reps % page == 0).all())
                or torch.unique(reps // page).numel() != reps.numel()
            ):
                raise RuntimeError("Async store received invalid GPU page mapping")
        lookup = {} if prepared_remote_match is None else {"prepared_remote_match": prepared_remote_match}
        return self.store(
            self._shadow(),
            pending.store_key,
            pending.token_ids,
            full,
            sglang_req_id=pending.sglang_req_id,
            namespace=pending.namespace,
            swa_indices=swa,
            **lookup,
        )

    def submit(self, pending):
        if self.lookup is not None:
            page_size = self.connector.page_size
            length = len(pending.token_ids)
            aligned = length // page_size * page_size
            token_ids = pending.token_ids if aligned == length else pending.token_ids[:aligned]
            return _StoreLookup(pending, self.lookup(token_ids, pending.namespace))
        return self._runtime().submit(self._execute, pending)

    def _dispatch_completed_lookups(self, runtime):
        if self.lookup is None:
            return
        for rid, job in self.jobs.items():
            if not isinstance(job, _StoreLookup):
                continue
            if not job.future.done():
                break
            try:
                match = job.future.result()
            except Exception as exc:
                # No PUT has been submitted. Retire as a skipped write through
                # the normal replicated completion frame, as for a failed match.
                logger.warning("FlexKV store lookup failed for %s: %s", rid, exc)
                skipped = Future()
                skipped.set_result(-1)
                self.jobs[rid] = skipped
                continue
            try:
                self.jobs[rid] = runtime.submit(self._execute, job.pending, match)
            except queue.Full:
                break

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
        frame = dict(
            frame=FRAME, generation=self.generation, rid=rid, accepted=False, error=""
        )
        if self.connector._sync_ctx.is_sync_leader:
            try:
                if len(self.jobs) < self.capacity:
                    future = self.submit(pending)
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
            if isinstance(future, _StoreLookup):
                continue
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
            self._dispatch_completed_lookups(owner)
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
        if (
            deadline is None
            and getattr(self.connector, "_l2_async_poll_announced", None) is False
        ):
            self.compact_skips = getattr(self, "compact_skips", 0) + 1
            return []
        frame = dict(
            frame=FRAME, generation=self.generation, done=[], error=self.error or ""
        )
        if self.connector._sync_ctx.is_sync_leader and (not frame["error"]):
            try:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Async store fence timed out; source slots retained"
                    )
                owner = self._runtime()
                self._dispatch_completed_lookups(owner)
                consumed = self.poll_future is not None and self.poll_future.done()
                if consumed:
                    frame["done"] = self.poll_future.result()
                    self.poll_future = None
                if self.poll_future is None and (not consumed):
                    self.poll_future = owner.submit(
                        self._query, tuple(self.jobs.items())
                    )
            except Exception as exc:
                frame["error"] = repr(exc)
        try:
            frame = self._fanout([frame], Channel.STORE_COMPLETION)
            self.polls += 1
            if len(frame) != 1:
                raise RuntimeError("Invalid async completion frame length")
            frame = frame[0]
            if (
                frame.get("frame") != FRAME
                or frame.get("generation") != self.generation
            ):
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
