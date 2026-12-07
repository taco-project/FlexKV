"""Native async PUT ownership and replicated source receipts."""

import logging
import os
import queue
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from threading import Lock
from types import SimpleNamespace
from typing import Any, Optional

from flexkv.common.type import PreparedStoreMatch
from flexkv.integration.sglang.l2_config import Switch


class _InvalidStoreMapping(RuntimeError):
    """Propagate validation failures through the source receipt."""


FRAME = "flexkv.async-store.probe.v1"
CAPACITY = 128
DEFAULT_STORE_ERROR_COOLDOWN_S = 5.0
logger = logging.getLogger(__name__)


def _fail_open_on_cache_error() -> bool:
    return os.getenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _store_error_cooldown_s() -> float:
    raw = os.getenv("FLEXKV_STORE_ERROR_COOLDOWN_S")
    if raw is None or not raw.strip():
        return DEFAULT_STORE_ERROR_COOLDOWN_S
    return max(0.0, float(raw.strip()))


@dataclass
class _StoreLookup:
    pending: Any
    future: Future
    submitted: Optional[Future] = None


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
        self.dispatch_on_lookup = (
            lookup is not None and os.getenv("FLEXKV_ASYNC_STORE_DISPATCH_ON_LOOKUP", "0") == "1"
        )
        self.lookup_callback_dispatches = 0
        self.dispatch_background = (
            os.getenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "1") != "0"
        )
        self.store_priority = Switch("FLEXKV_L2_STORE_PRIORITY").exists()
        self.lookup_background_dispatches = 0
        self._ready_lookups = deque()
        self._ready_lookup_lock = Lock()
        self._cooldown_until: float = 0.0
        self._cooldown_reason: Optional[str] = None
        self.cooldown_skips: int = 0

    def in_cooldown(self) -> bool:
        """O(1) check for whether background store enqueue is in error cooldown."""
        until = getattr(self, "_cooldown_until", 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() < until:
            return True
        self._cooldown_until = 0.0
        self._cooldown_reason = None
        return False

    def trigger_cooldown(self, reason: str) -> None:
        cooldown_s = _store_error_cooldown_s()
        if cooldown_s <= 0.0:
            return
        self._cooldown_until = time.monotonic() + cooldown_s
        self._cooldown_reason = reason
        logger.warning(
            "[FlexKV] StoreLedger entering %.1fs cooldown after store error: %s",
            cooldown_s,
            reason,
        )

    def clear_cooldown(self) -> None:
        self._cooldown_until = 0.0
        self._cooldown_reason = None

    def reset(self) -> None:
        """Clear cooldown and recoverable error state when no live DMA receipts remain."""
        self.clear_cooldown()
        if not self.jobs and not getattr(self, "_unresolved_batch", None):
            self.error = None
            self.poll_future = None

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
            value._store_tail_tasks = {}
            self.shadow = value
        return self.shadow

    def _validate_mapping(self, pending):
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

    def _validate_background_mapping(self, pending):
        try:
            self._validate_mapping(pending)
        except Exception as exc:
            raise _InvalidStoreMapping(str(exc)) from exc

    def _execute(self, pending, prepared_remote_match=None):
        if not isinstance(prepared_remote_match, PreparedStoreMatch):
            self._validate_mapping(pending)
        lookup = {} if prepared_remote_match is None else {"prepared_remote_match": prepared_remote_match}
        return self.store(
            self._shadow(),
            pending.store_key,
            pending.token_ids,
            pending.cpu_indices,
            sglang_req_id=pending.sglang_req_id,
            namespace=pending.namespace,
            swa_indices=pending.swa_indices,
            owned_cpu_snapshot=True,
            **lookup,
        )

    def submit(self, pending):
        if self.lookup is not None:
            page_size = self.connector.page_size
            length = len(pending.token_ids)
            aligned = length // page_size * page_size
            token_ids = pending.token_ids if aligned == length else pending.token_ids[:aligned]
            future = self.lookup(
                token_ids, pending.namespace,
                validate_slots=partial(self._validate_background_mapping, pending),
            )
            return _StoreLookup(pending, future)
        runtime = self._runtime()
        if self.store_priority or self.dispatch_background:
            submit_background = getattr(runtime, "submit_background", None)
            if submit_background is not None:
                return submit_background(self._execute, pending)
        return runtime.submit(self._execute, pending)

    def _dispatch_completed_lookups(self, runtime):
        if self.lookup is None:
            return
        if self.dispatch_on_lookup:
            self._progress_ready_lookups(runtime)
            for rid, job in self.jobs.items():
                if isinstance(job, _StoreLookup) and job.submitted is not None:
                    self.jobs[rid] = job.submitted
            return
        if self._defer_lookup_dispatch(runtime):
            return
        for rid, job in self.jobs.items():
            if not isinstance(job, _StoreLookup):
                continue
            if not job.future.done():
                break
            submitted = self._submit_resolved_lookup(rid, job, runtime)
            if submitted is None:
                break
            self.jobs[rid] = submitted

    def _submit_resolved_lookup(self, rid, job, runtime):
        try:
            match = job.future.result()
        except _InvalidStoreMapping:
            # Preserve the failed receipt semantics of validation in _execute.
            return job.future
        except Exception as exc:
            # No PUT has been submitted. The existing completion frame retires
            # the source receipt for a skipped write.
            logger.warning("FlexKV store lookup failed for %s: %s", rid, exc)
            if _fail_open_on_cache_error():
                self.trigger_cooldown(repr(exc))
            skipped = Future()
            skipped.set_result(-1)
            return skipped
        try:
            if self.dispatch_background:
                submit = getattr(runtime, "submit_background", None)
                if submit is not None:
                    submitted = submit(self._execute, job.pending, match)
                    self.lookup_background_dispatches += 1
                    return submitted
            return runtime.submit(self._execute, job.pending, match)
        except queue.Full:
            return None

    def _progress_ready_lookups(self, runtime, *, from_callback=False):
        with self._ready_lookup_lock:
            if self._ready_lookups and self._defer_lookup_dispatch(runtime):
                return
            while self._ready_lookups:
                rid, job = self._ready_lookups[0]
                if not job.future.done():
                    return
                try:
                    submitted = self._submit_resolved_lookup(rid, job, runtime)
                except Exception as exc:
                    # Do not wedge the head of _ready_lookups on a non-retryable
                    # runtime submission failure; surface it through the job future.
                    failed = Future()
                    failed.set_exception(exc)
                    submitted = failed
                if submitted is None:
                    return
                job.submitted = submitted
                self._ready_lookups.popleft()
                if from_callback:
                    self.lookup_callback_dispatches += 1

    def _defer_lookup_dispatch(self, runtime):
        if self.dispatch_background and getattr(runtime, "background_commands", None) is not None:
            return False
        is_paused = getattr(runtime, "is_paused", None)
        return is_paused is not None and is_paused()

    def record_accepted(self, rid, job):
        self.jobs[rid] = job
        if self.dispatch_on_lookup and isinstance(job, _StoreLookup):
            runtime = self._runtime()
            with self._ready_lookup_lock:
                self._ready_lookups.append((rid, job))
            # Only the accepted leader submits PUT work. The callback never
            # changes receipts or participates in the replicated commit wire.
            job.future.add_done_callback(
                lambda _: self._progress_ready_lookups(runtime, from_callback=True)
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
        frame = dict(
            frame=FRAME, generation=self.generation, rid=rid, accepted=False, error=""
        )
        if self.connector._sync_ctx.is_sync_leader:
            try:
                if self.in_cooldown():
                    self.cooldown_skips += 1
                elif len(self.jobs) < self.capacity:
                    future = self.submit(pending)
                    frame["accepted"] = True
            except queue.Full:
                pass
            except Exception as exc:
                if _fail_open_on_cache_error():
                    # submit() failed before any job/DMA was accepted.
                    logger.warning(
                        "[FlexKV] Async store submit failed before launch for %s; "
                        "skipping receipt and entering cooldown: %s",
                        rid,
                        exc,
                    )
                    self.trigger_cooldown(repr(exc))
                else:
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
            self.record_accepted(rid, future)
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
                try:
                    self.poll_future = owner.submit(self._query, tuple(self.jobs.items()))
                except queue.Full:
                    # A saturated command queue is retryable. Keep the source
                    # receipts and try polling again when the owner drains.
                    return False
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

    def _poll_tails(self):
        shadow = self.shadow
        if shadow is None or not shadow._store_tail_tasks:
            return True
        shadow._drain_store_tails()
        return not shadow._store_tail_tasks

    def drain_tails(self, deadline=None):
        """Drain the shadow's storage tails through its owner."""
        runtime = self._runtime()
        runtime_resume = getattr(runtime, "resume", None)
        if runtime_resume is not None:
            runtime_resume()
        if deadline is None:
            deadline = time.monotonic() + 30
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                poll = runtime.submit(self._poll_tails)
            except queue.Full:
                pass
            else:
                if poll.result(timeout=remaining):
                    return
            time.sleep(0.001)
        raise TimeoutError("Async store storage tails did not drain")

    def fence(self):
        from flexkv.integration.sglang.comm import FlexKVScatterChannel as Channel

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
            if (
                _fail_open_on_cache_error()
                and not self.jobs
                and not getattr(self, "_unresolved_batch", None)
            ):
                logger.warning(
                    "[FlexKV] StoreLedger fence recovering cleared error state: %s",
                    self.error,
                )
                self.error = None
                self.poll_future = None
            else:
                raise RuntimeError(self.error)
        self.clear_cooldown()
        status = {"error": ""}
        if self.connector._sync_ctx.is_sync_leader:
            try:
                if self.poll_future is not None:
                    self.poll_future.result(timeout=max(0, deadline - time.monotonic()))
                    self.poll_future = None
                self.drain_tails(deadline)
            except Exception as exc:
                status["error"] = repr(exc)
        status = self._fanout(status, Channel.STORE_RESET)
        if status["error"]:
            raise RuntimeError(status["error"])
        self.generation += 1
