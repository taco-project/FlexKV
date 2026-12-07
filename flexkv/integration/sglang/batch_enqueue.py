"""Batch producer-ready receipt messages without merging PUT ownership."""

import logging
import os
import queue

FRAME = "flexkv.async-store.batch-enqueue.v1"
logger = logging.getLogger(__name__)


def _fail_open_on_cache_error() -> bool:
    return os.getenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def enqueue_many(ledger, members):
    from flexkv.integration.sglang.comm import FlexKVScatterChannel as Channel

    sync = ledger.connector._sync_ctx
    ids = [m.store_key for m in members]
    error = None
    try:
        if ledger.error:
            raise RuntimeError(ledger.error)
        if not ids or len(set(ids)) != len(ids):
            raise RuntimeError("Empty/duplicate async batch")
        if any(rid in ledger.jobs for rid in ids):
            raise RuntimeError("Async receipt already exists")
        if getattr(ledger, "_unresolved_batch", None):
            raise RuntimeError("Previous enqueue batch unresolved")
    except Exception as exc:
        error = repr(exc)
    ready = int(error is None)
    if sync.needs_sync:
        ready = sync.all_reduce_min(ready)
    if not ready:
        raise RuntimeError(error or "Another rank rejected async enqueue batch")
    owned = [dict(rid=m.store_key, pending=m, future=None) for m in members]
    ledger._unresolved_batch = owned
    frame = dict(
        frame=FRAME, generation=ledger.generation, ids=ids, accepted=0, error=""
    )
    if sync.is_sync_leader:
        try:
            in_cooldown = getattr(ledger, "in_cooldown", None)
            if in_cooldown is not None and in_cooldown():
                ledger.cooldown_skips = getattr(ledger, "cooldown_skips", 0) + 1
                limit = 0
            else:
                limit = max(0, min(len(members), ledger.capacity - len(ledger.jobs)))
            for index in range(limit):
                try:
                    future = ledger.submit(members[index])
                except queue.Full:
                    break
                owned[index]["future"] = future
                frame["accepted"] += 1
        except Exception as exc:
            if frame["accepted"] == 0 and _fail_open_on_cache_error():
                # Zero futures were submitted, so no GPU D2H DMA could have started.
                logger.warning(
                    "[FlexKV] Async batch store submit failed before launch; "
                    "skipping batch and entering cooldown: %s",
                    exc,
                )
                trigger = getattr(ledger, "trigger_cooldown", None)
                if trigger is not None:
                    trigger(repr(exc))
            else:
                frame["error"] = repr(exc)
    try:
        frame = ledger._fanout(frame, Channel.STORE_START)
        error = None
        try:
            if (
                not isinstance(frame, dict)
                or frame.get("frame") != FRAME
                or frame.get("generation") != ledger.generation
                or (frame.get("ids") != ids)
                or (type(frame.get("accepted")) is not int)
                or (not 0 <= frame["accepted"] <= len(ids))
            ):
                raise RuntimeError("Invalid async enqueue batch manifest")
            if frame.get("error"):
                raise RuntimeError(frame["error"])
            count = frame["accepted"]
            if len(ledger.jobs) + count > ledger.capacity:
                raise RuntimeError("Async enqueue batch exceeds capacity")
            if sync.is_sync_leader and any(x["future"] is None for x in owned[:count]):
                raise RuntimeError("Async enqueue frame lost an accepted Future")
        except Exception as exc:
            error = repr(exc)
        ready = int(error is None)
        if sync.needs_sync:
            ready = sync.all_reduce_min(ready)
        if not ready:
            raise RuntimeError(error or "Another rank rejected async enqueue commit")
        for value in owned[:count]:
            ledger.record_accepted(value["rid"], value["future"])
        ledger.enqueued += count
        ledger.batch_enqueue_frames = getattr(ledger, "batch_enqueue_frames", 0) + 1
        ledger.batch_enqueue_receipts = (
            getattr(ledger, "batch_enqueue_receipts", 0) + count
        )
        ledger._unresolved_batch = []
        return ids[:count]
    except BaseException as exc:
        ledger.error = "Async enqueue batch ownership unresolved: " + repr(exc)
        raise
