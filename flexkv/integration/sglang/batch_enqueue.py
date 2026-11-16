"""Batch producer-ready receipt messages without merging PUT ownership."""

import queue

FRAME = "flexkv.async-store.batch-enqueue.v1"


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
            limit = max(0, min(len(members), ledger.capacity - len(ledger.jobs)))
            for index in range(limit):
                try:
                    future = ledger._runtime().submit(ledger._execute, members[index])
                except queue.Full:
                    break
                owned[index]["future"] = future
                frame["accepted"] += 1
        except Exception as exc:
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
            ledger.jobs[value["rid"]] = value["future"]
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
