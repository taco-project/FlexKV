"""Stage control for a single-node PP replica with an in-process FlexKV owner."""
from __future__ import annotations

import contextlib
import logging
import os
import re
from concurrent.futures import Future
from threading import Event, Thread
import time
from uuid import uuid4

import zmq

from flexkv.kvtask import PPStageMappingCoordinator
from flexkv.server.request import (
    CancelPPStageLoadRequest,
    LaunchPPStageLoadRequest,
    ReportPPStageMappingRequest,
    Response,
    WaitPPStageLoadRequest,
)

logger = logging.getLogger(__name__)


class EmbeddedStageRelay:
    """Own the relay sockets on one thread and execute task mutations on the engine owner."""

    def __init__(self, engine, client_id: int, pp_size: int):
        if getattr(engine, "_runtime", None) is None:
            raise RuntimeError("Embedded PP relay requires a serialized task engine")
        self.engine = engine
        self.client_id = client_id
        self.instance = uuid4().hex
        self.endpoint = f"ipc:///tmp/flexkv_pp_{os.getpid()}_{self.instance}"
        self._stop = Event()
        self._ready = Future()
        self._coordinator = PPStageMappingCoordinator(
            pp_size, self._launch_store, lambda task_id, reason: engine.cancel_tasks([task_id]))
        self._thread = Thread(target=self._run, name="FlexKV-PP-stage-relay", daemon=True)
        self._thread.start()
        self._ready.result(timeout=10)

    def _launch_store(self, task_id, full, states, draft_pages=None):
        self.engine.launch_tasks(
            task_ids=[task_id], slot_mappings=[full[0]], pp_slot_mappings=[full],
            mamba_slot_mappings=[states[0]] if states is not None else None,
            pp_mamba_slot_mappings=[states] if states is not None else None,
            **({"mamba_draft_gpu_blocks": [draft_pages]} if draft_pages is not None else {}),
            layerwise_transfer=False, as_batch=False)

    @staticmethod
    def _reply(ctx, req, **kwargs):
        # A timed-out peer discards its PULL socket and allocates a new address.
        # Limit the lifetime of this reply so disconnected peers cannot stall others.
        if not re.fullmatch(r"ipc:///tmp/flexkv_pp_reply_[0-9]+_[0-9]+_[0-9]+", req.reply_addr):
            logger.error("Dropping invalid embedded PP reply endpoint")
            return
        with ctx.socket(zmq.PUSH) as sock:
            sock.sndtimeo = 1000
            sock.linger = 500
            sock.connect(req.reply_addr)
            sock.send_pyobj(Response(dp_client_id=req.dp_client_id, rpc_id=req.rpc_id, **kwargs))

    def _dispatch(self, ctx, req, pending):
        if (isinstance(req, (LaunchPPStageLoadRequest, WaitPPStageLoadRequest))
                and not re.fullmatch(r"ipc:///tmp/flexkv_pp_reply_[0-9]+_[0-9]+_[0-9]+", req.reply_addr)):
            raise ValueError("Invalid PP reply endpoint")
        if (req.dp_client_id != self.client_id or req.client_generation != 0
                or req.server_instance_id != self.instance):
            raise ValueError("PP request belongs to a different embedded connector")
        if isinstance(req, ReportPPStageMappingRequest):
            self._coordinator.report(req.task_id, req.pp_rank, req.slot_mapping,
                                     req.mamba_slot_mapping, failed=req.failed, error=req.error,
                                     mamba_draft_gpu_blocks=getattr(req, "mamba_draft_gpu_blocks", None))
        elif isinstance(req, LaunchPPStageLoadRequest):
            tid = self.engine.launch_pp_stage_load(
                req.task_id, req.pp_rank, req.slot_mapping, req.mamba_slot_mapping,
                layerwise_transfer=req.layerwise_transfer, counter_id=req.counter_id,
                **({"mamba_draft_gpu_blocks": req.mamba_draft_gpu_blocks}
                   if getattr(req, "mamba_draft_gpu_blocks", None) is not None else {}))
            self._reply(ctx, req, task_id=tid)
        elif isinstance(req, CancelPPStageLoadRequest):
            self.engine.cancel_pp_stage_load(req.task_id, req.pp_rank, reason=req.reason)
        elif isinstance(req, WaitPPStageLoadRequest):
            pending.append((time.monotonic() + req.wait_timeout, req))
        else:
            raise ValueError(f"Unexpected stage request {type(req).__name__}")

    def _run(self):
        ctx = zmq.Context.instance()
        pending = []
        try:
            with ctx.socket(zmq.PULL) as pull:
                pull.linger = 0
                pull.bind(self.endpoint)
                self._ready.set_result(None)
                while not self._stop.is_set():
                    if pull.poll(5 if pending else 50):
                        req = pull.recv_pyobj()
                        try:
                            self._dispatch(ctx, req, pending)
                        except Exception as exc:
                            logger.exception("Embedded PP stage request failed")
                            if getattr(req, "reply_addr", None):
                                self._reply(ctx, req, error_msg=str(exc))
                    for entry in list(pending):
                        deadline, req = entry
                        try:
                            status = self.engine.wait(req.wait_task_ids, timeout=0, completely=True)
                            if (len(status) != len(req.wait_task_ids)
                                    or any(response.status.value not in
                                           ("success", "failed", "cancelled", "not_found")
                                           for response in status.values())) and time.monotonic() < deadline:
                                continue
                            self._reply(ctx, req, status=status)
                        except Exception as exc:
                            self._reply(ctx, req, error_msg=str(exc))
                        pending.remove(entry)
        except Exception as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
            else:
                logger.exception("Embedded PP relay stopped")
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.endpoint.removeprefix("ipc://"))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("Embedded PP relay did not stop")
