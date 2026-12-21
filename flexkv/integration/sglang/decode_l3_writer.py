"""Write sealed decode pages and optional snapshots without taking over the resident radix."""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import threading
import time
from array import array
from collections import Counter
from contextlib import nullcontext
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.external.mooncake_store_keys import PoolKind, build_key, build_keys_batch
from flexkv.external.mooncake_store_utils import (
    MooncakeStoreClient,
    close_client_bounded_metadata_rpc,
    run_client_bounded_metadata_rpc,
)
from .direct_l3_publisher import _DaemonProbeWorker
from .dsv41_decode_l3_common import (
    PAGE,
    STATE_ROWS,
    PageLayout,
    _draft_plan,
    full_cache_identity,
    _load_store_config_and_settings,
    _target_full_groups,
    cache_namespace,
    has_mm_features,
    is_multimodal_l3_compatible,
    join_namespace,
    namespace_hasher,
)

logger = logging.getLogger(__name__)
FULL_BATCH = 16
TAIL_PACK_MAX_FULL = FULL_BATCH + 1
STORE_BATCH = 16
DEFAULT_SWA_WINDOW = 128
BACKPRESSURE_WAIT_S = 5.0
DEFAULT_PROBE_TIMEOUT_S = 0.05
DEFAULT_FINISH_WAIT_S = 0.25
DEFAULT_BREAKER_THRESHOLD = 3
DEFAULT_BREAKER_COOLDOWN_S = 10.0
DEFAULT_PROBE_TIMEOUT_THRESHOLD = 3
DEFAULT_PROBE_COOLDOWN_S = 5.0
# Failed SDK unregistration leaves a raw pointer live for the process lifetime.
_retained_registrations: list[tuple[MooncakeStoreClient, torch.Tensor]] = []
# Undrained CUDA work can still reference both host and GPU staging.
_undrained_writers: set[DecodeL3Writer] = set()


def _parse_env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default
    return max(minimum, val)


def _parse_env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %.2f", name, raw, default)
        return default
    if not math.isfinite(val):
        logger.warning("Non-finite float for %s=%r; using default %.2f", name, raw, default)
        return default
    return max(minimum, val)


@dataclass(frozen=True)
class Tail:
    kind: PoolKind
    layout: PageLayout


@dataclass(frozen=True)
class WriterBinding:
    full: PageLayout
    tail: Tail | None
    namespace: str
    layout_version: str


@dataclass(frozen=True)
class WriterSettings:
    slots: int
    gpu_slots: int
    pages_per_step: int


@dataclass
class Prefix:
    namespace: list
    pages: int = 0
    probed: bool = False
    broken: bool = False
    probe: Future | None = None
    probe_deadline: float = 0.0
    probe_defers: int = 0
    prompt_seed_src: object = None
    prompt_seed_len: int = 0
    hasher: Hasher | None = None  # Only the FIFO store worker mutates the hasher.
    # Worker-owned receipt, distinct from the scheduler's capture cursor (pages).
    acked_page: int = 0
    acked_hash: np.ndarray | None = None


@dataclass
class _ChunkItem:
    prefix: Prefix
    tokens: array
    pages: int
    end_page: int
    full_off: int
    tail_off: int
    valid_off: int
    tail_valid_idx: int
    expected: list | None = None


@dataclass
class ChunkTransfer:
    slot: int
    items: list[_ChunkItem]
    enqueued: float


@dataclass
class _Receipt:
    item: _ChunkItem
    full_objs: list
    end_hash: np.ndarray | None
    tail_ptr: int | None
    enqueued: float
    tail_obj: tuple | None = None
    intact: bool = False


@dataclass
class _StagedCapture:
    prefix: Prefix
    rows: object
    tail_rows: object
    count: int
    tokens: array
    slot: int | None
    start: int = 0
    req: object = None
    req_finished: bool = False


def _plan_chunk(chunk: list[_StagedCapture], full_size: int, tail_size: int) -> tuple[list[_ChunkItem], int]:
    """Pack FULL rows first, then tails, in the same order as their validity bytes."""
    full_pages = sum(item.count for item in chunk)
    tail_off = full_pages * full_size
    page, tail_idx = 0, full_pages
    items = []
    for item in chunk:
        has_tail = item.tail_rows is not None
        items.append(_ChunkItem(
            prefix=item.prefix,
            tokens=item.tokens,
            pages=item.count,
            end_page=item.start + item.count,
            full_off=page * full_size,
            tail_off=tail_off if has_tail else -1,
            valid_off=page,
            tail_valid_idx=tail_idx if has_tail else -1,
        ))
        page += item.count
        if has_tail:
            tail_off += tail_size
            tail_idx += 1
    return items, tail_off


class _CaptureDrainError(RuntimeError):
    """GPU source pages may still be read by a failed snapshot."""


def _bounded_batch_exists(client, keys: list[str]) -> list[int]:
    runner = getattr(client, "run_bounded_metadata_rpc", None)
    if callable(runner):
        ok, statuses = runner(client.batch_exists_impl, keys)
        if not ok or statuses is None:
            raise TimeoutError("Mooncake batch_exists metadata RPC timed out or failed")
        return statuses
    return client.batch_exists_impl(keys)


def _probe_prompt(
    client, ids, namespace, stop_event, probe_slots, lane_owner, timeout_s,
):
    # This thread reads a stable prompt and never touches request/GPU state.
    try:
        if stop_event.is_set():
            return "error", 0, None
        ids = np.asarray(ids, dtype=np.int64)
        hasher = namespace_hasher(namespace)
        hashes = gen_hashes(ids, PAGE, hasher)
        keys = build_keys_batch(hashes, PoolKind.KV)
        ok, statuses = run_client_bounded_metadata_rpc(
            client, client.batch_exists_impl, keys,
            lane_owner=lane_owner, timeout_s=timeout_s,
        )
        if not ok or statuses is None:
            return "error", 0, None
        if len(statuses) != len(keys) or any(status not in (0, 1) for status in statuses):
            return "error", 0, None
        hit = next((i for i, status in enumerate(statuses) if status != 1), len(keys))
        if hit == 0:
            return "miss", 0, None
        if hit != len(hashes):
            hasher = namespace_hasher(namespace)
            gen_hashes(ids[: hit * PAGE], PAGE, hasher)
        return "hit", hit, hasher
    except Exception:
        logger.exception("Decode L3 prompt probe failed; backfilling from GPU")
        return "error", 0, None
    finally:
        probe_slots.release()


class DecodeL3Writer:
    supports_cache_namespace = True
    error: str | None = None
    strict: bool = False
    enabled: bool = True
    tail: Tail | None = None
    layout_version: str = ""
    backfill_prompt: bool = True
    sliding_window_size: int = DEFAULT_SWA_WINDOW
    pages_per_step: int = 0
    _step_active: bool = False
    block_on_backpressure: bool = False
    finish_wait_s: float = DEFAULT_FINISH_WAIT_S
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S
    max_retries: int = 3
    breaker_threshold: int = DEFAULT_BREAKER_THRESHOLD
    breaker_cooldown_s: float = DEFAULT_BREAKER_COOLDOWN_S
    _breaker_failures: int = 0
    _breaker_open_until: float = 0.0
    probe_timeout_threshold: int = DEFAULT_PROBE_TIMEOUT_THRESHOLD
    probe_cooldown_s: float = DEFAULT_PROBE_COOLDOWN_S
    _consecutive_probe_failures: int = 0
    _probe_cooldown_until: float = 0.0

    def _configure_dsv(self, scheduler, envs, resolved_dtype, settings):
        args = scheduler.server_args
        if (
            getattr(scheduler, "is_hybrid_ssm", False)
            or args.pp_size != 1
            or args.attn_cp_size != 1
            or not args.enable_dp_attention
            or args.tp_size != args.dp_size
        ):
            raise ValueError("Decode L3 needs PP1, CP1 and one attention owner per request")
        raw_window = getattr(scheduler, "sliding_window_size", None)
        self.sliding_window_size = int(raw_window) if raw_window and raw_window > 0 else DEFAULT_SWA_WINDOW
        target = scheduler.tp_worker.model_runner.token_to_kv_pool
        peer = settings.get("decode_l3_prefill_peer")

        # Release Prefill runs with `--enable-encoder-swa-bounded-replay`, which
        # drops SWA-only draft pools and uses versioned FULL keys.
        # Enable draft-cache SWA namespace/export only when
        # explicitly requested via env or a non-replay peer contract.
        peer_wants_swa = bool(peer and not peer.get("encoder_swa_replay", False) and "fingerprint" in peer)
        if envs.SGLANG_DSV41_DECODE_L3_EXPORT_SWA.get() or peer_wants_swa:
            if not scheduler.spec_algorithm.is_dspark() or scheduler.draft_worker is None:
                raise ValueError("Decode L3 SWA export requires DSpark draft worker")
            plan = _draft_plan(
                target,
                scheduler.draft_worker.primary_draft_kv_pool,
                args,
                peer,
                resolved_dtype,
            )
            self.cache_format_namespace = "sglang-draft-cache-v1:" + plan.fingerprint
            self.full_layout_fingerprint = plan.fingerprint
            self.full = PageLayout(plan.full_groups)
            self.tail = Tail(PoolKind.SWA, PageLayout(plan.swa_groups))
        else:
            expected_dtype = peer.get("resolved_kv_cache_dtype", "fp8_e4m3") if peer else "fp8_e4m3"
            if resolved_dtype != expected_dtype:
                raise ValueError(
                    f"P and D do not resolve to the same Flash KV precision: "
                    f"D={resolved_dtype}, expected={expected_dtype}"
                )
            full_groups = _target_full_groups(target)
            self.full_layout_fingerprint, self.cache_format_namespace = full_cache_identity(
                full_groups, resolved_dtype, args, target=target
            )
            if peer and "full_fingerprint" in peer and self.full_layout_fingerprint != peer["full_fingerprint"]:
                raise ValueError(
                    f"Physical FULL decode pages do not match the configured P "
                    f"full_fingerprint: {self.full_layout_fingerprint}"
                )
            self.full = PageLayout.full(full_groups)
            self.tail = None

        self.slots = envs.SGLANG_DSV41_DECODE_L3_SLOTS.get()
        requested_gpu_slots = envs.SGLANG_DSV41_DECODE_L3_GPU_STAGING_SLOTS.get()
        self.gpu_slots = max(1, min(self.slots, requested_gpu_slots))
        self.max_retries = max(0, envs.SGLANG_DSV41_DECODE_L3_MAX_RETRIES.get())
        self.probe_timeout_s = max(0, envs.SGLANG_DSV41_DECODE_L3_PROBE_TIMEOUT_MS.get()) / 1000.0
        self.finish_wait_s = max(0, envs.SGLANG_DSV41_DECODE_L3_FINISH_WAIT_MS.get()) / 1000.0
        self.backfill_prompt = envs.SGLANG_DSV41_DECODE_L3_BACKFILL_PROMPT.get()
        self.pages_per_step = max(0, envs.SGLANG_DSV41_DECODE_L3_PAGES_PER_STEP.get())
        self.audit = envs.SGLANG_DSV41_DECODE_L3_AUDIT_DIR.get()
        self.block_on_backpressure = bool(self.audit) or envs.SGLANG_DSV41_DECODE_L3_BLOCK_ON_BACKPRESSURE.get()

    def __init__(
        self, scheduler, envs, *,
        resolved_dtype=None, strip_thinking_cache=None, rank=0, ib_device=None, gpu_id=None,
    ):
        self._bind_scheduler(scheduler, strip_thinking_cache)
        store_cfg, settings = _load_store_config_and_settings(rank if gpu_id is None else gpu_id, ib_device)
        self._configure_dsv(scheduler, envs, resolved_dtype, settings)
        self._initialize(store_cfg, rank)

    @classmethod
    def from_binding(
        cls, scheduler, binding: WriterBinding, settings: WriterSettings, *,
        strip_thinking_cache=None, rank=0, ib_device=None, gpu_id=None, audit_dir=None,
        block_on_backpressure=False,
    ) -> DecodeL3Writer:
        """GLM V2: SGLang has verified the attention owner and the peer registration."""
        self = cls.__new__(cls)
        self._bind_scheduler(scheduler, strip_thinking_cache)
        full, tail = binding.full, binding.tail
        if (
            full is None or full.row_limits or full.ptrs.device != self.device
            or not isinstance(tail, Tail) or tail.kind is not PoolKind.MAMBA or tail.layout is None
            or len(tail.layout.row_limits) != STATE_ROWS or tail.layout.ptrs.device != self.device
            or not isinstance(binding.namespace, str) or not binding.namespace
            or not isinstance(binding.layout_version, str)
            or type(settings.slots) is not int or settings.slots < 1
            or type(settings.gpu_slots) is not int or type(settings.pages_per_step) is not int
        ):
            raise ValueError("Invalid bound FULL/STATE layouts or Decode L3 settings")
        self.full, self.tail = full, tail
        self.backfill_prompt = False
        self.cache_format_namespace = binding.namespace
        self.layout_version = binding.layout_version
        self.full_layout_fingerprint = None
        self.slots = settings.slots
        self.gpu_slots = max(1, min(self.slots, settings.gpu_slots))
        self.pages_per_step = max(0, settings.pages_per_step)
        self.audit = audit_dir
        self.block_on_backpressure = bool(audit_dir) or block_on_backpressure
        if gpu_id is None:
            gpu_id = self.device.index
        if ib_device is None:
            ib_device = getattr(scheduler.server_args, "disaggregation_ib_device", None)
        store_cfg, _ = _load_store_config_and_settings(rank if gpu_id is None else gpu_id, ib_device)
        self._initialize(store_cfg, rank)
        return self

    def _bind_scheduler(self, scheduler, strip_thinking_cache):
        if scheduler.disaggregation_mode.value not in ("decode", "null") or scheduler.page_size != PAGE:
            raise ValueError(f"Decode L3 requires decode mode and {PAGE}-token pages")
        if strip_thinking_cache is None:
            strip_thinking_cache = getattr(scheduler.server_args, "strip_thinking_cache", False)
        if strip_thinking_cache:
            raise ValueError("Decode L3 cannot export reasoning when strip_thinking_cache is enabled")
        self.table = scheduler.req_to_token_pool.req_to_token
        self.allocator = scheduler.token_to_kv_pool_allocator
        self.device = self.table.device
        self.forward = scheduler.forward_stream

    def _initialize(self, store_cfg, rank):
        # Allow a final cold-prompt batch plus one sealed decode page and one tail.
        tail_bytes = self.tail.layout.size if self.tail is not None else 0
        self.capacity = TAIL_PACK_MAX_FULL * self.full.size + tail_bytes
        if self.slots < 1:
            raise ValueError("Decode L3 needs at least one buffer slot")
        self.breaker_threshold = _parse_env_int(
            "FLEXKV_DECODE_L3_WRITER_BREAKER_THRESHOLD", DEFAULT_BREAKER_THRESHOLD, minimum=0
        )
        self.breaker_cooldown_s = _parse_env_float(
            "FLEXKV_DECODE_L3_WRITER_BREAKER_COOLDOWN_S", DEFAULT_BREAKER_COOLDOWN_S, minimum=0.0
        )
        self._breaker_failures = 0
        self._breaker_open_until = 0.0
        self.probe_timeout_threshold = DEFAULT_PROBE_TIMEOUT_THRESHOLD
        self.probe_cooldown_s = DEFAULT_PROBE_COOLDOWN_S
        self._consecutive_probe_failures = 0
        self._probe_cooldown_until = 0.0

        self.audit_remaining = 2 if self.audit else 0
        self.strict = bool(self.audit)
        if self.audit:
            audit_dir = Path(self.audit)
            audit_dir.mkdir(exist_ok=True, parents=True)
            self.audit = audit_dir / f"rank-{rank}.jsonl"

        self.gather_stream = torch.cuda.Stream(device=self.device)
        self.stream = torch.cuda.Stream(device=self.device)  # D2H DMA stream
        self._allocate_staging()
        self.free, self.pending = queue.Queue(), queue.Queue()
        for slot in range(self.slots):
            self.free.put(slot)
        self.stats = Counter(mm_requests_recorded=0)
        self.lock = threading.Lock()
        # Order capture submission and the close sentinel without blocking worker statistics.
        self._capture_lock = threading.RLock()
        self._client_lock = threading.Lock()
        self._teardown_lock = threading.Lock()
        self._teardown_claimed = False
        self._stop_event = threading.Event()
        self._closed = False
        self.error = None
        self.enabled = True
        self._step_active = False
        self._step_copy_done = None
        self._step_captures: list[_StagedCapture] = []

        # Prewarm Triton specializations before triton_load_watch marks serving started.
        self._prewarm_kernels()

        self.probe_client = None
        self._probe_rpc_lane = None
        self.probes = None
        self.probe_slots = None
        self.client = MooncakeStoreClient(store_cfg)
        try:
            self.client.register_buffer(self.host_storage)
            if self.backfill_prompt:
                # Use the same native store with a separate metadata lane from PUT.
                self._probe_rpc_lane = SimpleNamespace()
                self.probe_slots = threading.BoundedSemaphore(self.slots)
                self.probes = _DaemonProbeWorker(name="decode-l3-prefix", auto_start=False)
                self.probes.start()
            self.thread = threading.Thread(target=self._write, daemon=True, name="decode-flexkv-l3")
            self.thread.start()
            logger.info(
                "Decode L3 active: format=%s full_fp=%s tail_kind=%s backfill_prompt=%s full=%d tail=%d "
                "host_slots=%d gpu_slots=%d pinned_MiB=%.2f gpu_MiB=%.2f "
                "pages_per_step=%d (deferrable FULL only, 0=unlimited; finish exempt)",
                self.cache_format_namespace or "<raw-full-only>",
                self.full_layout_fingerprint,
                self.tail.kind.value if self.tail is not None else None,
                self.backfill_prompt,
                self.full.size,
                tail_bytes,
                self.slots,
                self.gpu_slots,
                self.host_storage.nbytes / 2**20,
                self.gpu_storage.nbytes / 2**20,
                self.pages_per_step,
            )
        except BaseException:
            self._closed = True
            self._stop_event.set()
            self.pending.put(None)
            try:
                if self.probes is not None:
                    self.probes.shutdown(wait=True)
            finally:
                self._teardown_client()
            raise

    def _allocate_staging(self):
        self.max_valid_flags = TAIL_PACK_MAX_FULL * 2
        # Reserve a validity byte per object before the payload. Align the
        # payload and each slot for the GPU gather and registered host reads.
        self.header_bytes = ((self.max_valid_flags + 255) // 256) * 256
        slot_bytes = ((self.header_bytes + self.capacity + 255) // 256) * 256
        self.host_storage = torch.empty((self.slots, slot_bytes), dtype=torch.uint8, pin_memory=True)
        self.gpu_storage = torch.empty((self.gpu_slots, slot_bytes), dtype=torch.uint8, device=self.device)
        # Prewarm can fail after enqueue, before the normal close path exists.
        self.gpu_storage.record_stream(self.gather_stream)
        self.gpu_storage.record_stream(self.stream)
        payload = slice(self.header_bytes, self.header_bytes + self.capacity)
        self.host = self.host_storage[:, payload]
        self.gpu = self.gpu_storage[:, payload]
        self.valid_pages = self.host_storage[:, : self.max_valid_flags]
        self.gpu_valid = self.gpu_storage[:, : self.max_valid_flags]
        # These borrowed views live as long as their registered staging buffers.
        self.gather_targets = tuple(zip(self.gpu.unbind(), self.gpu_valid.unbind(), strict=True))
        single_bytes = self.header_bytes + self.full.size
        self.single_gpu_copy = self.gpu_storage[:, :single_bytes].unbind()
        self.single_host_copy = self.host_storage[:, :single_bytes].unbind()
        self.gather_done = [torch.cuda.Event() for _ in range(self.gpu_slots)]
        self.gpu_d2h_done = [torch.cuda.Event() for _ in range(self.gpu_slots)]
        self.gpu_cursor = 0
        self.events = [torch.cuda.Event() for _ in range(self.slots)]

    def _prewarm_kernels(self):
        dummy_valid = self.gpu_valid[0, :1]
        # The binding stream builds the layout descriptors and staging storage.
        # Order their first use before switching to the dedicated gather stream.
        self.gather_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.gather_stream):
            dummy_row = torch.zeros(1, dtype=torch.int64, device=self.device)
            self.full.gather(dummy_row, self.gpu[0, : self.full.size], dummy_valid)
            if self.tail is not None:
                layout = self.tail.layout
                if layout.row_limits:
                    dummy_row = torch.zeros((1, len(layout.row_limits)), dtype=torch.int64, device=self.device)
                layout.gather(dummy_row, self.gpu[0, : layout.size], dummy_valid)
        self.gather_stream.synchronize()

    def _teardown_client(self):
        with self._teardown_lock:
            if self._teardown_claimed:
                return
            self._teardown_claimed = True
            try:
                if self.host_storage.data_ptr() in self.client._registered_buffers:
                    with self._client_lock:
                        self.client.unregister_buffer(self.host_storage)
            except BaseException:
                _retained_registrations.append((self.client, self.host_storage))
                logger.exception("Decode L3 buffer unregistration failed")
            finally:
                try:
                    self.client.shutdown_get_workers()
                except Exception:
                    logger.exception("Decode L3 GET worker shutdown failed")

    def close(self):
        with self.lock:
            already_closed = self._closed
            self._closed = True
            self.enabled = False
        if already_closed:
            # A previous close may have retained staging after a failed stream drain.
            if (
                self._stop_event.is_set()
                and (self.thread is None or not self.thread.is_alive())
                and not self._teardown_claimed
            ):
                self._finish_close()
            return
        try:
            with self._capture_lock:
                try:
                    self.finish_step()
                finally:
                    self._stop_event.set()
                    self.pending.put(None)
        finally:
            if self.probes is not None:
                self.probes.shutdown(wait=False, cancel_futures=True)
                lane_owner = getattr(self, "_probe_rpc_lane", None)
                if lane_owner is not None:
                    close_client_bounded_metadata_rpc(lane_owner)
            self.thread.join(timeout=10.0)
            timed_out = self.thread.is_alive()
            if not timed_out:
                self._finish_close()
            if self.strict and timed_out:
                raise RuntimeError("Decode L3 drain timed out with worker still active")
        if self.strict and self.error:
            raise RuntimeError(f"Decode L3 drain failed: {self.error}")

    def _finish_close(self):
        if self._teardown_claimed:
            return
        # A worker can exit concurrently with close() preparing the sentinel.
        # Fence the producer before draining GPU and unregistering host memory.
        with self._capture_lock:
            try:
                undrained = getattr(self, "_undrained_capture", None)
                if undrained is not None:
                    undrained[0].synchronize()
                    self._undrained_capture = None
                self.gather_stream.synchronize()
                self.stream.synchronize()
            except Exception:
                _undrained_writers.add(self)
                logger.exception("Decode L3 stream drain failed during close; staging retained")
                return
        _undrained_writers.discard(self)
        self._teardown_client()

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            breaker_rem = max(0.0, self._breaker_open_until - now) if self._breaker_open_until > 0.0 else 0.0
            probe_rem = max(0.0, self._probe_cooldown_until - now) if self._probe_cooldown_until > 0.0 else 0.0
            return dict(
                self.stats,
                error=self.error,
                enabled=self.enabled,
                breaker_open=breaker_rem > 0.0,
                breaker_cooldown_remaining_s=breaker_rem,
                probe_cooldown_remaining_s=probe_rem,
                export_swa=self.tail is not None and self.tail.kind == PoolKind.SWA,
                backfill_prompt=getattr(self, "backfill_prompt", True),
                pages_per_step=self.pages_per_step,
                buffer_bytes=self.host_storage.nbytes,
                gpu_buffer_bytes=self.gpu_storage.nbytes,
                buffer_slots=self.slots,
                gpu_buffer_slots=self.gpu_slots,
                namespace=self.cache_format_namespace,
                full_layout_fingerprint=getattr(self, "full_layout_fingerprint", None),
            )

    def _is_breaker_open(self) -> bool:
        open_until = self._breaker_open_until
        if open_until <= 0.0:
            return False
        if time.monotonic() < open_until:
            return True
        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                if self._breaker_open_until > 0.0 and time.monotonic() >= self._breaker_open_until:
                    self._breaker_open_until = 0.0
                    self._breaker_failures = 0
                    self.stats["breaker_recoveries"] += 1
        else:
            self._breaker_open_until = 0.0
            self._breaker_failures = 0
        return False

    def _record_breaker_success(self) -> None:
        if self._breaker_failures == 0 and self._breaker_open_until == 0.0:
            return
        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                self._breaker_failures = 0
                self._breaker_open_until = 0.0
        else:
            self._breaker_failures = 0
            self._breaker_open_until = 0.0

    def _record_breaker_failure(self, *, force_trip: bool = False, reason: str = "") -> bool:
        threshold = self.breaker_threshold
        if not force_trip and threshold <= 0:
            return False
        tripped = False
        cooldown = max(0.0, float(self.breaker_cooldown_s))
        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                self._breaker_failures += 1
                if force_trip or self._breaker_failures >= threshold:
                    if cooldown > 0.0:
                        self._breaker_open_until = max(self._breaker_open_until, time.monotonic() + cooldown)
                    self._breaker_failures = 0
                    self.stats["breaker_trips"] += 1
                    tripped = True
        else:
            self._breaker_failures += 1
            if force_trip or self._breaker_failures >= threshold:
                if cooldown > 0.0:
                    self._breaker_open_until = max(self._breaker_open_until, time.monotonic() + cooldown)
                self._breaker_failures = 0
                tripped = True
        if tripped:
            logger.warning(
                "Decode L3 writer circuit breaker tripped (cooldown=%.1fs%s)",
                cooldown,
                f", reason={reason}" if reason else "",
            )
        return tripped

    def _is_probe_cooldown_active(self) -> bool:
        until = self._probe_cooldown_until
        if until <= 0.0:
            return False
        if time.monotonic() < until:
            return True
        lock = getattr(self, "lock", None)
        if lock is not None:
            with lock:
                if self._probe_cooldown_until > 0.0 and time.monotonic() >= self._probe_cooldown_until:
                    self._probe_cooldown_until = 0.0
        else:
            self._probe_cooldown_until = 0.0
        return False

    @staticmethod
    def _seed_prompt_prefix(req, prefix: Prefix, prompt_pages: int) -> None:
        prompt_seed_len = prompt_pages * PAGE
        prompt_seed_src = req.origin_input_ids if prompt_seed_len else None
        if prompt_seed_len and getattr(req, "session", None) is not None:
            prompt_seed_src = prompt_seed_src[:prompt_seed_len]
        prefix.pages = prompt_pages
        prefix.probed = True
        prefix.probe = None
        prefix.prompt_seed_src = prompt_seed_src
        prefix.prompt_seed_len = prompt_seed_len

    def set_enabled(self, enabled: bool) -> bool:
        """Toggle capture at runtime; refuse re-enabling a faulted/closed writer."""
        desired = bool(enabled)
        with self.lock:
            if desired and (
                self.error is not None
                or getattr(self, "_closed", False)
                or (getattr(self, "thread", None) is not None and not self.thread.is_alive())
            ):
                self.enabled = False
                return False
            self.enabled = desired
            return True

    def _disable_on_error(self, message: str, exc: BaseException | None = None):
        if exc is not None:
            logger.exception("Disabling Decode L3 writer after error: %s", message)
        else:
            logger.error("Disabling Decode L3 writer after error: %s", message)
        with self.lock:
            if self.error is None:
                self.error = message
            self.stats["errors"] += 1
            self.enabled = False
        if getattr(self, "strict", False):
            if exc is not None:
                raise RuntimeError(f"Decode L3 write failed: {message}") from exc
            raise RuntimeError(f"Decode L3 write failed: {message}")

    def _flush_pending_step_captures(self) -> None:
        captures = getattr(self, "_step_captures", None)
        if not captures:
            return
        pending = captures
        self._step_captures = []
        self._step_bytes = 0
        self._step_flags = 0
        self._flush_staged_captures(pending, copy_done=getattr(self, "_step_copy_done", None))

    def _acquire_slot(
        self,
        *,
        allow_wait: bool = False,
        wait_budget_s: float | None = None,
    ) -> Optional[int]:
        if self.error:
            if getattr(self, "strict", False):
                raise RuntimeError(f"Decode L3 write failed: {self.error}")
            return None
        try:
            return self.free.get_nowait()
        except queue.Empty:
            pass

        should_block = allow_wait or getattr(self, "block_on_backpressure", False)
        if should_block:
            budget = BACKPRESSURE_WAIT_S if wait_budget_s is None else wait_budget_s
        elif wait_budget_s is not None and wait_budget_s > 0:
            budget = wait_budget_s
        else:
            return None

        started = time.monotonic()
        deadline = started + budget
        stop_event = getattr(self, "_stop_event", None)
        while time.monotonic() < deadline and (stop_event is None or not stop_event.is_set()):
            if self.error:
                if getattr(self, "strict", False):
                    raise RuntimeError(f"Decode L3 write failed: {self.error}")
                return None
            try:
                slot = self.free.get(timeout=min(0.02, max(0.001, deadline - time.monotonic())))
            except queue.Empty:
                continue
            with self.lock:
                self.stats["backpressure_events"] += 1
                self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
            return slot
        with self.lock:
            self.stats["backpressure_events"] += 1
            self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
        return None

    def _slot(self) -> int:
        """Acquire a host slot (blocking up to BACKPRESSURE_WAIT_S for legacy callers)."""
        slot = self._acquire_slot(allow_wait=True)
        if slot is None:
            raise RuntimeError("Decode L3 timed out waiting for a free buffer slot")
        return slot

    def _next_gpu_slot(self) -> int:
        gslot = self.gpu_cursor % self.gpu_slots
        self.gpu_cursor += 1
        return gslot

    _hasher = staticmethod(namespace_hasher)

    def _batch_exists(self, keys: list[str]) -> list[int]:
        # Metadata RPCs use no registered buffers and may overlap PUT and teardown.
        query_client = getattr(self, "probe_client", None) or self.client
        return _bounded_batch_exists(query_client, keys)

    def _batch_put(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        client_lock = getattr(self, "_client_lock", None)
        if client_lock is None:
            return self.client.batch_put(keys, ptrs, sizes)
        with client_lock:
            return self.client.batch_put(keys, ptrs, sizes)

    @staticmethod
    def _is_req_finished(req) -> bool:
        finished_fn = getattr(req, "finished", None)
        if callable(finished_fn):
            return bool(finished_fn())
        return getattr(req, "finished_reason", None) is not None

    def begin_step(self, copy_done=None) -> None:
        if self._step_captures:
            for stale in self._step_captures:
                stale.prefix.broken = True
                if stale.slot is not None:
                    self.free.put(stale.slot)
            self._step_captures.clear()
        self._step_bytes = 0
        self._step_flags = 0
        self._remaining_pages = self.pages_per_step
        self._step_active = True
        self._step_copy_done = copy_done

    def finish_step(self) -> None:
        with self._capture_lock:
            if not self._step_active or self._stop_event.is_set():
                return
            try:
                self._flush_pending_step_captures()
            finally:
                self._step_copy_done = None
                self._step_active = False

    def _submit_prompt_probe(self, req, prefix: Prefix, prompt_pages: int) -> bool:
        if (
            prompt_pages < 1
            or prefix.probed
            or prefix.probe is not None
            or getattr(self, "probes", None) is None
            or getattr(self, "probe_slots", None) is None
            or self._stop_event.is_set()
        ):
            return False
        if self._is_breaker_open():
            return False
        if self._is_probe_cooldown_active():
            lock = getattr(self, "lock", None)
            if lock is not None:
                with lock:
                    self.stats["probe_cooldown_skips"] += 1
            return False
        if not self.probe_slots.acquire(blocking=False):
            return False
        timeout_s = getattr(self, "probe_timeout_s", DEFAULT_PROBE_TIMEOUT_S)
        try:
            prefix.probe_deadline = time.monotonic() + timeout_s
            prefix.probe = self.probes.submit(
                _probe_prompt,
                getattr(self, "probe_client", None) or self.client,
                array("q", req.origin_input_ids[: prompt_pages * PAGE]),
                prefix.namespace,
                self._stop_event,
                self.probe_slots,
                getattr(self, "_probe_rpc_lane", None),
                timeout_s if timeout_s > 0 else DEFAULT_PROBE_TIMEOUT_S,
            )
            return True
        except Exception:
            self.probe_slots.release()
            if not self._stop_event.is_set():
                logger.exception("Failed to submit Decode L3 prompt probe")
            return False

    def _resolve_probe_if_ready(self, prefix: Prefix, *, req_finished: bool, crossed_prompt: bool) -> bool:
        """Consume completed probe or enforce bounded wait; returns True if ready to capture."""
        if prefix.probe is None:
            prefix.probed = True
            return True
        if prefix.probe.done():
            probe = prefix.probe
            prefix.probed = True
            prefix.probe = None
            try:
                status, prefix.pages, prefix.hasher = probe.result()
            except Exception:
                logger.exception("Decode L3 prompt probe result failed")
                status = "error"
            if status == "error":
                self._record_probe_failure("probe_errors")
            else:
                self._consecutive_probe_failures = 0
                if getattr(self, "lock", None) is not None:
                    with self.lock:
                        self.stats["prompt_pages_already_in_l3"] += prefix.pages
            return True
        if not crossed_prompt:
            return False
        now = time.monotonic()
        if (
            not req_finished
            and prefix.probe_defers < 1
            and (prefix.probe_deadline <= 0.0 or now < prefix.probe_deadline)
        ):
            prefix.probe_defers += 1
            if getattr(self, "lock", None) is not None:
                with self.lock:
                    self.stats["probe_defers"] += 1
            return False
        prefix.probed = True
        prefix.probe = None
        self._record_probe_failure("probe_timeouts")
        return True

    def _record_probe_failure(self, metric):
        self._consecutive_probe_failures += 1
        threshold = self.probe_timeout_threshold
        cooldown = self.probe_cooldown_s
        tripped = (
            threshold > 0
            and self._consecutive_probe_failures >= threshold
            and cooldown > 0.0
            and not self._is_probe_cooldown_active()
        )
        if tripped:
            self._probe_cooldown_until = time.monotonic() + cooldown
            logger.warning(
                "Decode L3 prompt probe had %d consecutive failures; entering %.1fs probe cooldown",
                self._consecutive_probe_failures,
                cooldown,
            )
        if getattr(self, "lock", None) is not None:
            with self.lock:
                self.stats[metric] += 1
                if tripped:
                    self.stats["probe_cooldown_trips"] += 1

    def _translate_pages_now(self, req_slot: int, start: int, end: int, swa: bool):
        """Translate virtual page slots to physical rows immediately before any KV release."""
        virtual = self.table[req_slot, start * PAGE : end * PAGE : PAGE].long()
        rows = self.allocator.translate_kv_indices_for_transfer(virtual) // PAGE
        tail = None
        if swa:
            last_page = virtual[max(0, len(virtual) - 1) :]
            tail = self.allocator.translate_swa_indices_for_transfer(last_page) // PAGE
        return rows, tail

    def _state_indices(self, state_rows, pages):
        """Reject malformed live IDs before padding only the missing window suffix."""
        count = min(pages, STATE_ROWS - 1)
        if (
            not isinstance(state_rows, (tuple, list)) or len(state_rows) != count + 1
            or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in state_rows)
            or any(not 0 < v < limit for v, limit in zip(state_rows, self.tail.layout.row_limits))
            or len(set(state_rows[1:])) != count
        ):
            raise ValueError("Invalid Mamba slot or draft page")
        rows = np.zeros((1, STATE_ROWS), dtype=np.int64)
        rows[0, : count + 1] = state_rows
        return rows

    def _emit_range(
        self,
        req,
        prefix: Prefix,
        prompt: int,
        target_end: int,
        *,
        allow_swa_at_end: bool,
        req_finished: bool,
        state_rows=None,
    ) -> None:
        export_swa = allow_swa_at_end and self.tail is not None and self.tail.kind == PoolKind.SWA
        swa_window = getattr(self, "sliding_window_size", DEFAULT_SWA_WINDOW)
        step_active = getattr(self, "_step_active", False)
        has_pool = hasattr(self, "free")
        finish_wait_s = getattr(self, "finish_wait_s", DEFAULT_FINISH_WAIT_S)
        allow_finish_wait = (
            req_finished and finish_wait_s > 0 and (getattr(self, "block_on_backpressure", False) or self.strict)
        )
        finish_deadline = time.monotonic() + finish_wait_s if allow_finish_wait else 0.0
        wrote_any = False

        # A final state may follow FULL already staged on this same FIFO.
        while prefix.pages < target_end or (prefix.pages == target_end and state_rows is not None):
            if prefix.broken:
                return
            start = prefix.pages
            remaining = target_end - start
            # Finished requests cannot retry. Live SWA tails also expire as
            # decode advances, so the budget only limits deferrable FULL work.
            budgeted = step_active and self.pages_per_step and not (req_finished or export_swa)
            if budgeted and self._remaining_pages == 0:
                with self.lock:
                    self.stats["capture_budget_deferred"] += 1
                return
            if has_pool and remaining <= TAIL_PACK_MAX_FULL and self.free.qsize() <= 1:
                end = target_end
            else:
                end = min(start + FULL_BATCH, target_end - int(export_swa and remaining > 1))
            if budgeted:
                end = min(end, start + self._remaining_pages)

            swa = export_swa and (end == target_end)
            if swa and end * PAGE - swa_window < req.kv.swa_evicted_seqlen:
                if self.strict:
                    raise RuntimeError("Decode L3 checkpoint missed the live SWA window")
                swa = False
                with self.lock:
                    self.stats["swa_window_missed"] += 1

            state = state_rows if end == target_end else None
            has_tail = swa or state is not None
            slot = None
            if has_pool:
                if step_active:
                    item_bytes = (end - start) * self.full.size + (self.tail.layout.size if has_tail else 0)
                    item_flags = end - start + int(has_tail)
                    if (
                        self._step_bytes + item_bytes > self.capacity
                        or self._step_flags + item_flags > self.max_valid_flags
                    ):
                        with self.lock:
                            self.stats["capture_capacity_splits"] += 1
                        self._flush_pending_step_captures()
                        if self.error is not None or prefix.broken:
                            return
                # The first item owns the slot until its entire chunk is published.
                if not step_active or not self._step_captures:
                    rem_wait = (
                        max(0.0, finish_deadline - time.monotonic())
                        if req_finished and wrote_any and finish_deadline > 0.0
                        else None
                    )
                    slot = self._acquire_slot(wait_budget_s=rem_wait)
                    if slot is None:
                        with self.lock:
                            key = "dropped_backpressure" if req_finished else "deferred_backpressure"
                            self.stats[key] += 1
                        return

            if start < end:
                lo, hi = start * PAGE, end * PAGE
                tokens = array("q", req.origin_input_ids[lo : min(hi, prompt)])
                tokens.extend(req.output_ids[max(0, lo - prompt) : max(0, hi - prompt)])
            else:
                tokens = array("q")

            if has_pool:
                try:
                    rows = tail_rows = None
                    if start < end:
                        rows, tail_rows = self._translate_pages_now(req.kv.req_pool_idx, start, end, swa)
                    if state is not None:
                        tail_rows = torch.from_numpy(state).to(self.device, non_blocking=True)
                except Exception as exc:
                    if slot is not None:
                        self.free.put(slot)
                    prefix.broken = True
                    logger.exception(
                        "Decode L3 page translation failed for req_pool_idx=%s; dropping request",
                        req.kv.req_pool_idx,
                    )
                    with self.lock:
                        self.stats["errors"] += 1
                        self.stats["translate_errors"] += 1
                    self._record_breaker_failure(reason=f"translate_pages: {exc}")
                    if getattr(self, "strict", False):
                        raise RuntimeError(f"Decode L3 write failed: {exc}") from exc
                    return
                staged = _StagedCapture(
                    prefix=prefix,
                    rows=rows,
                    tail_rows=tail_rows,
                    count=end - start,
                    tokens=tokens,
                    slot=slot,
                    start=start,
                    req=req,
                    req_finished=req_finished,
                )
                if step_active:
                    self._step_bytes += item_bytes
                    self._step_flags += item_flags
                    self._step_captures.append(staged)
                    if len(self._step_captures) >= STORE_BATCH:
                        self._flush_pending_step_captures()
                else:
                    self._flush_staged_captures([staged], copy_done=None)
            else:
                self._capture(prefix, req.kv.req_pool_idx, start, end, swa, tokens)

            if self.error is not None:
                return
            if budgeted:
                self._remaining_pages -= end - start
            prefix.pages = end
            wrote_any = True
            if end == target_end:
                return

    @staticmethod
    def _is_multimodal_compatible(req):
        if has_mm_features(req):
            return False
        mm = getattr(req, "multimodal_inputs", None)
        if mm is None:
            return True
        ids = getattr(req, "origin_input_ids", None)
        if ids is None:
            return False
        items = getattr(mm, "mm_items", None)
        if not isinstance(items, (list, tuple)):
            return False
        item_keys = []
        for item in items:
            offsets = getattr(item, "offsets", None)
            if not isinstance(offsets, (list, tuple)):
                return False
            item_keys.append(
                (
                    getattr(item, "pad_value", None),
                    tuple(tuple(span) if isinstance(span, list) else span for span in offsets),
                )
            )
        key = (id(ids), len(ids), id(mm), len(items), tuple(item_keys))
        cached = getattr(req, "_decode_l3_mm_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        ok = is_multimodal_l3_compatible(req)
        req._decode_l3_mm_cache = (key, ok)
        return ok

    def _recording_length(self, req, *, joint: bool) -> int | None:
        if self.error is not None:
            if self.strict:
                raise RuntimeError(f"Decode L3 write failed: {self.error}")
            return
        if not self.enabled:
            # Stop all new captures immediately when hot-disabled, and mark any
            # active request permanently off so re-enabling later cannot resume
            # across a gap in its page chain. Already-enqueued jobs still drain.
            req._decode_l3_recording = False
            req._decode_l3_next_len = 0
            return
        if self._breaker_open_until > 0.0 and self._is_breaker_open():
            # O(1) pause while write circuit breaker is open: avoid burning GPU
            # gather/D2H cycles and do NOT mark active requests permanently broken,
            # so they resume cleanly once cooldown elapses.
            lock = getattr(self, "lock", None)
            if lock is not None:
                with lock:
                    self.stats["breaker_skips"] += 1
            return

        # Fast path for the 255/256 decode steps that do not cross a page boundary.
        # Only a recording request without prompt backfill sets this boundary.
        next_len = getattr(req, "_decode_l3_next_len", 0)
        if not joint and next_len and len(req.origin_input_ids) + len(req.output_ids) < next_len:
            return
        recording = getattr(req, "_decode_l3_recording", None)
        if recording is None:
            recording = req._decode_l3_recording = True
        if not recording:
            return
        prefix = getattr(req, "_decode_l3_prefix", None)
        if prefix is not None and prefix.broken:
            req._decode_l3_recording = False
            return
        visible_output = len(req.output_ids) if req.finished_len is None else req.finished_len
        prompt = len(req.origin_input_ids)
        # The newest sampled ID has not been an input to either KV producer yet.
        return min(
            req.owned_kv_len(),
            prompt + visible_output,
            prompt + len(req.output_ids) - 1,
        )

    def _glm_checkpoint(self, req, prefix, length, end, namespace, state_rows, req_finished):
        # SGLang filters aborts and verifies ownership of the token and snapshot sources.
        if (
            req.kv.req_pool_idx is None or getattr(req, "is_retracted", False)
            or getattr(req, "retraction_count", 0) or getattr(req, "discard_output_reason", None) is not None
            or getattr(req, "skip_radix_cache_insert", False)
            or (namespace is not None and (
                not isinstance(namespace, (tuple, list)) or not all(isinstance(v, str) for v in namespace)
            ))
        ):
            req._decode_l3_recording = False
            return
        scope = join_namespace(self.cache_format_namespace, namespace)
        if prefix is not None and prefix.namespace != scope:
            req._decode_l3_recording = False
            return
        # Never truncate or move an external snapshot to a different page.
        if (
            not isinstance(end, (int, np.integer))
            or not len(req.origin_input_ids) < end <= length
            or int(end) % PAGE
        ):
            return
        complete = int(end) // PAGE
        if prefix is not None and prefix.pages > complete:
            return
        rows = None
        if req_finished and state_rows is not None:
            try:
                rows = self._state_indices(state_rows, complete)
            except ValueError:
                with self.lock:
                    self.stats["invalid_state_skips"] += 1
        return complete, scope, rows

    def _prepare_dsv(self, req, prefix, prompt, complete):
        prompt_pages = prompt // PAGE
        backfill_prompt = self.backfill_prompt
        if not backfill_prompt:
            next_page_base = max(prompt_pages, prefix.pages if prefix else 0)
            if complete <= next_page_base:
                req._decode_l3_next_len = (next_page_base + 1) * PAGE + 1
                return
        elif complete <= max(prompt_pages, prefix.pages if prefix else 0):
            if prefix is None and prompt_pages >= 1:
                pass
            elif (
                prefix is not None
                and hasattr(self, "free")
                and prefix.pages < prompt_pages
                and (prefix.probed or (prefix.probe is not None and prefix.probe.done()))
            ):
                # Progressive cold-prompt backfill while decode is still running
                # inside the first partial page, preventing a burst at boundary.
                pass
            else:
                return
        if (
            req.skip_radix_cache_insert
            or req.input_embeds is not None
            or not self._is_multimodal_compatible(req)
            or getattr(req, "positional_embed_overrides", None) is not None
            or req.beam_group is not None
            or req.kv_rotation_base
            or req.kv.req_pool_idx is None
        ):
            return
        if prefix is None:
            namespace = cache_namespace(self.cache_format_namespace, req.extra_key, req.cache_salt)
            if not backfill_prompt:
                # Prefill owns these pages. Seed their hash on the worker, with
                # an eager snapshot only for sessions that can edit the prompt.
                prefix = Prefix(namespace)
                self._seed_prompt_prefix(req, prefix, prompt_pages)
                req._decode_l3_prefix = prefix
            elif prompt_pages >= 1 and self._is_probe_cooldown_active():
                # During probe cooldown, skip probing and skip cold-prompt backfill
                # so network jitter cannot trigger full-prompt backfill PUT storms.
                prefix = Prefix(namespace)
                self._seed_prompt_prefix(req, prefix, prompt_pages)
                req._decode_l3_prefix = prefix
                lock = getattr(self, "lock", None)
                if lock is not None:
                    with lock:
                        self.stats["probe_cooldown_skips"] += 1
                        self.stats["probe_cooldown_backfill_skips"] += 1
            else:
                prefix = Prefix(
                    namespace,
                    probed=(prompt_pages == 0),
                )
                req._decode_l3_prefix = prefix
                if prompt_pages >= 1:
                    self._submit_prompt_probe(req, prefix, prompt_pages)
            if getattr(getattr(req, "multimodal_inputs", None), "mm_items", None):
                with self.lock:
                    self.stats["mm_requests_recorded"] += 1

        req_finished = self._is_req_finished(req)
        crossed_prompt = complete > prompt_pages
        if backfill_prompt and not self._resolve_probe_if_ready(
            prefix, req_finished=req_finished, crossed_prompt=crossed_prompt
        ):
            return
        if (
            backfill_prompt
            and prompt_pages >= 1
            and prefix.pages == 0
            and prefix.hasher is None
            and self._is_probe_cooldown_active()
        ):
            # Probe timeout tripped probe cooldown: skip full-prompt backfill PUT storm.
            self._seed_prompt_prefix(req, prefix, prompt_pages)
            lock = getattr(self, "lock", None)
            if lock is not None:
                with lock:
                    self.stats["probe_cooldown_backfill_skips"] += 1
            if not crossed_prompt:
                return

        if not crossed_prompt:
            # Opportunistically stream at most one FULL_BATCH of cold prompt gap
            # per decode step when plenty of host slots are free.
            if (
                hasattr(self, "free")
                and not req_finished
                and prefix.pages < prompt_pages
                and self.free.qsize() > max(1, getattr(self, "slots", 16) // 2)
            ):
                step_cap = min(prompt_pages, prefix.pages + FULL_BATCH)
                self._emit_range(
                    req,
                    prefix,
                    prompt,
                    step_cap,
                    allow_swa_at_end=False,
                    req_finished=False,
                )
            return
        return prefix, req_finished

    def checkpoint(
        self, req, *, end: int | None = None, state_rows: tuple[int, ...] | None = None,
        namespace: list[str] | None = None,
    ):
        """Capture sealed FULL pages; only a finishing GLM request may append STATE."""
        joint = self.tail is not None and self.tail.kind == PoolKind.MAMBA
        length = self._recording_length(req, joint=joint)
        if length is None:
            return
        prompt = len(req.origin_input_ids)
        prefix = getattr(req, "_decode_l3_prefix", None)
        if joint:
            req_finished = self._is_req_finished(req)
            checkpoint = self._glm_checkpoint(req, prefix, length, end, namespace, state_rows, req_finished)
            if checkpoint is None:
                return
            complete, scope, state_rows = checkpoint
            if prefix is None:
                prefix = req._decode_l3_prefix = Prefix(scope)
                self._seed_prompt_prefix(req, prefix, prompt // PAGE)
            if req_finished:
                # No second attempt after the scheduler may have released the sources.
                req._decode_l3_recording = False
        else:
            if end is not None or state_rows is not None or namespace is not None:
                raise ValueError("External checkpoints require a joint STATE layout")
            complete = length // PAGE
            prepared = self._prepare_dsv(req, prefix, prompt, complete)
            if prepared is None:
                return
            prefix, req_finished = prepared
        self._emit_range(
            req,
            prefix,
            prompt,
            complete,
            allow_swa_at_end=not joint,
            req_finished=req_finished,
            **({"state_rows": state_rows} if joint else {}),
        )
        if not self.backfill_prompt:
            req._decode_l3_next_len = (prefix.pages + 1) * PAGE + 1

    def _capture(self, prefix, req_slot, start, end, swa, tokens):
        slot = self._slot()
        rows, tail = self._translate_pages_now(req_slot, start, end, swa)
        self._flush_staged_captures(
            [
                _StagedCapture(
                    prefix=prefix,
                    rows=rows,
                    tail_rows=tail,
                    count=end - start,
                    tokens=tokens,
                    slot=slot,
                    start=start,
                )
            ],
            copy_done=None,
        )

    def _flush_staged_captures(self, captures: list[_StagedCapture], *, copy_done=None) -> None:
        with self._capture_lock:
            if self._stop_event.is_set() or self.error:
                self._mark_jobs_broken(captures)
                self.free.put(captures[0].slot)
                return
            try:
                self._execute_capture_chunk(captures, copy_done=copy_done)
            except Exception as exc:
                # A partial submission may have started DMA before recording
                # the receipt. Hold its slot and staging until close drains.
                self._mark_jobs_broken(captures)
                _undrained_writers.add(self)
                try:
                    self._disable_on_error(str(exc), exc)
                finally:
                    if isinstance(exc, _CaptureDrainError):
                        raise exc

    def _execute_capture_chunk(self, chunk: list[_StagedCapture], *, copy_done=None) -> None:
        gslot = self._next_gpu_slot()
        current = torch.cuda.current_stream(self.device)
        tail_size = self.tail.layout.size if self.tail is not None else 0
        chunk_items, total_bytes = _plan_chunk(chunk, self.full.size, tail_size)
        full_pages = chunk_items[-1].valid_off + chunk_items[-1].pages

        # Share ONE host slot for the entire coalesced chunk so N requests
        # crossing a boundary together consume 1 host slot and issue 1 contiguous
        # D2H DMA + 1 event record instead of N fragmented copies.
        shared_slot = chunk[0].slot

        # For a live FULL-only singleton, the producer has completed and the
        # scheduler must order future slot reuse after the snapshot anyway.
        # Enqueue it on the scheduler stream without two cross-stream fences.
        inline = (
            copy_done is not None
            and len(chunk) == 1
            and chunk[0].count == 1
            and chunk[0].tail_rows is None
            and not chunk[0].req_finished
        )
        capture_stream = current if inline else self.gather_stream
        capture_context = nullcontext() if inline else torch.cuda.stream(capture_stream)
        capture_started = False
        rows = tails = None
        try:
            with capture_context:
                if not inline:
                    capture_stream.wait_stream(current)
                if copy_done is None:
                    capture_stream.wait_stream(self.forward)
                capture_stream.wait_event(self.gpu_d2h_done[gslot])

                dst, gvalid = self.gather_targets[gslot]
                capture_started = True
                if len(chunk) == 1:
                    rows, tails = chunk[0].rows, chunk[0].tail_rows
                    tail_count = int(tails is not None)
                else:
                    if full_pages:
                        rows = torch.cat([item.rows for item in chunk if item.count], dim=0)
                    tail_rows = [item.tail_rows for item in chunk if item.tail_rows is not None]
                    tail_count = len(tail_rows)
                    if tail_rows:
                        tails = torch.cat(tail_rows, dim=0)
                if full_pages:
                    self.full.gather(rows, dst, gvalid[:full_pages])
                if tails is not None:
                    self.tail.layout.gather(
                        tails, dst[full_pages * self.full.size:], gvalid[full_pages : full_pages + tail_count]
                    )
                if self.audit_remaining:
                    for item, planned in zip(chunk, chunk_items, strict=True):
                        planned.expected = self.full.reference(item.rows) if item.count else []
                        if item.tail_rows is not None:
                            planned.expected.extend(self.tail.layout.reference(item.tail_rows))
                        self.audit_remaining -= 1
                        if not self.audit_remaining:
                            break

                # Every consumer enqueues its wait before this staging slot cycles.
                gathered = self.gather_done[gslot]
                gathered.record(capture_stream)

            # The inline snapshot already precedes subsequent scheduler-side slot
            # reuse. Always fence the forward stream against the gather event so
            # subsequent finish/retract/abort/SWA-overwrite paths can never recycle
            # or mutate source pages before the gather finishes.
            if not inline:
                current.wait_event(gathered)
            self.forward.wait_event(gathered)
            for item in chunk:
                if item.rows is not None:
                    item.rows.record_stream(capture_stream)
                if item.tail_rows is not None:
                    item.tail_rows.record_stream(capture_stream)

        except BaseException:
            if capture_started:
                # The failure can occur inside an enqueue, before the gather
                # event exists. Keep index storage live and drain the stream
                # that touched it before SGLang can recycle source KV pages.
                try:
                    if len(chunk) > 1:
                        for indices in (rows, tails):
                            if indices is not None:
                                indices.record_stream(capture_stream)
                    for item in chunk:
                        if item.rows is not None:
                            item.rows.record_stream(capture_stream)
                        if item.tail_rows is not None:
                            item.tail_rows.record_stream(capture_stream)
                except Exception:
                    logger.exception("Decode L3 could not record gather index storage")
                try:
                    capture_stream.synchronize()
                except Exception as drain_error:
                    self._undrained_capture = (capture_stream, chunk, rows, tails)
                    raise _CaptureDrainError(
                        "Decode L3 gather stream could not be drained; source KV pages are still owned"
                    ) from drain_error
            raise

        with torch.cuda.stream(self.stream):
            self.stream.wait_event(gathered)
            if total_bytes == self.full.size:
                src = self.single_gpu_copy[gslot]
                dst = self.single_host_copy[shared_slot]
            else:
                copy_bytes = self.header_bytes + total_bytes
                src = self.gpu_storage[gslot, :copy_bytes]
                dst = self.host_storage[shared_slot, :copy_bytes]
            dst.copy_(src, non_blocking=True)
            self.gpu_d2h_done[gslot].record(self.stream)
            self.events[shared_slot].record(self.stream)

        now = time.monotonic()
        with self.lock:
            self.stats["submitted"] += len(chunk_items)
            self.stats["pending"] += 1
            if len(chunk_items) > 1:
                self.stats["coalesced_capture_chunks"] += 1
            self.stats["high_water_slots"] = max(self.stats["high_water_slots"], self.stats["pending"])
        self.pending.put(ChunkTransfer(shared_slot, chunk_items, now))

    def _put(self, objects) -> set[str]:
        items = list(objects)
        if not items:
            return set()
        if self._is_breaker_open():
            lock = getattr(self, "lock", None)
            if lock is not None:
                with lock:
                    self.stats["dropped_objects"] += len(items)
                    self.stats["breaker_dropped_objects"] += len(items)
            return set()
        all_keys = {obj[0] for obj in items}
        pending = items
        max_retries = getattr(self, "max_retries", 3)
        stop_event = getattr(self, "_stop_event", None)
        delay = 0.05
        attempt = 0
        while pending:
            prev_len = len(pending)
            attempt_exc = None
            try:
                keys, ptrs, sizes = zip(*pending, strict=True)
                result = self._batch_put(list(keys), list(ptrs), list(sizes))
                pending = [obj for obj, ok in zip(pending, result, strict=True) if not ok]
            except Exception as exc:
                attempt_exc = exc
                logger.exception(
                    "Decode L3 batch_put failed (attempt %d/%d, %d objects)",
                    attempt + 1,
                    max_retries + 1,
                    len(pending),
                )
            if not pending:
                self._record_breaker_success()
                return all_keys
            counted_failure = False
            if attempt_exc is not None or len(pending) == prev_len:
                counted_failure = True
                reason = str(attempt_exc) if attempt_exc is not None else "batch_put_failed"
                if self._record_breaker_failure(reason=reason):
                    logger.warning(
                        "Dropping %d Decode L3 cache objects after write circuit breaker tripped",
                        len(pending),
                    )
                    with self.lock:
                        self.stats["dropped_objects"] += len(pending)
                    failed = {obj[0] for obj in pending}
                    return all_keys - failed
            if attempt >= max_retries or (stop_event is not None and stop_event.is_set()):
                if not counted_failure:
                    self._record_breaker_failure(reason="partial_batch_put_dropped")
                logger.warning(
                    "Dropping %d Decode L3 cache objects after %d failed attempts",
                    len(pending),
                    attempt + 1,
                )
                with self.lock:
                    self.stats["dropped_objects"] += len(pending)
                failed = {obj[0] for obj in pending}
                return all_keys - failed
            attempt += 1
            with self.lock:
                self.stats["retry_objects"] += len(pending)
            if stop_event is not None:
                if stop_event.wait(delay):
                    with self.lock:
                        self.stats["dropped_objects"] += len(pending)
                    failed = {obj[0] for obj in pending}
                    return all_keys - failed
            else:
                time.sleep(delay)
            delay = min(delay * 2, 2.0)
        return all_keys

    def _ensure_hasher(self, state: Prefix) -> Hasher:
        if state.hasher is None:
            state.hasher = self._hasher(state.namespace)
            if state.prompt_seed_src is not None and state.prompt_seed_len > 0:
                seed_arr = np.array(state.prompt_seed_src[: state.prompt_seed_len], dtype=np.int64, copy=True)
                state.prompt_seed_src = None
                state.prompt_seed_len = 0
                gen_hashes(seed_arr, PAGE, state.hasher)
        return state.hasher

    @staticmethod
    def _mark_jobs_broken(jobs) -> None:
        for job in jobs:
            if isinstance(job, ChunkTransfer):
                for item in job.items:
                    item.prefix.broken = True
            else:
                job.prefix.broken = True

    def _release_job_slots(self, slots_to_release: list[int]) -> None:
        if not slots_to_release:
            return
        with self.lock:
            self.stats["pending"] = max(0, self.stats["pending"] - len(slots_to_release))
        for slot in slots_to_release:
            self.free.put(slot)

    def _publish(self, jobs):
        slots_to_release = [job.slot for job in jobs]
        try:
            if self._is_breaker_open():
                self._mark_jobs_broken(jobs)
                with self.lock:
                    self.stats["breaker_dropped_batches"] += 1
                return

            full = {}
            receipts = []
            tail_size = self.tail.layout.size if self.tail is not None else 0
            joint = self.tail is not None and self.tail.kind == PoolKind.MAMBA
            for job in jobs:
                base = self.host[job.slot].data_ptr()
                valid_row = self.valid_pages[job.slot]
                for item in job.items:
                    state = item.prefix
                    if state.broken:
                        continue
                    pages_ok = not item.pages or bool(
                        valid_row[item.valid_off : item.valid_off + item.pages].all().item()
                    )
                    bad_tail = item.tail_valid_idx >= 0 and not valid_row[item.tail_valid_idx].item()
                    if not pages_ok or (bad_tail and not joint) or len(item.tokens) != item.pages * PAGE:
                        state.broken = True
                        logger.error(
                            "Skipping Decode L3 ChunkItem(slot=%d) with unbound or incomplete physical page",
                            job.slot,
                        )
                        with self.lock:
                            self.stats["invalid_page_skips"] += 1
                        if self.strict:
                            raise RuntimeError("Refusing to publish an unbound physical page")
                        continue
                    tail_ptr = None
                    if bad_tail:
                        # GLM STATE validity is independent of the sealed FULL rows.
                        with self.lock:
                            self.stats["invalid_state_skips"] += 1
                        if not item.pages:
                            continue
                    elif item.tail_off >= 0:
                        tail_ptr = base + item.tail_off
                    full_objs = []
                    end_hash = None
                    if item.pages:
                        hashes = gen_hashes(
                            np.frombuffer(item.tokens, dtype=np.int64), PAGE, self._ensure_hasher(state)
                        )
                        end_hash = hashes[-1]
                        for i, h in enumerate(hashes):
                            key = build_key(h, PoolKind.KV, layout_version=self.layout_version)
                            obj = (key, base + item.full_off + i * self.full.size, self.full.size)
                            full.setdefault(key, obj)
                            full_objs.append(obj)
                    receipts.append(_Receipt(item, full_objs, end_hash, tail_ptr, job.enqueued))

            if not receipts:
                return

            acked_full = self._put(full.values()) if full else set()
            if acked_full is None:
                acked_full = set(full)

            # Resolve in FIFO order, including FULL and a later STATE-only item
            # coalesced into this same Store batch. A capture cursor is not an ACK.
            eligible_tail = {}
            for receipt in receipts:
                item = receipt.item
                state = item.prefix
                if state.broken or any(obj[0] not in acked_full for obj in receipt.full_objs):
                    state.broken = True
                    continue
                receipt.intact = True
                if receipt.end_hash is not None:
                    state.acked_page = item.end_page
                    state.acked_hash = receipt.end_hash.copy()
                if (
                    receipt.tail_ptr is not None
                    and state.acked_page == item.end_page
                    and state.acked_hash is not None
                ):
                    key = build_key(state.acked_hash, self.tail.kind, layout_version=self.layout_version)
                    receipt.tail_obj = (key, receipt.tail_ptr, tail_size)
                    eligible_tail.setdefault(key, receipt.tail_obj)

            acked_tail = self._put(eligible_tail.values()) if eligible_tail else set()
            if acked_tail is None:
                acked_tail = set(eligible_tail)

            now = time.monotonic()
            total_full = 0
            total_tail = 0
            total_bytes = 0
            max_ack = 0.0
            for receipt in receipts:
                tail_obj = receipt.tail_obj
                acked_full_cnt = sum(1 for obj in receipt.full_objs if obj[0] in acked_full)
                acked_tail_cnt = int(tail_obj is not None and tail_obj[0] in acked_tail)
                total_full += acked_full_cnt
                total_tail += acked_tail_cnt
                total_bytes += acked_full_cnt * self.full.size + acked_tail_cnt * tail_size
                ack_ms = round(1000 * (now - receipt.enqueued), 2)
                if ack_ms > max_ack:
                    max_ack = ack_ms
                expected = receipt.item.expected
                if expected is not None and receipt.intact:
                    objects = receipt.full_objs
                    if tail_obj is not None:
                        objects = objects + [tail_obj]
                    elif receipt.item.tail_off >= 0:
                        expected = expected[:-1]  # Invalid or unmatched STATE was not published.
                    with self.audit.open("a") as f:
                        for (key, _, size), digest in zip(objects, expected, strict=True):
                            if key in acked_full or key in acked_tail:
                                print(
                                    json.dumps(dict(key=key, size=size, sha256=digest)),
                                    file=f,
                                )
            with self.lock:
                self.stats["full_pages"] += total_full
                self.stats["state_pages" if joint else "swa_pages"] += total_tail
                self.stats["ack_bytes"] += total_bytes
                self.stats["max_ack_ms"] = max(self.stats["max_ack_ms"], max_ack)
                self.stats["store_batches"] += 1
                self.stats["max_store_batch_jobs"] = max(self.stats["max_store_batch_jobs"], len(receipts))
        finally:
            self._release_job_slots(slots_to_release)

    def _write(self):
        unfenced_jobs = []
        try:
            torch.cuda.set_device(self.device)
            while True:
                first = self.pending.get()
                if first is None:
                    return
                jobs = [first]
                closing = False
                unfenced_jobs = jobs
                try:
                    # Coalesce receipts that arrive during the first D2H wait.
                    self.events[first.slot].synchronize()
                    for _ in range(STORE_BATCH - 1):
                        try:
                            job = self.pending.get_nowait()
                        except queue.Empty:
                            break
                        if job is None:
                            closing = True
                            break
                        jobs.append(job)
                    # All receipts were recorded in queue order on self.stream.
                    if len(jobs) > 1:
                        last_slot = jobs[len(jobs) - 1].slot
                        if not self.events[last_slot].query():
                            self.events[last_slot].synchronize()
                    unfenced_jobs = []
                    self._publish(jobs)
                except Exception as exc:
                    self._mark_jobs_broken(jobs)
                    if unfenced_jobs:
                        try:
                            self.stream.synchronize()
                        except Exception as drain_exc:
                            _undrained_writers.add(self)
                            raise RuntimeError(
                                f"Decode L3 D2H stream drain failed; staging retained: {drain_exc}"
                            ) from drain_exc
                        self._release_job_slots([job.slot for job in jobs])
                        unfenced_jobs = []
                    if self.strict:
                        raise
                    logger.exception(
                        "Transient Decode L3 writer batch error; tripping cooldown: %s",
                        exc,
                    )
                    with self.lock:
                        self.stats["errors"] += 1
                        self.stats["transient_write_errors"] += 1
                    self._record_breaker_failure(force_trip=True, reason=str(exc))
                if closing:
                    return
        except Exception as exc:
            logger.exception("Decode L3 worker stopped")
            with self.lock:
                self.error = str(exc)
                self.enabled = False
                self._stop_event.set()
            with self._capture_lock:
                while True:
                    try:
                        job = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    if job is not None:
                        unfenced_jobs.append(job)
                if unfenced_jobs:
                    # These receipts have no completion proof. Keep their
                    # slots unavailable until the writer and streams close.
                    self._mark_jobs_broken(unfenced_jobs)
                    _undrained_writers.add(self)
        finally:
            if self._closed:
                self._finish_close()
