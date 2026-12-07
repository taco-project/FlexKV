"""Lightweight direct-to-Mooncake L3 publisher and shared FULL-only cache contract.

Decouples storage protocol, host pinned ring-buffer management, incremental prefix
hashing, batch deduplication, and Mooncake Store I/O from SGLang's scheduler and
GPU gather path. Does not depend on FlexKVConnector's L2 tree, TaskRuntime, or
cross-rank collectives.
"""

from __future__ import annotations

from array import array
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from flexkv.common.block import _get_namespace_hash_key
from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.external.mooncake_store_keys import (
    PoolKind,
    build_key as build_mooncake_key,
)
from flexkv.external.mooncake_store_utils import (
    MooncakeStoreClient,
    MooncakeStoreConfig,
)
from flexkv.integration.sglang.draft_cache import (
    _extract_logical_pool_dtype,
    _group,
    _normalize_pool_dtype,
)

logger = logging.getLogger(__name__)

DEFAULT_PAGE_SIZE = 256
STORE_BATCH = 8
# Preserve the registered allocation and its SDK client if a caller drops a
# faulted publisher before DMA completion can be established. A successful
# retry of close() releases this process-lifetime reference.
_RETAINED_PUBLISHERS: set[DirectL3Publisher] = set()

FULL_CACHE_NAMESPACE_PREFIX = "sglang-full-cache-v1:"


def normalize_kv_dtype(dtype: Any) -> str | None:
    """Canonicalize torch.dtype or string KV cache dtypes; return None if unresolved.

    IEEE FP8 (``float8_e4m3fn`` / ``float8_e5m2``) and AMD CDNA3 FNUZ FP8
    (``float8_e4m3fnuz`` / ``float8_e5m2fnuz``) keep distinct canonical names
    because physical KV buffers are stored as raw ``uint8`` bytes with incompatible
    exponent bias / NaN encodings (e.g. ``0x38`` decodes to ``1.0`` vs ``0.5``).
    """
    return _normalize_pool_dtype(dtype)


def extract_pool_kv_dtype(target: Any) -> str | None:
    """Extract the concrete canonical KV dtype from a pool, its SWA pool, or split sub-pools."""
    return _extract_logical_pool_dtype(target)


def resolve_kv_cache_dtype(*candidates: Any) -> str | None:
    """Return the first concrete canonical KV cache dtype, skipping None/'auto'."""
    for candidate in candidates:
        norm = normalize_kv_dtype(candidate)
        if norm is not None:
            return norm
    return None


def pack_dsv4_indexer_full_pages(
    buffers: Sequence[torch.Tensor],
    *,
    full_page_size: int,
    compress_ratio: int,
    physical_page_size: int,
) -> tuple[list[torch.Tensor], int]:
    """View indexer rows so one GPU row corresponds to one FlexKV full page."""
    if compress_ratio < 1 or full_page_size % compress_ratio != 0:
        raise RuntimeError(
            f"FlexKV DSv4 indexer compress_ratio={compress_ratio} does not "
            f"divide page_size={full_page_size}"
        )
    slots_per_full_page = full_page_size // compress_ratio
    if physical_page_size < 1 or slots_per_full_page % physical_page_size != 0:
        raise RuntimeError(
            f"FlexKV DSv4 ratio-{compress_ratio} indexer page_size="
            f"{physical_page_size} does not tile a full page of "
            f"{slots_per_full_page} slots"
        )
    pages_per = slots_per_full_page // physical_page_size
    if pages_per <= 1:
        return list(buffers), slots_per_full_page
    packed: list[torch.Tensor] = []
    for buf in buffers:
        if buf.ndim != 2:
            raise RuntimeError(
                "FlexKV DSv4 indexer buffers must be 2D page rows, "
                f"got shape={tuple(buf.shape)}"
            )
        usable_rows = (buf.shape[0] // pages_per) * pages_per
        if usable_rows == 0:
            raise RuntimeError(
                "FlexKV DSv4 indexer is shorter than one full page: "
                f"rows={buf.shape[0]}, pages_per_full_page={pages_per}"
            )
        packed.append(
            buf[:usable_rows].reshape(
                usable_rows // pages_per, pages_per * buf.shape[1]
            )
        )
    return packed, slots_per_full_page


def build_dsv4_full_groups(
    target: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    allow_request_window: bool = False,
) -> list[dict[str, Any]]:
    """Build FlexKV FULL-only physical group descriptors for Flash-1017 split C1/C2 pools."""
    if (
        getattr(target, "_unified_kv", False)
        or (not allow_request_window and getattr(target, "request_window", None) is not None)
        or getattr(target, "page_size", None) != page_size
        or set(getattr(target, "kv_pools", {}) or ()) != {1, 2}
    ):
        raise ValueError("Direct L3 requires Flash-1017 split C1/C2 pools")
    groups: list[dict[str, Any]] = []
    for ratio in (1, 2):
        pool = target.kv_pools[ratio]
        groups.append(
            _group(
                f"c{ratio}",
                pool.kv_buffer,
                target.sources_by_ratio[ratio],
                pool.page_size,
                ratio,
            )
        )
    for ratio in (1, 2):
        indexer = target.index_pools[ratio]
        layers = target.sources_by_ratio[ratio]
        rows = indexer.contiguous_page_row_buffers()
        if not indexer.uses_aiter_fp4_layout or len(rows) != 2 * len(layers):
            raise ValueError("Expected AITER split FP4 indexer payload and scales")
        for suffix, buffers in (
            ("payload", rows[: len(layers)]),
            ("scale", rows[len(layers) :]),
        ):
            packed, subpage = pack_dsv4_indexer_full_pages(
                buffers,
                full_page_size=page_size,
                compress_ratio=ratio,
                physical_page_size=indexer.page_size,
            )
            groups.append(
                _group(f"c{ratio}_indexer_{suffix}", packed, layers, subpage, ratio)
            )
    return groups


def full_layout_fingerprint(
    full_groups: Sequence[dict[str, Any] | None],
    resolved_dtype: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    model_path: str | None = None,
    revision: str | None = None,
) -> str:
    """Compute a deterministic 16-hex digest covering model identity and physical FULL layout."""
    canon_dtype = resolve_kv_cache_dtype(resolved_dtype)
    if canon_dtype is None:
        raise ValueError(
            f"Concrete KV cache dtype required for FULL cache fingerprint, got {resolved_dtype!r}"
        )
    payload = {
        "page_size": int(page_size),
        "resolved_kv_cache_dtype": canon_dtype,
        "model_path": model_path,
        "revision": revision,
        "groups": [
            {
                "name": g["name"],
                "layer_ids": list(g["layer_ids"]),
                "sub_page_size": int(g["sub_page_size"]),
                "ratio": int(g["ratio"]),
                "bytes_per_token": int(g["bytes_per_token"]),
                "buffers": [
                    {
                        "row_shape": [int(d) for d in b.shape[1:]],
                        "dtype": str(b.dtype),
                    }
                    for b in g["buffers"]
                ],
            }
            for g in full_groups
            if g is not None
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def full_cache_format_namespace(fingerprint: str) -> str:
    return FULL_CACHE_NAMESPACE_PREFIX + fingerprint


def try_compute_full_cache_namespace(
    target: Any,
    resolved_dtype: Any,
    args: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    allow_request_window: bool = True,
) -> str | None:
    """Compute the shared versioned FULL-only namespace, or None if unsupported."""
    pool_dtype = extract_pool_kv_dtype(target)
    canon_dtype = resolve_kv_cache_dtype(resolved_dtype, pool_dtype)
    if canon_dtype in ("fp8_e4m3", "fp8_e5m2") and pool_dtype == f"{canon_dtype}fnuz":
        canon_dtype = pool_dtype
    if canon_dtype is None:
        logger.warning(
            "Skipping FULL-only DSv4 cache namespace: unresolved kv_cache_dtype=%r",
            resolved_dtype,
        )
        return None
    try:
        full_groups = build_dsv4_full_groups(
            target,
            page_size=page_size,
            allow_request_window=allow_request_window,
        )
        fp = full_layout_fingerprint(
            full_groups,
            canon_dtype,
            page_size=page_size,
            model_path=getattr(args, "model_path", None),
            revision=getattr(args, "revision", None),
        )
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    return full_cache_format_namespace(fp)


def load_mooncake_store_config_and_settings() -> tuple[MooncakeStoreConfig, dict]:
    """Load Mooncake Store client config from file or standard MOONCAKE_* env vars."""
    config_file = os.environ.get("FLEXKV_MOONCAKE_STORE_CONFIG_PATH")
    if config_file:
        settings = json.loads(Path(config_file).read_text())
        store_cfg = MooncakeStoreConfig.from_file(None, override_global_segment_size=0)
        return store_cfg, settings

    master = os.environ.get("MOONCAKE_MASTER", "").strip()
    if not master:
        raise ValueError(
            "Direct L3 requires either FLEXKV_MOONCAKE_STORE_CONFIG_PATH or MOONCAKE_MASTER"
        )
    master_host = master.rpartition(":")[0] if ":" in master else master
    metadata_server = os.environ.get(
        "MOONCAKE_TE_META_DATA_SERVER", f"http://{master_host}:8080/metadata"
    )
    protocol = os.environ.get("MOONCAKE_STORE_PROTOCOL", "rdma")
    device_name = (
        os.environ.get("MOONCAKE_DEVICE", "ionic_0") if protocol == "rdma" else ""
    )
    local_hostname = (
        os.environ.get("MOONCAKE_LOCAL_HOSTNAME")
        or os.environ.get("D_IP")
        or os.environ.get("SGLANG_HOST_IP")
        or master_host
    )
    metrics_port = int(os.environ.get("MOONCAKE_MASTER_METRICS_PORT", "9005"))
    store_cfg = MooncakeStoreConfig(
        master_addr=master,
        cluster_id=os.environ.get("MC_STORE_CLUSTER_ID", ""),
        metadata_server=metadata_server,
        protocol=protocol,
        device_name=device_name,
        local_hostname=local_hostname,
        global_segment_size=0,
        enable_ssd_offload=False,
        ssd_offload_path="",
        master_metrics_port=metrics_port,
    )
    return store_cfg, {}


@dataclass
class PrefixState:
    namespace: list[str]
    pages: int = 0
    probed: bool = False
    broken: bool = False
    probe: Future | None = None
    probe_deadline: float = 0.0
    probe_defers: int = 0
    prompt_seed_src: object = None
    prompt_seed_len: int = 0
    hasher: Hasher | None = None  # Only the FIFO store worker mutates the hasher.


@dataclass
class PublishedItem:
    prefix: PrefixState
    tokens: array
    pages: int
    swa: bool
    full_off: int
    swa_off: int
    valid_off: int
    swa_valid_idx: int
    expected: list[str] | None = None


@dataclass
class ChunkPublishJob:
    slot: int
    items: list[PublishedItem]
    enqueued: float


def _align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class _DaemonProbeWorker:
    """Single-daemon-thread executor without ThreadPoolExecutor's blocking atexit join."""

    def __init__(self, name: str = "decode-l3-prefix") -> None:
        self._queue: queue.Queue[
            tuple[Future, Callable[..., Any], tuple[Any, ...]] | None
        ] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        self._thread.start()

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            fut: Future = Future()
            self._queue.put((fut, fn, args))
            return fut

    def shutdown(self, wait: bool = False, cancel_futures: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not None:
                        item[0].cancel()
            self._queue.put(None)
        if wait and self._thread.ident is not None:
            self._thread.join()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fut, fn, args = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args))
            except Exception as exc:
                fut.set_exception(exc)


class DirectL3Publisher:
    """Host pinned ring-buffer + async Mooncake L3 publisher for packed KV pages.

    Framework adapters (such as SGLang's DecodeL3Writer) borrow a pinned host
    slot non-blockingly, D2H-copy packed GPU pages and per-page validity flags
    into ``host_storage[slot]``, record ``events[slot]`` on the DMA stream, and
    hand the slot off via ``submit_chunk``. The background writer thread waits
    on the D2H event, computes chained FlexKV block hashes, deduplicates and
    batches Mooncake PUTs, retries on transient errors, and returns the slot.
    """

    def __init__(
        self,
        *,
        store_cfg: MooncakeStoreConfig,
        device: torch.device,
        page_size: int = DEFAULT_PAGE_SIZE,
        full_page_bytes: int,
        swa_page_bytes: int = 0,
        capacity: int,
        slots: int = 16,
        max_valid_flags: int = 34,
        max_retries: int = 3,
        probe_timeout_s: float = 0.05,
        backfill_prompt: bool = False,
        block_on_backpressure: bool = False,
        strict: bool = False,
        audit_path: Path | None = None,
        store_batch: int = STORE_BATCH,
        close_timeout_s: float = 10.0,
        client_factory: Callable[..., Any] = MooncakeStoreClient,
        start_worker: bool = True,
    ):
        if slots < 1:
            raise ValueError("DirectL3Publisher needs at least one host buffer slot")
        self.device = device
        self.page_size = int(page_size)
        self.full_page_bytes = int(full_page_bytes)
        self.swa_page_bytes = int(swa_page_bytes)
        self.capacity = int(capacity)
        self.slots = int(slots)
        self.max_valid_flags = int(max_valid_flags)
        self.max_retries = max(0, int(max_retries))
        self.probe_timeout_s = max(0.0, float(probe_timeout_s))
        self.close_timeout_s = max(0.0, float(close_timeout_s))
        self.backfill_prompt = bool(backfill_prompt)
        self.block_on_backpressure = bool(block_on_backpressure)
        self.strict = bool(strict)
        self.audit = audit_path
        self.store_batch = max(1, int(store_batch))

        use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.header_bytes = _align_up(self.max_valid_flags, 256)
        self.slot_bytes = _align_up(self.header_bytes + self.capacity, 256)
        self.host_storage = torch.empty(
            (self.slots, self.slot_bytes), dtype=torch.uint8, pin_memory=use_cuda
        )
        payload = slice(self.header_bytes, self.header_bytes + self.capacity)
        self.host = self.host_storage[:, payload]
        self.valid_pages = self.host_storage[:, : self.max_valid_flags]
        self.events = (
            [torch.cuda.Event() for _ in range(self.slots)]
            if use_cuda
            else [None for _ in range(self.slots)]
        )

        self.free: queue.Queue[int] = queue.Queue()
        self.pending: queue.Queue[ChunkPublishJob | None] = queue.Queue()
        for slot in range(self.slots):
            self.free.put(slot)

        self.stats: Counter = Counter()
        self.lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._probe_client_lock = threading.Lock()
        self._main_teardown_lock = threading.Lock()
        self._producer_slots: set[int] = set()
        self._undrained_slots: dict[int, Any] = {}
        self._close_streams: dict[int, Any] = {}
        self._stop_event = threading.Event()
        self._closed = False
        self._buffer_registered = False
        self._main_client_torn_down = False
        self._probe_client_torn_down = False
        self._worker_exited = True
        self.error: str | None = None
        self.enabled = True
        self.client: Any = None
        self.probe_client: Any = None
        self.probes: _DaemonProbeWorker | None = None
        self.probe_slots: threading.BoundedSemaphore | None = None
        self.thread: threading.Thread | None = None

        try:
            self.client = client_factory(store_cfg)
            with self._client_lock:
                self.client.register_buffer(self.host_storage)
                self._buffer_registered = True

            if self.backfill_prompt:
                self.probe_client = client_factory(store_cfg, query_only=True)
                self.probes = _DaemonProbeWorker(name="decode-l3-prefix")
                self.probe_slots = threading.BoundedSemaphore(self.slots)

            if start_worker:
                worker = threading.Thread(
                    target=self._write_loop, daemon=True, name="decode-flexkv-l3"
                )
                with self.lock:
                    self._worker_exited = False
                try:
                    worker.start()
                except Exception:
                    with self.lock:
                        self._worker_exited = True
                    raise
                self.thread = worker
        except Exception:
            self.close()
            raise

    @staticmethod
    def make_hasher(namespace: list[str]) -> Hasher:
        hasher = Hasher()
        hasher.reset()
        ns_key = _get_namespace_hash_key(namespace)
        if ns_key is not None:
            hasher.update(ns_key)
        return hasher

    def _batch_put(self, keys, ptrs, sizes):
        lock = getattr(self, "_client_lock", None)
        if lock is None:
            return self.client.batch_put(keys, ptrs, sizes)
        with lock:
            return self.client.batch_put(keys, ptrs, sizes)

    def _batch_exists(self, keys: list[str]) -> list[int]:
        probe_client = getattr(self, "probe_client", None) or self.client
        lock = getattr(self, "_probe_client_lock", None) or getattr(
            self, "_client_lock", None
        )
        bounded_rpc = getattr(probe_client, "run_bounded_metadata_rpc", None)
        impl_fn = getattr(probe_client, "batch_exists_impl", None)

        def _call() -> list[int]:
            if callable(bounded_rpc) and callable(impl_fn):
                ok, raw = bounded_rpc(impl_fn, keys)
                if not ok or raw is None:
                    return [-1] * len(keys)
                return list(raw)
            fn = impl_fn or probe_client.batch_exists
            res = fn(keys)
            if isinstance(res, int):
                prefix = max(0, min(res, len(keys)))
                return [1] * prefix + [0] * (len(keys) - prefix)
            return list(res)

        try:
            if lock is None:
                return _call()
            with lock:
                return _call()
        finally:
            if getattr(self, "_closed", False) and getattr(self, "probe_client", None) is not None:
                self._teardown_probe_client(wait_lock=False)

    def try_borrow_slot(
        self,
        *,
        allow_wait: bool = False,
        wait_budget_s: float | None = None,
        block: bool | None = None,
        default_wait_s: float = 5.0,
    ) -> int | None:
        """Borrow a pinned host slot; returns None if closed, faulted, or exhausted."""
        if getattr(self, "_closed", False):
            return None
        if self.error:
            if self.strict:
                raise RuntimeError(f"Direct L3 write failed: {self.error}")
            return None
        try:
            slot = self.free.get_nowait()
            return self._claim_slot(slot)
        except queue.Empty:
            pass
        should_block = (
            allow_wait
            or (self.block_on_backpressure if block is None else bool(block))
        )
        if should_block:
            budget = default_wait_s if wait_budget_s is None else wait_budget_s
        elif wait_budget_s is not None and wait_budget_s > 0.0:
            budget = wait_budget_s
        else:
            return None
        if budget <= 0.0:
            return None

        started = time.monotonic()
        deadline = started + budget
        stop_event = getattr(self, "_stop_event", None)
        while time.monotonic() < deadline and (
            stop_event is None or not stop_event.is_set()
        ):
            if getattr(self, "_closed", False):
                return None
            if self.error:
                if self.strict:
                    raise RuntimeError(f"Direct L3 write failed: {self.error}")
                return None
            try:
                slot = self.free.get(
                    timeout=min(0.02, max(0.001, deadline - time.monotonic()))
                )
            except queue.Empty:
                continue
            with self.lock:
                self.stats["backpressure_events"] += 1
                self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
            return self._claim_slot(slot)
        with self.lock:
            self.stats["backpressure_events"] += 1
            self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
        return None

    def _claim_slot(self, slot: int) -> int | None:
        with self.lock:
            if self._closed or self.error:
                self.free.put(slot)
                if not self._closed and self.strict:
                    raise RuntimeError(f"Direct L3 write failed: {self.error}")
                return None
            self._producer_slots.add(slot)
            return slot

    def _validate_slot_index(self, slot: int) -> None:
        if isinstance(slot, bool) or not isinstance(slot, int) or not (0 <= slot < self.slots):
            raise ValueError(
                f"Invalid DirectL3Publisher slot={slot!r}; expected 0 <= slot < {self.slots}"
            )

    def return_slot(self, slot: int) -> None:
        self._validate_slot_index(slot)
        with self.lock:
            self._producer_slots.discard(slot)
            if self.free is not None:
                self.free.put(slot)
            closed = self._closed
        if closed:
            self._teardown_main_client()

    def drain_and_return_slot(self, slot: int, completion: Any) -> None:
        """Return an abandoned slot only after its last device write completes."""
        if completion is not None:
            try:
                completion.synchronize()
            except Exception:
                with self.lock:
                    self._undrained_slots[slot] = completion
                    self._producer_slots.discard(slot)
                    _RETAINED_PUBLISHERS.add(self)
                logger.exception("Quarantining Direct L3 slot %d after DMA sync failure", slot)
                return
        self.return_slot(slot)

    def submit_chunk(
        self,
        slot: int,
        items: list[PublishedItem],
        enqueued_at: float | None = None,
    ) -> bool:
        """Hand off ``slot`` to the background publisher.

        Always takes ownership. On rejection, drain the recorded producer
        event before recycling the slot; the producer must not return it again.
        """
        self._validate_slot_index(slot)
        now = time.monotonic() if enqueued_at is None else enqueued_at
        with self.lock:
            if not self._closed and self.error is None:
                self.stats["submitted"] += len(items)
                self.stats["pending"] += 1
                if len(items) > 1:
                    self.stats["coalesced_capture_chunks"] += 1
                self.stats["high_water_slots"] = max(
                    self.stats["high_water_slots"], self.stats["pending"]
                )
                self.pending.put(ChunkPublishJob(slot, items, now))
                self._producer_slots.discard(slot)
                return True
        for item in items:
            item.prefix.broken = True
        self.drain_and_return_slot(slot, self.events[slot])
        return False

    def start_prompt_probe(
        self,
        prefix: PrefixState,
        prompt_tokens: Sequence[int],
        prompt_pages: int,
    ) -> bool:
        """Schedule an async L3 existence probe for cold prompt pages."""
        if self.probes is None or self.probe_slots is None:
            prefix.probed = True
            return False
        if not self.probe_slots.acquire(blocking=False):
            with self.lock:
                self.stats["probe_skipped"] += 1
            return False
        tokens = array("q", prompt_tokens[: prompt_pages * self.page_size])
        try:
            fut = self.probes.submit(self._probe, prefix.namespace, tokens)
            fut.add_done_callback(lambda _: self.probe_slots.release())
        except Exception:
            self.probe_slots.release()
            prefix.probed = True
            return False
        prefix.probe = fut
        prefix.probe_deadline = time.monotonic() + self.probe_timeout_s
        return True

    def poll_prompt_probe(
        self,
        prefix: PrefixState,
        *,
        req_finished: bool,
        crossed_prompt: bool = True,
    ) -> bool:
        """Return True if ready to emit pages, False to defer one step while probing."""
        if prefix.probed:
            return True
        probe = prefix.probe
        if probe is None:
            if (
                not crossed_prompt
                and not req_finished
                and self.probes is not None
                and self.probe_slots is not None
            ):
                return False
            prefix.probed = True
            return True
        if probe.done():
            prefix.probed = True
            prefix.probe = None
            try:
                prefix.pages, prefix.hasher = probe.result()
                if prefix.hasher is not None:
                    prefix.prompt_seed_src = None
                    prefix.prompt_seed_len = 0
                with self.lock:
                    self.stats["prompt_pages_already_in_l3"] += prefix.pages
            except Exception:
                logger.exception(
                    "Decode L3 prompt probe failed; falling back to backfill"
                )
                with self.lock:
                    self.stats["probe_errors"] += 1
            return True
        if not crossed_prompt:
            return False
        if (
            not req_finished
            and prefix.probe_defers < 1
            and (prefix.probe_deadline <= 0.0 or time.monotonic() < prefix.probe_deadline)
        ):
            prefix.probe_defers += 1
            with self.lock:
                self.stats["probe_defers"] += 1
            return False
        prefix.probed = True
        prefix.probe = None
        with self.lock:
            self.stats["probe_timeouts"] += 1
        return True

    def _probe(self, namespace: list[str], tokens: array):
        if getattr(self, "_stop_event", None) is not None and self._stop_event.is_set():
            return 0, None
        ids = np.asarray(tokens, dtype=np.int64)
        hasher = self.make_hasher(namespace)
        hashes = gen_hashes(ids, self.page_size, hasher)
        keys = [build_mooncake_key(int(h), PoolKind.KV) for h in hashes]
        statuses = self._batch_exists(keys)
        if len(statuses) != len(keys):
            return 0, None
        existing = next(
            (i for i, status in enumerate(statuses) if status != 1), len(keys)
        )
        if existing == 0:
            return 0, None
        if existing < len(hashes):
            hasher = self.make_hasher(namespace)
            hasher.update(ids[: existing * self.page_size])
        return existing, hasher

    def _ensure_hasher(self, state: PrefixState) -> Hasher:
        if state.hasher is None:
            state.hasher = self.make_hasher(state.namespace)
            if state.prompt_seed_src is not None and state.prompt_seed_len > 0:
                src = state.prompt_seed_src
                if isinstance(src, array) and src.typecode == "q":
                    seed_arr = np.frombuffer(
                        src, dtype=np.int64, count=state.prompt_seed_len
                    )
                else:
                    seed_arr = np.asarray(src[: state.prompt_seed_len], dtype=np.int64)
                state.hasher.update(seed_arr)
                state.prompt_seed_src = None
                state.prompt_seed_len = 0
        return state.hasher

    def _put(self, objects: Sequence[tuple[str, int, int]]) -> set[str]:
        items = list(objects)
        if not items:
            return set()
        all_keys = {obj[0] for obj in items}
        pending = items
        delay = 0.05
        attempt = 0
        while pending:
            try:
                keys, ptrs, sizes = zip(*pending)
                result = self._batch_put(list(keys), list(ptrs), list(sizes))
                pending = [
                    obj for obj, ok in zip(pending, result, strict=True) if not ok
                ]
            except Exception:
                logger.exception(
                    "Direct L3 batch_put failed (attempt %d/%d, %d objects)",
                    attempt + 1,
                    self.max_retries + 1,
                    len(pending),
                )
            if not pending:
                return all_keys
            if attempt >= self.max_retries or self._stop_event.is_set():
                logger.warning(
                    "Dropping %d Direct L3 cache objects after %d failed attempts",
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
            if self._stop_event.wait(delay):
                with self.lock:
                    self.stats["dropped_objects"] += len(pending)
                failed = {obj[0] for obj in pending}
                return all_keys - failed
            delay = min(delay * 2, 2.0)
        return all_keys

    def _publish(self, jobs: list[ChunkPublishJob]) -> None:
        full: dict[str, tuple[str, int, int]] = {}
        swa: dict[str, tuple[str, int, int]] = {}
        receipts = []
        slots_to_release = [job.slot for job in jobs]
        swa_size = self.swa_page_bytes
        try:
            for job in jobs:
                self._validate_slot_index(job.slot)
                base = self.host[job.slot].data_ptr()
                valid_row = self.valid_pages[job.slot]
                for item in job.items:
                    state = item.prefix
                    if state.broken:
                        continue
                    try:
                        token_arr = np.frombuffer(item.tokens, dtype=np.int64)
                    except (TypeError, ValueError) as exc:
                        state.broken = True
                        msg = f"ChunkItem(slot={job.slot}) has invalid int64 token buffer"
                        logger.error("Skipping Direct L3 %s: %s", msg, exc)
                        with self.lock:
                            self.stats["invalid_page_skips"] += 1
                        if self.strict:
                            raise RuntimeError(msg) from exc
                        continue
                    expected_tokens = item.pages * self.page_size
                    has_swa = bool(item.swa and swa_size > 0)
                    swa_bounds_bad = (
                        (
                            item.swa_off < 0
                            or item.swa_off + swa_size > self.capacity
                            or not (0 <= item.swa_valid_idx < self.max_valid_flags)
                        )
                        if has_swa
                        else not (-1 <= item.swa_valid_idx < self.max_valid_flags)
                    )
                    if (
                        item.pages <= 0
                        or token_arr.size != expected_tokens
                        or item.valid_off < 0
                        or item.valid_off + item.pages > self.max_valid_flags
                        or item.full_off < 0
                        or item.full_off + item.pages * self.full_page_bytes > self.capacity
                        or swa_bounds_bad
                    ):
                        state.broken = True
                        msg = (
                            f"ChunkItem(slot={job.slot}) exceeds slot/valid-flag/token bounds: "
                            f"pages={item.pages}, tokens={token_arr.size} (expected {expected_tokens}), "
                            f"valid={item.valid_off}+{item.pages}/{self.max_valid_flags}, "
                            f"swa={item.swa}, swa_valid_idx={item.swa_valid_idx}, "
                            f"full_off={item.full_off}, swa_off={item.swa_off}, "
                            f"capacity={self.capacity}"
                        )
                        logger.error("Skipping Direct L3 %s", msg)
                        with self.lock:
                            self.stats["invalid_page_skips"] += 1
                        if self.strict:
                            raise RuntimeError(msg)
                        continue
                    pages_ok = bool(
                        valid_row[item.valid_off : item.valid_off + item.pages]
                        .all()
                        .item()
                    )
                    if pages_ok and item.swa_valid_idx >= 0:
                        pages_ok = bool(valid_row[item.swa_valid_idx].item())
                    if not pages_ok:
                        state.broken = True
                        logger.error(
                            "Skipping Direct L3 ChunkItem(slot=%d) with unbound physical page",
                            job.slot,
                        )
                        with self.lock:
                            self.stats["invalid_page_skips"] += 1
                        if self.strict:
                            raise RuntimeError(
                                "Refusing to publish an unbound physical page"
                            )
                        continue
                    hasher = self._ensure_hasher(state)
                    hashes = gen_hashes(
                        token_arr,
                        self.page_size,
                        hasher,
                    )
                    if len(hashes) != item.pages:
                        state.broken = True
                        msg = f"ChunkItem(slot={job.slot}) produced {len(hashes)} hashes for {item.pages} pages"
                        logger.error("Skipping Direct L3 %s", msg)
                        with self.lock:
                            self.stats["invalid_page_skips"] += 1
                        if self.strict:
                            raise RuntimeError(msg)
                        continue
                    full_objs = [
                        (
                            build_mooncake_key(int(h), PoolKind.KV),
                            base + item.full_off + i * self.full_page_bytes,
                            self.full_page_bytes,
                        )
                        for i, h in enumerate(hashes)
                    ]
                    for obj in full_objs:
                        full.setdefault(obj[0], obj)
                    swa_obj = None
                    if item.swa and item.swa_off >= 0 and swa_size > 0:
                        swa_obj = (
                            build_mooncake_key(int(hashes[len(hashes) - 1]), PoolKind.SWA),
                            base + item.swa_off,
                            swa_size,
                        )
                        swa.setdefault(swa_obj[0], swa_obj)
                    receipts.append((state, full_objs, swa_obj, item.expected, job.enqueued))

            if not receipts:
                return

            # Publish FULL pages before SWA so P never sees a dangling SWA entry.
            acked_full = self._put(list(full.values())) if full else set()
            if acked_full is None:
                acked_full = set(full)
            if full and len(acked_full) < len(full):
                for state, full_objs, _, _, _ in receipts:
                    if any(obj[0] not in acked_full for obj in full_objs):
                        state.broken = True
            swa_to_put: dict[str, tuple[str, int, int]] = {}
            for state, full_objs, swa_obj, _, _ in receipts:
                if (
                    swa_obj is not None
                    and not state.broken
                    and all(obj[0] in acked_full for obj in full_objs)
                ):
                    swa_to_put.setdefault(swa_obj[0], swa_obj)
            acked_swa = self._put(list(swa_to_put.values())) if swa_to_put else set()
            if acked_swa is None:
                acked_swa = set(swa_to_put)

            now = time.monotonic()
            total_full = 0
            total_swa = 0
            total_bytes = 0
            max_ack = 0.0
            for state, full_objs, swa_obj, expected, enqueued in receipts:
                acked_full_cnt = sum(1 for obj in full_objs if obj[0] in acked_full)
                acked_swa_cnt = (
                    1 if (swa_obj is not None and swa_obj[0] in acked_swa) else 0
                )
                objects = full_objs + ([swa_obj] if swa_obj is not None else [])
                intact = (
                    acked_full_cnt == len(full_objs)
                    and (swa_obj is None or acked_swa_cnt == 1)
                )
                acked_bytes = acked_full_cnt * self.full_page_bytes + (
                    acked_swa_cnt * swa_size if swa_obj is not None else 0
                )
                total_full += acked_full_cnt
                total_swa += acked_swa_cnt
                total_bytes += acked_bytes
                ack_ms = round(1000 * (now - enqueued), 2)
                if ack_ms > max_ack:
                    max_ack = ack_ms
                if expected is not None and intact and self.audit is not None:
                    with self.audit.open("a") as f:
                        for (key, _, size), digest in zip(objects, expected, strict=True):
                            if key in acked_full or key in acked_swa:
                                print(
                                    json.dumps(dict(key=key, size=size, sha256=digest)),
                                    file=f,
                                )
            with self.lock:
                self.stats["full_pages"] += total_full
                self.stats["swa_pages"] += total_swa
                self.stats["ack_bytes"] += total_bytes
                self.stats["max_ack_ms"] = max(self.stats["max_ack_ms"], max_ack)
                self.stats["store_batches"] += 1
                self.stats["max_store_batch_jobs"] = max(
                    self.stats["max_store_batch_jobs"], len(receipts)
                )
        finally:
            with self.lock:
                self._producer_slots.difference_update(slots_to_release)
                self.stats["pending"] = max(
                    0, self.stats["pending"] - len(slots_to_release)
                )
            if self.free is not None:
                for slot in slots_to_release:
                    if isinstance(slot, int) and not isinstance(slot, bool) and 0 <= slot < self.slots:
                        self.free.put(slot)

    def _write_loop(self) -> None:
        in_flight_jobs: list[ChunkPublishJob] = []
        try:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.set_device(self.device)
            while True:
                first = self.pending.get()
                if first is None:
                    return
                in_flight_jobs = [first]
                first_ev = self.events[first.slot]
                if first_ev is not None:
                    first_ev.synchronize()
                closing = False
                for _ in range(self.store_batch - 1):
                    try:
                        job = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    if job is None:
                        closing = True
                        break
                    in_flight_jobs.append(job)
                for idx in range(1, len(in_flight_jobs)):
                    ev = self.events[in_flight_jobs[idx].slot]
                    if ev is not None and not ev.query():
                        ev.synchronize()
                jobs_to_publish = in_flight_jobs
                in_flight_jobs = []
                self._publish(jobs_to_publish)
                if closing:
                    return
        except Exception as exc:
            logger.exception("Direct L3 publisher worker stopped")
            with self.lock:
                if self.error is None:
                    self.error = str(exc)
                self.enabled = False
            aborted = list(in_flight_jobs)
            in_flight_jobs = []
            while True:
                try:
                    job = self.pending.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    aborted.append(job)
            if aborted:
                for job in aborted:
                    for item in job.items:
                        item.prefix.broken = True
                    if isinstance(job.slot, int) and not isinstance(job.slot, bool) and 0 <= job.slot < self.slots:
                        self.drain_and_return_slot(job.slot, self.events[job.slot])
                with self.lock:
                    self.stats["pending"] = max(0, self.stats["pending"] - len(aborted))
        finally:
            with self.lock:
                self._worker_exited = True
                closed = self._closed
            if closed:
                self._teardown_main_client()

    def set_enabled(self, enabled: bool) -> bool:
        """Toggle publishing at runtime; refuse re-enabling a faulted/closed publisher."""
        desired = bool(enabled)
        with self.lock:
            if desired and (
                self.error is not None
                or self._closed
                or (self.thread is not None and not self.thread.is_alive())
            ):
                self.enabled = False
                return False
            self.enabled = desired
            return True

    def disable_on_error(self, message: str, exc: BaseException | None = None) -> None:
        if exc is not None:
            logger.exception("Decode L3 write failed; disabling publisher: %s", message)
        else:
            logger.error("Decode L3 write failed; disabling publisher: %s", message)
        with self.lock:
            if self.error is None:
                self.error = message
            self.enabled = False
            self.stats["errors"] += 1
        if self.strict:
            err_msg = (
                message
                if message.startswith("Decode L3")
                else f"Decode L3 write failed: {message}"
            )
            raise RuntimeError(err_msg) from exc

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(
                self.stats,
                error=self.error,
                enabled=self.enabled,
                backfill_prompt=self.backfill_prompt,
                buffer_bytes=self.host_storage.nbytes,
                buffer_slots=self.slots,
            )

    def _teardown_main_client(self) -> None:
        if self.client is None:
            return
        with self._main_teardown_lock:
            if self._main_client_torn_down:
                return
            with self.lock:
                if (
                    not getattr(self, "_worker_exited", True)
                    or self._producer_slots
                    or self._undrained_slots
                    or self._close_streams
                ):
                    return
            try:
                with self._client_lock:
                    if getattr(self, "_buffer_registered", False):
                        self.client.unregister_buffer(self.host_storage)
                        self._buffer_registered = False
                    if not getattr(self, "_main_workers_shutdown", False):
                        self.client.shutdown_get_workers()
                        self._main_workers_shutdown = True
                self._main_client_torn_down = True
                _RETAINED_PUBLISHERS.discard(self)
            except Exception:
                logger.exception("Direct L3 client teardown failed during close")

    def _teardown_probe_client(self, *, wait_lock: bool = True) -> None:
        if self.probe_client is None or self._probe_client_torn_down:
            return
        timeout = max(0.05, min(0.5, self.probe_timeout_s)) if wait_lock else 0.0
        acquired = (
            self._probe_client_lock.acquire(timeout=timeout)
            if wait_lock
            else self._probe_client_lock.acquire(blocking=False)
        )
        if not acquired:
            if wait_lock and not self._probe_client_torn_down:
                logger.warning(
                    "Skipping Direct L3 probe client teardown: "
                    "probe RPC still in flight after %.3fs",
                    timeout,
                )
            return
        try:
            if self._probe_client_torn_down:
                return
            shutdown_fn = getattr(self.probe_client, "shutdown_get_workers", None)
            if callable(shutdown_fn):
                shutdown_fn()
            self._probe_client_torn_down = True
        except Exception:
            logger.exception("Direct L3 probe client teardown failed during close")
        finally:
            self._probe_client_lock.release()

    def close(self, *, extra_streams: Sequence[Any] = ()) -> None:
        with self.lock:
            first_close = not self._closed
            if not self._main_client_torn_down:
                self._close_streams.update((id(s), s) for s in extra_streams)
                if self._producer_slots or self._close_streams:
                    _RETAINED_PUBLISHERS.add(self)
            self._closed = True
            self.enabled = False
            if first_close:
                self._stop_event.set()
                self.pending.put(None)
        if first_close and self.probes is not None:
            self.probes.shutdown(wait=False, cancel_futures=True)
        thread_alive = False
        try:
            if self.thread is not None and self.thread.ident is not None:
                if self.thread.is_alive():
                    self.thread.join(timeout=self.close_timeout_s)
                thread_alive = self.thread.is_alive()
            if self.strict and self.error:
                raise RuntimeError(f"Direct L3 drain failed: {self.error}")
            if self.strict and thread_alive:
                raise RuntimeError("Direct L3 drain timed out with worker still active")
        finally:
            with self.lock:
                streams = tuple(self._close_streams.values())
                slots = tuple(self._undrained_slots.items())
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception:
                    logger.exception("Direct L3 stream sync failed during close")
                else:
                    with self.lock:
                        self._close_streams.pop(id(stream), None)
            for slot, completion in slots:
                try:
                    completion.synchronize()
                except Exception:
                    logger.exception("Direct L3 slot %d remains quarantined", slot)
                else:
                    with self.lock:
                        if self._undrained_slots.pop(slot, None) is not None:
                            self.free.put(slot)
            thread_alive = (
                self.thread is not None
                and self.thread.ident is not None
                and self.thread.is_alive()
            )
            if not thread_alive:
                self._teardown_main_client()
            self._teardown_probe_client(wait_lock=True)
