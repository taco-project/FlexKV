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
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import torch

from flexkv.common.block import _get_namespace_hash_key
from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.external.mooncake_store_keys import (
    PoolKind,
    build_key as build_mooncake_key,
    build_keys_batch as build_mooncake_keys_batch,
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

_MOONCAKE_STORE_CLIENT_TYPE = MooncakeStoreClient
logger = logging.getLogger(__name__)

DEFAULT_PAGE_SIZE = 256
STORE_BATCH = 8
FULL_CACHE_NAMESPACE_PREFIX = "sglang-full-cache-v1:"
DEFAULT_BREAKER_THRESHOLD = 3
DEFAULT_BREAKER_COOLDOWN_S = 10.0
DEFAULT_PROBE_BREAKER_THRESHOLD = 3
DEFAULT_PROBE_COOLDOWN_S = 5.0
# A shared SDK may still reference the raw pointer after a publisher is dropped.
# Release the pin only after a successful unregister.
_failed_unregister_pins: dict[int, tuple[Any, torch.Tensor]] = {}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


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
    weights_digest_str: str | None = None,
) -> str:
    """Compute a deterministic 16-hex digest covering model identity and physical FULL layout."""
    canon_dtype = resolve_kv_cache_dtype(resolved_dtype)
    if canon_dtype is None:
        raise ValueError(
            f"Concrete KV cache dtype required for FULL cache fingerprint, got {resolved_dtype!r}"
        )
    from .dsv41_decode_l3_common import full_cache_identity

    return full_cache_identity(
        full_groups,
        canon_dtype,
        SimpleNamespace(model_path=model_path, revision=revision),
        page_size=page_size,
        weights_digest_str=weights_digest_str,
    )[0]


def full_cache_format_namespace(
    fingerprint: str, *, weights_digest_str: str | None = None
) -> str:
    namespace = FULL_CACHE_NAMESPACE_PREFIX + fingerprint
    if weights_digest_str is not None:
        namespace += ":weights:" + hashlib.sha256(weights_digest_str.encode()).hexdigest()
    return namespace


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
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    from .dsv41_decode_l3_common import full_cache_identity

    return full_cache_identity(full_groups, canon_dtype, args, target=target, page_size=page_size)[1]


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
    probe_prompt_pages: int = 0
    probe_prompt_tokens: array | None = None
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
    _slot_released: bool = False


def _align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


class _DaemonProbeWorker:
    """Single-daemon-thread executor without ThreadPoolExecutor's blocking atexit join."""

    def __init__(self, name: str = "decode-l3-prefix", *, auto_start: bool = True) -> None:
        self._queue: queue.Queue[
            tuple[Future, Callable[..., Any], tuple[Any, ...]] | None
        ] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self.drained = Future()
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        if auto_start:
            self._thread.start()

    def start(self) -> None:
        if self._thread.ident is None:
            self._thread.start()

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            fut: Future = Future()
            self._queue.put((fut, fn, args))
            return fut

    def shutdown(self, wait: bool = False, cancel_futures: bool = True) -> None:
        cancelled = []
        with self._lock:
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not None:
                        cancelled.append(item[0])
            if not self._closed or cancel_futures:
                self._queue.put(None)
            self._closed = True
        for future in cancelled:
            future.cancel()
        if wait and self._thread.ident is not None:
            self._thread.join()

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                fut, fn, args = item
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    result = fn(*args)
                except BaseException as exc:
                    fut.set_exception(exc)
                    if not isinstance(exc, Exception):
                        return
                else:
                    fut.set_result(result)
        finally:
            self.shutdown(wait=False, cancel_futures=True)
            if not self.drained.done():
                self.drained.set_result(None)


def _batch_exists(client, keys: list[str]) -> list[int] | None:
    if isinstance(client, _MOONCAKE_STORE_CLIENT_TYPE):
        return client.batch_exists_bounded(keys)
    runner = getattr(client, "run_bounded_metadata_rpc", None)
    fn = getattr(client, "batch_exists_impl", None)
    if fn is not None:
        if callable(runner):
            ok, statuses = runner(fn, keys)
            if not ok or statuses is None:
                raise TimeoutError("Mooncake batch_exists metadata RPC timed out or failed")
            return statuses
        return fn(keys)
    if callable(runner):
        ok, prefix = runner(client.batch_exists, keys)
        if not ok or prefix is None:
            raise TimeoutError("Mooncake batch_exists metadata RPC timed out or failed")
    else:
        prefix = client.batch_exists(keys)
    if isinstance(prefix, int):
        if not 0 <= prefix <= len(keys):
            raise ValueError("Mooncake batch_exists returned an invalid prefix length")
        return [1] * prefix + [0] * (len(keys) - prefix)
    return prefix


def _probe_prompt(
    client, namespace: list[str], tokens: array, page_size: int, stop_event: threading.Event
):
    if stop_event.is_set():
        return "error", 0, None
    ids = np.asarray(tokens, dtype=np.int64)
    hasher = DirectL3Publisher.make_hasher(namespace)
    hashes = gen_hashes(ids, page_size, hasher)
    keys = build_mooncake_keys_batch(hashes, PoolKind.KV)
    statuses = _batch_exists(client, keys)
    if (
        statuses is None
        or len(statuses) != len(keys)
        or any(status not in (0, 1) for status in statuses)
    ):
        return "error", 0, None
    existing = next(
        (i for i, status in enumerate(statuses) if status != 1), len(keys)
    )
    if existing == 0:
        return "miss", 0, None
    if existing < len(hashes):
        hasher = DirectL3Publisher.make_hasher(namespace)
        gen_hashes(ids[: existing * page_size], page_size, hasher)
    return "hit", existing, hasher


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
        breaker_threshold: int | None = None,
        breaker_cooldown_s: float | None = None,
        probe_breaker_threshold: int | None = None,
        probe_cooldown_s: float | None = None,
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
        self._close_cond = threading.Condition(self.lock)
        self._borrowed_slots: set[int] = set()
        self._close_streams: dict[Any, Any] = {}
        self._close_events: list[Any] = []
        self._slots_awaiting_close_fence: set[int] = set()
        self._resync_close_streams = False
        self._syncing_closes = 0
        self._failed_close_streams: list[Any] = []
        self._cleanup_in_progress = False
        self._cleanup_retry_requested = False
        self._unregister_started = False
        self._cleanup_on_writer_exit = False
        self._writer_exited = False
        self._cleanup_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._closed = False
        self._buffer_registered = False
        self._client_shutdown_requested = False
        self.error: str | None = None
        self.enabled = True
        self.breaker_threshold = max(
            0,
            _env_int("FLEXKV_DIRECT_L3_BREAKER_THRESHOLD", DEFAULT_BREAKER_THRESHOLD)
            if breaker_threshold is None
            else int(breaker_threshold),
        )
        self.breaker_cooldown_s = max(
            0.0,
            _env_float("FLEXKV_DIRECT_L3_BREAKER_COOLDOWN_S", DEFAULT_BREAKER_COOLDOWN_S)
            if breaker_cooldown_s is None
            else float(breaker_cooldown_s),
        )
        self.probe_breaker_threshold = max(
            0,
            _env_int(
                "FLEXKV_DIRECT_L3_PROBE_BREAKER_THRESHOLD",
                DEFAULT_PROBE_BREAKER_THRESHOLD,
            )
            if probe_breaker_threshold is None
            else int(probe_breaker_threshold),
        )
        self.probe_cooldown_s = max(
            0.0,
            _env_float("FLEXKV_DIRECT_L3_PROBE_COOLDOWN_S", DEFAULT_PROBE_COOLDOWN_S)
            if probe_cooldown_s is None
            else float(probe_cooldown_s),
        )
        self._consecutive_put_failures: int = 0
        self._breaker_open_until: float = 0.0
        self._consecutive_probe_failures: int = 0
        self._probe_cooldown_until: float = 0.0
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
                self.probes = _DaemonProbeWorker(name="decode-l3-prefix")
                self.probe_slots = threading.BoundedSemaphore(self.slots)

            if start_worker:
                worker = threading.Thread(
                    target=self._write_loop, daemon=True, name="decode-flexkv-l3"
                )
                worker.start()
                self.thread = worker
        except Exception:
            # No writes or probes have been submitted during construction.
            self._finish_close()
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

    def is_breaker_open(self) -> bool:
        """O(1) check for whether the write circuit breaker is currently open."""
        until = self._breaker_open_until
        if until <= 0.0:
            return False
        return time.monotonic() < until

    def is_probe_cooldown_active(self) -> bool:
        """O(1) check for whether prompt probe backfill backoff is active."""
        until = self._probe_cooldown_until
        if until <= 0.0:
            return False
        return time.monotonic() < until

    def _record_put_success(self) -> None:
        if self._consecutive_put_failures or self._breaker_open_until > 0.0:
            with self.lock:
                was_open = self._breaker_open_until > 0.0
                self._consecutive_put_failures = 0
                self._breaker_open_until = 0.0
                if was_open:
                    self.stats["breaker_recoveries"] += 1
                    logger.info(
                        "Direct L3 write circuit breaker recovered after successful PUT"
                    )

    def _record_put_failure(self, *, trip_immediately: bool = False) -> bool:
        threshold = self.breaker_threshold
        cooldown = self.breaker_cooldown_s
        if threshold <= 0 or cooldown <= 0.0:
            return False
        now = time.monotonic()
        with self.lock:
            self._consecutive_put_failures += 1
            if trip_immediately or self._consecutive_put_failures >= threshold:
                self._breaker_open_until = now + cooldown
                self.stats["breaker_trips"] += 1
                logger.warning(
                    "Direct L3 write circuit breaker opened for %.1fs "
                    "(consecutive_failures=%d, threshold=%d)",
                    cooldown,
                    self._consecutive_put_failures,
                    threshold,
                )
                return True
        return False

    def _record_probe_success(self) -> None:
        if self._consecutive_probe_failures or self._probe_cooldown_until > 0.0:
            with self.lock:
                self._consecutive_probe_failures = 0
                self._probe_cooldown_until = 0.0

    def _record_probe_failure(self) -> bool:
        threshold = self.probe_breaker_threshold
        cooldown = self.probe_cooldown_s
        if threshold <= 0 or cooldown <= 0.0:
            return False
        now = time.monotonic()
        with self.lock:
            self._consecutive_probe_failures += 1
            if self._consecutive_probe_failures >= threshold:
                self._probe_cooldown_until = now + cooldown
                self.stats["probe_cooldown_trips"] += 1
                logger.warning(
                    "Direct L3 prompt probe backoff opened for %.1fs "
                    "(consecutive_failures=%d, threshold=%d)",
                    cooldown,
                    self._consecutive_probe_failures,
                    threshold,
                )
                return True
        return False

    def _skip_prompt_backfill(
        self, prefix: PrefixState, prompt_pages: int, tokens: array | None
    ) -> None:
        """Skip prompt backfill cleanly while keeping decode-page hash chaining intact."""
        prefix.probed = True
        prefix.probe = None
        if prompt_pages > 0:
            if prompt_pages > prefix.pages:
                prefix.pages = prompt_pages
            if (
                prefix.hasher is None
                and prefix.prompt_seed_src is None
                and tokens is not None
            ):
                prefix.prompt_seed_src = tokens
                prefix.prompt_seed_len = prompt_pages * self.page_size
        prefix.probe_prompt_pages = 0
        prefix.probe_prompt_tokens = None

    def try_borrow_slot(
        self,
        *,
        allow_wait: bool = False,
        wait_budget_s: float | None = None,
        block: bool | None = None,
        default_wait_s: float = 5.0,
    ) -> int | None:
        """Borrow a pinned host slot; returns None if closed, faulted, breaker-open, or exhausted."""
        if getattr(self, "_closed", False):
            return None
        if self.error:
            if self.strict:
                raise RuntimeError(f"Direct L3 write failed: {self.error}")
            return None
        if self.is_breaker_open():
            with self.lock:
                self.stats["breaker_skips"] += 1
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
            if self.is_breaker_open():
                with self.lock:
                    self.stats["breaker_skips"] += 1
                return None
            try:
                slot = self.free.get(
                    timeout=min(0.02, max(0.001, deadline - time.monotonic()))
                )
            except queue.Empty:
                continue
            slot = self._claim_slot(slot)
            with self.lock:
                self.stats["backpressure_events"] += 1
                self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
            return slot
        with self.lock:
            self.stats["backpressure_events"] += 1
            self.stats["backpressure_ms"] += (time.monotonic() - started) * 1000
        return None

    def _claim_slot(self, slot: int) -> int | None:
        breaker_open = self.is_breaker_open()
        with self.lock:
            if not self._closed and not self.error and not breaker_open:
                self._borrowed_slots.add(slot)
                return slot
            self.free.put(slot)
            if not self._closed and not self.error and breaker_open:
                self.stats["breaker_skips"] += 1
                return None
            if not self._closed and self.strict:
                raise RuntimeError(f"Direct L3 write failed: {self.error}")
            return None

    def _validate_slot_index(self, slot: int) -> None:
        if isinstance(slot, bool) or not isinstance(slot, int) or not (0 <= slot < self.slots):
            raise ValueError(
                f"Invalid DirectL3Publisher slot={slot!r}; expected 0 <= slot < {self.slots}"
            )

    def return_slot(self, slot: int) -> None:
        """Return a slot without handing off a copy to the writer."""
        self._validate_slot_index(slot)
        with self.lock:
            self._borrowed_slots.discard(slot)
            self.free.put(slot)
            retry_close = self._closed and not self._borrowed_slots
        if retry_close:
            self._schedule_close_cleanup()

    def submit_chunk(
        self,
        slot: int,
        items: list[PublishedItem],
        enqueued_at: float | None = None,
    ) -> bool:
        """Hand off ``slot`` to the background publisher.

        Always takes ownership of ``slot``. A rejected submission breaks
        the affected prefixes and returns ``False``. The publisher still
        owns any outstanding copy (callers must not call ``return_slot``).
        """
        self._validate_slot_index(slot)
        now = time.monotonic() if enqueued_at is None else enqueued_at
        with self.lock:
            borrowed = slot in self._borrowed_slots
            self._borrowed_slots.discard(slot)
            if self._closed or self.error is not None:
                for item in items:
                    item.prefix.broken = True
                event = self.events[slot]
                if borrowed and event is not None:
                    # The producer recorded this event before handing us the slot.
                    self._close_events.append(event)
                    self._slots_awaiting_close_fence.add(slot)
                elif self.free is not None:
                    self.free.put(slot)
                retry_close = self._closed and not self._borrowed_slots
            elif self.is_breaker_open():
                for item in items:
                    item.prefix.broken = True
                if self.events[slot] is None:
                    self.free.put(slot)
                else:
                    # Keep the slot on the writer until the recorded D2H fence
                    # completes, even if cooldown expires before it runs.
                    self.stats["pending"] += 1
                    self.pending.put(ChunkPublishJob(slot, [], now))
                self.stats["breaker_skips"] += 1
                retry_close = False
            else:
                self.stats["submitted"] += len(items)
                self.stats["pending"] += 1
                if len(items) > 1:
                    self.stats["coalesced_capture_chunks"] += 1
                self.stats["high_water_slots"] = max(
                    self.stats["high_water_slots"], self.stats["pending"]
                )
                self.pending.put(ChunkPublishJob(slot, items, now))
                return True
        if retry_close:
            self._schedule_close_cleanup()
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
        if self.is_probe_cooldown_active() or self.is_breaker_open():
            tokens = (
                array("q", prompt_tokens[: prompt_pages * self.page_size])
                if prompt_pages > 0
                else None
            )
            self._skip_prompt_backfill(prefix, int(prompt_pages), tokens)
            with self.lock:
                self.stats["probe_skipped"] += 1
                self.stats["probe_cooldown_skips"] += 1
            return False
        if not self.probe_slots.acquire(blocking=False):
            with self.lock:
                self.stats["probe_skipped"] += 1
            return False
        tokens = array("q", prompt_tokens[: prompt_pages * self.page_size])
        try:
            fut = self.probes.submit(
                _probe_prompt, self.client, prefix.namespace, tokens, self.page_size, self._stop_event
            )
            fut.add_done_callback(lambda _, slots=self.probe_slots: slots.release())
        except Exception:
            self.probe_slots.release()
            prefix.probed = True
            return False
        prefix.probe = fut
        prefix.probe_deadline = time.monotonic() + self.probe_timeout_s
        prefix.probe_prompt_pages = int(prompt_pages)
        prefix.probe_prompt_tokens = tokens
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
            prompt_pages = prefix.probe_prompt_pages
            prompt_tokens = prefix.probe_prompt_tokens
            prefix.probe_prompt_pages = 0
            prefix.probe_prompt_tokens = None
            try:
                status, prefix.pages, prefix.hasher = probe.result()
                if status == "error":
                    raise RuntimeError("Mooncake returned invalid existence probe results")
                self._record_probe_success()
                with self.lock:
                    self.stats["prompt_pages_already_in_l3"] += prefix.pages
            except Exception:
                logger.exception(
                    "Decode L3 prompt probe failed; falling back to backfill"
                )
                with self.lock:
                    self.stats["probe_errors"] += 1
                if self._record_probe_failure() or self.is_probe_cooldown_active():
                    self._skip_prompt_backfill(prefix, prompt_pages, prompt_tokens)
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
        prompt_pages = prefix.probe_prompt_pages
        prompt_tokens = prefix.probe_prompt_tokens
        prefix.probed = True
        prefix.probe = None
        prefix.probe_prompt_pages = 0
        prefix.probe_prompt_tokens = None
        with self.lock:
            self.stats["probe_timeouts"] += 1
        if self._record_probe_failure() or self.is_probe_cooldown_active():
            self._skip_prompt_backfill(prefix, prompt_pages, prompt_tokens)
        return True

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
                gen_hashes(seed_arr, self.page_size, state.hasher)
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
            if self.is_breaker_open():
                for job in jobs:
                    for item in job.items:
                        item.prefix.broken = True
                with self.lock:
                    self.stats["breaker_skips"] += sum(bool(job.items) for job in jobs)
                return
            for job in jobs:
                if not job.items:
                    continue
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
                            build_mooncake_key(h, PoolKind.KV),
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
                            build_mooncake_key(hashes[len(hashes) - 1], PoolKind.SWA),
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

            attempted_full = len(full)
            attempted_swa = len(swa_to_put)
            if attempted_full > 0 or attempted_swa > 0:
                if len(acked_full) < attempted_full or len(acked_swa) < attempted_swa:
                    self._record_put_failure()
                else:
                    self._record_put_success()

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
            for job in jobs:
                job._slot_released = True
            with self.lock:
                self._borrowed_slots.difference_update(slots_to_release)
                self.stats["pending"] = max(
                    0, self.stats["pending"] - len(slots_to_release)
                )
            if self.free is not None:
                for slot in slots_to_release:
                    if isinstance(slot, int) and not isinstance(slot, bool) and 0 <= slot < self.slots:
                        self.free.put(slot)

    def _release_unreturned_jobs(self, jobs: list[ChunkPublishJob]) -> None:
        unreleased = [job for job in jobs if not getattr(job, "_slot_released", False)]
        if not unreleased:
            return
        slots_to_release = [job.slot for job in unreleased]
        for job in unreleased:
            job._slot_released = True
        with self.lock:
            self._borrowed_slots.difference_update(slots_to_release)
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
                try:
                    self._publish(jobs_to_publish)
                except Exception:
                    if self.strict or self._closed or self._stop_event.is_set():
                        raise
                    logger.exception(
                        "Direct L3 publish batch failed (recoverable); "
                        "tripping write breaker cooldown and keeping worker alive"
                    )
                    for job in jobs_to_publish:
                        for item in job.items:
                            item.prefix.broken = True
                    self._release_unreturned_jobs(jobs_to_publish)
                    with self.lock:
                        self.stats["errors"] += 1
                        self.stats["recoverable_worker_errors"] += 1
                    self._record_put_failure(trip_immediately=True)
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
                    if 0 <= job.slot < len(self.events):
                        ev = self.events[job.slot]
                        if ev is not None:
                            try:
                                ev.synchronize()
                            except Exception:
                                with self.lock:
                                    self._failed_close_streams.append(ev)
                                    self._slots_awaiting_close_fence.add(job.slot)
                                continue
                        if self.free is not None:
                            self.free.put(job.slot)
                with self.lock:
                    self.stats["pending"] = max(0, self.stats["pending"] - len(aborted))

        finally:
            with self.lock:
                self._writer_exited = True
                cleanup = self._cleanup_on_writer_exit
            if cleanup:
                self._finish_close()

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
        breaker_open = self.is_breaker_open()
        probe_cooldown = self.is_probe_cooldown_active()
        with self.lock:
            return dict(
                self.stats,
                error=self.error,
                enabled=self.enabled,
                backfill_prompt=self.backfill_prompt,
                buffer_bytes=self.host_storage.nbytes,
                buffer_slots=self.slots,
                breaker_open=breaker_open,
                consecutive_put_failures=self._consecutive_put_failures,
                probe_cooldown_active=probe_cooldown,
                consecutive_probe_failures=self._consecutive_probe_failures,
            )

    def _finish_close(self) -> None:
        # The writer owns the registered buffer until its last batch_put returns.
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join()
        while True:
            try:
                with self._close_cond:
                    self._cleanup_retry_requested = False
                    ready = (
                        self._buffer_registered
                        and not self._borrowed_slots
                        and self._syncing_closes == 0
                        and not self._failed_close_streams
                    )
                    fences = []
                    if ready:
                        fences, self._close_events = self._close_events, []
                        if self._resync_close_streams:
                            fences.extend(self._close_streams.values())
                            self._resync_close_streams = False
                        if fences:
                            self._syncing_closes += 1
                    unregister = ready and not fences
                    if unregister:
                        if self.free is not None:
                            for slot in self._slots_awaiting_close_fence:
                                self.free.put(slot)
                        self._slots_awaiting_close_fence.clear()
                        self._unregister_started = True
                if fences:
                    self._sync_close_streams(fences)
                    continue
                if unregister:
                    with self._client_lock:
                        self.client.unregister_buffer(self.host_storage)
                    with self._close_cond:
                        self._buffer_registered = False
                    _failed_unregister_pins.pop(id(self.host_storage), None)
            except Exception:
                with self._close_cond:
                    self._unregister_started = False
                logger.exception("Direct L3 buffer unregister failed during close")
            finally:
                if self._buffer_registered:
                    _failed_unregister_pins[id(self.host_storage)] = self.client, self.host_storage
            try:
                if self.client is not None and not self._client_shutdown_requested:
                    if self.probes is None:
                        self.client.shutdown_get_workers()
                    else:
                        # A wedged probe can outlive the publisher and its storage.
                        # Only the client is needed when the probe eventually drains.
                        self.probes.shutdown(wait=False)
                        self.probes.drained.add_done_callback(
                            lambda _, client=self.client: client.shutdown_get_workers()
                        )
                    self._client_shutdown_requested = True
            except Exception:
                logger.exception("Direct L3 client teardown failed during close")
            with self._close_cond:
                if not self._cleanup_retry_requested:
                    self._cleanup_in_progress = False
                    return

    def _sync_close_streams(self, streams: Sequence[Any]) -> None:
        failed_streams = []
        try:
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception:
                    failed_streams.append(stream)
                    logger.exception("Direct L3 stream sync failed during close")
        finally:
            with self._close_cond:
                self._failed_close_streams.extend(failed_streams)
                self._syncing_closes -= 1

    def _schedule_close_cleanup(self) -> threading.Thread | None:
        cleanup_inline = False
        with self.lock:
            cleanup = self._cleanup_thread
            if self._cleanup_in_progress:
                if (
                    self._buffer_registered and not self._unregister_started
                    and not self._borrowed_slots and not self._syncing_closes
                    and not self._failed_close_streams
                ):
                    self._cleanup_retry_requested = True
            elif self._buffer_registered or not self._client_shutdown_requested:
                self._cleanup_in_progress = True
                cleanup = threading.Thread(
                    target=self._finish_close,
                    name="decode-l3-cleanup", daemon=True,
                )
                try:
                    cleanup.start()
                except (RuntimeError, OSError):
                    cleanup = None
                    if self.thread is not None and not self._writer_exited and self.thread.is_alive():
                        self._cleanup_on_writer_exit = True
                    else:
                        cleanup_inline = True
                self._cleanup_thread = cleanup

        if cleanup_inline:
            self._finish_close()
        return cleanup

    @staticmethod
    def _stream_key(stream: Any) -> Any:
        try:
            hash(stream)
        except TypeError:
            return ("id", id(stream))
        return ("obj", stream)

    def close(self, *, extra_streams: Sequence[Any] = ()) -> None:
        """Close the ring. Supply producer streams before unregistration starts."""
        deadline = time.monotonic() + self.close_timeout_s
        with self._close_cond:
            if self._unregister_started:
                if any(self._stream_key(stream) not in self._close_streams for stream in extra_streams):
                    raise RuntimeError("Cannot add a Direct L3 producer stream after unregister starts")
                streams = []
            else:
                self._close_streams.update((self._stream_key(stream), stream) for stream in extra_streams)
                streams = [*self._failed_close_streams, *extra_streams]
                self._failed_close_streams.clear()
                if self._borrowed_slots:
                    # A borrowed slot can still enqueue copies after this sync.
                    self._resync_close_streams = True
            if streams:
                self._syncing_closes += 1
            if not self._closed:
                self._closed = True
                self.enabled = False
                self._stop_event.set()
                self.pending.put(None)
        if streams:
            self._sync_close_streams(streams)
        if self.probes is not None:
            self.probes.shutdown(wait=False)

        cleanup = self._schedule_close_cleanup()
        if self.thread is not None:
            self.thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if cleanup is not None:
            # Let fast teardown finish synchronously. A wedged probe or native
            # unregister must never hold the caller past this short grace period.
            cleanup.join(timeout=max(0.0, min(0.05, deadline - time.monotonic())))
        if self.strict and self.error:
            raise RuntimeError(f"Direct L3 drain failed: {self.error}")
        if self.strict and self.thread is not None and self.thread.is_alive():
            raise RuntimeError("Direct L3 drain timed out with worker still active")
