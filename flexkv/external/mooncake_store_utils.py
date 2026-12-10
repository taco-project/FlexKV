"""
mooncake_store_utils.py
-----------------------
Adapter layer that connects FlexKV to the mooncake-store distributed KV
cache pool (``mooncake.store.MooncakeDistributedStore``).

Three public objects are exposed:

* ``MooncakeStoreConfig``  – plain config dataclass (mirrors ``CacheConfig``
  mooncake-store fields so the worker needs only one argument).
* ``MooncakeStoreClient`` – thin wrapper around
  ``MooncakeDistributedStore`` with FlexKV-friendly helpers.
* ``MooncakeStoreCacheEngine`` – presents a ``match()`` / ``insert()``
  interface compatible with ``CacheEngineAccel`` so it can be used as
  ``remote_cache_engine`` inside the ``KVCacheManager`` factory.
"""

from __future__ import annotations

import os
import math
import re
import threading
import weakref
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional, Set, Union, Any, List, Tuple, TYPE_CHECKING

import base64
import time
import json
import torch
import requests
import uuid
import numpy as np

from flexkv.common.block import SequenceMeta
from flexkv.common.config import isolate_remote_worker_faults, remote_worker_init_timeout_s
from flexkv.common.debug import flexkv_logger
from flexkv.common.type import MatchResultAccel
from flexkv.metrics.l3_fault_observability import get_l3_fault_observer

# from flexkv.common.config import CacheConfig
from flexkv.common.hash_utils import hashes_to_hex_list
from flexkv.external.mooncake_store_keys import PoolKind, build_key, build_keys_batch, format_hash_key

if TYPE_CHECKING:
    from flexkv.common.config import CacheConfig

DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024  # 16 MB
SETUP_TIMEOUT = 600
# Blocking requests can outlive the readiness deadline. Bound how many probes
# may still hold a thread when DNS or a slow HTTP peer does not return.
_READINESS_PROBE_SLOTS = 4
_readiness_probe_slots = threading.BoundedSemaphore(_READINESS_PROBE_SLOTS)


def _resolve_setup_timeout() -> float:
    raw = os.getenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S")
    if raw is not None and raw.strip() != "":
        try:
            value = float(raw.strip())
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
        flexkv_logger.warning(
            "[MooncakeStoreClient] Invalid FLEXKV_MOONCAKE_SETUP_TIMEOUT_S=%r; "
            "falling back to SETUP_TIMEOUT=%s",
            raw,
            SETUP_TIMEOUT,
        )
    return float(SETUP_TIMEOUT)

# --- etcd-based master discovery (HA deployments) --------------------------
ETCD_DEFAULT_PORT = 2379
ETCD_REQUEST_TIMEOUT = 3
DEFAULT_CLUSTER_ID = "mooncake_cluster"
# Key the elected master writes itself into; ``cluster_id`` is substituted.
MASTER_VIEW_KEY_TEMPLATE = "mooncake-store/{cluster_id}/master_view"
# Fields to probe when master_view holds a JSON document instead of "host:port".
MASTER_VIEW_ADDRESS_FIELDS = (
    "leader_address",
    "master_address",
    "address",
    "rpc_address",
    "leader",
    "master",
)


def _canonical_master_addr(master_addr: str) -> str:
    tokens = [token.strip() for token in master_addr.replace(";", ",").split(",")]
    prefix = "etcd://" if any(token.startswith("etcd://") for token in tokens) else ""
    endpoints = {
        token.removeprefix("etcd://").strip().rstrip("/") for token in tokens
    }
    return prefix + ",".join(sorted(endpoints - {""}))


def _sdk_cluster_id() -> str:
    return (os.getenv("MC_STORE_CLUSTER_ID") or DEFAULT_CLUSTER_ID).removesuffix("/")


def _split_host_port(addr: str) -> Tuple[str, str]:
    """Split ``host:port`` into its parts, tolerating IPv6 and bare hosts."""
    addr = addr.strip()
    if addr.startswith("["):  # [::1]:2379
        closing = addr.find("]")
        if closing != -1:
            host = addr[: closing + 1]
            rest = addr[closing + 1 :]
            return host, rest[1:] if rest.startswith(":") else ""
    if ":" in addr:
        host, _, port = addr.rpartition(":")
        return host, port
    return addr, ""


def _parse_master_view_value(raw: str) -> Optional[str]:
    """Extract the master host from a ``master_view`` value.

    Accept a plain endpoint, a JSON document, or a text-formatted MasterView.
    """
    raw = raw.strip()
    if not raw or raw.startswith("__mooncake_service_warming__:"):
        return None
    if raw.startswith("{"):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        for field_name in MASTER_VIEW_ADDRESS_FIELDS:
            candidate = payload.get(field_name)
            if isinstance(candidate, str) and candidate.strip():
                raw = candidate.strip()
                break
        else:
            return None
    elif raw.startswith("ha::MasterView{"):
        view = re.fullmatch(
            r'ha::MasterView\{\s*leader_address:\s*"([^"]+)"\s*,?\s*view_version:\s*\d+\s*\}',
            raw,
        )
        if not view:
            return None
        raw = view.group(1)
    endpoint = re.fullmatch(r"(\[[\w:.%\-]+\]|[\w.-]+)(?::\d+)?", raw.strip())
    return endpoint.group(1) if endpoint else None


def _query_etcd_master_view(
    endpoint: str, key: str, timeout_s: float = ETCD_REQUEST_TIMEOUT,
) -> Optional[str]:
    """Read ``key`` through the etcd v3 gRPC-gateway and return the master host.

    Uses the HTTP gateway instead of an etcd client library so the adapter
    keeps its current dependency set (``requests`` only).

    TODO(etcd-auth/tls): this probe is unauthenticated and plaintext-only. It
    works for the current deployment (etcd started with a plain ``http://``
    listener and no ``--auth``), but will BREAK in the following cases:

      * etcd with authentication enabled (``etcd --auth``): ``/v3/kv/range``
        returns HTTP 401, ``raise_for_status()`` throws, ``_resolve_master_host``
        swallows it and keeps returning None -> ``check_server`` waits until
        SETUP_TIMEOUT and then fails, looking exactly like "no master elected".
      * etcd behind TLS (``https://`` endpoint): the request either fails the
        certificate check or, with a bare ``verify=False``, silently trusts an
        unverified peer. mTLS (client-cert required) fails outright.

    Expected fix (implement only when a secured etcd is actually deployed):
      1. Extend ``MooncakeStoreConfig`` with non-secret fields: ``etcd_username``,
         ``etcd_ca_cert``, ``etcd_client_cert``, ``etcd_client_key``,
         ``etcd_tls_verify`` (read from the JSON config). The password/private
         key stay OUT of the JSON and are read from env (e.g.
         ``MC_STORE_ETCD_PASSWORD``) per the secrets-in-env baseline.
      2. TLS: pass ``verify=<ca_path or True>`` and ``cert=(client_cert,
         client_key)`` to every ``requests`` call. Default ``verify`` MUST stay
         truthy; never hardcode ``verify=False``.
      3. Token auth: POST ``{"name","password"}`` to ``/v3/auth/authenticate``,
         cache the returned token, send it as the ``Authorization`` header
         (etcd's gateway expects the bare token, no ``Bearer`` prefix), and on a
         401 re-authenticate once and retry (tokens are TTL-bound).
      All new fields default to the current unauthenticated/plaintext behaviour,
      so enabling them is opt-in and introduces no regression.
    """
    response = requests.post(
        f"{endpoint}/v3/kv/range",
        json={"key": base64.b64encode(key.encode()).decode()},
        timeout=timeout_s,
    )
    response.raise_for_status()
    kvs = response.json().get("kvs") or []
    if not kvs:
        return None
    value = base64.b64decode(kvs[0]["value"]).decode(errors="replace")
    return _parse_master_view_value(value)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class MooncakeStoreConfig:
    """All settings required to initialise a ``MooncakeDistributedStore``."""

    master_addr: str = (
        ""  # Address of the Mooncake master / etcd endpoint, e.g. "192.168.1.1:2379".
    )

    # etcd HA cluster for both the SDK watch and readiness probe. A configured
    # ID initializes $MC_STORE_CLUSTER_ID if unset and must match it otherwise.
    cluster_id: str = ""

    metadata_server: str = (
        "P2PHANDSHAKE"  # Metadata server type string passed to the store SDK.
    )

    protocol: str = "rdma"  # Transport protocol: "rdma" or "tcp".

    device_name: str = (
        ""  # RDMA device name, e.g. "mlx5_0". Empty string means auto-select.
    )

    local_hostname: str = ""  # Local IP or hostname for RDMA buffer registration.

    global_segment_size: int = (
        256 * 1024 * 1024 * 1024
    )  # Size (bytes) of the memory segment registered with the store. Default 256 GiB.

    enable_ssd_offload: bool = False  # Enable SSD offload.

    ssd_offload_path: Optional[str] = None  # SSD offload path.

    master_metrics_port: int = 9003  # Master metrics port.
    # Per-SDK Get call budget, including each object's O_DIRECT allocation
    # padding. Zero preserves unbounded batching for existing deployments.
    # Budget aggregate concurrent clients separately in the provider pool.
    max_get_batch_bytes: int = 0
    # Optional per-client Get concurrency override (1..8). Zero falls back to
    # $FLEXKV_MOONCAKE_GET_CONCURRENCY (default 1).
    get_concurrency: int = 0
    # Decode can keep one extra native GET for an attributed healthy peer.
    get_recovery_lane: bool = False

    def __post_init__(self) -> None:
        if self.max_get_batch_bytes < 0:
            raise ValueError("max_get_batch_bytes must be nonnegative")
        if not 0 <= self.get_concurrency <= 8:
            raise ValueError("get_concurrency must be 0 or in [1, 8]")

    @classmethod
    def from_file(
        cls, cache_config, override_global_segment_size: Optional[int] = None
    ) -> MooncakeStoreConfig:
        """Load MooncakeStoreConfig from JSON file.

        Parameters
        ----------
        cache_config:
            FlexKV CacheConfig instance (used to locate the config file path).
        override_global_segment_size:
            If provided, overrides the ``global_segment_size`` from the JSON file.
            Use ``0`` to create a *pure-client* instance that does NOT contribute
            any segment to the cluster pool.  This is useful for sidecar workers
            (e.g. indexer) which only need to read/write data into pre-registered
            buffers and do not need their own storage segment.
        """
        file_path = getattr(cache_config, "mooncake_store_config_path", None)
        if file_path is None:
            file_path = os.getenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", None)
            if file_path is None:
                raise ValueError(
                    "Mooncake store config file path not found in cache config or "
                    "environment variable MOONCAKE_STORE_CONFIG_PATH"
                )
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Mooncake store config file not found: {file_path}"
            )
        with open(file_path) as f:
            config = json.load(f)

        global_segment_size = (
            override_global_segment_size
            if override_global_segment_size is not None
            else config["global_segment_size"] * 1024 * 1024 * 1024
        )
        flexkv_logger.info(
            "[MooncakeStoreConfig] global_segment_size for mooncake store is: %d GB",
            global_segment_size / 1024 / 1024 / 1024,
        )

        return cls(
            master_addr=config["master_addr"],
            cluster_id=config.get("cluster_id", ""),
            metadata_server=config["metadata_server"],
            protocol=config["protocol"],
            device_name=config["device_name"],
            local_hostname=config["local_hostname"],
            global_segment_size=global_segment_size,
            enable_ssd_offload=config["enable_ssd_offload"],
            ssd_offload_path=config["ssd_offload_path"],
            master_metrics_port=config["master_metrics_port"],
            max_get_batch_bytes=int(config.get("max_get_batch_bytes", 0)),
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


# Mooncake C++ ErrorCode values that represent benign cache miss / eviction
# rather than a transport, RPC, etcd, or engine fault (see mooncake-store/include/types.h).
_MOONCAKE_GET_MISS_CODES = frozenset({
    -703,   # REPLICA_IS_NOT_READY
    -704,   # OBJECT_NOT_FOUND
    -707,   # LEASE_EXPIRED
    -710,   # REPLICA_NOT_FOUND
    -712,   # REPLICA_IS_GONE
    -713,   # REPLICA_NOT_IN_LOCAL_MEMORY
    -1100,  # FILE_NOT_FOUND
})


def _is_mooncake_get_transport_error(actual: Optional[int], expected: int) -> bool:
    """Return True when a raw batch_get_into code indicates a transport/store error or short read."""
    return actual != expected and actual not in _MOONCAKE_GET_MISS_CODES


def _default_metadata_timeout_s() -> float:
    timeout_ms = float(os.getenv("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS", "1000"))
    if not math.isfinite(timeout_ms) or timeout_ms < 0:
        raise ValueError("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS must be finite and nonnegative")
    # A production metadata lookup must have a caller deadline. Use the
    # standard deadline for legacy configurations that supplied zero.
    return timeout_ms / 1000.0 if timeout_ms > 0 else 1.0


def _default_metadata_lane_recycle_s() -> float:
    recycle_s = float(os.getenv("FLEXKV_MOONCAKE_METADATA_LANE_RECYCLE_S", "30.0"))
    if not math.isfinite(recycle_s) or recycle_s < 0:
        raise ValueError("FLEXKV_MOONCAKE_METADATA_LANE_RECYCLE_S must be finite and nonnegative")
    return recycle_s


def _default_metadata_max_wedged_threads() -> int:
    max_wedged = int(os.getenv("FLEXKV_MOONCAKE_METADATA_MAX_WEDGED_THREADS", "4"))
    if max_wedged < 0:
        raise ValueError("FLEXKV_MOONCAKE_METADATA_MAX_WEDGED_THREADS must be nonnegative")
    return max_wedged


class _MetadataRPCLaneIdentity:
    __slots__ = ("__weakref__",)


@dataclass(slots=True, eq=False)
class _ClientMetadataRPCLane:
    """Single-flight metadata RPC guard on a daemon worker thread."""

    pid: int = field(default_factory=os.getpid)
    cond: threading.Condition = field(default_factory=lambda: threading.Condition(threading.Lock()))
    thread: Optional[threading.Thread] = None
    task: Optional[Tuple[Any, threading.Event, List[Any]]] = None
    inflight_done: Optional[threading.Event] = None
    inflight_started_at: float = 0.0
    worker_gen: int = 0
    wedged_threads: List[threading.Thread] = field(default_factory=list)
    closing: bool = False
    bypasses: int = 0
    recycles: int = 0
    timeouts: int = 0
    rpc_exceptions: int = 0
    busy_bypasses: int = 0
    exhausted_bypasses: int = 0
    exhaustion_reported: bool = False
    wedged: bool = False
    wedged_seq: int = 0
    identity: _MetadataRPCLaneIdentity = field(default_factory=_MetadataRPCLaneIdentity)

    def _worker_loop(self, worker_gen: int) -> None:
        while True:
            with self.cond:
                while not self.closing and self.worker_gen == worker_gen and self.task is None:
                    self.cond.wait()
                if self.closing or self.worker_gen != worker_gen or self.task is None:
                    return
                invoke, done_ev, box = self.task
                self.task = None
            try:
                box.append((True, invoke()))
            except BaseException as exc:
                box.append((False, exc))
            finally:
                # An idle worker must not pin the previous bound method's client.
                del invoke, box
                cleared_seq = 0
                with self.cond:
                    done_ev.set()
                    if self.inflight_done is done_ev:
                        self.inflight_started_at = 0.0
                        if self.wedged:
                            self.wedged = False
                            self.wedged_seq += 1
                            cleared_seq = self.wedged_seq
                    self.cond.notify_all()
                if cleared_seq:
                    get_l3_fault_observer().update_metadata_rpc_wedged_lane(
                        self.identity, False, cleared_seq
                    )


_METADATA_LANE_INIT_LOCK = threading.Lock()


def _metadata_rpc_lane(owner: Any) -> _ClientMetadataRPCLane:
    lane = getattr(owner, "_bounded_rpc_lane", None)
    if lane is not None:
        return lane

    # Allocation can trigger GC and reenter lane initialization through
    # KVTaskEngine.__del__. Serialize publication, with any lane installed by
    # a concurrent or reentrant shutdown taking precedence.
    candidate = _ClientMetadataRPCLane()
    with _METADATA_LANE_INIT_LOCK:
        lane = getattr(owner, "_bounded_rpc_lane", None)
        if lane is not None:
            return lane
        try:
            owner._bounded_rpc_lane = candidate
        except (AttributeError, TypeError) as exc:
            raise TypeError("lane_owner must support setting _bounded_rpc_lane") from exc
    return candidate


def run_client_bounded_metadata_rpc(
    client: Any, fn, *args, timeout_s: Optional[float] = None, lane_owner: Any = None
) -> Tuple[bool, Any]:
    """Run one metadata RPC; a busy lane bypasses immediately.

    A nonpositive timeout waits until completion or lane closure. Each owner
    uses a daemon thread so a wedged native RPC can outlive its caller. If the
    in-flight RPC remains wedged past ``FLEXKV_MOONCAKE_METADATA_LANE_RECYCLE_S``,
    the wedged worker is detached (up to ``FLEXKV_MOONCAKE_METADATA_MAX_WEDGED_THREADS``)
    and replaced with a fresh worker so metadata RPCs can recover automatically.
    """
    if timeout_s is None:
        timeout_s = getattr(client, "_metadata_timeout_s", None)
        if timeout_s is None:
            timeout_s = _default_metadata_timeout_s()
    lane = _metadata_rpc_lane(client if lane_owner is None else lane_owner)
    if lane.pid != os.getpid():
        raise RuntimeError("metadata RPC lane cannot be reused across os.fork()")

    # A native bound method (including a replica lookup) owns only the SDK
    # object. Keep its weak-registry entry discoverable until the RPC returns.
    def invoke(_entry=getattr(client, "_shared_entry", None)):
        return fn(*args)

    done_ev = threading.Event()
    box: List[Any] = []
    bypass_reason: Optional[str] = None
    wedged_seq = 0
    cleared_seq = 0
    start_exc: Optional[BaseException] = None
    with lane.cond:
        if lane.closing:
            return False, None
        if lane.inflight_done is not None:
            if not lane.inflight_done.is_set():
                recycle_s = getattr(client, "_metadata_lane_recycle_s", None)
                if recycle_s is None:
                    recycle_s = _default_metadata_lane_recycle_s()
                now = time.monotonic()
                wedged_elapsed = (
                    now - lane.inflight_started_at if lane.inflight_started_at > 0.0 else 0.0
                )
                can_recycle = False
                if recycle_s > 0.0 and lane.inflight_started_at > 0.0 and wedged_elapsed >= recycle_s:
                    max_wedged = getattr(client, "_metadata_max_wedged_threads", None)
                    if max_wedged is None:
                        max_wedged = _default_metadata_max_wedged_threads()
                    lane.wedged_threads = [t for t in lane.wedged_threads if t.is_alive()]
                    if len(lane.wedged_threads) < max_wedged:
                        if lane.thread is not None and lane.thread.is_alive():
                            lane.wedged_threads.append(lane.thread)
                        lane.worker_gen += 1
                        lane.thread = None
                        lane.task = None
                        lane.inflight_done = None
                        lane.inflight_started_at = 0.0
                        lane.recycles += 1
                        lane.exhaustion_reported = False
                        if lane.wedged:
                            lane.wedged = False
                            lane.wedged_seq += 1
                            cleared_seq = lane.wedged_seq
                        lane.cond.notify_all()
                        flexkv_logger.warning(
                            "[MooncakeStoreClient] metadata RPC lane wedged for %.1f s; "
                            "detaching wedged worker (%d/%d) and spawning fresh lane",
                            wedged_elapsed,
                            len(lane.wedged_threads),
                            max_wedged,
                        )
                        can_recycle = True
                    else:
                        lane.exhausted_bypasses += 1
                        if not lane.exhaustion_reported:
                            lane.exhaustion_reported = True
                            flexkv_logger.warning(
                                "[MooncakeStoreClient] metadata RPC lane wedged for %.1f s but "
                                "wedged worker cap (%d/%d) reached; bypassing remote metadata",
                                wedged_elapsed,
                                len(lane.wedged_threads),
                                max_wedged,
                            )
                else:
                    lane.busy_bypasses += 1
                if not can_recycle:
                    lane.bypasses += 1
                    bypass_reason = "busy"
            else:
                lane.inflight_done = None
                lane.inflight_started_at = 0.0
                lane.exhaustion_reported = False
        if bypass_reason is None:
            submitted_gen = lane.worker_gen
            lane.task = (invoke, done_ev, box)
            lane.inflight_done = done_ev
            lane.inflight_started_at = time.monotonic()
            if lane.thread is None or not lane.thread.is_alive():
                worker_thread = threading.Thread(
                    target=lane._worker_loop,
                    args=(submitted_gen,),
                    name="flexkv-mooncake-meta",
                    daemon=True,
                )
                try:
                    worker_thread.start()
                except BaseException as exc:
                    lane.task = None
                    lane.inflight_done = None
                    lane.inflight_started_at = 0.0
                    lane.thread = None
                    start_exc = exc
                else:
                    lane.thread = worker_thread
            if start_exc is None:
                lane.cond.notify_all()
                lane.cond.wait_for(
                    lambda: done_ev.is_set() or lane.closing or lane.worker_gen != submitted_gen,
                    timeout=None if timeout_s <= 0 else timeout_s,
                )
                if lane.closing or lane.worker_gen != submitted_gen:
                    bypass_reason = "closed"
                elif not done_ev.is_set():
                    lane.bypasses += 1
                    lane.timeouts += 1
                    if lane.inflight_done is done_ev and not lane.wedged:
                        lane.wedged = True
                        lane.wedged_seq += 1
                        wedged_seq = lane.wedged_seq
                    bypass_reason = "timeout"
                elif lane.inflight_done is done_ev:
                    lane.inflight_done = None
                    lane.inflight_started_at = 0.0

    if cleared_seq:
        get_l3_fault_observer().update_metadata_rpc_wedged_lane(lane.identity, False, cleared_seq)
    if bypass_reason == "busy":
        get_l3_fault_observer().record_metadata_rpc_bypass("busy")
        return False, None
    if start_exc is not None:
        flexkv_logger.warning(
            "[MooncakeStoreClient] failed to start metadata RPC thread (%s); bypassing remote tier",
            start_exc,
        )
        get_l3_fault_observer().record_metadata_rpc_bypass("thread_start_failed")
        return False, None
    if bypass_reason == "closed":
        return False, None
    if bypass_reason == "timeout":
        flexkv_logger.warning(
            "[MooncakeStoreClient] metadata RPC timed out after %.1f ms; "
            "bypassing remote metadata until in-flight RPC drains",
            timeout_s * 1000.0,
        )
        obs = get_l3_fault_observer()
        if wedged_seq:
            obs.update_metadata_rpc_wedged_lane(lane.identity, True, wedged_seq)
        obs.record_metadata_rpc_bypass("timeout")
        return False, None
    ok_call, outcome = box[0]
    if not ok_call:
        if isinstance(outcome, Exception):
            with lane.cond:
                lane.rpc_exceptions += 1
            flexkv_logger.warning(
                "[MooncakeStoreClient] metadata RPC failed (%s); bypassing remote tier",
                outcome,
            )
            get_l3_fault_observer().record_metadata_rpc_bypass("error")
            return False, None
        raise outcome
    return True, outcome


def close_client_bounded_metadata_rpc(lane_owner: Any) -> None:
    # Also fence first use racing shutdown, before a worker has been started.
    lane = _metadata_rpc_lane(lane_owner)
    if lane.pid != os.getpid():
        return
    with lane.cond:
        if lane.closing:
            return
        lane.closing = True
        thread = lane.thread
        inflight_done = lane.inflight_done
        lane.task = None
        lane.inflight_done = None
        lane.inflight_started_at = 0.0
        lane.wedged = False
        lane.wedged_seq += 1
        closed_seq = lane.wedged_seq
        lane.cond.notify_all()
    get_l3_fault_observer().update_metadata_rpc_wedged_lane(lane.identity, False, closed_seq)
    if thread is not None and (inflight_done is None or inflight_done.is_set()):
        thread.join(timeout=0.5)


def _normalize_peer_id(endpoint: str) -> str:
    raw = str(endpoint or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        _, _, raw = raw.partition("://")
    raw = raw.split("/", 1)[0]
    return raw


def _extract_replica_peers(descriptors: Any) -> Tuple[str, ...]:
    if not descriptors:
        return ()
    peers: List[str] = []
    for rep in descriptors:
        ep = ""
        if isinstance(rep, str):
            ep = rep
        else:
            is_mem = getattr(rep, "is_memory_replica", None)
            if callable(is_mem):
                with suppress(Exception):
                    if is_mem():
                        mem_desc = rep.get_memory_descriptor()
                        buf_desc = getattr(mem_desc, "buffer_descriptor", mem_desc)
                        ep = str(getattr(buf_desc, "transport_endpoint", "") or "")
            if not ep:
                for attr in ("transport_endpoint", "segment_name", "peer"):
                    val = getattr(rep, attr, None)
                    if val:
                        ep = str(val)
                        break
        norm = _normalize_peer_id(ep)
        # The SDK may choose any replica. A known endpoint is insufficient
        # when another replica (for example LOCAL_DISK) cannot be attributed.
        if not norm:
            return ()
        if norm not in peers:
            peers.append(norm)
    return tuple(peers)


@dataclass
class _SharedMooncakeStore:
    store: Any
    group: _SharedMooncakeStores
    readiness_lock: threading.Lock = field(default_factory=threading.Lock)
    checked_targets: set[tuple[str, int, bool]] = field(default_factory=set)
    warmed_up: bool = False
    buffer_lock: threading.Lock = field(default_factory=threading.Lock)
    registered_buffers: dict[int, tuple[int, int]] = field(default_factory=dict)


@dataclass
class _SharedMooncakeStores:
    cluster_id: str
    master_addr: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    data_stores: dict[tuple, weakref.ReferenceType[_SharedMooncakeStore]] = field(default_factory=dict)
    # Keep the rpc_only entry discoverable even if a newer data store goes away.
    query_store: Optional[weakref.ReferenceType[_SharedMooncakeStore]] = None

    def live_entries(self) -> dict[tuple, _SharedMooncakeStore]:
        # Caller holds lock. The newest live data store is preferred for queries.
        entries = {}
        rpc_only = self.query_store() if self.query_store is not None else None
        if rpc_only is None:
            self.query_store = None
        else:
            entries[("rpc_only",)] = rpc_only
        for signature, ref in list(self.data_stores.items()):
            entry = ref()
            if entry is None:
                del self.data_stores[signature]
            else:
                entries[signature] = entry
        return entries


_shared_stores: weakref.WeakValueDictionary[tuple, _SharedMooncakeStores] = weakref.WeakValueDictionary()
_shared_stores_lock = threading.Lock()


def _reset_shared_mooncake_stores_for_test() -> None:
    with _shared_stores_lock:
        _shared_stores.clear()


def _reset_mooncake_locks_after_fork() -> None:
    # A vanished parent thread may own a lock or a probe slot. PID-keyed entries
    # ensure the child never touches a parent SDK object or its setup lock.
    global _shared_stores_lock, _METADATA_LANE_INIT_LOCK, _readiness_probe_slots
    _shared_stores_lock = threading.Lock()
    _METADATA_LANE_INIT_LOCK = threading.Lock()
    _readiness_probe_slots = threading.BoundedSemaphore(_READINESS_PROBE_SLOTS)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_mooncake_locks_after_fork)


@dataclass(slots=True)
class _GetSubmission:
    ready: threading.Event = field(default_factory=threading.Event)
    accepted: bool = False


class MooncakeStoreClient:
    """
    Thin wrapper around ``mooncake.store.MooncakeDistributedStore`` that adds
    FlexKV-specific helpers (register_buffer, batch_put, batch_get, batch_exists).

    Compatible clients share one SDK store and master-view watch in each process.
    """

    def __init__(
        self, config: MooncakeStoreConfig, query_only: bool = False, *, read_only: bool = False,
    ) -> None:
        self._init_pid = os.getpid()
        self._config = config
        self._bw_limit_bps = float(os.getenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", "0") or 0.0) * 1e6
        if not math.isfinite(self._bw_limit_bps) or self._bw_limit_bps < 0:
            raise ValueError("FLEXKV_REMOTE_BW_LIMIT_MBPS must be finite and nonnegative")
        if self._bw_limit_bps > 0:
            self._bw_next_free_ts = 0.0
            self._bw_lock = threading.Lock()
        concurrency = (
            config.get_concurrency
            if getattr(config, "get_concurrency", 0) > 0
            else int(os.getenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1"))
        )
        if not 1 <= concurrency <= 8:
            raise ValueError("FLEXKV_MOONCAKE_GET_CONCURRENCY must be in [1, 8]")
        self._get_concurrency = 1 if query_only else concurrency
        self._get_max_inflight_bytes = int(
            os.getenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(512 * 1024 * 1024))
        )
        if self._get_concurrency > 1 and self._get_max_inflight_bytes <= 0:
            raise ValueError("parallel Get requires a positive aggregate byte budget")
        self._get_lock = threading.Lock()
        self._get_cond = threading.Condition(self._get_lock)
        self._get_closed = False
        self._inflight_get_calls = 0
        self._escaped_get_calls = 0
        self._inflight_get_bytes = 0
        self._escaped_get_bytes = 0
        self._active_outer_gets = 0
        self._escaped_outer_gets = 0
        self._next_outer_get_id = 0
        self._outer_get_calls: dict[int, List[Any]] = {}
        self._next_get_call_id = 0
        self._active_get_calls: dict[int, List[Any]] = {}
        self._quarantined_peers: dict[str, int] = {}
        self._suspect_peers: dict[str, int] = {}
        self._suspect_probing_peers: dict[str, int] = {}
        self._call_attributed_peers: dict[int, set[str]] = {}
        self._peer_wedged_calls: dict[str, set[int]] = {}
        self._peer_obs_seq = 0
        self._peer_obs_dirty = False
        self._peer_obs_new_quarantines = 0
        self._peer_obs_new_suspects = 0
        read_lanes = int(os.getenv("FLEXKV_MOONCAKE_READ_LANES", "4"))
        if read_lanes < 1:
            raise ValueError("FLEXKV_MOONCAKE_READ_LANES must be >= 1")
        self._max_outer_get_lanes = 1 if query_only else max(read_lanes, self._get_concurrency)
        suspect_ms = float(os.getenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "50"))
        suspect_min_bw_gbps = float(
            os.getenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MIN_BW_GBPS", "2.0")
        )
        quarantine_s = float(os.getenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "10"))
        if not (
            math.isfinite(suspect_ms)
            and suspect_ms >= 0
            and math.isfinite(suspect_min_bw_gbps)
            and suspect_min_bw_gbps >= 0
            and math.isfinite(quarantine_s)
            and quarantine_s >= 0
        ):
            raise ValueError("invalid Mooncake peer isolation timeout settings")
        self._peer_suspect_ns = int(suspect_ms * 1_000_000)
        self._peer_suspect_min_bw_bps = suspect_min_bw_gbps * 1e9
        self._peer_quarantine_ns = int(quarantine_s * 1_000_000_000)
        self._metadata_timeout_s = _default_metadata_timeout_s()
        self._metadata_lane_recycle_s = _default_metadata_lane_recycle_s()
        self._metadata_max_wedged_threads = _default_metadata_max_wedged_threads()
        self._prompt_probe_rpc_owner = SimpleNamespace()
        self._get_executor = (
            ThreadPoolExecutor(max_workers=self._get_concurrency, thread_name_prefix="flexkv-store-get")
            if self._get_concurrency > 1 else None
        )
        self._store = None
        self._shared_entry: Optional[_SharedMooncakeStore] = None
        self._registered_buffers: dict[int, int] = {}
        self._is_setup = False
        self._query_only = query_only
        self._read_only = read_only
        self.setup()

    def setup(self) -> None:
        """Initialise the underlying MooncakeDistributedStore.

        Must be called once in the worker process *before* any put/get.
        Importing ``mooncake.store`` is deferred here so that processes that
        do not use the backend are not affected by the import cost.
        """
        self._ensure_current_process()
        if self._is_setup:
            return
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "mooncake-store Python SDK not found. "
                "Install it with: pip install mooncake-store"
            ) from exc

        entry = self._acquire_shared_entry(MooncakeDistributedStore)
        # A dedicated reader registers its actual destination pool before the
        # worker reports ready. Write readiness and the metrics HTTP endpoint
        # must not gate reads of existing objects.
        check_write_readiness = not (self._query_only or self._read_only)
        with (entry.readiness_lock if check_write_readiness else nullcontext()):
            self._shared_entry = entry
            self._store = entry.store
            try:
                if check_write_readiness:
                    target = (
                        self._cluster_id(), self._config.master_metrics_port,
                        self._config.global_segment_size == 0,
                    )
                    if target not in entry.checked_targets:
                        self.check_server()
                        entry.checked_targets.add(target)
                    if not entry.warmed_up:
                        self.warm_up()
                        entry.warmed_up = True
            except BaseException:
                self._store = self._shared_entry = None
                del entry  # A retained readiness traceback must not keep the watch alive.
                raise
            self._is_setup = True

    def _acquire_shared_entry(self, store_cls) -> _SharedMooncakeStore:
        cfg = self._config
        pid = os.getpid()
        master_addr = _canonical_master_addr(cfg.master_addr)
        etcd = master_addr.startswith("etcd://")
        with _shared_stores_lock:
            # Pin the first HA client's cluster before native setup. A later
            # JSON-only client must not redirect an in-flight default watch.
            if self._etcd_endpoints():
                if not os.environ.get("MC_STORE_CLUSTER_ID"):
                    os.environ["MC_STORE_CLUSTER_ID"] = cfg.cluster_id or DEFAULT_CLUSTER_ID
                elif cfg.cluster_id and cfg.cluster_id.removesuffix("/") != _sdk_cluster_id():
                    raise ValueError(
                        f"Mooncake cluster_id={cfg.cluster_id!r} conflicts with "
                        f"MC_STORE_CLUSTER_ID={os.environ['MC_STORE_CLUSTER_ID']!r}"
                    )
            cluster_id = _sdk_cluster_id()
            # The SDK's etcd watch registry is keyed by prefix across endpoints.
            key = (pid, store_cls, "etcd://" if etcd else master_addr, cluster_id)
            group = _shared_stores.get(key)
            if group is None:
                group = _shared_stores[key] = _SharedMooncakeStores(cluster_id, master_addr)

        signature = (
            cfg.metadata_server.strip(), cfg.protocol, cfg.device_name,
            cfg.local_hostname, cfg.global_segment_size,
        )
        with group.lock:
            if _sdk_cluster_id() != cluster_id:
                raise RuntimeError("MC_STORE_CLUSTER_ID changed while acquiring the Mooncake store")
            live = group.live_entries()
            if live and group.master_addr != master_addr:
                raise RuntimeError(
                    f"Mooncake etcd watch for cluster {cluster_id!r} already uses "
                    f"{group.master_addr!r}, requested {master_addr!r}"
                )
            if self._query_only:
                entry = next(reversed(live.values()), None)
            else:
                entry = live.get(signature)
            if entry is not None:
                return entry
            if live:
                message = (
                    f"Incompatible MooncakeDistributedStore in PID {pid} for etcd watch prefix "
                    f"{MASTER_VIEW_KEY_TEMPLATE.format(cluster_id=cluster_id)}: "
                    f"existing={list(live)}, requested={signature}"
                )
                if etcd or os.getenv("FLEXKV_MOONCAKE_STRICT_SINGLE_CLIENT") == "1":
                    if ("rpc_only",) in live:
                        message += "; initialize the data client before the query-only client"
                    raise RuntimeError(message)
                flexkv_logger.warning(message)
            store = self._create_store(store_cls)
            if _sdk_cluster_id() != cluster_id:
                del store
                raise RuntimeError("MC_STORE_CLUSTER_ID changed during Mooncake store setup")
            if not live:
                group.master_addr = master_addr
            entry = _SharedMooncakeStore(store, group)
            if self._query_only:
                group.query_store = weakref.ref(entry)
            else:
                group.data_stores[signature] = weakref.ref(entry)
            return entry

    def _create_store(self, store_cls):
        cfg = self._config
        protocol = "rpc_only" if self._query_only else cfg.protocol
        global_segment_size = 0 if self._query_only else cfg.global_segment_size
        local_segment_size = 0 if self._query_only else DEFAULT_LOCAL_BUFFER_SIZE
        store = store_cls()
        ret_code = store.setup(
            cfg.local_hostname,  # 1: client_hostname
            cfg.metadata_server.strip(),  # 2: metadata_server
            global_segment_size,  # 3: global_segment_size
            local_segment_size,  # 4: local_buffer_size (16 MB SDK buffer)
            protocol,  # 5: protocol
            cfg.device_name,  # 6: device_name
            _canonical_master_addr(cfg.master_addr),  # 7: master_server_address
            # cfg.enable_ssd_offload,       # 8: enable ssd offload
            # cfg.ssd_offload_path,         # 9: ssd offload path
        )
        if ret_code:
            del store
            raise RuntimeError(
                f"[MooncakeStoreClient] MooncakeDistributedStore.setup() failed "
                f"with error code: {ret_code}"
            )
        flexkv_logger.info(
            "[MooncakeStoreClient] Store initialised: "
            f"master_addr={cfg.master_addr}, protocol={protocol}"
        )
        return store

    def _cluster_id(self) -> str:
        return self._shared_entry.group.cluster_id

    def _etcd_endpoints(self) -> List[str]:
        """Return etcd base URLs when ``master_addr`` points at etcd, else []."""
        raw = _canonical_master_addr(self._config.master_addr)
        if not raw:
            return []
        is_etcd = raw.startswith("etcd://")
        if is_etcd:
            raw = raw[len("etcd://") :]

        endpoints: List[str] = []
        for entry in raw.split(","):
            entry = entry.strip().rstrip("/")
            if not entry:
                continue
            if entry.startswith(("http://", "https://")):
                scheme, _, hostport = entry.partition("://")
            else:
                scheme, hostport = "http", entry
            _, port = _split_host_port(hostport)
            if not port:
                hostport = f"{hostport}:{ETCD_DEFAULT_PORT}"
                port = str(ETCD_DEFAULT_PORT)
            # A bare "<host>:2379" is etcd too, even without the explicit scheme.
            if port == str(ETCD_DEFAULT_PORT):
                is_etcd = True
            endpoints.append(f"{scheme}://{hostport}")

        return sorted(set(endpoints)) if is_etcd else []

    def _resolve_master_host(self, deadline: Optional[float] = None) -> Optional[str]:
        """Resolve the host exposing the master metrics endpoint.

        With direct addressing ``master_addr`` already is the master. In etcd
        based HA setups it is the etcd endpoint instead, so the elected leader
        must be read from ``mooncake-store/<cluster_id>/master_view``. Returns
        ``None`` while no leader is discoverable so the caller keeps waiting.
        """
        endpoints = self._etcd_endpoints()
        if not endpoints:
            host, _ = _split_host_port(self._config.master_addr)
            return host or None

        key = MASTER_VIEW_KEY_TEMPLATE.format(cluster_id=self._cluster_id())
        for endpoint in endpoints:
            timeout_s = ETCD_REQUEST_TIMEOUT
            if deadline is not None:
                timeout_s = min(timeout_s, deadline - time.perf_counter())
                if timeout_s <= 0:
                    break
            try:
                master_host = _query_etcd_master_view(endpoint, key, timeout_s)
            except Exception as exc:  # unreachable endpoint, try the next one
                # WARNING (not debug): a failing etcd query (endpoint down, HTTP
                # 401 once auth is enabled, TLS error) otherwise gets swallowed
                # into a None return and check_server reports it as "waiting for
                # master election", masking the real cause until SETUP_TIMEOUT.
                # Surfacing it here separates "etcd unreachable/rejected" from
                # "no leader elected yet".
                flexkv_logger.warning(
                    "[MooncakeStoreClient] etcd query failed on %s (key=%s): %s",
                    endpoint,
                    key,
                    exc,
                )
                continue
            if master_host:
                return master_host
        return None

    def check_server(self) -> None:
        start_time = time.perf_counter()
        deadline = start_time + _resolve_setup_timeout()
        slots = _readiness_probe_slots
        if slots.acquire(timeout=max(0.0, deadline - time.perf_counter())):
            ready: Future[bool] = Future()

            def probe() -> None:
                try:
                    ready.set_result(self._check_server_until(start_time, deadline))
                except BaseException as exc:
                    ready.set_exception(exc)
                finally:
                    slots.release()

            # requests timeouts limit socket inactivity, so the caller also
            # waits on an absolute deadline covering DNS, headers and body.
            worker = threading.Thread(target=probe, name="flexkv-mooncake-readiness", daemon=True)
            try:
                worker.start()
            except BaseException:
                slots.release()
                raise
            completed = wait((ready,), timeout=max(0.0, deadline - time.perf_counter())).done
            if completed and ready.result() and time.perf_counter() < deadline:
                flexkv_logger.info(
                    "[MooncakeStoreClient] Mooncake store server started successfully."
                )
                return

        message = "[MooncakeStoreClient] Launch mooncake store server timeout"
        flexkv_logger.error(message)
        raise ValueError(message)

    def _check_server_until(self, start_time: float, deadline: float) -> bool:
        # Segment providers mount their own pool; only pure clients must wait for
        # an existing segment to show up in the master metrics endpoint.
        require_existing_segments = self._config.global_segment_size == 0

        while time.perf_counter() < deadline:
            # Re-resolve the leader every round, within the same readiness budget.
            master_server_ip = self._resolve_master_host(deadline)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if master_server_ip is None:
                master_view = MASTER_VIEW_KEY_TEMPLATE.format(cluster_id=self._cluster_id())
                detail = (
                    f"waiting for mooncake master election (no {master_view} in etcd "
                    f"at {self._config.master_addr})"
                )
            else:
                segments_url = (
                    f"http://{master_server_ip}:"
                    f"{self._config.master_metrics_port}/get_all_segments"
                )
                try:
                    response = requests.get(segments_url, timeout=min(3.0, remaining))
                except Exception:
                    detail = f"{segments_url} unreachable"
                else:
                    if time.perf_counter() >= deadline:
                        break
                    status_code = getattr(response, "status_code", 200)
                    if status_code != 200:
                        detail = f"{segments_url} returned HTTP {status_code}"
                    elif require_existing_segments and not (response.text or "").strip():
                        detail = f"no segment mounted yet at {segments_url}"
                    else:
                        return True

            now = time.perf_counter()
            flexkv_logger.info(
                "[MooncakeStoreClient] Waiting for readiness (%s), elapsed %.2f seconds.",
                detail,
                now - start_time,
            )
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            time.sleep(min(3.0, remaining))

        return False

    def warm_up(self):
        self._ensure_current_process()
        flexkv_logger.info(
            "[MooncakeStoreClient] Warmup the mooncake store server by writing a 4KB warmup value to the store."
        )
        warmup_key = "flexkv_mooncake_store_warmup_key" + uuid.uuid4().hex
        warmup_value = bytes(4 * 1024)  # 4 KB
        # Retry logic to handle Transfer Engine startup race condition
        max_retries = 10
        retry_delay = 1.0  # seconds
        for attempt in range(max_retries):
            ret = self._store.put(warmup_key, warmup_value)
            if ret == 0:
                break
            flexkv_logger.warning(
                f"[MooncakeStoreClient] Warmup put failed (attempt {attempt + 1}/{max_retries}), "
                f"ret={ret}, retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)
        else:
            raise RuntimeError(
                f"[MooncakeStoreClient] Warmup put failed after {max_retries} attempts, "
                "Transfer Engine might not be ready"
            )

        try:
            if self._store.is_exist(warmup_key) != 1:
                raise RuntimeError("[MooncakeStoreClient] Warmup put verification failed")
            if self._store.get(warmup_key) != warmup_value:
                raise RuntimeError("[MooncakeStoreClient] Warmup get verification failed")
        finally:
            remove_fn = getattr(self._store, "remove", None)
            if callable(remove_fn):
                with suppress(Exception):
                    remove_fn(warmup_key)

    def register_buffer(
        self,
        tensor_or_ptr: Union[torch.Tensor, int],  # ensure the params type
        size: int = 0,
    ) -> None:
        """Register a pinned CPU tensor (or raw ptr + size) with the store for zero-copy RDMA.

        Parameters
        ----------
        tensor_or_ptr:
            Either a ``torch.Tensor`` (ptr and size are derived automatically)
            or a raw integer pointer (``size`` must be provided).
        size:
            Byte size of the region.  Ignored when ``tensor_or_ptr`` is a tensor.
        """
        self._ensure_setup()
        if isinstance(tensor_or_ptr, torch.Tensor):
            ptr: int = tensor_or_ptr.data_ptr()
            size = tensor_or_ptr.numel() * tensor_or_ptr.element_size()
        else:
            ptr = int(tensor_or_ptr)
        entry = self._shared_entry
        assert entry is not None
        with entry.buffer_lock:
            registered_size, owners = entry.registered_buffers.get(ptr, (size, 0))
            if registered_size != size:
                raise ValueError(f"Buffer 0x{ptr:x} already registered with size {registered_size}")
            if ptr in self._registered_buffers:
                return
            if owners == 0:
                ret_code = entry.store.register_buffer(ptr, size)
                if ret_code != 0:
                    message = f"[MooncakeStoreClient] register_buffer failed with error code: {ret_code}"
                    flexkv_logger.error(message)
                    raise RuntimeError(message)
            entry.registered_buffers[ptr] = (size, owners + 1)
            self._registered_buffers[ptr] = size
        flexkv_logger.info(
            f"[MooncakeStoreClient] Registered buffer ptr=0x{ptr:x} size={size}"
        )

    def unregister_buffer(self, buffer_or_ptr: Union[torch.Tensor, int]) -> None:
        """Unregister a buffer from the store."""
        self._ensure_setup()
        if isinstance(buffer_or_ptr, torch.Tensor):
            ptr = buffer_or_ptr.data_ptr()
        else:
            ptr = int(buffer_or_ptr)
        entry = self._shared_entry
        assert entry is not None
        with entry.buffer_lock:
            if ptr not in self._registered_buffers:
                raise ValueError(f"Buffer 0x{ptr:x} is not registered by this client")
            size, owners = entry.registered_buffers[ptr]
            if owners == 1:
                ret_code = entry.store.unregister_buffer(ptr)
                if ret_code != 0:
                    message = f"[MooncakeStoreClient] unregister_buffer failed with error code: {ret_code}"
                    flexkv_logger.error(message)
                    raise RuntimeError(message)
                del entry.registered_buffers[ptr]
            else:
                entry.registered_buffers[ptr] = (size, owners - 1)
            del self._registered_buffers[ptr]
        flexkv_logger.info(f"[MooncakeStoreClient] Unregistered buffer ptr=0x{ptr:x}")

    def run_bounded_metadata_rpc(
        self, fn, *args, timeout_s: Optional[float] = None
    ) -> Tuple[bool, Any]:
        self._ensure_setup()
        return run_client_bounded_metadata_rpc(self, fn, *args, timeout_s=timeout_s)

    def close_metadata_rpc_guard(self) -> None:
        self._ensure_current_process()
        close_client_bounded_metadata_rpc(self)
        prompt_owner = getattr(self, "_prompt_probe_rpc_owner", None)
        if prompt_owner is not None:
            close_client_bounded_metadata_rpc(prompt_owner)

    def put(self, key: str, buffer_ptr: int, buffer_size: int) -> bool:
        """Write a KV block to the store."""
        self._ensure_setup()
        assert (
            buffer_ptr is not None and buffer_size is not None
        ), "[MooncakeStoreClient] buffer_ptr and buffer_size must be provided"
        ok, exist_results = self.run_bounded_metadata_rpc(self.batch_exists_impl, [key])
        if not ok or exist_results is None or len(exist_results) != 1:
            return False
        status = int(exist_results[0])
        if status == 1:
            flexkv_logger.info(
                f"[MooncakeStoreClient] key {key} already exists, skip put"
            )
            return True
        if status != 0:
            flexkv_logger.warning(
                f"[MooncakeStoreClient] skip put for key {key}: metadata status={status}"
            )
            return False
        ret_code = self._store.batch_put_from([key], [buffer_ptr], [buffer_size])

        if isinstance(ret_code, (list, tuple)):
            return len(ret_code) == 1 and ret_code[0] == 0
        return ret_code == 0

    def batch_put(
        self,
        key_strs: list[str],
        buffer_ptrs: list[int],
        buffer_sizes: list[int],
    ) -> List[bool]:
        self._ensure_setup()
        assert buffer_ptrs is not None and buffer_sizes is not None
        assert len(key_strs) == len(buffer_ptrs) == len(buffer_sizes)
        if not key_strs:
            return []

        ok, exist_results = self.run_bounded_metadata_rpc(self.batch_exists_impl, key_strs)
        if not ok or exist_results is None or len(exist_results) != len(key_strs):
            flexkv_logger.warning(
                "[MooncakeStoreClient] batch_put skipped: metadata query unavailable or invalid"
            )
            return [False] * len(key_strs)
        flexkv_logger.info(f"[MooncakeStoreClient] batch_put exist_results: {exist_results}")
        set_keys = []
        set_buffer_ptrs = []
        set_buffer_sizes = []
        set_indices = []
        set_results = [-1] * len(key_strs)
        total_size = 0
        for i in range(len(key_strs)):
            status = int(exist_results[i])
            if status == 1:
                set_results[i] = 0
            elif status == 0:
                set_keys.append(key_strs[i])
                set_buffer_ptrs.append(buffer_ptrs[i])
                set_buffer_sizes.append(buffer_sizes[i])
                set_indices.append(i)
                total_size += buffer_sizes[i]
            else:
                # Negative / unexpected status means query failed; keep -1 (False)
                # and skip remote write to avoid amplifying pressure on errors.
                set_results[i] = -1

        if len(set_keys) > 0:
            start_time = time.perf_counter()
            put_results = self.zero_copy_put_impl(
                set_keys, set_buffer_ptrs, set_buffer_sizes
            )
            end_time = time.perf_counter()
            flexkv_logger.info(
                f"[MooncakeStoreClient] batch_put: "
                f"{len(set_keys)} keys put in {end_time - start_time:.2f} seconds"
            )
            for i in range(len(set_indices)):
                set_results[set_indices[i]] = put_results[i]
        return self._check_success(set_results, is_set_operate=True)

    def get(self, key: str, buffer_ptr: int, buffer_size: int) -> bool:
        """Read a KV block from the store."""
        self._ensure_setup()
        assert buffer_ptr is not None and buffer_size is not None
        return self.batch_get([key], [buffer_ptr], [buffer_size])[0]

    def _ensure_get_state(self) -> threading.Condition:
        cond = getattr(self, "_get_cond", None)
        if cond is None:
            lock = getattr(self, "_get_lock", None)
            if lock is None:
                lock = self._get_lock = threading.Lock()
            cond = self._get_cond = threading.Condition(lock)
            self._inflight_get_calls = 0
            self._escaped_get_calls = 0
            self._inflight_get_bytes = 0
            self._escaped_get_bytes = 0
            self._active_outer_gets = 0
            self._escaped_outer_gets = 0
            self._next_outer_get_id = 0
            self._outer_get_calls = {}
            self._next_get_call_id = 0
            self._active_get_calls = {}
            self._quarantined_peers = {}
            self._suspect_peers = {}
            self._suspect_probing_peers = {}
            self._call_attributed_peers = {}
            self._peer_wedged_calls = {}
            self._peer_obs_seq = 0
            self._peer_obs_dirty = False
            self._peer_obs_new_quarantines = 0
            self._peer_obs_new_suspects = 0
            self._max_outer_get_lanes = max(4, int(getattr(self, "_get_concurrency", 1)))
            self._peer_suspect_ns = 50_000_000
            self._peer_suspect_min_bw_bps = 2.0e9
            self._peer_quarantine_ns = 10_000_000_000
            if not hasattr(self, "_get_closed"):
                self._get_closed = False
            if not hasattr(self, "_get_executor"):
                self._get_executor = None
            if not hasattr(self, "_get_concurrency"):
                self._get_concurrency = 1
        return cond

    def _effective_suspect_ns(self, nbytes: int) -> int:
        base_ns = self._peer_suspect_ns
        if base_ns <= 0:
            return 0
        min_bw_bps = getattr(self, "_peer_suspect_min_bw_bps", 0.0)
        if min_bw_bps > 0.0 and nbytes > 0:
            return base_ns + int(nbytes * 1_000_000_000 / min_bw_bps)
        return base_ns

    @staticmethod
    def _is_clean_sdk_get_return(raw: Any, sizes: List[int]) -> bool:
        return (
            isinstance(raw, (list, tuple))
            and len(raw) == len(sizes)
            and all(
                isinstance(actual, (int, np.integer))
                and not isinstance(actual, bool)
                and not _is_mooncake_get_transport_error(actual, expected)
                for actual, expected in zip(raw, sizes, strict=True)
            )
        )

    def _clear_recovered_peer_locked(self, peer: str) -> None:
        if (peer in self._peer_wedged_calls
                or (peer not in self._suspect_peers and peer not in self._quarantined_peers)):
            return
        if self._active_get_calls and self._peer_suspect_ns > 0:
            self._promote_stuck_calls_locked(time.perf_counter_ns())
            # An escaped call whose metadata has not arrived can still involve
            # this peer. Keep the fault state until its attribution or drain.
            if any(
                rec[3] and cid not in self._call_attributed_peers
                for cid, rec in self._active_get_calls.items()
            ):
                return
        cleared_q = self._quarantined_peers.pop(peer, None) is not None
        cleared_s = self._suspect_peers.pop(peer, None) is not None
        if cleared_q or cleared_s:
            self._mark_peer_obs_dirty_locked()

    def _mark_peer_obs_dirty_locked(
        self, *, new_quarantines: int = 0, new_suspects: int = 0
    ) -> None:
        self._peer_obs_dirty = True
        if new_quarantines > 0:
            self._peer_obs_new_quarantines = (
                getattr(self, "_peer_obs_new_quarantines", 0) + new_quarantines
            )
        if new_suspects > 0:
            self._peer_obs_new_suspects = (
                getattr(self, "_peer_obs_new_suspects", 0) + new_suspects
            )

    def _take_peer_obs_snapshot_locked(self):
        if not getattr(self, "_peer_obs_dirty", False):
            return None
        self._peer_obs_dirty = False
        seq = getattr(self, "_peer_obs_seq", 0) + 1
        self._peer_obs_seq = seq
        new_q = getattr(self, "_peer_obs_new_quarantines", 0)
        new_s = getattr(self, "_peer_obs_new_suspects", 0)
        self._peer_obs_new_quarantines = 0
        self._peer_obs_new_suspects = 0
        return (
            seq,
            frozenset(self._quarantined_peers),
            frozenset(self._suspect_peers),
            int(self._escaped_get_calls),
            int(getattr(self, "_escaped_get_bytes", 0)),
            new_q,
            new_s,
        )

    def _publish_peer_obs(self, snap) -> None:
        if snap is None:
            return
        seq, q_peers, s_peers, escaped_calls, escaped_bytes, new_q, new_s = snap
        get_l3_fault_observer().update_peer_fault_state(
            id(self),
            seq=seq,
            quarantined_peers=q_peers,
            suspect_peers=s_peers,
            escaped_get_calls=escaped_calls,
            escaped_get_bytes=escaped_bytes,
            new_quarantines=new_q,
            new_suspects=new_s,
        )

    def _prune_peer_ttl_locked(self, now_ns: int) -> None:
        wedged_map = getattr(self, "_peer_wedged_calls", None) or {}
        if self._quarantined_peers:
            expired = [
                p
                for p, exp_ns in self._quarantined_peers.items()
                if now_ns >= exp_ns and not wedged_map.get(p)
            ]
            if expired:
                for p in expired:
                    self._quarantined_peers.pop(p, None)
                    if self._peer_quarantine_ns > 0:
                        self._suspect_peers[p] = now_ns + self._peer_quarantine_ns
                self._mark_peer_obs_dirty_locked()
        if self._suspect_peers:
            expired_s = [
                p
                for p, exp_ns in self._suspect_peers.items()
                if now_ns >= exp_ns and not wedged_map.get(p)
            ]
            if expired_s:
                for p in expired_s:
                    self._suspect_peers.pop(p, None)
                self._mark_peer_obs_dirty_locked()

    def _promote_stuck_calls_locked(self, now_ns: int) -> Optional[int]:
        """Mark calls exceeding their byte-scaled suspect threshold as escaped; return next due ns."""
        suspect_ns = self._peer_suspect_ns
        if suspect_ns <= 0:
            return None
        earliest_due: Optional[int] = None
        for rec in self._active_get_calls.values():
            if rec[3]:
                continue
            due_ns = rec[0] + rec[6]
            if now_ns >= due_ns:
                rec[3] = True
                self._escaped_get_calls += 1
                self._escaped_get_bytes += rec[5]
                self._mark_peer_obs_dirty_locked()
                outer_id = rec[4]
                outer_rec = self._outer_get_calls.get(outer_id)
                if outer_rec is not None and not outer_rec[1]:
                    outer_rec[1] = True
                    self._escaped_outer_gets += 1
            elif earliest_due is None or due_ns < earliest_due:
                earliest_due = due_ns
        for outer_rec in self._outer_get_calls.values():
            if outer_rec[1] or outer_rec[0] <= 0:
                continue
            outer_due_ns = outer_rec[0] + outer_rec[2]
            if now_ns >= outer_due_ns:
                outer_rec[1] = True
                self._escaped_outer_gets += 1
            elif earliest_due is None or outer_due_ns < earliest_due:
                earliest_due = outer_due_ns
        return earliest_due

    def has_peer_fault_state(self) -> bool:
        self._ensure_setup()
        cond = getattr(self, "_get_cond", None)
        if cond is None:
            return False
        if (
            not self._quarantined_peers
            and not self._suspect_peers
            and not self._active_get_calls
        ):
            return False
        now_ns = time.perf_counter_ns()
        suspect_ns = self._peer_suspect_ns
        with cond:
            self._prune_peer_ttl_locked(now_ns)
            peer_snap = self._take_peer_obs_snapshot_locked()
            if self._quarantined_peers or self._suspect_peers:
                result = True
            else:
                result = bool(
                    suspect_ns > 0
                    and any((now_ns - rec[0]) >= rec[6] for rec in self._active_get_calls.values())
                )
        self._publish_peer_obs(peer_snap)
        return result

    def all_read_lanes_wedged(self, max_lanes: int) -> bool:
        self._ensure_setup()
        cond = getattr(self, "_get_cond", None)
        if cond is None:
            return False
        now_ns = time.perf_counter_ns()
        with cond:
            self._promote_stuck_calls_locked(now_ns)
            peer_snap = self._take_peer_obs_snapshot_locked()
            wedged = self._escaped_get_calls >= max(1, int(max_lanes))
        self._publish_peer_obs(peer_snap)
        return wedged

    def oldest_active_get_age(self) -> Optional[Tuple[int, float]]:
        """Return the SDK call ID and age in seconds for the watchdog."""
        if not self._active_get_calls:
            return None
        with self._get_cond:
            if not self._active_get_calls:
                return None
            call_id, record = min(self._active_get_calls.items(), key=lambda call: call[1][0])
            return call_id, (time.perf_counter_ns() - record[0]) / 1e9

    def shutdown_get_workers(self) -> None:
        """Drain all SDK calls before the worker unregisters destination MRs."""
        if self._init_pid != os.getpid():
            return
        cond = self._ensure_get_state()
        with cond:
            self._get_closed = True
            cond.notify_all()
            while self._inflight_get_calls > 0:
                cond.wait(timeout=0.05)
            executor = self._get_executor
            self._get_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        get_l3_fault_observer().remove_peer_client(id(self))
        self.close_metadata_rpc_guard()

    def _lookup_key_peers(self, keys: List[str]) -> Optional[dict[str, Tuple[str, ...]]]:
        store = getattr(self, "_store", None)
        if store is None or not keys:
            return None
        batch_fn = getattr(store, "batch_get_replica_desc", None)
        single_fn = getattr(store, "get_replica_desc", None)
        if not callable(batch_fn) and not callable(single_fn):
            return None

        def _fetch(ks: List[str]) -> dict[str, Tuple[str, ...]]:
            if callable(batch_fn):
                raw_map = batch_fn(ks)
                if not isinstance(raw_map, dict):
                    return {}
                return {k: _extract_replica_peers(raw_map.get(k)) for k in ks}
            return {k: _extract_replica_peers(single_fn(k)) for k in ks}

        ok, peer_map = self.run_bounded_metadata_rpc(_fetch, list(keys))
        return peer_map if ok and isinstance(peer_map, dict) else None

    def _refresh_peer_fault_state(self, now_ns: int) -> bool:
        cond = self._ensure_get_state()
        stuck_batches: List[Tuple[int, Tuple[str, ...]]] = []
        suspect_ns = self._peer_suspect_ns
        retry_backoff_ns = min(max(suspect_ns, 10_000_000), 200_000_000)
        peer_snap = None
        with cond:
            self._prune_peer_ttl_locked(now_ns)
            self._promote_stuck_calls_locked(now_ns)
            if suspect_ns > 0:
                for cid, rec in self._active_get_calls.items():
                    if (now_ns - rec[0]) >= rec[6] and now_ns >= rec[2]:
                        rec[2] = now_ns + retry_backoff_ns
                        stuck_batches.append((cid, rec[1]))
            has_fault = bool(
                self._quarantined_peers
                or self._suspect_peers
                or self._escaped_get_calls > 0
            )
            if not stuck_batches:
                peer_snap = self._take_peer_obs_snapshot_locked()
        self._publish_peer_obs(peer_snap)
        published_in_loop = False
        for cid, stuck_keys in stuck_batches:
            peer_map = self._lookup_key_peers(list(stuck_keys))
            if not peer_map or any(not peer_map.get(key) for key in stuck_keys):
                # A partial descriptor reply cannot identify the culprit or
                # certify a fully attributed lane for the extra GET budget.
                continue
            involved = {p for peers in peer_map.values() for p in peers if p}
            if not involved:
                continue
            commit_ns = time.perf_counter_ns()
            peer_snap = None
            with cond:
                # Re-verify the call is STILL stuck in C++ before quarantining:
                # if it finished while replica descriptors were fetched, do not blame the peer.
                if cid not in self._active_get_calls:
                    continue
                self._active_get_calls[cid][2] = 1 << 62
                attr_map = getattr(self, "_call_attributed_peers", None)
                if attr_map is None:
                    attr_map = self._call_attributed_peers = {}
                wedged_map = getattr(self, "_peer_wedged_calls", None)
                if wedged_map is None:
                    wedged_map = self._peer_wedged_calls = {}
                attr_map.setdefault(cid, set()).update(involved)
                for p in involved:
                    wedged_map.setdefault(p, set()).add(cid)
                if len(involved) == 1 and self._peer_quarantine_ns > 0:
                    sole_peer = next(iter(involved))
                    was_q = sole_peer in self._quarantined_peers
                    self._quarantined_peers[sole_peer] = commit_ns + self._peer_quarantine_ns
                    self._suspect_peers.pop(sole_peer, None)
                    self._mark_peer_obs_dirty_locked(new_quarantines=0 if was_q else 1)
                elif self._peer_quarantine_ns > 0:
                    exp_ns = commit_ns + self._peer_quarantine_ns
                    added_suspects = 0
                    for p in involved:
                        if p not in self._suspect_peers:
                            added_suspects += 1
                        self._suspect_peers[p] = exp_ns
                    self._mark_peer_obs_dirty_locked(new_suspects=added_suspects)
                has_fault = True
                peer_snap = self._take_peer_obs_snapshot_locked()
            if peer_snap is not None:
                published_in_loop = True
                self._publish_peer_obs(peer_snap)
        if stuck_batches and not published_in_loop:
            with cond:
                trailing_snap = self._take_peer_obs_snapshot_locked()
            self._publish_peer_obs(trailing_snap)
        return has_fault

    def _invoke_sdk_get(
        self,
        sub_keys: List[str],
        sub_ptrs: List[int],
        sub_sizes: List[int],
        batch_cost: int,
        raw_bytes: Optional[int] = None,
        outer_id: int = 0,
        enforce_budget: bool = False,
        recovery_peer: str = "",
    ) -> List[Optional[int]]:
        cond = self._ensure_get_state()
        max_bytes = int(getattr(self, "_get_max_inflight_bytes", 0) or 0)
        max_concurrency = max(1, int(getattr(self, "_get_concurrency", 1) or 1))
        max_lanes = max(
            int(getattr(self, "_max_outer_get_lanes", 4) or 4),
            max_concurrency,
        )
        suspect_ns = self._peer_suspect_ns
        peer_snap = None
        fail_open = False
        closed_err = False
        with cond:
            while not self._get_closed:
                now_ns = time.perf_counter_ns() if (suspect_ns > 0 and self._inflight_get_calls > 0) else 0
                earliest_due = (
                    self._promote_stuck_calls_locked(now_ns)
                    if now_ns
                    else None
                )
                healthy_active = self._inflight_get_calls - self._escaped_get_calls
                healthy_inflight_bytes = max(
                    0,
                    self._inflight_get_bytes - getattr(self, "_escaped_get_bytes", 0),
                )
                bytes_blocked = (
                    enforce_budget
                    and max_bytes > 0
                    and healthy_active > 0
                    and (healthy_inflight_bytes + batch_cost > max_bytes)
                )
                lanes_blocked = self._inflight_get_calls >= max_lanes
                conc_blocked = healthy_active >= max_concurrency
                if not (bytes_blocked or lanes_blocked or conc_blocked):
                    break
                # One extra GET is allowed for a known healthy peer once all
                # regular lanes are wedged and attributed. Keep their buffers
                # owned by the original calls and fail fast at the hard cap.
                if healthy_active == 0 and lanes_blocked:
                    if (
                        recovery_peer
                        and self._inflight_get_calls == max_lanes
                        and len(self._call_attributed_peers) == self._inflight_get_calls
                        and recovery_peer not in self._peer_wedged_calls
                        and recovery_peer not in self._quarantined_peers
                        and recovery_peer not in self._suspect_peers
                    ):
                        break
                    fail_open = True
                    break
                if earliest_due is not None and now_ns:
                    wait_s = max(0.0005, (earliest_due - now_ns) / 1e9)
                    cond.wait(timeout=wait_s)
                else:
                    cond.wait()
            if fail_open:
                peer_snap = self._take_peer_obs_snapshot_locked()
            elif self._get_closed:
                closed_err = True
                peer_snap = self._take_peer_obs_snapshot_locked()
            else:
                # The watchdog also uses this timestamp when peer isolation is disabled.
                start_ns = time.perf_counter_ns()
                call_suspect_ns = (
                    self._effective_suspect_ns(
                        sum(sub_sizes) if raw_bytes is None else raw_bytes
                    )
                    if suspect_ns > 0
                    else 0
                )
                self._inflight_get_calls += 1
                self._inflight_get_bytes += batch_cost
                call_id = self._next_get_call_id
                self._next_get_call_id += 1
                self._active_get_calls[call_id] = [
                    start_ns,
                    tuple(sub_keys),
                    0,
                    False,
                    outer_id,
                    batch_cost,
                    call_suspect_ns,
                ]
                if self._active_outer_gets > 1:
                    cond.notify_all()
                peer_snap = self._take_peer_obs_snapshot_locked()
        self._publish_peer_obs(peer_snap)
        if fail_open:
            return [None] * len(sub_keys)
        if closed_err:
            raise RuntimeError("Mooncake Get workers are closed")
        raw = None
        try:
            raw = self.zero_copy_get_impl(sub_keys, sub_ptrs, sub_sizes)
            return raw
        finally:
            peer_snap_end = None
            with cond:
                rec = self._active_get_calls.pop(call_id, None)
                if rec is not None and rec[3]:
                    self._escaped_get_calls = max(0, self._escaped_get_calls - 1)
                    self._escaped_get_bytes = max(
                        0, getattr(self, "_escaped_get_bytes", 0) - rec[5]
                    )
                    self._mark_peer_obs_dirty_locked()
                attr_peers = getattr(self, "_call_attributed_peers", {}).pop(call_id, None)
                if attr_peers:
                    clean_return = self._is_clean_sdk_get_return(raw, sub_sizes)
                    wedged_map = getattr(self, "_peer_wedged_calls", {})
                    for p in attr_peers:
                        cset = wedged_map.get(p)
                        if cset is not None:
                            cset.discard(call_id)
                            if not cset:
                                wedged_map.pop(p, None)
                        if clean_return:
                            self._clear_recovered_peer_locked(p)
                self._inflight_get_calls -= 1
                self._inflight_get_bytes -= batch_cost
                cond.notify_all()
                peer_snap_end = self._take_peer_obs_snapshot_locked()
            self._publish_peer_obs(peer_snap_end)

    def _read_get_subbatch(
        self, keys, pointers, sizes, batch_cost, raw_bytes, outer_id, enforce_budget,
        *, preserve_partial, recovery_peer="", submission: Optional[_GetSubmission] = None,
    ) -> Tuple[List[Optional[int]], bool]:
        if submission is not None:
            submission.ready.wait()
            if not submission.accepted:
                return [], False
        try:
            raw = self._invoke_sdk_get(
                keys, pointers, sizes, batch_cost, raw_bytes, outer_id, enforce_budget,
                recovery_peer=recovery_peer,
            )
            if len(raw) != len(keys):
                raise RuntimeError("Mooncake Get result count does not match request")
        except Exception:
            if not preserve_partial:
                raise
            # The synchronous SDK call has returned or raised. Never expose
            # unverified destinations, even when part of this subbatch was written.
            flexkv_logger.warning("Mooncake Get subbatch failed (%d keys)", len(keys), exc_info=True)
            return [None] * len(keys), True
        codes = [
            int(code) if isinstance(code, (int, np.integer)) and not isinstance(code, bool) else None
            for code in raw
        ]
        return codes, False

    def batch_get(
        self, key_strs: List[str], buffer_ptrs: List[int], buffer_sizes: List[int]
    ) -> List[bool]:
        codes = self._get_codes(key_strs, buffer_ptrs, buffer_sizes, preserve_partial=False)
        return [code == size for code, size in zip(codes, buffer_sizes, strict=True)]

    def batch_get_with_errors(
        self, key_strs: List[str], buffer_ptrs: List[int], buffer_sizes: List[int]
    ) -> Tuple[List[bool], bool]:
        """Return byte-exact successes and whether any failure was not a known miss."""
        codes = self.batch_get_with_status(key_strs, buffer_ptrs, buffer_sizes)
        return (
            [code == size for code, size in zip(codes, buffer_sizes, strict=True)],
            any(
                _is_mooncake_get_transport_error(code, size)
                for code, size in zip(codes, buffer_sizes, strict=True)
            ),
        )

    def batch_get_with_status(
        self, key_strs: List[str], buffer_ptrs: List[int], buffer_sizes: List[int]
    ) -> List[Optional[int]]:
        """Return bytes or the SDK error per key; None means skipped or unverified."""
        return self._get_codes(key_strs, buffer_ptrs, buffer_sizes, preserve_partial=True)

    def _get_codes(self, key_strs, buffer_ptrs, buffer_sizes, *, preserve_partial) -> List[Optional[int]]:
        self._ensure_setup()
        codes = self._batch_get_bounded(
            key_strs, buffer_ptrs, buffer_sizes, preserve_partial=preserve_partial,
        )
        if self._bw_limit_bps > 0:
            if not self._query_only:
                total_bytes = sum(
                    size for size, code in zip(buffer_sizes, codes, strict=True) if code == size
                )
                if total_bytes:
                    needed_s = total_bytes / self._bw_limit_bps
                    with self._bw_lock:
                        now = time.monotonic()
                        target = max(now, self._bw_next_free_ts) + needed_s
                        self._bw_next_free_ts = target
                        sleep_s = target - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
        return codes

    def _batch_get_bounded(
        self,
        key_strs: List[str],
        buffer_ptrs: List[int],
        buffer_sizes: List[int],
        *,
        preserve_partial: bool,
    ) -> List[Optional[int]]:
        """Bounded reads with ordered per-key statuses and fault-only peer isolation.

        All accepted futures drain even after an exception or submission error.
        Callers cannot recycle or publish their destination blocks early.
        """
        cond = self._ensure_get_state()
        with cond:
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
        if not (len(key_strs) == len(buffer_ptrs) == len(buffer_sizes)):
            raise ValueError("Mooncake Get vector lengths differ")
        if not key_strs:
            return []
        limit = self._config.max_get_batch_bytes
        max_bytes = int(getattr(self, "_get_max_inflight_bytes", 0) or 0)
        costs = []
        total_bytes = 0
        for size in buffer_sizes:
            if size <= 0:
                raise ValueError("Mooncake Get sizes must be positive")
            size = int(size)
            total_bytes += size
            costs.append(((size + 4095) // 4096) * 4096 + 8192)
        if limit and any(cost > limit for cost in costs):
            raise ValueError("A Mooncake Get object exceeds max_get_batch_bytes")
        if self._get_concurrency > 1 and max_bytes > 0 and any(cost > max_bytes for cost in costs):
            raise ValueError("A Mooncake Get object exceeds the aggregate padded-byte budget")

        # Serialize healthy outer callers so normal operation preserves exact
        # FLEXKV_MOONCAKE_GET_CONCURRENCY and cannot stampede all read lanes into
        # a newly dead peer before _peer_suspect_ns elapses. Once an outer call
        # exceeds _peer_suspect_ns, it escapes its healthy outer slot so waiting
        # callers wake up, attribute/quarantine the dead peer, and proceed.
        suspect_ns = self._peer_suspect_ns
        max_outer = max(1, int(getattr(self, "_max_outer_get_lanes", 4) or 4))
        # Decode can admit one extra call for an independently attributed
        # healthy peer. The SDK lane budget still limits peer-isolated reads.
        if getattr(self._config, "get_recovery_lane", False):
            max_outer += 1
        outer_fail_open = False
        with cond:
            while self._active_outer_gets and not self._get_closed:
                now_ns = time.perf_counter_ns() if suspect_ns > 0 else 0
                earliest_due = self._promote_stuck_calls_locked(now_ns) if now_ns else None
                if self._escaped_outer_gets >= max_outer:
                    outer_fail_open = True
                    break
                if self._active_outer_gets == self._escaped_outer_gets:
                    break
                if earliest_due is not None and now_ns:
                    cond.wait(timeout=max(0.0005, (earliest_due - now_ns) / 1e9))
                else:
                    cond.wait()
            outer_closed = self._get_closed
            if not outer_fail_open and not outer_closed:
                outer_id = self._next_outer_get_id + 1
                self._next_outer_get_id = outer_id
                self._active_outer_gets += 1
                outer_start_ns = time.perf_counter_ns() if suspect_ns > 0 else 0
                outer_suspect_ns = self._effective_suspect_ns(total_bytes) if suspect_ns > 0 else 0
                self._outer_get_calls[outer_id] = [outer_start_ns, False, outer_suspect_ns]
                need_fault_check = bool(
                    self._quarantined_peers
                    or self._suspect_peers
                    or self._escaped_get_calls > 0
                    or self._escaped_outer_gets > 0
                )
            peer_snap = self._take_peer_obs_snapshot_locked()
        self._publish_peer_obs(peer_snap)
        if outer_fail_open:
            return [None] * len(key_strs)
        if outer_closed:
            raise RuntimeError("Mooncake Get workers are closed")

        try:
            if need_fault_check:
                now_ns = time.perf_counter_ns()
                if self._refresh_peer_fault_state(now_ns):
                    return self._batch_get_peer_isolated(
                        key_strs,
                        buffer_ptrs,
                        buffer_sizes,
                        costs,
                        limit,
                        now_ns,
                        outer_id,
                        preserve_partial=preserve_partial,
                    )

            if self._get_executor is not None:
                return self._parallel_get(
                    key_strs,
                    buffer_ptrs,
                    buffer_sizes,
                    costs,
                    limit,
                    outer_id,
                    preserve_partial=preserve_partial,
                )
            with cond:
                enforce_budget = self._escaped_get_calls > 0
            eff_limit = (
                (min(limit, max_bytes) if limit else max_bytes)
                if (enforce_budget and max_bytes > 0)
                else limit
            )
            batches = []
            start = 0
            while start < len(key_strs):
                end, cost, raw_bytes = start, 0, 0
                while end < len(key_strs) and (not eff_limit or cost + costs[end] <= eff_limit):
                    cost += costs[end]
                    raw_bytes += int(buffer_sizes[end])
                    end += 1
                if end == start:
                    return [None] * len(key_strs)
                batches.append((start, end, cost, raw_bytes))
                start = end
            results = []
            for begin, end, batch_cost, raw_bytes in batches:
                codes, _ = self._read_get_subbatch(
                    key_strs[begin:end],
                    buffer_ptrs[begin:end],
                    buffer_sizes[begin:end],
                    batch_cost,
                    raw_bytes,
                    outer_id,
                    enforce_budget,
                    preserve_partial=preserve_partial,
                )
                results.extend(codes)
            return results
        finally:
            with cond:
                outer_rec = self._outer_get_calls.pop(outer_id, None)
                if outer_rec is not None and outer_rec[1]:
                    self._escaped_outer_gets = max(0, self._escaped_outer_gets - 1)
                self._active_outer_gets = max(0, self._active_outer_gets - 1)
                cond.notify_all()

    def _batch_get_peer_isolated(
        self,
        keys: List[str],
        pointers: List[int],
        sizes: List[int],
        costs: List[int],
        limit: int,
        now_ns: int,
        outer_id: int,
        *,
        preserve_partial: bool,
    ) -> List[Optional[int]]:
        peer_map = self._lookup_key_peers(keys)
        if peer_map is None:
            # Fault state is active and Master replica metadata is unreachable:
            # fail open so callers never enter blind C++ Get on a dead peer/Master.
            return [None] * len(keys)
        cond = self._ensure_get_state()
        with cond:
            self._prune_peer_ttl_locked(now_ns)
            quarantined = set(self._quarantined_peers)
            suspect = set(self._suspect_peers)
            peer_snap = self._take_peer_obs_snapshot_locked()
        self._publish_peer_obs(peer_snap)

        max_bytes = int(getattr(self, "_get_max_inflight_bytes", 0) or 0)
        eff_limit = (min(limit, max_bytes) if limit else max_bytes) if max_bytes > 0 else limit
        results: List[Optional[int]] = [None] * len(keys)
        peer_groups: dict[str, List[int]] = {}
        for idx, key in enumerate(keys):
            peers = peer_map.get(key) or ()
            # Skip missing/unattributed keys and any key touching a quarantined
            # replica (the SDK selects replicas internally and could pick the dead one).
            # For multi-replica keys, also skip if any replica is suspect because
            # batch_get_into cannot pin a healthy replica and would bypass the
            # single-peer suspect probe cap.
            if not peers:
                continue
            if any(p in quarantined for p in peers):
                continue
            if len(peers) > 1 and any(p in suspect for p in peers):
                continue
            group_key = peers[0] if len(peers) == 1 else ""
            peer_groups.setdefault(group_key, []).append(idx)

        # Run known-healthy single-peer groups first, then multi-replica keys,
        # then suspect peers last so a slow suspect probe cannot delay healthy peers
        # in the same batch.
        ordered_groups = sorted(
            peer_groups.items(),
            key=lambda item: (
                0 if (item[0] and item[0] not in suspect) else (1 if not item[0] else 2)
            ),
        )

        probing_map = getattr(self, "_suspect_probing_peers", None)
        if probing_map is None:
            probing_map = self._suspect_probing_peers = {}

        for peer, indices in ordered_groups:
            claimed_probe = False
            if peer:
                skip_peer = False
                with cond:
                    self._prune_peer_ttl_locked(time.perf_counter_ns())
                    if peer in self._quarantined_peers:
                        skip_peer = True
                    elif peer in self._suspect_peers:
                        # Cap concurrent probes per suspect peer to 1 so a dead peer
                        # from an earlier mixed-peer batch cannot wedge multiple lanes.
                        if probing_map.get(peer, 0) >= 1:
                            skip_peer = True
                        else:
                            probing_map[peer] = 1
                            claimed_probe = True
                    peer_snap = self._take_peer_obs_snapshot_locked()
                self._publish_peer_obs(peer_snap)
                if skip_peer:
                    continue
            try:
                pos = 0
                while pos < len(indices):
                    end_pos = pos
                    batch_cost = raw_bytes = 0
                    while end_pos < len(indices) and (
                        not eff_limit or batch_cost + costs[indices[end_pos]] <= eff_limit
                    ):
                        idx = indices[end_pos]
                        batch_cost += costs[idx]
                        raw_bytes += int(sizes[idx])
                        end_pos += 1
                    if end_pos == pos:
                        # Single object exceeds eff_limit under fault budget: skip safely.
                        pos += 1
                        continue
                    sub_idx = indices[pos:end_pos]
                    pos = end_pos
                    sub_keys = [keys[i] for i in sub_idx]
                    sub_ptrs = [pointers[i] for i in sub_idx]
                    sub_sizes = [sizes[i] for i in sub_idx]
                    try:
                        raw, bad_reply = self._read_get_subbatch(
                            sub_keys,
                            sub_ptrs,
                            sub_sizes,
                            batch_cost,
                            raw_bytes,
                            outer_id,
                            True,
                            preserve_partial=preserve_partial,
                            recovery_peer=peer if getattr(self._config, "get_recovery_lane", False) else "",
                        )
                    except Exception:
                        if peer and self._peer_quarantine_ns > 0:
                            with cond:
                                was_q = peer in self._quarantined_peers
                                self._quarantined_peers[peer] = (
                                    time.perf_counter_ns() + self._peer_quarantine_ns
                                )
                                self._suspect_peers.pop(peer, None)
                                self._mark_peer_obs_dirty_locked(
                                    new_quarantines=0 if was_q else 1
                                )
                                peer_snap = self._take_peer_obs_snapshot_locked()
                            self._publish_peer_obs(peer_snap)
                        raise
                    clean_rpc = self._is_clean_sdk_get_return(raw, sub_sizes)
                    for idx_pos, code in zip(sub_idx, raw, strict=True):
                        results[idx_pos] = code
                    if peer:
                        stop_peer = False
                        with cond:
                            if clean_rpc:
                                self._clear_recovered_peer_locked(peer)
                            elif self._peer_quarantine_ns > 0 and (
                                bad_reply or peer in suspect
                            ):
                                was_q = peer in self._quarantined_peers
                                self._quarantined_peers[peer] = (
                                    time.perf_counter_ns() + self._peer_quarantine_ns
                                )
                                self._suspect_peers.pop(peer, None)
                                self._mark_peer_obs_dirty_locked(
                                    new_quarantines=0 if was_q else 1
                                )
                                stop_peer = True
                            peer_snap = self._take_peer_obs_snapshot_locked()
                        self._publish_peer_obs(peer_snap)
                        if stop_peer:
                            break
            finally:
                if claimed_probe:
                    with cond:
                        rem = probing_map.get(peer, 0) - 1
                        if rem > 0:
                            probing_map[peer] = rem
                        else:
                            probing_map.pop(peer, None)
                        cond.notify_all()
        return results

    def _parallel_get(
        self, keys, pointers, sizes, costs, limit, outer_id=0, *, preserve_partial: bool,
    ) -> List[Optional[int]]:
        if not keys:
            return []
        largest = max(costs)
        if largest > self._get_max_inflight_bytes:
            raise ValueError("A Mooncake Get object exceeds the aggregate padded-byte budget")
        concurrency = min(
            self._get_concurrency, len(keys), self._get_max_inflight_bytes // largest
        )
        share = self._get_max_inflight_bytes // concurrency
        # Preserve internal's padded per-call limit as well as the aggregate
        # budget. Public uses a raw-byte per-call limit; these are distinct.
        call_limit = min(limit, share) if limit else share
        max_objects = (len(keys) + concurrency - 1) // concurrency
        batches, start = [], 0
        while start < len(keys):
            end, cost, raw_bytes = start, 0, 0
            while (
                end < len(keys)
                and end - start < max_objects
                and cost + costs[end] <= call_limit
            ):
                cost += costs[end]
                raw_bytes += int(sizes[end])
                end += 1
            batches.append((start, end, cost, raw_bytes))
            start = end

        results: List[Optional[int]] = [None] * len(keys)
        pending, offset = {}, 0
        try:
            while offset < len(batches) or pending:
                while offset < len(batches) and len(pending) < concurrency:
                    begin, end, batch_cost, raw_bytes = batches[offset]
                    submission = _GetSubmission()
                    try:
                        future = self._get_executor.submit(
                            self._read_get_subbatch,
                            keys[begin:end],
                            pointers[begin:end],
                            sizes[begin:end],
                            batch_cost,
                            raw_bytes,
                            outer_id,
                            True,
                            preserve_partial=preserve_partial,
                            submission=submission,
                        )
                        pending[future] = (begin, end)
                        submission.accepted = True
                    except RuntimeError:
                        if not preserve_partial:
                            raise
                        flexkv_logger.warning("Mooncake Get executor rejected a subbatch", exc_info=True)
                        offset = len(batches)
                        break
                    finally:
                        # ThreadPoolExecutor may enqueue before starting a
                        # thread fails. Only an owned Future may touch buffers.
                        submission.ready.set()
                    offset += 1
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    begin, end = pending.pop(future)
                    codes, _ = future.result()
                    results[begin:end] = codes
        except BaseException:
            # No accepted SDK writer may outlive a failed batch_get call.
            for future in pending:
                with suppress(BaseException):
                    future.result()
            raise
        return results

    def batch_exists_bounded(
        self,
        keys_strs: list[str],
        *,
        timeout_s: Optional[float] = None,
    ) -> Optional[List[int]]:
        """Check prompt keys through a bounded lane independent of PUT metadata.

        Returns:
            Optional[List[int]]: per-key raw status codes (1=exists, 0=missing,
            -1=store error), or ``None`` if the metadata RPC timed out, bypassed
            because the lane is wedged/closing, raised an exception, or returned
            a mismatched length.
        """
        self._ensure_setup()
        if not keys_strs:
            return []
        ok, exist_results = run_client_bounded_metadata_rpc(
            self, self.batch_exists_impl, keys_strs,
            timeout_s=timeout_s, lane_owner=self._prompt_probe_rpc_owner,
        )
        if not ok or exist_results is None or len(exist_results) != len(keys_strs):
            flexkv_logger.warning(
                "[MooncakeStoreClient] batch_exists_bounded unavailable (ok=%s, keys=%d)",
                ok,
                len(keys_strs),
            )
            return None
        return [int(x) for x in exist_results]

    def batch_exists(self, keys_strs: list[str]) -> int:
        """
        Check existence of multiple keys in the store.
        Returns:
            int: longest prefix of keys that exist in the store.
        """
        self._ensure_setup()
        if not keys_strs:
            return 0
        ok, exit_results = self.run_bounded_metadata_rpc(
            self.batch_exists_impl, keys_strs
        )
        if not ok or exit_results is None or len(exit_results) != len(keys_strs):
            flexkv_logger.warning(
                "[MooncakeStoreClient] batch_exists unavailable (ok=%s, keys=%d)",
                ok,
                len(keys_strs),
            )
            return 0
        flexkv_logger.info(f"[MooncakeStoreClient] batch_exists, exit_results: {exit_results}")
        for i in range(len(keys_strs)):
            if exit_results[i] != 1:
                return i

        return len(keys_strs)

    def exists(self, key: str) -> bool:
        """Check existence of a key in the store."""
        self._ensure_setup()
        ok, result = self.run_bounded_metadata_rpc(self.batch_exists_impl, [key])
        return bool(ok and result and len(result) == 1 and result[0] == 1)

    def zero_copy_put_impl(
        self, keys_strs: list[str], buffer_ptrs: list[int], buffer_sizes: list[int]
    ) -> List[int]:
        """Write sequential byte-bounded batches, preserving per-key results.

        A single object larger than the configured budget is sent alone.
        This limits each SDK call; it does not retry failed writes.
        """
        self._ensure_setup()
        if not (len(keys_strs) == len(buffer_ptrs) == len(buffer_sizes)):
            raise ValueError("Mooncake Put vector lengths differ")
        cap = int(os.environ.get("FLEXKV_MOONCAKE_PUT_BATCH_BYTES", "0"))
        if cap < 0:
            raise ValueError("FLEXKV_MOONCAKE_PUT_BATCH_BYTES must be nonnegative")
        results = []
        start = 0
        while start < len(keys_strs):
            end = start
            size = 0
            while end < len(keys_strs) and (
                end == start or cap == 0 or size + buffer_sizes[end] <= cap
            ):
                size += buffer_sizes[end]
                end += 1
            batch_results = self._store.batch_put_from(
                keys_strs[start:end], buffer_ptrs[start:end], buffer_sizes[start:end]
            )
            if len(batch_results) != end - start:
                raise RuntimeError("Mooncake Put returned a mismatched result count")
            results.extend(batch_results)
            start = end
        return results

    def zero_copy_get_impl(
        self, keys_strs: list[str], buffer_ptrs: list[int], buffer_sizes: list[int]
    ) -> List[int]:
        """Read multiple KV blocks from the store in one call."""
        self._ensure_setup()
        return self._store.batch_get_into(keys_strs, buffer_ptrs, buffer_sizes)

    def batch_exists_impl(self, keys_strs: list[str]) -> List[int]:
        """Check existence of multiple keys in the store.
        Returns:
            List[int]: per-key raw status codes from the SDK.
                1  = key exists,
                0  = key not found,
                -1 = store error.
        """
        self._ensure_setup()
        return self._store.batch_is_exist(keys_strs)

    def _check_success(self, results: List[int], is_set_operate: bool) -> List[bool]:
        # put: success when return == 0; get: success when return > 0 (bytes read)
        return [k_res == 0 if is_set_operate else k_res > 0 for k_res in results]

    def _ensure_setup(self) -> None:
        self._ensure_current_process()
        if not self._is_setup:
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
            raise RuntimeError(
                "MooncakeStoreClient.setup() must be called before any I/O. "
                "Call setup() inside the worker process after forking."
            )

    def _ensure_current_process(self) -> None:
        if self._init_pid != os.getpid():
            raise RuntimeError(
                "MooncakeStoreClient cannot be reused across os.fork(); create a new client in the child process"
            )

    def clear(self, *, allow_remove_all: bool = False) -> None:
        """Clear the store (disabled by default to protect shared Mooncake clusters)."""
        self._ensure_setup()
        env_allow = os.getenv("FLEXKV_MOONCAKE_ALLOW_REMOVE_ALL", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not (allow_remove_all or env_allow):
            raise RuntimeError(
                "[MooncakeStoreClient] Refusing global remove_all() on shared Mooncake "
                "cluster; pass allow_remove_all=True or set FLEXKV_MOONCAKE_ALLOW_REMOVE_ALL=1 "
                "only in isolated test environments."
            )
        self._store.remove_all()


# ---------------------------------------------------------------------------
# Cache engine
# ---------------------------------------------------------------------------


class _MooncakeStoreDummyNode:
    """Placeholder node for MooncakeStoreCacheEngine.insert(); unlock/set_ready are no-ops."""

    def size(self) -> int:
        return 0


class MooncakeStoreCacheEngine:
    """
    Presents the same ``match()`` / ``insert()`` interface as
    ``CacheEngineAccel`` so that it can be dropped in as
    ``KVCacheManager.remote_cache_engine``.

    """

    # Special sentinel returned in matched_pos so the GET path can branch.
    MATCHED_POS = "global"

    def __init__(
        self,
        cache_config: CacheConfig,
    ) -> None:
        self.tokens_per_block = cache_config.tokens_per_block
        # PP isolation + layer-range key suffix; see ``build_key`` docstring.
        # Single source of truth = cache_config (filled by
        # update_default_config_from_user_config + transfer_manager).
        self.pp_rank = int(getattr(cache_config, "mooncake_store_pp_rank", 0) or 0)
        self.pp_size = int(getattr(cache_config, "mooncake_store_pp_size", 1) or 1)
        self.node_layer_start = int(
            getattr(cache_config, "mooncake_store_node_layer_start", 0) or 0
        )
        self.node_layer_end = int(
            getattr(cache_config, "mooncake_store_node_layer_end", 0) or 0
        )
        self.layout_version = getattr(cache_config, "mooncake_store_layout_version", "")
        self.total_layers = int(
            getattr(cache_config, "mooncake_store_total_layers", 0) or 0
        )
        swa_cfg = getattr(cache_config, "swa", None)
        self._swa_enabled = swa_cfg is not None and getattr(swa_cfg, "enabled", False)
        self._mamba_enabled = bool(getattr(getattr(cache_config, "mamba", None), "enabled", False))
        if self._mamba_enabled and self._swa_enabled:
            raise ValueError("Mooncake joint SWA+Mamba matching is not supported")
        self._metadata_timeout_s = _default_metadata_timeout_s()
        self._init_metadata_lanes()

        self._query_store_config = MooncakeStoreConfig.from_file(cache_config)
        if self._query_store_config is None:
            raise ValueError(
                "[MooncakeStoreCacheEngine] MooncakeStoreConfig is not found in cache config"
            )
        if isolate_remote_worker_faults():
            timeout = remote_worker_init_timeout_s()
            init_thread = self._start_query_client_init()
            if init_thread is not None:
                init_thread.join(timeout)
                if init_thread.is_alive():
                    flexkv_logger.warning(
                        "Mooncake query client exceeded its %.2fs init deadline; bypassing remote metadata",
                        timeout,
                    )
        else:
            self.mooncake_store_client = MooncakeStoreClient(self._query_store_config, query_only=True)

        flexkv_logger.info(
            f"[MooncakeStoreCacheEngine] swa_enabled={self._swa_enabled}"
        )

    @property
    def swa_enabled(self) -> bool:
        return self._swa_enabled

    @property
    def mamba_enabled(self) -> bool:
        return getattr(self, "_mamba_enabled", False)

    def _init_metadata_lanes(self) -> None:
        self.mooncake_store_client: Optional[MooncakeStoreClient] = None
        self._query_init_thread: Optional[threading.Thread] = None
        self._query_retry_at = 0.0
        self._fg_rpc_lane = SimpleNamespace()
        self._legacy_query_clients = {}
        self._meta_lock = threading.Lock()
        self._meta_closing = False

    def _start_query_client_init(self) -> Optional[threading.Thread]:
        with self._meta_lock:
            if self._meta_closing or self.mooncake_store_client is not None:
                return None
            if self._query_init_thread is not None and self._query_init_thread.is_alive():
                return self._query_init_thread
            if time.monotonic() < self._query_retry_at:
                return None
            thread = threading.Thread(
                target=self._init_query_client, name="flexkv-mooncake-query-init", daemon=True,
            )
            try:
                thread.start()
            except RuntimeError as exc:
                self._query_retry_at = time.monotonic() + 1.0
                flexkv_logger.warning("Could not start Mooncake query client setup: %s", exc)
                return None
            self._query_init_thread = thread
            return thread

    def _init_query_client(self) -> None:
        # The xMooncake setup binding releases the GIL during native setup.
        # Keep one attempt in flight so late success can reuse the same SDK store.
        try:
            client = MooncakeStoreClient(self._query_store_config, query_only=True)
        except Exception as exc:
            with self._meta_lock:
                self._query_retry_at = time.monotonic() + 1.0
            flexkv_logger.warning("Mooncake query client init failed; bypassing remote metadata: %s", exc)
            return
        with self._meta_lock:
            if not self._meta_closing:
                self.mooncake_store_client = client

    def get_query_client(self) -> Optional[MooncakeStoreClient]:
        """Use the shared client or trigger a lazy retry without waiting for SDK setup."""
        if self._meta_closing:
            return None
        client = self.mooncake_store_client
        if client is None:
            self._start_query_client_init()
        return client

    def _build_pool_key(self, block_hash: str, kind: PoolKind) -> str:
        return build_key(
            block_hash,
            kind,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            node_layer_start=self.node_layer_start,
            node_layer_end=self.node_layer_end,
            total_layers=self.total_layers,
            layout_version=getattr(self, "layout_version", ""),
        )

    def _build_pool_keys_batch(self, block_hashes: np.ndarray, kind: PoolKind) -> List[str]:
        return build_keys_batch(
            block_hashes,
            kind,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            node_layer_start=self.node_layer_start,
            node_layer_end=self.node_layer_end,
            total_layers=self.total_layers,
            layout_version=getattr(self, "layout_version", ""),
        )

    def _longest_kv_prefix(self, exists: List[int], n_blocks: int) -> int:
        matched = 0
        for i in range(n_blocks):
            if exists[i] == 1:
                matched += 1
            else:
                break
        return matched

    def _joint_match_with_status(
        self, block_hashes: List[str], *, query_client: Optional[MooncakeStoreClient] = None
    ) -> Tuple[int, int, int, Tuple[int, ...], Optional[Tuple[int, ...]]]:
        n_blocks = len(block_hashes)
        if n_blocks == 0:
            return 0, 0, 0, (), () if self._swa_enabled or self.mamba_enabled else None
        client = self.mooncake_store_client if query_client is None else query_client
        if client is None:
            raise RuntimeError("Mooncake query client is unavailable")
        kv_keys = [self._build_pool_key(h, PoolKind.KV) for h in block_hashes]
        if not (self._swa_enabled or self.mamba_enabled):
            raw = client.batch_exists_impl(kv_keys)
            if len(raw) != n_blocks:
                raise RuntimeError("invalid Mooncake KV metadata result length")
            kv_exists = tuple(int(x) for x in raw)
            kv_matched = self._longest_kv_prefix(list(kv_exists), n_blocks)
            return kv_matched, kv_matched, 0, kv_exists, None

        kind = PoolKind.MAMBA if self.mamba_enabled else PoolKind.SWA
        checkpoint_keys = [self._build_pool_key(h, kind) for h in block_hashes]
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length kv_keys: {kv_keys}")
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length checkpoint_keys: {checkpoint_keys}")
        raw = client.batch_exists_impl(kv_keys + checkpoint_keys)
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length raw: {raw}")
        if len(raw) != 2 * n_blocks:
            raise RuntimeError("invalid Mooncake joint metadata result length")
        kv_exists = tuple(int(x) for x in raw[:n_blocks])
        checkpoint_exists = tuple(int(x) for x in raw[n_blocks:])
        kv_matched = self._longest_kv_prefix(list(kv_exists), n_blocks)
        if kv_matched == 0:
            return 0, 0, 0, kv_exists, checkpoint_exists

        joint_matched = 0
        for L in range(kv_matched, 0, -1):
            if checkpoint_exists[L - 1] == 1:
                joint_matched = L
                break
        return joint_matched, kv_matched, joint_matched, kv_exists, checkpoint_exists

    def _joint_match_length(
        self, block_hashes: List[str], *, query_client: Optional[MooncakeStoreClient] = None
    ) -> Tuple[int, int, int]:
        joint_matched, kv_matched, swa_hit, _, _ = self._joint_match_with_status(
            block_hashes, query_client=query_client
        )
        return joint_matched, kv_matched, swa_hit

    def _run_bounded_metadata_rpc(
        self, client: MooncakeStoreClient, fn, *args, lane_owner=None
    ) -> Tuple[bool, Any]:
        with self._meta_lock:
            if self._meta_closing:
                return False, None
            if lane_owner is None:
                if client is self.mooncake_store_client:
                    lane_owner = self._fg_rpc_lane
                else:
                    lane_owner = client
                    _metadata_rpc_lane(client)
                    self._legacy_query_clients[id(client)] = client
        timeout_s = getattr(self, "_metadata_timeout_s", None)
        if timeout_s is None:
            timeout_s = _default_metadata_timeout_s()
            self._metadata_timeout_s = timeout_s
        return run_client_bounded_metadata_rpc(
            client, fn, *args, timeout_s=timeout_s,
            lane_owner=lane_owner,
        )

    def swa_tail_key_status(self, tail_hash) -> Optional[bool]:
        """Return True/False when known, or None when remote metadata is unavailable."""
        if not self._swa_enabled:
            return False
        client = self.get_query_client()
        if client is None:
            return None
        key = self._build_pool_key(format_hash_key(tail_hash), PoolKind.SWA)
        ok, raw = self._run_bounded_metadata_rpc(client, client.batch_exists_impl, [key])
        if not ok or raw is None or len(raw) != 1:
            return None
        status = int(raw[0])
        if status == 1:
            return True
        if status == 0:
            return False
        return None

    def swa_tail_key_exists(self, tail_hash) -> bool:
        return bool(self.swa_tail_key_status(tail_hash))

    def match_swa_from_result(self, match_result, sequence_meta, upper_bound_blocks: int,
                              lock_for_load: bool = False):
        """Mooncake REMOTE tier: SWA is keyed by tail hash, not a mounted slot."""
        # lock_for_load is unused: Mooncake SWA is hash-keyed, so no slot lock is needed.
        swa_hit = int(getattr(match_result, "swa_hit_blocks", 0) or 0) if match_result else 0
        if swa_hit <= 0 or upper_bound_blocks <= 0:
            return 0, -1, None
        swa_hit = min(swa_hit, int(upper_bound_blocks))
        return swa_hit, 0, None

    def match_swa_locked(self, sequence_meta, upper_bound_blocks: int):
        return self.match_swa_from_result(None, sequence_meta, upper_bound_blocks, True)

    def match_swa(self, sequence_meta, upper_bound_blocks: int, lock_for_load: bool = False):
        hit, slot, _ = self.match_swa_locked(sequence_meta, upper_bound_blocks)
        return hit, slot

    def swa_alloc_slot(self) -> int:
        return -1

    def set_swa(self, node, slot: int) -> None:
        pass

    def _drain_swa_slots(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Public interface (matches CacheEngineAccel)
    # ------------------------------------------------------------------

    def match(
        self, sequence_meta: SequenceMeta, *, query_client: Optional[MooncakeStoreClient] = None,
        rpc_lane_owner=None,
    ) -> MatchResultAccel:
        """KV longest prefix + optional SWA tail joint hit (single RPC)."""
        n_blocks = sequence_meta.num_blocks
        if n_blocks == 0:
            return MatchResultAccel(
                num_ready_matched_blocks=0,
                num_matched_blocks=0,
                kv_matched_blocks=0,
                swa_hit_blocks=0,
                last_ready_node=None,
                last_node=None,
                last_node_matched_length=0,
                physical_blocks=np.arange(0, dtype=np.int64),
                matched_pos=self.MATCHED_POS,
            )

        block_hashes = hashes_to_hex_list(sequence_meta.block_hashes)
        client = self.get_query_client() if query_client is None else query_client
        ok, outcome = False, None
        if client is not None:
            ok, outcome = self._run_bounded_metadata_rpc(
                client,
                lambda hashes: self._joint_match_with_status(hashes, query_client=client),
                block_hashes,
                lane_owner=rpc_lane_owner,
            )
        if not ok:
            return MatchResultAccel(
                num_ready_matched_blocks=0,
                num_matched_blocks=0,
                kv_matched_blocks=0,
                swa_hit_blocks=0,
                last_ready_node=None,
                last_node=None,
                last_node_matched_length=0,
                physical_blocks=np.arange(0, dtype=np.int64),
                matched_pos=self.MATCHED_POS,
                remote_unavailable=True,
            )
        joint_matched, kv_matched, swa_hit, kv_exists, swa_exists = outcome
        all_unmatched_failed = bool(
            kv_matched < n_blocks
            and all(status not in (0, 1) for status in kv_exists[kv_matched:])
        )
        if (
            not all_unmatched_failed
            and self._swa_enabled
            and kv_matched == n_blocks
            and swa_exists is not None
            and joint_matched < n_blocks
            and swa_exists[n_blocks - 1] not in (0, 1)
        ):
            all_unmatched_failed = True

        # A stateful model tracks its exact checkpoint separately from the
        # dense prefix, so a later PUT can fill just the missing state.
        full_end = kv_matched if self.mamba_enabled else joint_matched
        return MatchResultAccel(
            num_ready_matched_blocks=full_end,
            num_matched_blocks=full_end,
            kv_matched_blocks=kv_matched,
            swa_hit_blocks=0 if self.mamba_enabled else swa_hit,
            mamba_hit_blocks=joint_matched if self.mamba_enabled else 0,
            last_ready_node=None,
            last_node=None,
            last_node_matched_length=full_end,
            physical_blocks=np.arange(full_end, dtype=np.int64),
            matched_pos=self.MATCHED_POS,
            remote_unavailable=all_unmatched_failed,
            remote_kv_exists=kv_exists,
            remote_swa_exists=None if self.mamba_enabled else swa_exists,
            remote_mamba_exists=swa_exists if self.mamba_enabled else None,
        )

    def insert(
        self,
        sequence_meta: SequenceMeta,
        physical_block_ids,
        num_insert_blocks: int = -1,
        is_ready: bool = True,
        match_result: Optional[MatchResultAccel] = None,
    ) -> _MooncakeStoreDummyNode:
        """No-op. Writes to mooncake-store are performed by the transfer worker."""
        return _MooncakeStoreDummyNode()

    def reset(self) -> None:
        """No-op. The store manages its own state."""
        pass

    def start(self) -> None:
        """Start the cache engine."""
        pass

    def close_foreground_metadata_lane(self) -> None:
        lane = getattr(self, "_fg_rpc_lane", None)
        if lane is not None:
            close_client_bounded_metadata_rpc(lane)

    def stop(self) -> None:
        """Stop the cache engine without blocking on a hung remote RPC."""
        lock = getattr(self, "_meta_lock", None)
        if lock is None:
            return
        with lock:
            self._meta_closing = True
            clients = list(self._legacy_query_clients.values())
            self._legacy_query_clients.clear()
        self.close_foreground_metadata_lane()
        for client in clients:
            close_client_bounded_metadata_rpc(client)

    def lock_node(self, node: Any) -> None:
        pass

    def unlock(self, node: Any) -> None:
        pass

    def set_ready(self, node: Any, ready: bool, ready_length: int) -> None:
        pass

    def insert_and_publish(self, node: Any) -> bool:
        return True

    # TAKE is skipped as the real index is managed by Mooncake-store itself
    def take(
        self,
        num_required_blocks: int,
        protected_node: Optional[Any] = None,
        strict: bool = True,
    ) -> np.ndarray:
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, block_ids: np.ndarray) -> None:
        pass
