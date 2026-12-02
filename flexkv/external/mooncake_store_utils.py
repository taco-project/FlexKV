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
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Optional, Set, Union, Any, List, Tuple, TYPE_CHECKING

import base64
import time
import json
import torch
import requests
import uuid
import numpy as np

from flexkv.common.block import SequenceMeta
from flexkv.common.debug import flexkv_logger
from flexkv.common.type import MatchResultAccel

# from flexkv.common.config import CacheConfig
from flexkv.external.mooncake_store_keys import PoolKind, build_key

if TYPE_CHECKING:
    from flexkv.common.config import CacheConfig

DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024  # 16 MB
SETUP_TIMEOUT = 600

# --- etcd-based master discovery (HA deployments) --------------------------
ETCD_DEFAULT_PORT = 2379
ETCD_REQUEST_TIMEOUT = 3
DEFAULT_CLUSTER_ID = "mooncake_cluster"
# Key the elected master writes itself into; ``cluster_id`` is substituted.
MASTER_VIEW_KEY_TEMPLATE = "mooncake-store/{cluster_id}/master_view"
# Fields to probe when master_view holds a JSON document instead of "host:port".
MASTER_VIEW_ADDRESS_FIELDS = (
    "master_address",
    "address",
    "rpc_address",
    "leader",
    "master",
)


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

    The value is either a plain ``host:port`` string or a JSON document; both
    forms are accepted so the probe keeps working across mooncake versions.
    """
    raw = raw.strip()
    if not raw:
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
    host, _ = _split_host_port(raw)
    return host or None


def _query_etcd_master_view(endpoint: str, key: str) -> Optional[str]:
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
        timeout=ETCD_REQUEST_TIMEOUT,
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

    # Cluster id used to locate the master_view key in etcd-based HA setups.
    # Empty falls back to $MC_STORE_CLUSTER_ID, then to DEFAULT_CLUSTER_ID.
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

    def __post_init__(self) -> None:
        if self.max_get_batch_bytes < 0:
            raise ValueError("max_get_batch_bytes must be nonnegative")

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


def _default_metadata_timeout_s() -> float:
    timeout_ms = float(os.getenv("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS", "1000"))
    if not math.isfinite(timeout_ms) or timeout_ms < 0:
        raise ValueError("FLEXKV_MOONCAKE_METADATA_TIMEOUT_MS must be finite and nonnegative")
    return timeout_ms / 1000.0


class _ClientMetadataRPCLane:
    """Per-client single-flight metadata RPC guard with busy-bypass."""

    __slots__ = ("lock", "executor", "inflight", "closing", "bypasses")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.executor: Optional[ThreadPoolExecutor] = None
        self.inflight: Optional[Any] = None
        self.closing = False
        self.bypasses = 0


_METADATA_LANE_INIT_LOCK = threading.Lock()


def run_client_bounded_metadata_rpc(
    client: Any, fn, *args, timeout_s: Optional[float] = None
) -> Tuple[bool, Any]:
    """Run one metadata RPC on ``client`` with a hard timeout and 0ms busy-bypass.

    In normal healthy operation this reuses a single warm worker thread per
    client without creating threads per call. When an RPC hangs in native C++
    (e.g. Mooncake Master STW), the first caller times out at ``timeout_s`` and
    subsequent callers bypass in 0ms until the hung native call drains.
    """
    if timeout_s is None:
        timeout_s = getattr(client, "_metadata_timeout_s", None)
        if timeout_s is None:
            timeout_s = _default_metadata_timeout_s()
    if timeout_s <= 0:
        return True, fn(*args)

    lane: Optional[_ClientMetadataRPCLane] = getattr(client, "_bounded_rpc_lane", None)
    if lane is None:
        with _METADATA_LANE_INIT_LOCK:
            lane = getattr(client, "_bounded_rpc_lane", None)
            if lane is None:
                lane = _ClientMetadataRPCLane()
                with suppress(Exception):
                    client._bounded_rpc_lane = lane

    with lane.lock:
        if lane.closing:
            return False, None
        if lane.inflight is not None:
            if not lane.inflight.done():
                lane.bypasses += 1
                return False, None
            with suppress(BaseException):
                lane.inflight.result()
            lane.inflight = None
        if lane.executor is None:
            lane.executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="flexkv-mooncake-meta"
            )
        future = lane.executor.submit(fn, *args)
        lane.inflight = future

    try:
        result = future.result(timeout=timeout_s)
    except TimeoutError:
        with lane.lock:
            lane.bypasses += 1
        flexkv_logger.warning(
            "[MooncakeStoreClient] metadata RPC timed out after %.1f ms; "
            "bypassing remote metadata until in-flight RPC drains",
            timeout_s * 1000.0,
        )
        return False, None
    except Exception as exc:
        with lane.lock:
            if lane.inflight is future:
                lane.inflight = None
        flexkv_logger.warning(
            "[MooncakeStoreClient] metadata RPC failed (%s); bypassing remote tier",
            exc,
        )
        return False, None

    with lane.lock:
        if lane.inflight is future:
            lane.inflight = None
    return True, result


def close_client_bounded_metadata_rpc(client: Any) -> None:
    lane: Optional[_ClientMetadataRPCLane] = getattr(client, "_bounded_rpc_lane", None)
    if lane is None:
        return
    with lane.lock:
        lane.closing = True
        executor = lane.executor
        inflight = lane.inflight
        lane.executor = None
        lane.inflight = None
    if executor is not None:
        executor.shutdown(
            wait=(inflight is None or inflight.done()),
            cancel_futures=True,
        )


def _normalize_peer_id(endpoint: str) -> str:
    raw = str(endpoint or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        _, _, raw = raw.partition("://")
    raw = raw.split("/", 1)[0]
    host, port = _split_host_port(raw)
    return host if host and port else raw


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
        if norm and norm not in peers:
            peers.append(norm)
    return tuple(peers)


class MooncakeStoreClient:
    """
    Thin wrapper around ``mooncake.store.MooncakeDistributedStore`` that adds
    FlexKV-specific helpers (register_buffer, batch_put, batch_get, batch_exists).

    The underlying store object is lazily created on first use to allow
    pickling of the config across process boundaries.
    """

    def __init__(self, config: MooncakeStoreConfig, query_only: bool = False) -> None:
        self._config = config
        self._bw_limit_bps = float(os.getenv("FLEXKV_REMOTE_BW_LIMIT_MBPS", "0") or 0.0) * 1e6
        if not math.isfinite(self._bw_limit_bps) or self._bw_limit_bps < 0:
            raise ValueError("FLEXKV_REMOTE_BW_LIMIT_MBPS must be finite and nonnegative")
        if self._bw_limit_bps > 0:
            self._bw_next_free_ts = 0.0
            self._bw_lock = threading.Lock()
        concurrency = int(os.getenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", "1"))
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
        self._inflight_get_bytes = 0
        self._next_get_call_id = 0
        self._active_get_calls: dict[int, List[Any]] = {}
        self._quarantined_peers: dict[str, int] = {}
        self._suspect_peers: set[str] = set()
        read_lanes = int(os.getenv("FLEXKV_MOONCAKE_READ_LANES", "4"))
        if read_lanes < 1:
            raise ValueError("FLEXKV_MOONCAKE_READ_LANES must be >= 1")
        self._max_outer_get_lanes = 1 if query_only else max(read_lanes, self._get_concurrency)
        suspect_ms = float(os.getenv("FLEXKV_MOONCAKE_PEER_SUSPECT_MS", "50"))
        quarantine_s = float(os.getenv("FLEXKV_MOONCAKE_PEER_QUARANTINE_S", "10"))
        if not (
            math.isfinite(suspect_ms)
            and suspect_ms >= 0
            and math.isfinite(quarantine_s)
            and quarantine_s >= 0
        ):
            raise ValueError("invalid Mooncake peer isolation timeout settings")
        self._peer_suspect_ns = int(suspect_ms * 1_000_000)
        self._peer_quarantine_ns = int(quarantine_s * 1_000_000_000)
        self._metadata_timeout_s = _default_metadata_timeout_s()
        self._get_executor = (
            ThreadPoolExecutor(max_workers=self._get_concurrency, thread_name_prefix="flexkv-store-get")
            if self._get_concurrency > 1 else None
        )
        self._store = None  # created lazily in setup()
        self._is_setup = False
        self._query_only = query_only
        self.setup()
        print("client setup done")
        if not self._query_only:
            self.check_server()
            print("client check server done")
        if not self._query_only:
            # only warm up when not in query only mode
            self.warm_up()

    def setup(self) -> None:
        """Initialise the underlying MooncakeDistributedStore.

        Must be called once in the worker process *before* any put/get.
        Importing ``mooncake.store`` is deferred here so that processes that
        do not use the backend are not affected by the import cost.
        """
        if self._is_setup:
            return
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "mooncake-store Python SDK not found. "
                "Install it with: pip install mooncake-store"
            ) from exc

        cfg = self._config
        protocol = "rpc_only" if self._query_only else cfg.protocol
        global_segment_size = 0 if self._query_only else cfg.global_segment_size
        local_segment_size = 0 if self._query_only else DEFAULT_LOCAL_BUFFER_SIZE
        self._store = MooncakeDistributedStore()
        ret_code = self._store.setup(
            cfg.local_hostname,  # 1: client_hostname
            cfg.metadata_server,  # 2: metadata_server
            global_segment_size,  # 3: global_segment_size
            local_segment_size,  # 4: local_buffer_size (16 MB SDK buffer)
            protocol,  # 5: protocol
            cfg.device_name,  # 6: device_name
            cfg.master_addr,  # 7: master_server_address
            # cfg.enable_ssd_offload,       # 8: enable ssd offload
            # cfg.ssd_offload_path,         # 9: ssd offload path
        )
        if ret_code:
            raise RuntimeError(
                f"[MooncakeStoreClient] MooncakeDistributedStore.setup() failed "
                f"with error code: {ret_code}"
            )
        self._is_setup = True
        flexkv_logger.info(
            "[MooncakeStoreClient] Store initialised: "
            f"master_addr={cfg.master_addr}, protocol={protocol}"
        )

    def _cluster_id(self) -> str:
        return (
            self._config.cluster_id
            or os.getenv("MC_STORE_CLUSTER_ID", "")
            or DEFAULT_CLUSTER_ID
        )

    def _etcd_endpoints(self) -> List[str]:
        """Return etcd base URLs when ``master_addr`` points at etcd, else []."""
        raw = self._config.master_addr.strip()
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

        return endpoints if is_etcd else []

    def _resolve_master_host(self) -> Optional[str]:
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
            try:
                master_host = _query_etcd_master_view(endpoint, key)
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
        # Segment providers mount their own pool; only pure clients must wait for
        # an existing segment to show up in the master metrics endpoint.
        require_existing_segments = self._config.global_segment_size == 0

        start_time = time.perf_counter()
        check_result = False
        while time.perf_counter() - start_time < SETUP_TIMEOUT:
            # Re-resolved every round: in HA setups the master may not have won
            # the election yet, and the leader can change while we wait.
            master_server_ip = self._resolve_master_host()
            if master_server_ip is None:
                flexkv_logger.info(
                    "[MooncakeStoreClient] waiting for mooncake master election "
                    "(no %s in etcd at %s), cost_time: %.2f seconds.",
                    MASTER_VIEW_KEY_TEMPLATE.format(cluster_id=self._cluster_id()),
                    self._config.master_addr,
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            segments_url = (
                f"http://{master_server_ip}:"
                f"{self._config.master_metrics_port}/get_all_segments"
            )
            try:
                check_segments_resp = requests.get(segments_url, timeout=3)
            except Exception:
                flexkv_logger.info(
                    "[MooncakeStoreClient] waiting mooncake store server started "
                    "(%s unreachable), cost_time: %.2f seconds.",
                    segments_url,
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            if require_existing_segments and check_segments_resp.text == "":
                flexkv_logger.info(
                    "[MooncakeStoreClient] waiting mooncake store server started "
                    "(no segment mounted yet, %s), cost_time: %.2f seconds.",
                    segments_url,
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            flexkv_logger.info(
                "[MooncakeStoreClient] Mooncake store server started successfully."
            )
            check_result = True
            break

        if not check_result:
            flexkv_logger.error(
                "[MooncakeStoreClient] Launch mooncake store server timeout"
            )
            raise ValueError(
                "[MooncakeStoreClient] Launch mooncake store server timeout"
            )

    def warm_up(self):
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

        assert (
            self._store.is_exist(warmup_key) == 1
        ), "[MooncakeStoreClient] Warmup put failed"
        assert (
            self._store.get(warmup_key) == warmup_value
        ), "[MooncakeStoreClient] Warmup get failed"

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
        # TODO: we should ensure the tensor is BLOCKFIRST aligned
        # assert
        if isinstance(tensor_or_ptr, torch.Tensor):
            ptr: int = tensor_or_ptr.data_ptr()
            size = tensor_or_ptr.numel() * tensor_or_ptr.element_size()
        else:
            ptr = int(tensor_or_ptr)
        ret_code = self._store.register_buffer(ptr, size)
        if ret_code != 0:
            flexkv_logger.error(
                f"[MooncakeStoreClient] register_buffer failed with error code: {ret_code}"
            )
            raise RuntimeError(
                f"[MooncakeStoreClient] register_buffer failed "
                f"with error code: {ret_code}"
            )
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
        ret_code = self._store.unregister_buffer(ptr)
        if ret_code != 0:
            flexkv_logger.error(
                f"[MooncakeStoreClient] unregister_buffer failed with error code: {ret_code}"
            )
            raise RuntimeError(
                f"[MooncakeStoreClient] unregister_buffer failed "
                f"with error code: {ret_code}"
            )
        flexkv_logger.info(f"[MooncakeStoreClient] Unregistered buffer ptr=0x{ptr:x}")

    def run_bounded_metadata_rpc(
        self, fn, *args, timeout_s: Optional[float] = None
    ) -> Tuple[bool, Any]:
        return run_client_bounded_metadata_rpc(self, fn, *args, timeout_s=timeout_s)

    def close_metadata_rpc_guard(self) -> None:
        close_client_bounded_metadata_rpc(self)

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

        return ret_code == 0

    def batch_put(
        self,
        key_strs: list[str],
        buffer_ptrs: list[int],
        buffer_sizes: list[int],
    ) -> List[bool]:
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
            self._inflight_get_bytes = 0
            self._next_get_call_id = 0
            self._active_get_calls = {}
            self._quarantined_peers = {}
            self._suspect_peers = set()
            self._max_outer_get_lanes = max(4, int(getattr(self, "_get_concurrency", 1)))
            self._peer_suspect_ns = 50_000_000
            self._peer_quarantine_ns = 10_000_000_000
        return cond

    def has_peer_fault_state(self) -> bool:
        if getattr(self, "_quarantined_peers", None) or getattr(self, "_suspect_peers", None):
            return True
        active = getattr(self, "_active_get_calls", None)
        if not active:
            return False
        suspect_ns = getattr(self, "_peer_suspect_ns", 50_000_000)
        now_ns = time.perf_counter_ns()
        with self._get_lock:
            return any(now_ns - rec[0] >= suspect_ns for rec in active.values())

    def shutdown_get_workers(self) -> None:
        """Drain all SDK calls before the worker unregisters destination MRs."""
        cond = self._ensure_get_state()
        with cond:
            self._get_closed = True
            while self._inflight_get_calls > 0:
                cond.wait(timeout=0.05)
            executor = self._get_executor
            self._get_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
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
                raw_map = batch_fn(ks) or {}
                return {k: _extract_replica_peers(raw_map.get(k)) for k in ks}
            return {k: _extract_replica_peers(single_fn(k)) for k in ks}

        ok, peer_map = self.run_bounded_metadata_rpc(_fetch, list(keys))
        return peer_map if ok and isinstance(peer_map, dict) else None

    def _refresh_peer_fault_state(self, now_ns: int) -> bool:
        cond = self._ensure_get_state()
        stuck_batches: List[Tuple[int, Tuple[str, ...]]] = []
        suspect_ns = self._peer_suspect_ns
        with cond:
            if self._quarantined_peers:
                expired = [
                    p for p, exp_ns in self._quarantined_peers.items() if now_ns >= exp_ns
                ]
                for p in expired:
                    self._quarantined_peers.pop(p, None)
                    self._suspect_peers.add(p)
            for cid, rec in self._active_get_calls.items():
                if not rec[2] and (now_ns - rec[0]) >= suspect_ns:
                    rec[2] = True
                    stuck_batches.append((cid, rec[1]))
            has_fault = bool(self._quarantined_peers or self._suspect_peers)
        for _cid, stuck_keys in stuck_batches:
            peer_map = self._lookup_key_peers(list(stuck_keys))
            if not peer_map:
                continue
            involved = {p for peers in peer_map.values() for p in peers if p}
            if not involved:
                continue
            with cond:
                if len(involved) == 1 and self._peer_quarantine_ns > 0:
                    sole_peer = next(iter(involved))
                    self._quarantined_peers[sole_peer] = now_ns + self._peer_quarantine_ns
                    self._suspect_peers.discard(sole_peer)
                else:
                    self._suspect_peers.update(involved)
                has_fault = True
        return has_fault

    def _invoke_sdk_get(
        self,
        sub_keys: List[str],
        sub_ptrs: List[int],
        sub_sizes: List[int],
        batch_cost: int,
    ) -> List[int]:
        cond = self._ensure_get_state()
        max_bytes = int(getattr(self, "_get_max_inflight_bytes", 0) or 0)
        max_lanes = max(
            int(getattr(self, "_max_outer_get_lanes", 4) or 4),
            int(getattr(self, "_get_concurrency", 1) or 1),
        )
        with cond:
            while not self._get_closed and self._inflight_get_calls > 0 and (
                self._inflight_get_calls >= max_lanes
                or (max_bytes > 0 and self._inflight_get_bytes + batch_cost > max_bytes)
            ):
                cond.wait()
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
            self._inflight_get_calls += 1
            self._inflight_get_bytes += batch_cost
            call_id = self._next_get_call_id
            self._next_get_call_id += 1
            self._active_get_calls[call_id] = [time.perf_counter_ns(), tuple(sub_keys), False]
        try:
            return self.zero_copy_get_impl(sub_keys, sub_ptrs, sub_sizes)
        finally:
            with cond:
                self._active_get_calls.pop(call_id, None)
                self._inflight_get_calls -= 1
                self._inflight_get_bytes -= batch_cost
                cond.notify_all()

    def batch_get(
        self, key_strs: List[str], buffer_ptrs: List[int], buffer_sizes: List[int]
    ) -> List[bool]:
        results = self._batch_get_bounded(key_strs, buffer_ptrs, buffer_sizes)
        if self._bw_limit_bps > 0:
            if not self._query_only:
                total_bytes = sum(size for size, ok in zip(buffer_sizes, results) if ok)
                if total_bytes:
                    needed_s = total_bytes / self._bw_limit_bps
                    with self._bw_lock:
                        now = time.monotonic()
                        target = max(now, self._bw_next_free_ts) + needed_s
                        self._bw_next_free_ts = target
                        sleep_s = target - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
        return results

    def _batch_get_bounded(
        self, key_strs: List[str], buffer_ptrs: List[int], buffer_sizes: List[int]
    ) -> List[bool]:
        """Bounded reads with ordered byte-exact results and fault-only peer isolation.

        All accepted futures drain even after an exception or submission error.
        Callers cannot recycle or publish their destination blocks early.
        """
        cond = self._ensure_get_state()
        with cond:
            if self._get_closed:
                raise RuntimeError("Mooncake Get workers are closed")
        self._ensure_setup()
        if not (len(key_strs) == len(buffer_ptrs) == len(buffer_sizes)):
            raise ValueError("Mooncake Get vector lengths differ")
        if not key_strs:
            return []
        limit = self._config.max_get_batch_bytes
        costs = [((int(size) + 4095) // 4096) * 4096 + 8192 for size in buffer_sizes]
        if any(size <= 0 for size in buffer_sizes):
            raise ValueError("Mooncake Get sizes must be positive")
        if limit and any(cost > limit for cost in costs):
            raise ValueError("A Mooncake Get object exceeds max_get_batch_bytes")

        now_ns = time.perf_counter_ns()
        if self._refresh_peer_fault_state(now_ns):
            isolated = self._batch_get_peer_isolated(
                key_strs, buffer_ptrs, buffer_sizes, costs, limit, now_ns
            )
            if isolated is not None:
                return isolated

        if self._get_executor is not None:
            return self._parallel_get(key_strs, buffer_ptrs, buffer_sizes, costs, limit)
        batches = []
        start = 0
        while start < len(key_strs):
            end, cost = start, 0
            while end < len(key_strs) and (not limit or cost + costs[end] <= limit):
                cost += costs[end]
                end += 1
            batches.append((start, end, cost))
            start = end
        results = []
        for begin, end, batch_cost in batches:
            raw = self._invoke_sdk_get(
                key_strs[begin:end],
                buffer_ptrs[begin:end],
                buffer_sizes[begin:end],
                batch_cost,
            )
            if len(raw) != end - begin:
                raise RuntimeError("Mooncake Get result count does not match request")
            results.extend(actual == expected for actual, expected in
                           zip(raw, buffer_sizes[begin:end], strict=True))
        return results

    def _batch_get_peer_isolated(
        self,
        keys: List[str],
        pointers: List[int],
        sizes: List[int],
        costs: List[int],
        limit: int,
        now_ns: int,
    ) -> Optional[List[bool]]:
        peer_map = self._lookup_key_peers(keys)
        if peer_map is None:
            return None
        cond = self._ensure_get_state()
        with cond:
            quarantined = {
                p for p, exp_ns in self._quarantined_peers.items() if now_ns < exp_ns
            }
            suspect = set(self._suspect_peers)

        results = [False] * len(keys)
        peer_groups: dict[str, List[int]] = {}
        for idx, key in enumerate(keys):
            peers = peer_map.get(key) or ()
            if peers and all(p in quarantined for p in peers):
                continue
            chosen = next((p for p in peers if p not in quarantined), "")
            peer_groups.setdefault(chosen, []).append(idx)

        for peer, indices in peer_groups.items():
            pos = 0
            while pos < len(indices):
                end_pos = pos
                batch_cost = 0
                while end_pos < len(indices) and (
                    not limit or batch_cost + costs[indices[end_pos]] <= limit
                ):
                    batch_cost += costs[indices[end_pos]]
                    end_pos += 1
                sub_idx = indices[pos:end_pos]
                pos = end_pos
                sub_keys = [keys[i] for i in sub_idx]
                sub_ptrs = [pointers[i] for i in sub_idx]
                sub_sizes = [sizes[i] for i in sub_idx]
                try:
                    raw = self._invoke_sdk_get(
                        sub_keys,
                        sub_ptrs,
                        sub_sizes,
                        batch_cost,
                    )
                except Exception:
                    if peer and self._peer_quarantine_ns > 0:
                        with cond:
                            self._quarantined_peers[peer] = (
                                time.perf_counter_ns() + self._peer_quarantine_ns
                            )
                            self._suspect_peers.discard(peer)
                    raise
                if len(raw) != len(sub_idx):
                    raise RuntimeError("Mooncake Get result count does not match request")
                sub_ok = [
                    actual == expected
                    for actual, expected in zip(raw, sub_sizes, strict=True)
                ]
                for idx_pos, ok in zip(sub_idx, sub_ok, strict=True):
                    results[idx_pos] = ok
                if peer:
                    with cond:
                        if all(sub_ok):
                            self._suspect_peers.discard(peer)
                            self._quarantined_peers.pop(peer, None)
                        elif peer in suspect and self._peer_quarantine_ns > 0:
                            self._quarantined_peers[peer] = (
                                time.perf_counter_ns() + self._peer_quarantine_ns
                            )
                            self._suspect_peers.discard(peer)
        return results

    def _parallel_get(self, keys, pointers, sizes, costs, limit):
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
            end, cost = start, 0
            while (
                end < len(keys)
                and end - start < max_objects
                and cost + costs[end] <= call_limit
            ):
                cost += costs[end]
                end += 1
            batches.append((start, end, cost))
            start = end

        results = [False] * len(keys)
        pending, offset = {}, 0
        try:
            while offset < len(batches) or pending:
                while offset < len(batches) and len(pending) < concurrency:
                    begin, end, batch_cost = batches[offset]
                    future = self._get_executor.submit(
                        self._invoke_sdk_get,
                        keys[begin:end],
                        pointers[begin:end],
                        sizes[begin:end],
                        batch_cost,
                    )
                    pending[future] = (begin, end)
                    offset += 1
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    begin, end = pending.pop(future)
                    raw = future.result()
                    if len(raw) != end - begin:
                        raise RuntimeError("Mooncake Get result count does not match request")
                    results[begin:end] = [
                        actual == expected
                        for actual, expected in zip(raw, sizes[begin:end], strict=True)
                    ]
        except BaseException:
            # No accepted SDK writer may outlive a failed batch_get call.
            for future in pending:
                with suppress(BaseException):
                    future.result()
            raise
        return results

    def batch_exists(self, keys_strs: list[str]) -> int:
        """
        Check existence of multiple keys in the store.
        Returns:
            int: longest prefix of keys that exist in the store.
        """
        self._ensure_setup()
        exit_results = self.batch_exists_impl(keys_strs)
        flexkv_logger.info(f"[MooncakeStoreClient] batch_exists, exit_results: {exit_results}")
        for i in range(len(keys_strs)):
            if exit_results[i] != 1:
                return i

        return len(keys_strs)

    def exists(self, key: str) -> bool:
        """Check existence of a key in the store."""
        self._ensure_setup()
        result = self._store._batch_exist([key])
        return result[0] == 1

    def zero_copy_put_impl(
        self, keys_strs: list[str], buffer_ptrs: list[int], buffer_sizes: list[int]
    ) -> List[int]:
        """Write sequential byte-bounded batches, preserving per-key results.

        A single object larger than the configured budget is sent alone.
        This limits each SDK call; it does not retry failed writes.
        """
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
        return self._store.batch_get_into(keys_strs, buffer_ptrs, buffer_sizes)

    def batch_exists_impl(self, keys_strs: list[str]) -> List[int]:
        """Check existence of multiple keys in the store.
        Returns:
            List[int]: per-key raw status codes from the SDK.
                1  = key exists,
                0  = key not found,
                -1 = store error.
        """
        return self._store.batch_is_exist(keys_strs)

    def _check_success(self, results: List[int], is_set_operate: bool) -> List[bool]:
        # put: success when return == 0; get: success when return > 0 (bytes read)
        return [k_res == 0 if is_set_operate else k_res > 0 for k_res in results]

    def _ensure_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError(
                "MooncakeStoreClient.setup() must be called before any I/O. "
                "Call setup() inside the worker process after forking."
            )

    def clear(self) -> None:
        """Clear the store."""
        self._ensure_setup()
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
        self.total_layers = int(
            getattr(cache_config, "mooncake_store_total_layers", 0) or 0
        )
        swa_cfg = getattr(cache_config, "swa", None)
        self._swa_enabled = swa_cfg is not None and getattr(swa_cfg, "enabled", False)
        self._metadata_timeout_s = _default_metadata_timeout_s()
        self._tracked_rpc_clients: List[Any] = []
        self._meta_closing = False

        mooncake_store_config = MooncakeStoreConfig.from_file(cache_config)
        if mooncake_store_config is None:
            raise ValueError(
                "[MooncakeStoreCacheEngine] MooncakeStoreConfig is not found in cache config"
            )
        self.mooncake_store_client = MooncakeStoreClient(
            mooncake_store_config, query_only=True
        )

        flexkv_logger.info(
            f"[MooncakeStoreCacheEngine] swa_enabled={self._swa_enabled}"
        )

    @property
    def swa_enabled(self) -> bool:
        return self._swa_enabled

    def _build_pool_key(self, block_hash: str, kind: PoolKind) -> str:
        return build_key(
            block_hash,
            kind,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            node_layer_start=self.node_layer_start,
            node_layer_end=self.node_layer_end,
            total_layers=self.total_layers,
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
            return 0, 0, 0, (), () if self._swa_enabled else None
        client = self.mooncake_store_client if query_client is None else query_client
        kv_keys = [self._build_pool_key(h, PoolKind.KV) for h in block_hashes]
        if not self._swa_enabled:
            raw = client.batch_exists_impl(kv_keys)
            if len(raw) != n_blocks:
                raise RuntimeError("invalid Mooncake KV metadata result length")
            kv_exists = tuple(int(x) for x in raw)
            kv_matched = self._longest_kv_prefix(list(kv_exists), n_blocks)
            return kv_matched, kv_matched, 0, kv_exists, None

        swa_keys = [self._build_pool_key(h, PoolKind.SWA) for h in block_hashes]
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length kv_keys: {kv_keys}")
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length swa_keys: {swa_keys}")
        raw = client.batch_exists_impl(kv_keys + swa_keys)
        flexkv_logger.debug(f"[MooncakeStoreCacheEngine] _joint_match_length raw: {raw}")
        if len(raw) != 2 * n_blocks:
            raise RuntimeError("invalid Mooncake joint metadata result length")
        kv_exists = tuple(int(x) for x in raw[:n_blocks])
        swa_exists = tuple(int(x) for x in raw[n_blocks:])
        kv_matched = self._longest_kv_prefix(list(kv_exists), n_blocks)
        if kv_matched == 0:
            return 0, 0, 0, kv_exists, swa_exists

        joint_matched = 0
        for L in range(kv_matched, 0, -1):
            if swa_exists[L - 1] == 1:
                joint_matched = L
                break
        return joint_matched, kv_matched, joint_matched, kv_exists, swa_exists

    def _joint_match_length(
        self, block_hashes: List[str], *, query_client: Optional[MooncakeStoreClient] = None
    ) -> Tuple[int, int, int]:
        joint_matched, kv_matched, swa_hit, _, _ = self._joint_match_with_status(
            block_hashes, query_client=query_client
        )
        return joint_matched, kv_matched, swa_hit

    def _run_bounded_metadata_rpc(
        self, client: MooncakeStoreClient, fn, *args
    ) -> Tuple[bool, Any]:
        if getattr(self, "_meta_closing", False):
            return False, None
        timeout_s = getattr(self, "_metadata_timeout_s", None)
        if timeout_s is None:
            timeout_s = _default_metadata_timeout_s()
            self._metadata_timeout_s = timeout_s
        tracked = getattr(self, "_tracked_rpc_clients", None)
        if tracked is None:
            tracked = self._tracked_rpc_clients = []
        if not any(existing is client for existing in tracked):
            tracked.append(client)
        return run_client_bounded_metadata_rpc(client, fn, *args, timeout_s=timeout_s)

    def swa_tail_key_status(self, tail_hash: str) -> Optional[bool]:
        """Return True/False when known, or None when remote metadata is unavailable."""
        if not self._swa_enabled:
            return False
        key = self._build_pool_key(str(tail_hash), PoolKind.SWA)
        ok, raw = self._run_bounded_metadata_rpc(
            self.mooncake_store_client, self.mooncake_store_client.batch_exists_impl, [key]
        )
        if not ok or raw is None or len(raw) != 1:
            return None
        status = int(raw[0])
        if status == 1:
            return True
        if status == 0:
            return False
        return None

    def swa_tail_key_exists(self, tail_hash: str) -> bool:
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
        self, sequence_meta: SequenceMeta, *, query_client: Optional[MooncakeStoreClient] = None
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

        block_hashes = [str(sequence_meta.block_hashes[i]) for i in range(n_blocks)]
        client = self.mooncake_store_client if query_client is None else query_client
        ok, outcome = self._run_bounded_metadata_rpc(
            client,
            lambda hashes: self._joint_match_with_status(hashes, query_client=client),
            block_hashes,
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

        return MatchResultAccel(
            num_ready_matched_blocks=joint_matched,
            num_matched_blocks=joint_matched,
            kv_matched_blocks=kv_matched,
            swa_hit_blocks=swa_hit,
            last_ready_node=None,
            last_node=None,
            last_node_matched_length=joint_matched,
            physical_blocks=np.arange(joint_matched, dtype=np.int64),
            matched_pos=self.MATCHED_POS,
            remote_unavailable=all_unmatched_failed,
            remote_kv_exists=kv_exists,
            remote_swa_exists=swa_exists,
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

    def stop(self) -> None:
        """Stop the cache engine without blocking on a hung remote RPC."""
        self._meta_closing = True
        client = getattr(self, "mooncake_store_client", None)
        if client is not None:
            close_client_bounded_metadata_rpc(client)
        for tracked_client in getattr(self, "_tracked_rpc_clients", ()):
            close_client_bounded_metadata_rpc(tracked_client)
        if hasattr(self, "_tracked_rpc_clients"):
            self._tracked_rpc_clients.clear()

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
