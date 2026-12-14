# SPDX-License-Identifier: Apache-2.0
# cython: boundscheck=True, wraparound=True
"""
Attaching the radixshmem-backed CPU tier to this node's radix-server.

The radix-server is a process the operator starts on every node, with nothing
model-specific on its command line::

    radix-server --name /flexkv --data-bytes 64G [--swa-ratio 0.5] [cluster flags]

It owns the radix index shm, the SlotStore (the CPU KV pool), the RDMA transfer
engine and the etcd membership. FlexKV neither creates it nor sizes it:

  * the first FlexKV client hands the server FlexKV's *geometry* -- tokens per
    block, bytes of one CPU block, bytes of one SWA page and the SWA window,
    the slot alignment that keeps the SlotStore stride equal to the block
    (``RadixGeometry``, ``expected_geometry``); the server plans the slot
    COUNTS from its byte budget and publishes them (idempotent: every further
    client with the same geometry is accepted, one with another geometry is
    refused);
  * every FlexKV process (the DP schedulers, the TE and its workers) attaches by
    the server's name (``attach_radix_client``), checks the published regions
    against its own layout (``check_geometry``) and takes the slot counts over
    into ``CacheConfig`` (``adopt_geometry``): ``num_cpu_blocks`` and
    ``swa.num_slots`` are the server's, not ``cpu_cache_gb``'s.

Geometry: one FULL slot holds exactly one CPU block as ``StorageEngine`` lays
it out (BLOCKFIRST: all layers of a block contiguous), one SWA slot
``swa.pages_per_slot`` SWA pages. ``slot_align`` is chosen so that the
SlotStore stride equals the slot size exactly, which lets the H2D / D2H workers
address the pool with the strides of a plain tensor.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from flexkv.common.config import (GLOBAL_CONFIG_FROM_ENV, CacheConfig, LayerGroupSpec,
                                  ModelConfig, SWAPoolConfig)
from flexkv.common.debug import flexkv_logger
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType, StorageHandle

try:
    import radixshmem
except ImportError:  # pragma: no cover
    radixshmem = None


_MAX_SLOT_ALIGN = 4096

DEFAULT_SERVER_NAME = "/flexkv"
READY_TIMEOUT_S = 600.0
SSD_READY_TIMEOUT_S = float(os.getenv("FLEXKV_RADIXSHMEM_SSD_READY_TIMEOUT_S", "3600"))
# Name of the SSD files every FlexKV of a node shares (the SWA pool adds "_swa").
SSD_FILE_PREFIX = "flexkv_rsm_ssd"
PREFETCH_TIMEOUT_MS = 5000
PREFETCH_MAX_INFLIGHT = 128
MAX_OUTSTANDING = 256


def radix_server_name() -> str:
    """The ``--name`` of this node's radix-server: ``FLEXKV_RADIXSHMEM_SERVER_NAME``
    (default ``/flexkv``). A shm name: starts with '/', no whitespace."""
    name = str(GLOBAL_CONFIG_FROM_ENV.radixshmem_server_name or DEFAULT_SERVER_NAME)
    if not name.startswith("/") or len(name) < 2 or any(c.isspace() for c in name):
        raise ValueError(
            f"FLEXKV_RADIXSHMEM_SERVER_NAME={name!r} must be a shm name that starts with '/' "
            f"(the radix-server's --name, e.g. '/flexkv')")
    return name


def radix_ssd_server_name() -> Optional[str]:
    """The ``--name`` of this node's index-only SSD radix-server
    (``FLEXKV_RADIXSHMEM_SSD_SERVER_NAME``), or None when the SSD tier is not
    indexed by radixshmem."""
    name = str(GLOBAL_CONFIG_FROM_ENV.radixshmem_ssd_server_name or "")
    if not name:
        return None
    if not name.startswith("/") or len(name) < 2 or any(c.isspace() for c in name):
        raise ValueError(
            f"FLEXKV_RADIXSHMEM_SSD_SERVER_NAME={name!r} must be a shm name that starts with '/'")
    if name == radix_server_name():
        raise ValueError(
            f"FLEXKV_RADIXSHMEM_SSD_SERVER_NAME={name!r} is the CPU tier's radix-server; the SSD "
            f"tier needs its own index-only server")
    return name


def prepare_ssd_persistence(model_config, cache_config):
    """Keep existing slot metadata current even when checkpointing is disabled."""
    name = radix_ssd_server_name()
    deadline = time.monotonic() + SSD_READY_TIMEOUT_S
    while True:
        try:
            probe = radixshmem.RadixClient(name)
            break
        except Exception as exc:
            if not _nothing_answers(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    try:
        info = probe.info
    finally:
        probe.close()
    cache_config._ssd_storage = None
    dirs = cache_config.ssd_cache_dir
    marker = os.path.abspath(ssd_marker_path(dirs)) if dirs else None
    if not getattr(info, "persist_enabled", False):
        if not marker:
            return None, None
        if not os.path.exists(marker + ".meta"):
            try:
                with open(marker) as f:
                    previous = json.load(f)
                    if not isinstance(previous, dict) or not previous.get("storage_id"):
                        return None, None
            except (FileNotFoundError, ValueError):
                return None, None
    if not marker or info.data_plane or info.world_size > 1:
        raise ValueError("Persistent SSD storage needs a directory and a standalone index-only server")
    from flexkv.server.ssd_persistence import prepare
    scheme = GLOBAL_CONFIG_FROM_ENV.hash_scheme or "xxh64-v1"
    return prepare(model_config, cache_config, info, name, marker,
                   num_layers_per_pp_stage(model_config, cache_config), scheme)


def ssd_index_geometry(cache_config: CacheConfig) -> "radixshmem.Geometry":
    """Each index slot maps to the same block ID in FlexKV's SSD files."""
    _ensure_radixshmem()
    swa = swa_pool_config(cache_config)
    swa_slots = int(swa.num_ssd_slots) if swa is not None else 0
    storage = getattr(cache_config, "_ssd_storage", None)
    spec = {} if storage is None else dict(storage_id=storage.storage_id,
                                          slot_meta_path=storage.meta_path,
                                          hash_scheme=storage.hash_scheme)
    return radixshmem.Geometry(
        **spec,
        block_size=int(cache_config.tokens_per_block),
        full_slots=int(cache_config.num_ssd_blocks),
        swa_slots=swa_slots,
        swa_window_blocks=int(swa.window_blocks) if swa_slots > 0 else 0,
    )


def attach_ssd_index_client(cache_config: CacheConfig,
                            *,
                            attach_index: bool = True,
                            timeout_s: Optional[float] = None,
                            label: str = "radixshmem-ssd") -> "radixshmem.RadixClient":
    """Attach only if the index-only server matches this node's SSD layout."""
    name = radix_ssd_server_name()
    if name is None:
        raise ValueError(f"{label}: FLEXKV_RADIXSHMEM_SSD_SERVER_NAME is not set")
    geometry = ssd_index_geometry(cache_config)
    client = attach_radix_client(name, geometry=geometry, attach_index=attach_index,
                                 timeout_s=timeout_s or SSD_READY_TIMEOUT_S, label=label)
    try:
        if getattr(cache_config, "_ssd_storage", None) is not None:
            if client.info.world_size > 1 or client.info.index_name != name:
                raise ValueError("Persistent SSD storage requires a standalone index")
            if (getattr(client.info, "persist_enabled", False)
                    and client.geometry["storage_id"] != geometry.storage_id):
                raise ValueError("SSD server and FlexKV disagree on storage identity")
        if client.info.data_plane:
            raise ValueError(
                f"{label}: radix-server {name} has a data plane (--data-bytes); the SSD tier "
                f"needs an index-only server (slot ids are FlexKV's SSD blocks)")
        pools = _published_geometry(client, label)["pools"]
        diffs = []
        if int(pools["full"]["num_slots"]) != int(cache_config.num_ssd_blocks):
            diffs.append(f"FULL slots server={pools['full']['num_slots']} "
                         f"flexkv={cache_config.num_ssd_blocks}")
        want_swa = int(geometry.swa_slots)
        have_swa = int((pools.get("swa") or {}).get("num_slots", 0))
        if want_swa != have_swa:
            diffs.append(f"SWA slots server={have_swa} flexkv={want_swa}")
        if diffs:
            raise ValueError(
                f"{label}: radix-server {name} indexes another SSD layout: " + "; ".join(diffs))
    except BaseException:
        client.close()
        raise
    return client


def ssd_marker_path(cache_dir) -> str:
    first = cache_dir if isinstance(cache_dir, str) else cache_dir[0]
    return os.path.join(first, f"{SSD_FILE_PREFIX}.json")


def _ssd_files_entry(handle: StorageHandle) -> Dict[str, Any]:
    return {"files": {str(k): list(v) for k, v in handle.get_file_list().items()},
            "blocks_per_file": int(handle.num_blocks_per_file),
            "num_blocks": int(handle.kv_layout.num_block),
            "block_bytes": int(handle.kv_layout.get_elements_per_block() * handle.dtype.itemsize)}


def claim_ssd_files(cache_config: CacheConfig, handles: Dict[str, Optional[StorageHandle]],
                    label: str = "TransferManager-SSD") -> None:
    """Validate recovered storage by storage_id and legacy files by index_id and layout."""
    from flexkv.storage.allocator import shared_ssd_files_lock

    storage = getattr(cache_config, "_ssd_storage", None)
    if storage is not None:
        storage.check()
        return
    layout = {kind: _ssd_files_entry(h) for kind, h in handles.items() if h is not None}
    path = ssd_marker_path(cache_config.ssd_cache_dir)
    with shared_ssd_files_lock(path):
        client = attach_ssd_index_client(cache_config, label=label)
        try:
            index_id = str(getattr(client.status(), "index_id", "") or "")
            if not index_id:
                raise RuntimeError(
                    f"{label}: SSD radix-server {client.name} does not report an index id; "
                    f"FlexKV's shared SSD files need a radixshmem with NodeInfo.index_id")
            try:
                with open(path) as f:
                    marker = json.load(f)
            except (FileNotFoundError, ValueError):
                marker = None
            if marker == {"index_id": index_id, "layout": layout}:
                flexkv_logger.info(f"{label}: SSD index {client.name} ({index_id}) still describes "
                                   f"the SSD files; keeping its {int(client.total_blocks())} blocks")
                return
            if marker is None:
                why = "the SSD files are new or carry no marker"
            elif marker.get("layout") != layout:
                why = "the SSD files were laid out differently"
            else:
                why = f"the index started over since ({marker.get('index_id')} -> {index_id})"
            stale = int(client.total_blocks())
            if stale > 0:
                flexkv_logger.warning(f"{label}: clearing {stale} blocks of SSD index {client.name}: {why}")
            client.reset()
            index_id = str(client.status().index_id)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump({"index_id": index_id, "layout": layout}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            flexkv_logger.info(f"{label}: SSD files claimed for index {client.name} ({index_id}): {why}")
        finally:
            client.close()


def cpu_sizing_notice(cache_config: CacheConfig, server_name: str) -> Tuple[str, str]:
    """(log level, text) telling the operator at start-up that ``cpu_cache_gb``
    does not size the CPU tier in radixshmem mode: the radix-server's budget
    does, and its slot counts replace ``num_cpu_blocks`` / ``swa.num_slots``.
    A warning when the deployment configured cpu_cache_gb itself (it expects
    the value to matter), info for a bare default."""
    user_gb = float(getattr(cache_config, "_user_cpu_cache_gb", 0) or 0)
    setting = f"cpu_cache_gb={user_gb:g}" if user_gb > 0 else "cpu_cache_gb"
    swa = cache_config.swa
    has_swa = swa is not None and swa.enabled
    replaced = "num_cpu_blocks" + (" and swa.num_slots" if has_swa else "")
    text = (f"radixshmem mode: {setting} is ignored. The CPU tier is radix-server {server_name}'s "
            f"SlotStore, sized by its --data-bytes" + (" and --swa-ratio" if has_swa else "")
            + f"; the slot counts it planned replace {replaced} "
            f"(num_cpu_blocks={cache_config.num_cpu_blocks} until then)")
    return ("warning" if user_gb > 0 else "info"), text


def default_endpoint(server_name: str) -> str:
    """The gRPC socket radixshmem derives from ``radix-server --name <server_name>``:
    ``unix:///dev/shm/<name without the leading slash, '/' -> '_'>.sock``."""
    return f"unix:///dev/shm/{server_name.lstrip('/').replace('/', '_')}.sock"


def _ensure_radixshmem() -> None:
    if radixshmem is None:
        raise ImportError(
            "radixshmem is not installed; install it from the radixshmem repo "
            "(pip install -e radixshmem/python)")
    for name in ("RadixClient", "Geometry", "GeometryMismatch", "ServerNotReady"):
        if not hasattr(radixshmem, name):
            raise ImportError(
                f"radixshmem lacks {name}: FlexKV needs a radixshmem whose radix-server takes "
                f"its geometry from the client (RadixClient(name, Geometry))")


def _resolve_groups(groups: Optional[List[LayerGroupSpec]],
                    default_dtype: torch.dtype) -> Optional[List[LayerGroupSpec]]:
    if groups is None:
        return None
    return [g if g.dtype is not None else dataclasses.replace(g, dtype=default_dtype)
            for g in groups]


def num_layers_per_pp_stage(model_config: ModelConfig, cache_config: CacheConfig) -> int:
    """Layers one CPU block covers: what the adapter recorded, else an even split."""
    recorded = int(getattr(cache_config, "_num_layers_per_pp_stage", 0) or 0)
    if recorded > 0:
        return recorded
    return max(1, model_config.num_layers // max(1, model_config.pp_size))


def layout_block_bytes(layout: KVCacheLayout, dtype: torch.dtype) -> int:
    """Bytes of one block of ``layout`` (a multi-group layout is byte-flat)."""
    if layout.layer_groups is not None:
        return int(layout.get_block_stride())
    return int(layout.get_block_stride()) * dtype.itemsize


def cpu_kv_layout(model_config: ModelConfig, cache_config: CacheConfig,
                  num_blocks: int) -> KVCacheLayout:
    """The CPU FULL layout exactly as ``StorageEngine`` builds it."""
    return KVCacheLayout(
        type=GLOBAL_CONFIG_FROM_ENV.cpu_layout_type,
        num_layer=num_layers_per_pp_stage(model_config, cache_config),
        num_block=num_blocks,
        tokens_per_block=cache_config.tokens_per_block,
        num_head=model_config.num_kv_heads_per_node,
        head_size=model_config.head_size,
        kv_dim=model_config.kv_dim,
        num_kv_heads=model_config.num_kv_heads,
        layer_groups=_resolve_groups(model_config.layer_groups, model_config.dtype),
        tp_size=model_config.host_rank_copies,
    )


def cpu_block_bytes(model_config: ModelConfig, cache_config: CacheConfig) -> int:
    return layout_block_bytes(cpu_kv_layout(model_config, cache_config, 1), model_config.dtype)


def swa_pool_config(cache_config: CacheConfig) -> Optional[SWAPoolConfig]:
    """The SWA tier FlexKV wants on the server, or None. The slot count is the
    server's business (it may still be the placeholder ``cpu_cache_gb`` gave)."""
    swa = cache_config.swa
    if swa is None or not swa.enabled:
        return None
    return swa


def swa_cpu_kv_layout(model_config: ModelConfig, cache_config: CacheConfig,
                      num_blocks: int) -> KVCacheLayout:
    """The CPU SWA layout of ``num_blocks`` pages exactly as ``StorageEngine``
    builds it (uint8; DSv4 sidecar groups come from ``SWAPoolConfig.layer_groups``)."""
    swa = cache_config.swa
    return KVCacheLayout(
        type=GLOBAL_CONFIG_FROM_ENV.cpu_layout_type,
        num_layer=swa.num_swa_layers,
        num_block=num_blocks,
        tokens_per_block=cache_config.tokens_per_block,
        num_head=1,
        head_size=swa.bytes_per_token_per_layer,
        kv_dim=1,
        num_kv_heads=1,
        layer_groups=_resolve_groups(swa.layer_groups, torch.uint8),
        tp_size=model_config.host_rank_copies,
    )


def swa_block_bytes(model_config: ModelConfig, cache_config: CacheConfig) -> int:
    """Bytes of one SWA slot: ``pages_per_slot`` pages."""
    return cache_config.swa.pages_per_slot * layout_block_bytes(
        swa_cpu_kv_layout(model_config, cache_config, 1), torch.uint8)


def slot_align_for(*sizes: int) -> int:
    """Largest power of two <= 4096 dividing every size. radixshmem rounds each
    slot's stride up to ``slot_align``, so this keeps stride == slot bytes."""
    align = _MAX_SLOT_ALIGN
    for size in sizes:
        if size <= 0:
            continue
        while size % align:
            align //= 2
    return max(align, 1)


@dataclasses.dataclass(frozen=True)
class RadixGeometry:
    """FlexKV's side of the geometry: what one slot of each pool must hold. The
    slot counts are not here; the server plans them from its byte budget. Nor
    is the RHT registration chunk unless pinned: ``register_chunk_tokens`` 0
    leaves it to the server's ``--register-chunk-tokens`` (radixshmem's default,
    4096 tokens) and FlexKV adopts the published value (:func:`adopt_geometry`,
    :func:`register_chunk_blocks`)."""
    tokens_per_block: int
    full_slot_bytes: int
    swa_slot_bytes: int = 0
    swa_window_blocks: int = 0
    register_chunk_tokens: int = 0
    # How blocks are named ("" = radixshmem's own XXH64 scheme); every client
    # of a node and every node of a cluster must agree.
    hash_scheme: str = ""

    @property
    def has_swa(self) -> bool:
        return self.swa_slot_bytes > 0

    @property
    def slot_align(self) -> int:
        return slot_align_for(self.full_slot_bytes, self.swa_slot_bytes)

    def to_radixshmem(self) -> "radixshmem.Geometry":
        """The ``radixshmem.Geometry`` handed to the server (data mode: bytes and
        window only, no counts)."""
        _ensure_radixshmem()
        return radixshmem.Geometry(
            block_size=int(self.tokens_per_block),
            full_slot_bytes=int(self.full_slot_bytes),
            swa_slot_bytes=int(self.swa_slot_bytes),
            swa_window_blocks=int(self.swa_window_blocks) if self.has_swa else 0,
            slot_align=int(self.slot_align),
            register_chunk_tokens=int(self.register_chunk_tokens),
            **({"hash_scheme": self.hash_scheme} if self.hash_scheme else {}),
        )

    def describe(self) -> str:
        s = f"tokens_per_block={self.tokens_per_block}, FULL slot {self.full_slot_bytes} B"
        if self.has_swa:
            s += f", SWA slot {self.swa_slot_bytes} B (window {self.swa_window_blocks})"
        s += f", slot_align={self.slot_align}"
        if self.hash_scheme:
            s += f", hash_scheme={self.hash_scheme}"
        if self.register_chunk_tokens:
            s += f", register_chunk_tokens={self.register_chunk_tokens}"
        return s


def register_chunk_blocks(register_chunk_tokens: int, tokens_per_block: int) -> int:
    """The RHT registration chunk in blocks, by radixshmem's rule
    (``ShmConfig::effective_register_chunk_size``): ``register_chunk_tokens //
    block_size``, at least 1. 0 tokens = no chunk alignment."""
    tokens = int(register_chunk_tokens)
    if tokens <= 0:
        return 0
    return max(1, tokens // max(1, int(tokens_per_block)))


def expected_geometry(model_config: ModelConfig, cache_config: CacheConfig) -> RadixGeometry:
    if GLOBAL_CONFIG_FROM_ENV.cpu_layout_type != KVCacheLayoutType.BLOCKFIRST:
        raise ValueError(
            "radixshmem needs FLEXKV_CPU_LAYOUT=BLOCKFIRST: one SlotStore slot is one "
            "contiguous block, which LAYERFIRST does not give")
    geo = RadixGeometry(
        tokens_per_block=int(cache_config.tokens_per_block),
        full_slot_bytes=cpu_block_bytes(model_config, cache_config),
        hash_scheme=GLOBAL_CONFIG_FROM_ENV.hash_scheme,
    )
    swa = swa_pool_config(cache_config)
    if swa is not None:
        if swa.window_blocks < 1:
            raise ValueError(
                f"cache_config.swa.window_blocks={swa.window_blocks} must be >= 1")
        geo = dataclasses.replace(
            geo, swa_slot_bytes=swa_block_bytes(model_config, cache_config),
            swa_window_blocks=int(swa.window_blocks))
    return geo


def _nothing_answers(e: BaseException) -> bool:
    """Whether an attach error means no server answered at the socket yet.
    radixshmem's RPC layer raises ``RuntimeError("UNAVAILABLE: ...")`` for a
    missing or unreachable server and ``TimeoutError`` for an RPC deadline;
    both are worth retrying. Anything else is a live server's answer (e.g.
    ``INTERNAL: server is closed``) or a programming error and is raised as is."""
    return isinstance(e, TimeoutError) or (
        isinstance(e, RuntimeError) and str(e).startswith("UNAVAILABLE"))


def _current_status(client: "radixshmem.RadixClient"):
    """The server's state now (one RPC); the constructor-time info when the
    server cannot be asked any more."""
    try:
        return client.status()
    except Exception:  # noqa: BLE001 - gone or unreachable: report what we had
        return client.info


def attach_radix_client(name: Optional[str] = None,
                        *,
                        geometry: Any = None,
                        timeout_s: Optional[float] = None,
                        max_outstanding: Optional[int] = None,
                        attach_index: bool = False,
                        label: str = "radixshmem") -> "radixshmem.RadixClient":
    """A ready ``radixshmem.RadixClient`` on the radix-server ``name`` (default:
    :func:`radix_server_name`), at the socket radixshmem derives from the name.

    ``attach_index=True`` also brings the index client up before returning
    (RDMA queue pairs to every peer's RHT shard on a cluster) and retries a
    peer that does not accept yet; callers that only read ``info`` (adopting
    counts, asking about the cluster) leave it off and open no RDMA state.

    With ``geometry`` (a :class:`RadixGeometry` or a ``radixshmem.Geometry``) the
    client hands the server FlexKV's slot shape on the way; the server plans
    the counts from its budget. That is idempotent, so every FlexKV process
    may bring it; a server already serving another geometry (another model or
    page size on this node) is refused, and so is one whose budget cannot hold
    FlexKV's slots. Without a geometry the call only waits for a server that
    somebody else configured.

    Retries while the server is not reachable yet (the operator may start it
    late), then blocks in ``wait_ready`` -- the rendezvous of a cluster and
    the SlotStore prefault happen there -- for ``timeout_s`` in total
    (default ``READY_TIMEOUT_S``).
    """
    _ensure_radixshmem()
    name = name or radix_server_name()
    if timeout_s is None:
        timeout_s = READY_TIMEOUT_S
    if max_outstanding is None:
        max_outstanding = MAX_OUTSTANDING
    spec = geometry.to_radixshmem() if isinstance(geometry, RadixGeometry) else geometry
    where = default_endpoint(name)

    deadline = time.monotonic() + float(timeout_s)
    last: Optional[BaseException] = None
    while True:
        try:
            client = radixshmem.RadixClient(name, spec, max_outstanding=max_outstanding)
            break
        except radixshmem.GeometryMismatch as e:
            raise ValueError(
                f"{label}: radix-server {name} already serves another geometry ({e}); every "
                f"engine attached to one server must run the same model, page size and SWA "
                f"configuration") from e
        except ValueError as e:
            raise ValueError(
                f"{label}: radix-server {name} cannot serve FlexKV's geometry ({e}); check its "
                f"--data-bytes / --swa-ratio") from e
        except Exception as e:  # noqa: BLE001 - classified below
            if not _nothing_answers(e):
                flexkv_logger.error(
                    f"{label}: attach to radix-server {name} at {where} failed: {e!r}")
                raise
            last = e
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{label}: no radix-server named {name} reachable at {where} within "
                    f"{timeout_s:.0f}s (start it with `radix-server --name {name} "
                    f"--data-bytes ...`): {last}") from e
            flexkv_logger.debug(f"{label}: radix-server {name} not reachable yet ({e}); retrying")
            time.sleep(0.5)

    remaining = max(1.0, deadline - time.monotonic())
    try:
        info = client.wait_ready(remaining)
    except TimeoutError as e:
        info = _current_status(client)
        mode, err = info.mode, info.last_error
        client.close()
        raise TimeoutError(
            f"{label}: radix-server {name} not ready within {timeout_s:.0f}s (mode={mode}"
            + (f", last_error={err!r}" if err else "")
            + ("; nobody handed it a geometry" if spec is None and mode == "waiting" else "")
            + ")") from e
    except RuntimeError as e:
        client.close()
        raise RuntimeError(f"{label}: radix-server {name} failed to configure: {e}") from e
    if attach_index:
        if getattr(spec, "slot_meta_path", "") and not getattr(info, "persist_enabled", False):
            # Recreate the lock after a reboot so attach takes a shared lock.
            from radixshmem.persist import WriterLock
            fence = WriterLock(name)
            try:
                _attach_index(client, name, deadline, label)
            finally:
                del fence
        else:
            _attach_index(client, name, deadline, label)
    flexkv_logger.info(
        f"{label}: attached radix-server {name} ({where}): index={info.index_name}, "
        f"rank={info.rank}/{info.world_size}, data_plane={info.data_plane}, "
        f"geometry={_describe_published(info.geometry)}")
    return client


def _attach_index(client: "radixshmem.RadixClient", name: str, deadline: float, label: str) -> None:
    """Bring the index client up now (``client.index``) instead of on first use.
    On a cluster this opens the RDMA queue pairs to every peer's RHT shard;
    right after the rendezvous a peer's holder may not accept yet, and
    radixshmem gives up on such a connect with ``RhtConsumer: failed to
    connect RHT holder``. That is retried until ``deadline``; any other error
    is raised at once."""
    attempt = 0
    while True:
        try:
            client.index
            return
        except RuntimeError as e:
            transient = "RHT" in str(e) or "RhtConsumer" in str(e)
            if not transient or time.monotonic() >= deadline:
                client.close()
                raise RuntimeError(f"{label}: radix-server {name}: attaching the index failed: {e}") from e
            attempt += 1
            flexkv_logger.warning(
                f"{label}: radix-server {name}: RHT peer not reachable yet ({e}); retry {attempt} "
                f"in 5s")
            time.sleep(5.0)


def _describe_published(g: Optional[Dict[str, Any]]) -> str:
    if not g:
        return "(none)"
    parts = [f"block_size={g.get('block_size')}",
             f"register_chunk_tokens={g.get('register_chunk_tokens', 0)}"]
    for kind, pool in (g.get("pools") or {}).items():
        s = f"{kind.upper()} {pool.get('num_slots')} x {pool.get('slot_bytes')} B"
        if kind == "swa":
            s += f" (window {pool.get('window_blocks')})"
        parts.append(s)
    return ", ".join(parts)


def _published_geometry(client: "radixshmem.RadixClient", label: str) -> Dict[str, Any]:
    g = client.geometry
    if not g:
        info = client.status()
        g = info.geometry
        if not g:
            raise ValueError(
                f"{label}: radix-server {client.name} has no geometry yet (mode={info.mode}); "
                f"attach with FlexKV's geometry first")
    return g


def check_geometry(client: "radixshmem.RadixClient", expected: RadixGeometry,
                   label: str = "radixshmem") -> None:
    """Fail closed when the server's regions differ from FlexKV's own layout: a
    stride or page mismatch would otherwise become a silent misaddressed
    transfer. Slot counts are not checked here -- they are the server's, taken
    over by :func:`adopt_geometry`."""
    _ensure_radixshmem()
    g = _published_geometry(client, label)
    pools = g["pools"]
    diffs: List[str] = []
    if int(g["block_size"]) != expected.tokens_per_block:
        diffs.append(f"tokens_per_block server={g['block_size']} flexkv={expected.tokens_per_block}")
    chunk_tokens = int(g.get("register_chunk_tokens", 0))
    if expected.register_chunk_tokens and chunk_tokens != expected.register_chunk_tokens:
        diffs.append(f"register_chunk_tokens server={chunk_tokens} "
                     f"flexkv={expected.register_chunk_tokens}")
    elif chunk_tokens % max(1, expected.tokens_per_block):
        flexkv_logger.warning(
            f"{label}: radix-server {client.name}'s register_chunk_tokens={chunk_tokens} is not a "
            f"multiple of tokens_per_block={expected.tokens_per_block}; the RHT registration "
            f"chunk is {register_chunk_blocks(chunk_tokens, expected.tokens_per_block)} blocks")
    served_scheme = str(g.get("hash_scheme") or "xxh64-v1")
    if served_scheme != (expected.hash_scheme or "xxh64-v1"):
        diffs.append(f"hash_scheme server={served_scheme} flexkv={expected.hash_scheme or 'xxh64-v1'}")
    full = pools["full"]
    if int(full["slot_bytes"]) != expected.full_slot_bytes:
        diffs.append(f"FULL slot_bytes server={full['slot_bytes']} flexkv={expected.full_slot_bytes}")
    if not client.info.data_plane:
        diffs.append("server is index-only (no --data-bytes); FlexKV needs the data plane")
    else:
        store = client.store
        stride = int(store.pool(radixshmem.ComponentType.FULL).slot_bytes)
        if stride != expected.full_slot_bytes:
            diffs.append(f"FULL stride server={stride} flexkv={expected.full_slot_bytes} "
                         f"(the server rounds slots up to slot_align={g.get('slot_align')}; "
                         f"FlexKV asks for {expected.slot_align})")
    swa = pools.get("swa")
    if expected.has_swa:
        if swa is None:
            diffs.append("server has no SWA pool but FlexKV's SWA tier is on "
                         "(start it with --swa-ratio)")
        else:
            if int(swa["slot_bytes"]) != expected.swa_slot_bytes:
                diffs.append(f"SWA slot_bytes server={swa['slot_bytes']} flexkv={expected.swa_slot_bytes}")
            if int(swa.get("window_blocks", 0)) != expected.swa_window_blocks:
                diffs.append(f"SWA window server={swa.get('window_blocks')} "
                             f"flexkv={expected.swa_window_blocks}")
            if client.info.data_plane:
                stride = int(client.store.pool(radixshmem.ComponentType.SWA).slot_bytes)
                if stride != expected.swa_slot_bytes:
                    diffs.append(f"SWA stride server={stride} flexkv={expected.swa_slot_bytes}")
    elif swa is not None:
        diffs.append("server has an SWA pool that FlexKV's configuration does not")
    if diffs:
        raise ValueError(
            f"{label}: the radix-server's regions do not match FlexKV's layout "
            f"({expected.describe()}): " + "; ".join(diffs))


def adopt_geometry(cache_config: CacheConfig, client: "radixshmem.RadixClient",
                   label: str = "radixshmem") -> Dict[str, int]:
    """Take over what the server planned and published: the slot counts into
    ``cache_config`` (``num_cpu_blocks`` = the FULL pool, ``swa.num_slots`` =
    the SWA pool; whatever ``cpu_cache_gb`` had produced was a placeholder in
    this mode) and the RHT registration chunk, which FlexKV does not bring
    itself: ``register_chunk_tokens`` is the server's ``--register-chunk-tokens``
    and ``register_chunk_blocks`` that in FlexKV blocks. Run it after any
    ``recompute_cache_block_counts`` in the same process (that recompute sizes
    from ``cpu_cache_gb`` and would undo this). Returns ``{"full": n, "swa": m,
    "register_chunk_tokens": t, "register_chunk_blocks": b}`` ("swa" only with
    an SWA tier)."""
    g = _published_geometry(client, label)
    pools = g["pools"]
    counts: Dict[str, int] = {"full": int(pools["full"]["num_slots"])}
    before = int(cache_config.num_cpu_blocks)
    cache_config.num_cpu_blocks = counts["full"]
    note = f"FULL {counts['full']} slots (cpu_cache_gb had given {before})"
    swa = swa_pool_config(cache_config)
    if swa is not None:
        published = pools.get("swa")
        if published is None:
            raise ValueError(
                f"{label}: FlexKV's SWA tier is on but radix-server {client.name} planned no SWA "
                f"pool; start it with --swa-ratio")
        counts["swa"] = int(published["num_slots"])
        swa_before = int(swa.num_slots)
        swa.num_slots = counts["swa"]
        note += f", SWA {counts['swa']} slots (had {swa_before})"
    counts["register_chunk_tokens"] = int(g.get("register_chunk_tokens", 0))
    counts["register_chunk_blocks"] = register_chunk_blocks(counts["register_chunk_tokens"],
                                                            int(g["block_size"]))
    note += (f"; RHT registration chunk {counts['register_chunk_tokens']} tokens = "
             f"{counts['register_chunk_blocks']} blocks")
    flexkv_logger.info(f"{label}: adopted radix-server {client.name}'s geometry: {note}")
    return counts


def adopt_radix_server(model_config: ModelConfig, cache_config: CacheConfig,
                       *,
                       name: Optional[str] = None,
                       label: str = "radixshmem") -> Dict[str, int]:
    """Attach to this node's radix-server with FlexKV's geometry, take over the
    slot counts it planned (:func:`adopt_geometry`) and its cluster rank
    (``cache_config.distributed_node_id``), then detach. Every process that
    sizes something from ``cache_config`` runs this before it does: the
    KVManager before it starts a KVServer or a KVTaskEngine, the KVTaskEngine
    host itself (a KVServer may be started on its own) and, with a live client,
    the TE. Idempotent: the server accepts the same geometry any number of
    times."""
    geometry = expected_geometry(model_config, cache_config)
    client = attach_radix_client(name, geometry=geometry, label=label)
    try:
        counts = adopt_geometry(cache_config, client, label=label)
        cache_config.distributed_node_id = radix_cluster_rank(client)
        flexkv_logger.info(
            f"{label}: radix-server {client.name}: cluster rank "
            f"{cache_config.distributed_node_id}/{client.info.world_size}, "
            f"FlexKV geometry {geometry.describe()}")
        return counts
    finally:
        client.close()


def radix_server_is_distributed(model_config: ModelConfig, cache_config: CacheConfig,
                                *,
                                name: Optional[str] = None,
                                timeout_s: Optional[float] = None,
                                label: str = "radixshmem") -> bool:
    """Whether this node's radix-server is part of a cluster (world_size > 1),
    i.e. whether peer pulls are possible. Asked of the server itself once it
    is ready, so every process that asks gets the same answer -- the framework
    adapters gate the prefetch path on it in every TP rank, and the ranks must
    agree. The attach brings FlexKV's geometry like every other one, so the
    question can be asked of a server nobody has configured yet."""
    geometry = expected_geometry(model_config, cache_config)
    client = attach_radix_client(name, geometry=geometry, timeout_s=timeout_s, label=label)
    try:
        return int(client.info.world_size) > 1
    finally:
        client.close()


def radix_cluster_rank(client: "radixshmem.RadixClient") -> int:
    """This node's rank in the radix cluster (0 on a standalone server)."""
    rank = int(getattr(client.info, "rank", -1))
    return rank if rank >= 0 else int(client.rank())
