"""Shared BLOCKFIRST layout, cache identity and Store configuration."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from flexkv.common.block import _get_namespace_hash_key
from flexkv.common.hash_utils import Hasher
from flexkv.external.mooncake_store_utils import MooncakeStoreConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.integration.sglang.connector import _dsv4_layer_group_specs, _pack_dsv4_indexer_full_pages
from flexkv.integration.sglang.draft_cache import _group, build_draft_cache_plan

from .weights_identity import CanonicalModelIdentityError, resolve_canonical_model_identity, weights_digest

logger = logging.getLogger(__name__)

PAGE = 256
STATE_ROWS = 1 + 8  # Mamba slot followed by the chronological draft window.
TILE_BYTES = 8192
MM_PAD_SHIFT_VALUE = 1_000_000
MM_PAD_MAX_VALUE = MM_PAD_SHIFT_VALUE + (1 << 30) - 1


def has_mm_features(req) -> bool:
    features = getattr(req, "mm_features", None)
    return features.numel() > 0 if isinstance(features, torch.Tensor) else bool(features)


def extract_request_mm_backend(req, fallback: str | None = None) -> str | None:
    """Read the preprocessing backend that produced the request's image identities."""
    mm = getattr(req, "multimodal_inputs", None)
    items = getattr(mm, "mm_items", None)
    backends = set()
    if isinstance(items, (list, tuple)):
        for item in items:
            metadata = getattr(item, "model_specific_data", None)
            if not isinstance(metadata, dict):
                continue
            config = metadata.get("dsv41_image_cache_config")
            backend = config.get("backend") if isinstance(config, dict) else None
            if isinstance(backend, str) and backend:
                backends.add(backend)
    if len(backends) > 1:
        return "mixed"
    return next(iter(backends), fallback if isinstance(fallback, str) and fallback else None)


def inspect_multimodal_l3_request(req, *, max_token_len: int | None = None) -> tuple[bool, int, int]:
    """Validate image identity in the actual hash input, including spans beyond the pull limit."""
    if has_mm_features(req):
        return False, 0, 0
    mm = getattr(req, "multimodal_inputs", None)
    if mm is None:
        return True, 0, 0
    if getattr(mm, "mrope_positions", None) is not None or getattr(mm, "mrope_position_delta", None) is not None:
        return False, 0, 0
    items = getattr(mm, "mm_items", None)
    if not isinstance(items, (list, tuple)):
        return False, 0, 0
    if not items:
        return True, 0, 0
    ids = getattr(req, "origin_input_ids", None)
    if ids is None or not len(ids):
        return False, 0, 0
    n = len(ids)
    cap = n if max_token_len is None else max(0, min(n, int(max_token_len)))
    spans = []
    for item in items:
        modality = getattr(item, "modality", None)
        if modality != "IMAGE" and getattr(modality, "name", None) != "IMAGE":
            return False, 0, 0
        pad = getattr(item, "pad_value", None)
        if not isinstance(pad, int) or isinstance(pad, bool) or not MM_PAD_SHIFT_VALUE <= pad <= MM_PAD_MAX_VALUE:
            return False, 0, 0
        offsets = getattr(item, "offsets", None)
        if not isinstance(offsets, (list, tuple)) or not offsets:
            return False, 0, 0
        for span in offsets:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                return False, 0, 0
            start, end = span
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in span) or not 0 <= start <= end < n:
                return False, 0, 0
            spans.append((start, end, pad))

    previous_end = -1
    prefix = total = 0
    for start, end, pad in sorted(spans):
        if start <= previous_end or ids[start] != pad or ids[end] != pad:
            return False, 0, 0
        try:
            padded = np.asarray(ids[start : end + 1], dtype=np.int64)
        except (TypeError, ValueError, OverflowError):
            return False, 0, 0
        if not (padded == pad).all():
            return False, 0, 0
        total += end + 1 - start
        prefix += max(0, min(end + 1, cap) - start)
        previous_end = end
    return True, prefix, total


def is_multimodal_l3_compatible(req) -> bool:
    return inspect_multimodal_l3_request(req)[0]


def count_validated_image_tokens(req, start: int, stop: int) -> int:
    """Count validated image tokens in [start, stop) without reading token buffers again."""
    return sum(
        max(0, min(end + 1, stop) - max(begin, start))
        for item in req.multimodal_inputs.mm_items
        for begin, end in item.offsets
    )


@dataclass(frozen=True)
class PageEntry:
    component: str
    ratio: int
    source_layer_id: int
    buffer: torch.Tensor
    base: int
    offset: int
    width: int
    row_index: int = 0
    src_offset: int = 0


class PageLayout:
    """BLOCKFIRST rows, or gather-only slices selected by a vector of row IDs."""

    def __init__(self, groups):
        entries = []
        offset = 0
        for group in groups:
            layers = group.get("layer_ids", range(len(group["buffers"])))
            for layer, buf in zip(layers, group["buffers"], strict=True):
                buf = buf.view(torch.uint8)
                if buf.ndim != 2 or not buf.is_contiguous():
                    raise ValueError("Expected contiguous physical page rows")
                width = int(buf.shape[1])
                entries.append(
                    PageEntry(group.get("name", "page"), group.get("ratio", 1), layer,
                              buf, buf.data_ptr(), offset, width)
                )
                offset += width
        self._bind(entries)

    @classmethod
    def from_segments(
        cls, segments: list[tuple[torch.Tensor, int, int, int, int]], *, num_index_columns: int
    ) -> PageLayout:
        """Bind ordered (buffer, index column, source byte, destination byte, width) slices."""
        if type(num_index_columns) is not int or num_index_columns <= 0:
            raise ValueError("Expected a positive integer number of index columns")
        entries = []
        limits = [None] * num_index_columns
        offset = 0
        for buf, col, src, dst, width in segments:
            if (
                not isinstance(buf, torch.Tensor)
                or buf.dtype != torch.uint8 or buf.ndim != 2 or not buf.is_contiguous()
                or not all(type(v) is int for v in (col, src, dst, width))
                or not 0 <= col < num_index_columns or dst != offset or width <= 0
                or src < 0 or src + width > buf.shape[1] or len(buf) <= 1
            ):
                raise ValueError("Invalid STATE segment or non-contiguous destination")
            entries.append(PageEntry("state", 1, len(entries), buf, buf.data_ptr() + src, dst, width, col, src))
            limits[col] = min(limits[col] or len(buf), len(buf))
            offset += width
        if None in limits:
            raise ValueError("Segments must cover every index column")
        layout = cls.__new__(cls)
        layout._bind(entries, tuple(limits))
        return layout

    def _bind(self, entries, row_limits=()):
        if not entries:
            raise ValueError("Expected at least one physical page buffer")
        self.entries = entries
        self.buffers = [e.buffer for e in entries]
        self.offsets = [e.offset for e in entries]
        self.size = entries[-1].offset + entries[-1].width
        self.row_limits = row_limits
        # For STATE each index addresses every slice in its column; use their minimum capacity.
        capacities = row_limits or [len(b) for b in self.buffers]
        device = self.buffers[0].device
        tile_entries = []
        for part, entry in enumerate(entries):
            if entry.buffer.device != device:
                raise ValueError("Expected all page buffers on the same device")
            extra = (entry.row_index, entry.buffer.shape[1]) if row_limits else ()
            for start in range(0, entry.width, TILE_BYTES):
                tile_entries.append((part, start, entry.width, entry.offset, *extra))
        self.ptrs = torch.tensor([e.base for e in entries], dtype=torch.uint64, device=device)
        self.capacities = torch.tensor(capacities, device=device, dtype=torch.int64)
        self.tile_map = torch.tensor(tile_entries, device=device, dtype=torch.int64)
        self.capacity = min(capacities)
        self.total_tiles = len(tile_entries)

    @classmethod
    def full(cls, groups):
        layout = cls(groups)
        store_layout = KVCacheLayout(
            type=KVCacheLayoutType.BLOCKFIRST,
            num_layer=len(layout.buffers),
            num_block=1,
            tokens_per_block=PAGE,
            num_head=1,
            head_size=1,
            kv_dim=1,
            layer_groups=_dsv4_layer_group_specs(groups),
        )
        if layout.size != store_layout.get_block_stride():
            raise ValueError("FULL page descriptor does not match FlexKV BLOCKFIRST stride")
        return layout

    def gather(self, rows, dst, page_valid=None):
        if self.row_limits and (
            rows.ndim != 2 or rows.shape[1] != len(self.row_limits)
            or rows.dtype != torch.int64 or not rows.is_contiguous()
            or rows.device != self.ptrs.device or dst.device != rows.device
            or dst.dtype != torch.uint8 or not dst.is_contiguous() or dst.numel() < len(rows) * self.size
            or (page_valid is not None and (
                page_valid.device != rows.device or not page_valid.is_contiguous() or page_valid.numel() < len(rows)
            ))
        ):
            raise ValueError("Invalid STATE index matrix or gather destination")
        num_pages = len(rows) if self.row_limits else int(rows.numel())
        if num_pages == 0 or self.total_tiles == 0:
            return
        has_valid = page_valid is not None
        if dst.device.type == "cpu":
            if self.row_limits:
                good = (rows[:, 0] > 0) & ((rows >= 0) & (rows < self.capacities)).all(dim=1)
            else:
                good = (rows > 0) & (rows < self.capacity)
            output = dst.view(-1)[: num_pages * self.size].view(num_pages, self.size)
            for e in self.entries:
                ids = rows[:, e.row_index] if self.row_limits else rows
                limit = self.row_limits[e.row_index] if self.row_limits else len(e.buffer)
                valid = (ids > 0) & (ids < limit)
                part = output[:, e.offset : e.offset + e.width]
                part.zero_()
                part[valid] = e.buffer[ids[valid].long(), e.src_offset : e.src_offset + e.width]
            if has_valid:
                page_valid[:num_pages].copy_(good)
            return
        from .dsv41_decode_l3_kernels import _gather_rows

        _gather_rows[(self.total_tiles, num_pages)](
            rows,
            self.ptrs,
            self.capacities,
            self.tile_map,
            dst,
            page_valid if has_valid else rows,
            self.capacity,
            self.size,
            TILE_BYTES,
            has_valid,
            len(self.row_limits),
        )

    def reference(self, rows):
        # Accuracy-only reference. Independent Torch indexing and host assembly.
        digests = []
        for row in rows.cpu().tolist():
            digest = hashlib.sha256()
            for e in self.entries:
                index = row[e.row_index] if self.row_limits else row
                limit = self.row_limits[e.row_index] if self.row_limits else len(e.buffer)
                if 0 < index < limit:
                    digest.update(e.buffer[index, e.src_offset : e.src_offset + e.width].cpu().numpy().tobytes())
                else:
                    digest.update(bytes(e.width))
            digests.append(digest.hexdigest())
        return digests


def _target_full_groups(target):
    if (
        getattr(target, "_unified_kv", False)
        or target.page_size != PAGE
        or set(target.index_pools) != {1, 2}
        or set(target.kv_pools) != {1, 2}
    ):
        raise ValueError("Decode L3 requires Flash-1017 split C1/C2 pools")
    groups = []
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
            if any(buf.ndim != 2 or not buf.is_contiguous() for buf in buffers):
                raise ValueError("FP4 subpages must admit an aliasing FULL page view")
            packed, subpage = _pack_dsv4_indexer_full_pages(
                buffers,
                full_page_size=PAGE,
                compress_ratio=ratio,
                physical_page_size=indexer.page_size,
            )
            groups.append(_group(f"c{ratio}_indexer_{suffix}", packed, layers, subpage, ratio))
    if any(group is None for group in groups):
        raise ValueError("Incomplete FULL layout")
    return groups


def full_cache_identity(
    full_groups, resolved_dtype, args, *, target=None, page_size=PAGE, weights_digest_str=None
):
    """Return the physical fingerprint and the namespace advertised to peers."""
    from .direct_l3_publisher import (
        extract_pool_kv_dtype, full_cache_format_namespace, resolve_kv_cache_dtype,
    )

    pool_dtype = extract_pool_kv_dtype(target) if target is not None else None
    canon_dtype = resolve_kv_cache_dtype(resolved_dtype, pool_dtype)
    if canon_dtype in ("fp8_e4m3", "fp8_e5m2") and pool_dtype == f"{canon_dtype}fnuz":
        canon_dtype = pool_dtype
    if canon_dtype is None:
        canon_dtype = str(resolved_dtype)
    model_path = getattr(args, "model_path", None)
    # Fingerprint the original checkpoint path before resolving its canonical alias.
    generation = weights_digest(model_path) if weights_digest_str is None else weights_digest_str.strip() or None
    model_path, revision = resolve_canonical_model_identity(
        model_path, getattr(args, "revision", None), weights_digest_str=generation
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
    if generation is not None:
        payload["weights_digest"] = generation
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fingerprint = hashlib.sha256(encoded).hexdigest()[:16]
    return fingerprint, full_cache_format_namespace(fingerprint, weights_digest_str=generation)


def _full_layout_fingerprint(full_groups, resolved_dtype, args) -> str:
    return full_cache_identity(full_groups, resolved_dtype, args)[0]


def try_compute_full_cache_namespace(target, resolved_dtype, args) -> str | None:
    """Compute the shared versioned FULL-only namespace, or None if unsupported."""
    from .direct_l3_publisher import extract_pool_kv_dtype, resolve_kv_cache_dtype

    pool_dtype = extract_pool_kv_dtype(target)
    canon_dtype = resolve_kv_cache_dtype(resolved_dtype, pool_dtype)
    if canon_dtype is None:
        return None
    try:
        full_groups = _target_full_groups(target)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return None
    # A malformed checkpoint must never fall back to writing unversioned KV.
    try:
        return full_cache_identity(full_groups, canon_dtype, args, target=target)[1]
    except CanonicalModelIdentityError:
        raise
    except (RuntimeError, ValueError, OSError) as exc:
        logger.warning("Failed to compute FULL cache namespace from weights identity (%s)", exc)
        return None


def _draft_plan(target, draft, args, peer, resolved_dtype):
    if (
        draft is None
        or getattr(target, "swa_kv_pool", None) is None
        or len(target.swa_kv_pool.kv_buffer) != 40
        or draft.layer_num != 3
    ):
        raise ValueError("Decode L3 SWA export requires Flash-1017 split C1/C2, paged SWA and DSpark")
    groups = _target_full_groups(target)
    identity = {
        k: getattr(args, k, None)
        for k in (
            "model_path",
            "revision",
            "speculative_algorithm",
            "speculative_draft_model_path",
            "speculative_draft_model_revision",
            "kv_cache_dtype",
            "speculative_draft_kv_cache_dtype",
            "tp_size",
            "pp_size",
            "dp_size",
            "attn_dp_size",
            "attn_cp_size",
            "dcp_size",
            "nnodes",
            "enable_dp_attention",
            "speculative_draft_tp_size",
        )
    }
    if peer:
        topology = peer.get("topology") or {}
        allowed = {
            "tp_size",
            "dp_size",
            "attn_dp_size",
            "attn_cp_size",
            "enable_dp_attention",
        }
        if set(topology) - allowed:
            raise ValueError("Only P topology fields may be overridden in the decode L3 peer contract")
        identity.update(topology)
        # FlexKV fingerprints the raw launch spelling. The release P uses
        # "auto", while D explicitly requests the same resolved FP8 type.
        # Check the resolved precision in addition to the full physical digest.
        if "requested_kv_cache_dtype" in peer:
            if (
                peer["requested_kv_cache_dtype"] != "auto"
                or peer.get("resolved_kv_cache_dtype") != "fp8_e4m3"
                or resolved_dtype != peer["resolved_kv_cache_dtype"]
            ):
                raise ValueError("P and D do not resolve to the same Flash FP8 KV precision")
            identity["kv_cache_dtype"] = "auto"
    plan = build_draft_cache_plan(
        target_pool=target,
        draft_pools=(draft,),
        target_layers=40,
        page_size=PAGE,
        target_groups=groups,
        is_dsv4=True,
        identity=identity,
    )
    if peer and "fingerprint" in peer and plan.fingerprint != peer["fingerprint"]:
        raise ValueError(f"Physical decode pages do not match the configured P fingerprint: {plan.fingerprint}")
    return plan


def _rank_device(mapping, rank, fallback):
    if isinstance(mapping, str):
        value = mapping.strip()
        if value and not (value.startswith(("{", "[")) or value.endswith(".json")):
            # SGLang already resolved the local GPU. A comma list is one NIC group.
            return value
    mapping = mapping or os.getenv("MOONCAKE_DEVICE_MAP")
    if not mapping and os.environ.get("MOONCAKE_DEVICE"):
        return os.environ["MOONCAKE_DEVICE"]
    if not mapping and Path("rdma.json").is_file():
        mapping = "rdma.json"
    if not mapping:
        return fallback
    if isinstance(mapping, str):
        value = mapping.strip()
        if value.startswith(("{", "[")):
            mapping = json.loads(value)
        elif value.endswith(".json"):
            mapping = json.loads(Path(value).read_text())
        elif "," in value:
            mapping = value.split(",")
        else:
            return value
    try:
        if rank < 0:
            raise ValueError(f"Invalid local rank {rank}")
        if isinstance(mapping, dict):
            device = mapping[str(rank)] if str(rank) in mapping else mapping[rank]
        else:
            device = mapping[rank]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"RDMA device mapping lacks local rank {rank}") from exc
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"Invalid RDMA device for local rank {rank}")
    return device.strip()


def _load_store_config_and_settings(rank=0, disaggregation_ib_device=None) -> tuple[MooncakeStoreConfig, dict]:
    """Load Mooncake Store client config from file or standard MOONCAKE_* env vars."""
    config_file = os.environ.get("FLEXKV_MOONCAKE_STORE_CONFIG_PATH")
    if config_file:
        settings = json.loads(Path(config_file).read_text())
        store_cfg = MooncakeStoreConfig.from_file(None, override_global_segment_size=0)
        if store_cfg.protocol == "rdma":
            store_cfg.device_name = _rank_device(disaggregation_ib_device, rank, store_cfg.device_name)
        return store_cfg, settings

    master = os.environ.get("MOONCAKE_MASTER", "").strip()
    if not master:
        raise ValueError("Decode L3 requires either FLEXKV_MOONCAKE_STORE_CONFIG_PATH or MOONCAKE_MASTER")
    master_host = master.rpartition(":")[0] if ":" in master else master
    metadata_server = os.environ.get("MOONCAKE_TE_META_DATA_SERVER", f"http://{master_host}:8080/metadata")
    protocol = os.environ.get("MOONCAKE_STORE_PROTOCOL", "rdma")
    device_name = _rank_device(disaggregation_ib_device, rank, "ionic_0") if protocol == "rdma" else ""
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


def join_namespace(model_namespace, scope):
    """Append an already encoded request scope, without a second encoding."""
    components = [model_namespace] if model_namespace is not None else []
    if scope is not None:
        components.extend(scope)
    return components


def cache_namespace(cache_format, extra_key=None, cache_salt=None):
    components = [cache_format] if cache_format is not None else []
    if extra_key is not None or cache_salt:
        components.extend(
            ("sglang:radix:v1", json.dumps([extra_key, cache_salt or None], ensure_ascii=True, separators=(",", ":")))
        )
    return components


def namespace_hasher(namespace):
    hasher = Hasher()
    hasher.reset()
    ns_key = _get_namespace_hash_key(namespace)
    if ns_key is not None:
        hasher.update(ns_key)
    return hasher
