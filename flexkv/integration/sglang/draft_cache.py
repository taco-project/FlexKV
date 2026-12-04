"""Physical draft members of one atomic FlexKV cache entry.

Compatible rows join an existing group as tail layers (packed). Other rows
remain native heterogeneous groups (sidecars), in the same registration and
transfer task. No independent cache index or publication is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json


from flexkv.integration.sglang.weights_identity import weights_digest


def _normalize_pool_dtype(dtype) -> str | None:
    if dtype is None:
        return None
    raw = str(dtype).strip().lower()
    if not raw or raw == "auto":
        return None
    if raw.startswith("torch."):
        raw = raw[len("torch.") :]
    if raw in ("fp8_e4m3fnuz", "float8_e4m3fnuz"):
        return "fp8_e4m3fnuz"
    if raw in ("fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn"):
        return "fp8_e4m3"
    if raw in ("fp8_e5m2fnuz", "float8_e5m2fnuz"):
        return "fp8_e5m2fnuz"
    if raw in ("fp8_e5m2", "fp8_e5m2fn", "float8_e5m2"):
        return "fp8_e5m2"
    if raw in ("bf16", "bfloat16"):
        return "bfloat16"
    if raw in ("fp16", "float16", "half"):
        return "float16"
    if raw in ("fp32", "float32", "float"):
        return "float32"
    return raw


def _extract_logical_pool_dtype(pool) -> str | None:
    for candidate in (pool, getattr(pool, "swa_kv_pool", None)):
        if candidate is None:
            continue
        norm = _normalize_pool_dtype(getattr(candidate, "dtype", None))
        if norm is not None:
            return norm
    kv_pools = getattr(pool, "kv_pools", None)
    if isinstance(kv_pools, dict):
        for sub in kv_pools.values():
            norm = _normalize_pool_dtype(getattr(sub, "dtype", None))
            if norm is not None:
                return norm
    return None


def _signature(group):
    sample = group["buffers"][0]
    return (
        group["ratio"],
        group["sub_page_size"],
        tuple(sample.shape),
        tuple(sample.stride()),
        str(sample.dtype),
        str(sample.device),
    )


def _group(name, buffers, layers, page, ratio=1):
    if not buffers or all(b.numel() == 0 for b in buffers):
        return None
    sample = buffers[0]
    if sample.ndim != 2 or not sample.is_contiguous():
        raise ValueError(f"{name}: expected contiguous physical page rows")
    if sample.shape[1] % page:
        raise ValueError(f"{name}: row width does not tile its physical page")
    if len(buffers) != len(layers) or any(
        b.shape != sample.shape or b.dtype != sample.dtype or b.device != sample.device or not b.is_contiguous()
        for b in buffers
    ):
        raise ValueError(f"{name}: inconsistent layer buffers")
    return dict(
        name=name,
        buffers=list(buffers),
        layer_ids=list(layers),
        sub_page_size=page,
        ratio=ratio,
        bytes_per_token=sample.shape[1] // page * sample.element_size(),
        dtype=sample.dtype,
    )


def _paged_rows(buffers, page, name):
    rows = []
    for buffer in buffers:
        if buffer.ndim != 3 or not buffer.is_contiguous() or buffer.shape[0] % page:
            raise ValueError(f"{name}: MLA token rows must tile full pages")
        rows.append(buffer.view(buffer.shape[0] // page, -1))
    return rows


def _indexer_group(name, buffers, layers, page, skip=None):
    """Retain logical IDs when skip-topk layers have no Index-K storage."""
    if len(buffers) != len(layers) or (skip is not None and len(skip) != len(layers)):
        raise ValueError(f"{name}: indexer layer metadata length mismatch")
    if skip is not None:
        if any(not flag and buffer.numel() == 0 for flag, buffer in zip(skip, buffers)):
            raise ValueError(f"{name}: missing active indexer buffer")
        # Ordinary pools can alias a previous active buffer for skip-topk;
        # layer-split nonowners are rejected before this generic planner.
        active = [(buffer, layer) for buffer, layer, flag in zip(buffers, layers, skip) if not flag]
    else:
        active = [(buffer, layer) for buffer, layer in zip(buffers, layers) if buffer.numel()]
    return _group(name, [buffer for buffer, _ in active], [layer for _, layer in active], 1, page)


def _append(groups, candidate):
    if candidate is None:
        return "empty"
    for existing in groups:
        if _signature(existing) == _signature(candidate):
            existing["buffers"].extend(candidate["buffers"])
            existing["layer_ids"].extend(candidate["layer_ids"])
            return "packed"
    groups.append(candidate)
    return "sidecar"


@dataclass
class DraftCachePlan:
    full_groups: list
    swa_groups: list
    target_layers: int
    transfer_layers: int
    modes: list
    fingerprint: str


def build_draft_cache_plan(*, target_pool, draft_pools, target_layers, page_size, target_groups, is_dsv4, identity):
    """Build a PP1 plan for MLA and DeepSeek split pools with shared slot maps.

    Request rings and unified/fused arenas have different lifetimes. They are
    rejected here until their owning reconstruction/alias contract is passed
    explicitly, instead of serializing request-scoped state as prefix pages.
    """
    if any(getattr(pool, "layer_shard_enabled", False) for pool in (target_pool, *draft_pools)):
        raise NotImplementedError("Layer-sharded draft caches require an owner-aware layer-split registration")
    if not target_groups or any(group is None for group in target_groups):
        raise ValueError("Draft caches require nonempty target KV groups")
    full = [{**g, "buffers": list(g["buffers"]), "layer_ids": list(g["layer_ids"])} for g in target_groups]
    swa = []
    target_swa = getattr(target_pool, "swa_kv_pool", None)
    if target_swa is not None:
        buffers = list(target_swa.kv_buffer)
        ids = list(range(len(buffers)))
        target_group = _group("swa", buffers, ids, int(target_swa.page_size))
        if target_group is None:
            raise ValueError("Draft caches require nonempty target SWA buffers")
        swa.append(target_group)
    modes = []
    tail = target_layers
    for index, pool in enumerate(draft_pools):
        count = int(pool.layer_num)
        if count <= 0:
            raise ValueError("Draft caches require a positive layer count")
        layers = list(range(tail, tail + count))
        if getattr(pool, "_unified_kv", False) or getattr(pool, "swa_req_ring_size", None) is not None:
            raise NotImplementedError("FlexKV draft request rings/unified arenas require reconstruction support")
        if hasattr(pool, "compression_ratios"):
            start = int(getattr(pool, "_stage_start", 0))
            end = int(getattr(pool, "_stage_end", start + count))
            if any(pool.compression_ratios[start:end]):
                raise NotImplementedError("FlexKV compressed full draft pools are not supported yet")
            draft_swa = getattr(pool, "swa_kv_pool", None)
            if target_swa is None or draft_swa is None:
                raise NotImplementedError("Paged DeepSeek draft SWA requires the target SWA mapping")
            if int(draft_swa.page_size) != int(target_swa.page_size):
                raise ValueError("Draft/target SWA page sizes must share the same physical slot mapping")
            # SGLang binds the draft to the target allocator. Both paged SWA
            # pools must cover the same physical slot space; a full-capacity
            # identity-mapped draft must not follow the target SWA map.
            if int(getattr(pool, "swa_size", -1)) != int(getattr(target_pool, "swa_size", -2)):
                raise ValueError("Draft/target SWA slot capacities differ")
            source_map = getattr(target_pool, "full_to_swa_index_mapping", None)
            draft_map = getattr(pool, "full_to_swa_index_mapping", None)
            if source_map is None or draft_map is None or (
                draft_map is not source_map and (
                    draft_map.data_ptr() != source_map.data_ptr()
                    or draft_map.dtype != source_map.dtype
                    or draft_map.shape != source_map.shape
                    or draft_map.stride() != source_map.stride()
                )
            ):
                raise ValueError("Draft SWA must share the target full-to-SWA mapping")
            candidate = _group(f"draft{index}_swa", list(draft_swa.kv_buffer), layers, int(draft_swa.page_size))
            if candidate is None or candidate["buffers"][0].shape[0] < swa[0]["buffers"][0].shape[0]:
                raise ValueError("Draft SWA does not cover the target allocator's physical page space")
            modes.append(_append(swa, candidate))
        else:
            buffers = getattr(pool, "kv_buffer", None)
            if buffers is None:
                raise NotImplementedError("FlexKV draft support currently requires MLA or DeepSeek split pools")
            if len(buffers) != count:
                raise ValueError("Draft KV layer count mismatch")
            rows = _paged_rows(buffers, page_size, "draft KV")
            required_pages = full[0]["buffers"][0].shape[0]
            if rows[0].shape[0] < required_pages:
                raise ValueError("Draft KV does not cover the target allocator's physical page space")
            modes.append(_append(full, _group(f"draft{index}_kv", rows, layers, page_size)))
            indexers = list(getattr(pool, "index_k_with_scale_buffer", None) or [])
            if indexers:
                candidate = _indexer_group(
                    f"draft{index}_indexer", indexers, layers, page_size, getattr(pool, "skip_topk_layers", None)
                )
                if candidate is not None and candidate["buffers"][0].shape[0] < required_pages:
                    raise ValueError("Draft indexer does not cover the target allocator's physical page space")
                modes.append(_append(full, candidate))
        tail += count
    target_device = full[0]["buffers"][0].device
    if any(b.device != target_device for group in full + swa for b in group["buffers"]):
        raise ValueError("Draft and target buffers must belong to the same rank device")
    identity = dict(identity)
    for field, key, is_draft in (
        ("model_path", "weights_digest", False),
        ("speculative_draft_model_path", "draft_weights_digest", True),
    ):
        generation = weights_digest(identity.get(field), draft=is_draft)
        if generation is not None:
            identity[key] = generation
    description = {
        "version": 1,
        "identity": identity,
        "target_layers": target_layers,
        "transfer_layers": tail,
        "full": [],
        "swa": [],
    }
    physical_formats = []
    for p in (target_pool, *draft_pools):
        fmt = dict(
            type=type(p).__name__,
            layout=str(getattr(p, "kv_layout", None)),
            start_layer=getattr(p, "start_layer", getattr(p, "_stage_start", None)),
            end_layer=getattr(p, "end_layer", getattr(p, "_stage_end", None)),
        )
        pool_dtype = _extract_logical_pool_dtype(p)
        if pool_dtype is not None:
            fmt["kv_dtype"] = pool_dtype
        physical_formats.append(fmt)
    description["physical_formats"] = physical_formats
    for label, groups in [("full", full), ("swa", swa)]:
        for group in groups:
            sample = group["buffers"][0]
            # Capacity may differ across otherwise compatible instances. Cache
            # identity describes the bytes of a page, not the allocation size.
            description[label].append(
                dict(
                    layers=group["layer_ids"],
                    ratio=group["ratio"],
                    page=group["sub_page_size"],
                    width=sample.shape[1],
                    dtype=str(sample.dtype),
                )
            )
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    return DraftCachePlan(full, swa, target_layers, tail, modes, fingerprint)


def standard_target_groups(pool, page_size, target_layers, indexer_group=None):
    if getattr(pool, "layer_shard_enabled", False):
        raise NotImplementedError("Layer-sharded target caches require an owner-aware layer-split registration")
    buffers = getattr(pool, "kv_buffer", None)
    if buffers is None:
        raise NotImplementedError("FlexKV draft target must use MLA or DeepSeek split pools")
    groups = [_group("kv", _paged_rows(buffers, page_size, "target KV"), range(target_layers), page_size)]
    indexers = (
        list(indexer_group.buffers)
        if indexer_group is not None
        else list(getattr(pool, "index_k_with_scale_buffer", None) or [])
    )
    if indexers:
        layer_ids = indexer_group.layer_indices if indexer_group is not None else range(target_layers)
        skip = getattr(pool, "skip_topk_layers", None) if indexer_group is None else None
        indexer = _indexer_group("indexer", indexers, layer_ids, page_size, skip)
        if indexer is not None:
            groups.append(indexer)
    return groups


class TargetDraftTransferCounter:
    """Preserve target overlap, and drain draft tail layers at its last layer."""

    def __init__(self, counter, target_layers, transfer_layers):
        self.counter = counter
        self.target_layers = target_layers
        self.transfer_layers = transfer_layers

    def wait_until(self, layer):
        self.counter.wait_until(layer)
        if layer == self.target_layers - 1:
            for pending in range(self.transfer_layers):
                self.counter.wait_until(pending)


class DraftTransferCounter:
    def __init__(self, counter, transfer_layers):
        self.counter = counter
        self.transfer_layers = transfer_layers

    def wait_until(self, layer):
        # Some draft backends can read before the last target attention hook.
        # Fence every outstanding member before the counter's terminal layer
        # retires the consumer; do not assume completion order across workers.
        for pending in range(self.transfer_layers):
            self.counter.wait_until(pending)
