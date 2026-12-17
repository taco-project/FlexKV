"""Physical draft members of one atomic FlexKV cache entry.

Draft layers normally use the target page IDs. A sliding draft window can
instead occupy the tail of each Mamba checkpoint, with an independent GPU
page table for a request-local ring. Both layouts use the target cache index
and publish the draft together with its checkpoint.

Target MLA rows may use the rank-shared copy modes. Draft MHA rows default to
``rank_private``. An explicitly replicated prefill draft can use a single host
copy with each TP rank writing part of the row.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from flexkv.integration.sglang.weights_identity import draft_cache_identity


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


def mamba_cache_settings(args, *, include_paths=False):
    """Resolve the same Mamba plan inputs on both peers, without placement or capacity."""
    resolved = {}
    for _, overrides in getattr(args, "_resolved_overrides", None) or ():
        resolved.update(overrides)
    fields = (
        "dtype", "quantization", "kv_cache_dtype", "mamba_ssm_dtype", "context_length",
        "json_model_override_args", "speculative_algorithm", "speculative_draft_model_quantization",
        "speculative_draft_kv_cache_dtype", "speculative_draft_window_size", "speculative_draft_sink_size",
        "speculative_num_draft_tokens", "speculative_dflash_block_size", "_speculative_draft_quantization_explicitly_set",
    )
    if include_paths:
        fields += ("model_path", "speculative_draft_model_path")
    settings = {key: resolved.get(key, getattr(args, key, None)) for key in fields}
    block_size = settings.pop("speculative_dflash_block_size")
    settings["speculative_num_draft_tokens"] = settings["speculative_num_draft_tokens"] or block_size
    overrides = settings["json_model_override_args"] or {}
    settings["json_model_override_args"] = json.loads(overrides) if isinstance(overrides, str) else overrides
    for key in ("dtype", "kv_cache_dtype", "mamba_ssm_dtype", "speculative_draft_kv_cache_dtype"):
        settings[key] = _normalize_pool_dtype(settings[key])
    if not settings["speculative_draft_kv_cache_dtype"]:
        settings["speculative_draft_kv_cache_dtype"] = settings["kv_cache_dtype"]
    return settings


def page_format(pool, buffer):
    """Describe one native token/page row before flattening it for transfer."""
    return dict(shape=list(buffer.shape[1:]), dtype=str(buffer.dtype),
                layout=str(getattr(pool, "kv_layout", getattr(pool, "kv_cache_layout", None))),
                kv_dtype=_extract_logical_pool_dtype(pool),
                fp8=getattr(pool, "dsa_kv_cache_store_fp8", False),
                kv_lora_rank=getattr(pool, "kv_lora_rank", None),
                qk_rope_head_dim=getattr(pool, "qk_rope_head_dim", None),
                index_kpool=getattr(pool, "index_kpool", 1),
                index_compress=getattr(pool, "index_kpool_compress", False),
                index_head_dim=getattr(pool, "index_head_dim", None),
                quant_block_size=getattr(pool, "quant_block_size", None))


def _signature(group):
    sample = group["buffers"][0]
    return (
        group["ratio"],
        group["sub_page_size"],
        tuple(sample.shape),
        tuple(sample.stride()),
        str(sample.dtype),
        str(sample.device),
        group.get("rank_private", False),
        group.get("tp_replicated", False),
    )


def _group(name, buffers, layers, page, ratio=1, *, rank_private=False, tp_replicated=False):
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
        rank_private=rank_private,
        tp_replicated=tp_replicated,
    )


def _paged_rows(buffers, page, name):
    rows = []
    for buffer in buffers:
        if buffer.ndim != 3 or not buffer.is_contiguous() or buffer.shape[0] % page:
            raise ValueError(f"{name}: MLA token rows must tile full pages")
        rows.append(buffer.view(buffer.shape[0] // page, -1))
    return rows


def _mha_page_rows(pool, buffers, page, name):
    """View per-layer K or V storage as one opaque row per physical page.

    NHD storage is ``[slots, H, D]``; paged layouts (HND, vectorized) already
    lead with the page dimension. The bytes inside a row stay in the pool's
    native layout, which is part of the plan fingerprint.
    """
    slot_rows = getattr(pool, "kv_cache_layout", "nhd") == "nhd"
    rows = []
    for buffer in buffers:
        if not buffer.is_contiguous() or (slot_rows and buffer.shape[0] % page):
            raise ValueError(f"{name}: MHA rows must be contiguous and tile full pages")
        rows.append(buffer.view(buffer.shape[0] // page if slot_rows else buffer.shape[0], -1))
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
        # A group holds one member per layer; K and V of the same layers stay
        # separate groups even when their rows look alike.
        if (_signature(existing) == _signature(candidate)
                and not set(existing["layer_ids"]) & set(candidate["layer_ids"])):
            existing["buffers"].extend(candidate["buffers"])
            existing["layer_ids"].extend(candidate["layer_ids"])
            return "packed"
    groups.append(candidate)
    return "sidecar"


_MHA_SIDE_BUFFERS = ("k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer")


def _full_draft_members(pool, index, layers, page_size, *, share_tp_replicas):
    """Physical groups of one full-attention draft pool, in transfer order."""
    count = len(layers)
    if getattr(pool, "kv_buffer", None) is not None:
        # MLA / DSA: one combined row per layer, identical across TP ranks.
        buffers = list(pool.kv_buffer)
        if len(buffers) != count:
            raise ValueError("Draft KV layer count mismatch")
        members = [_group(f"draft{index}_kv", _paged_rows(buffers, page_size, "draft KV"), layers, page_size)]
        indexers = list(getattr(pool, "index_k_with_scale_buffer", None) or [])
        if indexers:
            members.append(_indexer_group(
                f"draft{index}_indexer", indexers, layers, page_size, getattr(pool, "skip_topk_layers", None)))
        return members
    if getattr(pool, "k_buffer", None) is not None and getattr(pool, "v_buffer", None) is not None:
        if any(getattr(pool, name, None) is not None for name in _MHA_SIDE_BUFFERS):
            raise NotImplementedError("FlexKV draft MHA pools with block scales are not supported yet")
        replicated = share_tp_replicas and getattr(pool, "tp_replicated_draft_kv", False) is True
        members = []
        for part, buffers in (("k", list(pool.k_buffer)), ("v", list(pool.v_buffer))):
            if len(buffers) != count:
                raise ValueError("Draft KV layer count mismatch")
            rows = _mha_page_rows(pool, buffers, page_size, f"draft {part.upper()}")
            members.append(_group(f"draft{index}_{part}", rows, layers, page_size,
                                  rank_private=not replicated, tp_replicated=replicated))
        return members
    raise NotImplementedError("FlexKV draft caches require MLA, DSA, MHA or DeepSeek split pools")


@dataclass
class DraftCachePlan:
    full_groups: list
    swa_groups: list
    target_layers: int
    transfer_layers: int
    modes: list
    fingerprint: str
    # First draft tail layer id: the number of model layers in front of it.
    draft_layer_start: int = -1
    mamba_draft_tail_pages: int = 0
    mamba_draft_ring: bool = False
    weight_digests: tuple[str | None, str | None] | None = None


def is_draft_ring(pool):
    return (getattr(pool, "draft_ring_meta", None) is not None
            or getattr(pool, "swa_req_ring_size", None) is not None)


def build_draft_cache_plan(*, target_pool, draft_pools, target_layers, page_size, target_groups, is_dsv4, identity,
                           draft_layer_start=None, share_tp_replicas=False, mamba_draft_window=0):
    """Build a rank-local plan; request rings require the joint Mamba slot."""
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
    tail = target_layers if draft_layer_start is None else draft_layer_start
    first_draft_layer = tail
    if any(layer_id >= tail for group in full for layer_id in group["layer_ids"]):
        raise ValueError("Draft layer IDs overlap the target layer namespace")
    ring = any(is_draft_ring(pool) for pool in draft_pools)
    if ring and not (len(draft_pools) == 1 and not is_dsv4 and not swa
                     and share_tp_replicas and 0 < mamba_draft_window <= 2048):
        raise NotImplementedError("FlexKV draft request rings require the joint Mamba slot")
    for index, pool in enumerate(draft_pools):
        count = int(pool.layer_num)
        if count <= 0:
            raise ValueError("Draft caches require a positive layer count")
        layers = list(range(tail, tail + count))
        if getattr(pool, "_unified_kv", False):
            raise NotImplementedError("FlexKV draft unified arenas require reconstruction support")
        if ring and hasattr(pool, "compression_ratios"):
            raise NotImplementedError("FlexKV joint Mamba draft rings require independent MHA rows")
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
            if int(getattr(pool, "page_size", page_size)) != page_size:
                raise ValueError("Draft and target KV must use the same physical page size")
            required_pages = full[0]["buffers"][0].shape[0]
            for candidate in _full_draft_members(
                pool, index, layers, page_size, share_tp_replicas=share_tp_replicas,
            ):
                if (candidate is not None and not ring
                        and candidate["buffers"][0].shape[0] < required_pages):
                    raise ValueError(
                        f"{candidate['name']} does not cover the target allocator's physical page space")
                if candidate is not None and (ring or (mamba_draft_window and candidate.get("tp_replicated"))):
                    # Never pack request-local rows into a Full group, even
                    # when their tensor shapes happen to be identical.
                    full.append(candidate)
                    modes.append("sidecar")
                else:
                    modes.append(_append(full, candidate))
        tail += count
    target_device = full[0]["buffers"][0].device
    if any(b.device != target_device for group in full + swa for b in group["buffers"]):
        raise ValueError("Draft and target buffers must belong to the same rank device")
    mamba_draft_tail_pages = 0
    if 0 < mamba_draft_window <= 2048 and len(draft_pools) == 1:
        replicas = [g for g in full if g.get("tp_replicated") and min(g["layer_ids"]) >= first_draft_layer]
        draft_layers = list(range(first_draft_layer, tail))
        if len(replicas) == 2 and all(
            g["sub_page_size"] == page_size and g["layer_ids"] == draft_layers for g in replicas
        ):
            mamba_draft_tail_pages = (mamba_draft_window + page_size - 1) // page_size
            identity = {**identity, "mamba_draft_window": (mamba_draft_window,)}
    if ring and not mamba_draft_tail_pages:
        raise NotImplementedError("FlexKV draft rings require replicated MHA K/V in the joint Mamba slot")
    if ring and (ring_format := getattr(draft_pools[0], "dflash2_ring_format", None)):
        identity = {key: value for key, value in identity.items()
                    if key != "speculative_draft_kv_cache_dtype"}
        identity["dflash2_ring_format"] = ring_format
    description = {
        "version": 1,
        "identity": draft_cache_identity(identity),
        "target_layers": target_layers,
        "transfer_layers": tail,
        "full": [],
        "swa": [],
    }
    physical_formats = []
    for p in (target_pool, *draft_pools):
        fmt = dict(
            type=type(p).__name__,
            layout=str(getattr(p, "kv_layout", getattr(p, "kv_cache_layout", None))),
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
            entry = dict(
                layers=group["layer_ids"],
                ratio=group["ratio"],
                page=group["sub_page_size"],
                width=sample.shape[1],
                dtype=str(sample.dtype),
            )
            if group.get("rank_private", False):
                entry["rank_private"] = True
            if group.get("tp_replicated", False):
                entry["tp_replicated"] = True
            description[label].append(entry)
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    identity = description["identity"]
    return DraftCachePlan(full, swa, target_layers, tail, modes, fingerprint, first_draft_layer,
                          mamba_draft_tail_pages, ring,
                          (identity.get("weights_digest"), identity.get("draft_weights_digest")))


def standard_target_groups(pool, page_size, target_layers, indexer_group=None, *, target_layer_ids=None):
    if getattr(pool, "layer_shard_enabled", False):
        raise NotImplementedError("Layer-sharded target caches require an owner-aware layer-split registration")
    buffers = getattr(pool, "kv_buffer", None)
    if buffers is None:
        raise NotImplementedError("FlexKV draft target must use MLA or DeepSeek split pools")
    ids = list(range(target_layers) if target_layer_ids is None else target_layer_ids)
    if len(ids) != target_layers or len(set(ids)) != target_layers or any(i < 0 for i in ids):
        raise ValueError("Invalid target attention layer IDs")
    groups = [_group("kv", _paged_rows(buffers, page_size, "target KV"), ids, page_size)]
    indexers = (
        list(indexer_group.buffers)
        if indexer_group is not None
        else list(getattr(pool, "index_k_with_scale_buffer", None) or [])
    )
    if indexers:
        if indexer_group is not None:
            local_ids = indexer_group.layer_indices
            if any(i < 0 or i >= target_layers for i in local_ids):
                raise ValueError("Invalid target Index-K layer IDs")
            layer_ids = [ids[i] for i in local_ids]
            skip = None
        else:
            layer_ids = ids
            skip = getattr(pool, "skip_topk_layers", None)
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


class StageLayerCounter:
    """A PP stage's view of one per-layer FlexKV completion counter.

    Every consumer of the stage (target attention, Mamba state, draft KV) waits
    on its own stage-local layer id, so hybrid stages keep per-layer overlap.
    Ids that no consumer reads in a given forward -- the draft tail during a
    prefill only writes it -- are drained when the stage's last model layer is
    reached; draining also retires the slot at the counter's terminal layer.
    """

    def __init__(self, counter, last_model_layer, num_layers):
        if not 0 <= last_model_layer < num_layers:
            raise ValueError("The last model layer must lie inside the counter's layer range")
        self.counter = counter
        self.last_model_layer = last_model_layer
        self.num_layers = num_layers

    @property
    def consumer_index(self):
        return self.counter.consumer_index

    def wait_until(self, layer):
        self.counter.wait_until(layer)
        if layer == self.last_model_layer:
            for pending in range(self.num_layers):
                self.counter.wait_until(pending)


class DraftTransferCounter:
    def __init__(self, counter, transfer_layers):
        self.counter = counter
        self.transfer_layers = transfer_layers

    @property
    def consumer_index(self):
        return self.counter.consumer_index

    def wait_until(self, layer):
        # Some draft backends can read before the last target attention hook.
        # Fence every outstanding member before the counter's terminal layer
        # retires the consumer; do not assume completion order across workers.
        for pending in range(self.transfer_layers):
            self.counter.wait_until(pending)
