"""Isolated static-page allocation receipts; no mutable CPU allocator mirror.

Only a view of the allocator's original, unchanged arange is eligible. Holding
that exact tensor prevents storage-address reuse. Merged/reordered/in-place
modified free lists take the existing GPU snapshot path.
"""

from .config import Switch

from functools import wraps
import os
from pathlib import Path
import time
import weakref

FLAG = Switch("FLEXKV_L2_CPU_SLOT")


def tensor_version(value):
    try:
        return value._version
    except RuntimeError:
        return None


def page_start(allocator, count):
    import torch

    initial = getattr(allocator, "_l2_initial_pages", None)
    current = allocator.free_pages
    if (
        initial is None
        or count < 0
        or count > current.numel()
        or (current.dtype != torch.int64)
        or (current.ndim != 1)
        or (current.stride() != (1,))
        or (tensor_version(initial) is None)
        or (tensor_version(initial) != getattr(allocator, "_l2_initial_version", None))
        or (tensor_version(current) != tensor_version(initial))
        or (current.untyped_storage()._cdata != initial.untyped_storage()._cdata)
    ):
        return None
    offset = current.storage_offset()
    if offset < 0 or offset + current.numel() > initial.numel():
        return None
    return offset + 1


def install_allocators():
    import torch
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator as Paged
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator as SWA

    original_clear = Paged.clear

    @wraps(original_clear)
    def clear(self, *args, **kwargs):
        result = original_clear(self, *args, **kwargs)
        value = self.free_pages
        if (
            type(self) is Paged
            and value.dtype == torch.int64
            and (value.ndim == 1)
            and (value.stride() == (1,))
            and (value.storage_offset() == 0)
            and (value.numel() == self.num_pages)
            and (tensor_version(value) is not None)
        ):
            self._l2_initial_pages = value
            self._l2_initial_version = tensor_version(value)
        else:
            self._l2_initial_pages = None
        return result

    Paged.clear = clear
    original = SWA.alloc_aligned_swa_tail

    @wraps(original)
    def aligned(self, need_size, tail_length):
        starts = None
        page = self.page_size
        if (
            FLAG.exists()
            and type(self) is SWA
            and (page > 1)
            and (need_size > 0)
            and (0 <= tail_length <= need_size)
            and (need_size % page == tail_length % page == 0)
            and (not self._swa_req_ring)
            and (type(self.full_attn_allocator) is Paged)
            and (type(self.swa_attn_allocator) is Paged)
        ):
            full = page_start(self.full_attn_allocator, need_size // page)
            tail = page_start(self.swa_attn_allocator, tail_length // page) if tail_length else 0
            if full is not None and tail is not None:
                starts = (full, tail)
        result = original(self, need_size, tail_length)
        if (
            starts is not None
            and result is not None
            and (result is not NotImplemented)
            and (tensor_version(result) is not None)
        ):
            (first, tail) = starts
            cpu_full = torch.arange(first * page, first * page + need_size, dtype=torch.int64)
            raw_swa = torch.arange(tail * page, tail * page + tail_length, dtype=torch.int64)
            result._l2_cpu_slot_receipt = (weakref.ref(result), tensor_version(result), cpu_full, raw_swa)
            self._l2_cpu_slot_allocations = getattr(self, "_l2_cpu_slot_allocations", 0) + 1
        return result

    SWA.alloc_aligned_swa_tail = aligned


def install_connector(module):
    import torch
    import flexkv.integration.sglang.batch_restore as batch

    original = module.FlexKVConnector.start_load_kv_layerwise

    @wraps(original)
    def start(self, rid, slot_mapping, *, defer_launch=False):
        receipt = getattr(slot_mapping, "_l2_cpu_slot_receipt", None)
        if (
            not FLAG.exists()
            or receipt is None
            or (not defer_launch)
            or (not getattr(self, "_batch_mapping_snapshots", False))
            or self._sync_ctx.should_send_slot_mapping_to_remote
        ):
            return original(self, rid, slot_mapping, defer_launch=defer_launch)
        (owner, version, full, swa) = receipt
        if owner() is not slot_mapping or version != tensor_version(slot_mapping):
            return original(self, rid, slot_mapping, defer_launch=defer_launch)
        assert self.enable_layerwise and self.layer_done_counter is not None
        if getattr(self, "_layerwise_batch_launch_error", None):
            raise RuntimeError("Previous layerwise batch has unknown launch status")
        if rid in self._prepared_layerwise_loads:
            raise RuntimeError(f"Duplicate prepared layerwise load: rid={rid}")
        if any(m.producer_id >= 0 for m in self._prepared_layerwise_loads.values()):
            raise RuntimeError("Cannot mix registered and deferred mappings")
        if (
            full.device.type != "cpu"
            or swa.device.type != "cpu"
            or full.dtype != torch.int64
            or (swa.dtype != torch.int64)
            or (full.numel() != slot_mapping.numel())
            or (swa.numel() > full.numel())
        ):
            raise RuntimeError("Invalid CPU page allocation receipt")
        task_id = self._pending_lookups.pop(rid, -1)
        context = self._pop_context("_pending_lookup_contexts", rid, "load", task_id)
        prepared = module._PreparedLayerwiseLoad(
            task_id, -1, full, swa if self._swa_kv_pool is not None else None, context, time.perf_counter_ns()
        )
        prepared._l2_gpu_receipt_source = (slot_mapping, version)
        self._prepared_layerwise_loads[rid] = prepared
        self._l2_cpu_slot_restores = getattr(self, "_l2_cpu_slot_restores", 0) + 1
        return (int(slot_mapping.numel()), -1)

    module.FlexKVConnector.start_load_kv_layerwise = start
    original_snapshot = batch.snapshot_mappings

    @wraps(original_snapshot)
    def snapshot(self, members):
        for member in members:
            source = getattr(member, "_l2_gpu_receipt_source", None)
            if source is not None and tensor_version(source[0]) != source[1]:
                member.slot_mapping = source[0]
                translate = getattr(getattr(self, "_kvcache", None), "translate_loc_from_full_to_swa", None)
                member.swa_slot_mapping = (
                    translate(source[0]) if self._swa_kv_pool is not None and translate is not None else None
                )
        fast = []
        cpu = []
        gpu = []
        for member in members:
            source = getattr(member, "_l2_gpu_receipt_source", None)
            if (
                source is not None
                and member.slot_mapping.device.type == "cpu"
                and (member.swa_slot_mapping is None or member.swa_slot_mapping.device.type == "cpu")
            ):
                full = member.slot_mapping
                swa = member.swa_slot_mapping
                if full.dtype != torch.int64 or full.ndim != 1 or full.numel() != source[0].numel():
                    raise RuntimeError("Invalid owned CPU slot snapshot")
                if swa is not None and (swa.dtype != torch.int64 or swa.ndim != 1):
                    raise RuntimeError("Invalid owned CPU SWA tail snapshot")
                member.swa_slot_mapping = None if swa is None else self._mapped_swa_tail(swa)
                fast.append(member)
            elif member.slot_mapping.device.type == "cpu":
                cpu.append(member)
            else:
                gpu.append(member)
        original_snapshot(self, cpu)
        original_snapshot(self, gpu)
        self._l2_cpu_slot_nocopy = getattr(self, "_l2_cpu_slot_nocopy", 0) + len(fast)

    batch.snapshot_mappings = snapshot
