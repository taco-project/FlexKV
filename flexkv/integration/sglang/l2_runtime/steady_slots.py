"""Isolated immutable free-page snapshots for fragmented steady restores.

No CPU allocator mirror: each receipt owns a GPU tensor, its exact storage/
version/range and a private CPU snapshot. It is usable only after its copy event
is ready and both mutation clocks still agree. Unknown layouts or clocks use
the existing GPU readback. All accepted async copies retain both buffers until
their event completes; uncertain submission fails closed. Enable only through a supported startup preset.
"""

from .config import Switch

from functools import wraps
import os
from pathlib import Path
import weakref

FLAG = Switch("FLEXKV_L2_STEADY_CPU_SLOT")
MAX_PENDING = 16


def version(value):
    try:
        return value._version
    except (AttributeError, RuntimeError):
        return None


def storage(value):
    return value.untyped_storage()._cdata


class PageSnapshot:
    def __init__(self, source, cpu, event=None, *, known=False):
        self.source = source
        self.cpu = cpu
        self.event = event
        self.recorded = known
        self.source_owner = weakref.ref(source)
        self.cpu_owner = weakref.ref(cpu)
        self.source_version = version(source)
        self.cpu_version = version(cpu)
        self.source_storage = storage(source)
        self.offset = source.storage_offset()
        self.length = source.numel()

    def ready(self):
        return self.recorded and (self.event is None or self.event.query())

    def covers(self, current, count):
        offset = current.storage_offset() - self.offset
        return (
            self.source_owner() is self.source
            and self.cpu_owner() is self.cpu
            and (self.source_version is not None)
            and (self.cpu_version is not None)
            and (version(self.source) == self.source_version == version(current))
            and (version(self.cpu) == self.cpu_version)
            and (storage(self.source) == self.source_storage == storage(current))
            and (str(current.dtype) == str(self.source.dtype) == str(self.cpu.dtype) == "torch.int64")
            and (current.device.type == self.source.device.type == "cuda")
            and (self.cpu.device.type == "cpu")
            and (current.ndim == self.source.ndim == self.cpu.ndim == 1)
            and (current.stride() == self.source.stride() == self.cpu.stride() == (1,))
            and (0 <= count <= current.numel())
            and (offset >= 0)
            and (offset + current.numel() <= self.length == self.cpu.numel())
        )

    def read(self, current, count):
        if not self.covers(current, count) or not self.ready():
            return None
        offset = current.storage_offset() - self.offset
        return self.cpu[offset : offset + count]


class SnapshotRegistry:
    def __init__(self, capacity=MAX_PENDING):
        self.active = None
        self.retired = []
        self.capacity = capacity
        self.error = None
        self.captured = self.known = self.skipped = 0

    def before_capture(self):
        if self.error:
            raise RuntimeError(self.error)
        ready = [value.ready() for value in self.retired]
        active_ready = self.active.ready() if self.active is not None else True
        kept = [value for (value, done) in zip(self.retired, ready, strict=False) if not done]
        pending = len(kept) + (not active_ready)
        if pending >= self.capacity:
            self.retired = kept
            self.skipped += 1
            return False
        if self.active is not None and (not active_ready):
            kept.append(self.active)
        self.retired = kept
        self.active = None
        return True

    def publish(self, value):
        if self.active is not None:
            raise RuntimeError("Snapshot rotation was not prepared")
        self.active = value

    def fence(self, synchronize):
        synchronize()
        if self.error:
            raise RuntimeError(self.error)
        self.active = None
        self.retired = []


def allocator_parts(allocator):
    full = getattr(allocator, "full_attn_allocator", None)
    swa = getattr(allocator, "swa_attn_allocator", None)
    return [value for value in (full, swa) if value is not None] or [allocator]


def fence_allocator(allocator):
    state = getattr(allocator, "_l2_page_snapshots", None)
    if state is None:
        return
    stream = getattr(allocator, "_l2_page_snapshot_stream", None)
    state.fence(stream.synchronize if stream is not None else lambda: None)


def snapshot_status(allocator):
    """Call from the existing all-rank idle observer, including final drain."""
    result = dict(pending=0, captured=0, known=0, skipped=0, errors=[])
    for part in allocator_parts(allocator):
        state = getattr(part, "_l2_page_snapshots", None)
        if state is None:
            continue
        values = state.retired + ([state.active] if state.active is not None else [])
        result["pending"] += sum(not value.ready() for value in values)
        for name in ["captured", "known", "skipped"]:
            result[name] += getattr(state, name)
        if state.error:
            result["errors"].append(state.error)
    return result


def enabled():
    from . import cpu_slots as cpu_slot_ab

    return FLAG.exists() and cpu_slot_ab.FLAG.exists()


def registry(allocator):
    value = getattr(allocator, "_l2_page_snapshots", None)
    if value is None:
        value = SnapshotRegistry()
        allocator._l2_page_snapshots = value
    return value


def capture_pages(allocator, *, known_initial=False):
    if not enabled():
        return
    import torch
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator as Paged

    source = allocator.free_pages
    if (
        type(allocator) is not Paged
        or source.device.type != "cuda"
        or source.dtype != torch.int64
        or (source.ndim != 1)
        or (source.stride() != (1,))
        or (version(source) is None)
    ):
        return
    state = registry(allocator)
    if state.error:
        raise RuntimeError(state.error)
    if state.active is not None and state.active.covers(source, source.numel()):
        return
    if not state.before_capture():
        return
    if known_initial:
        if source.storage_offset() != 0 or source.numel() != allocator.num_pages:
            raise RuntimeError("Initial arange receipt has unexpected range")
        cpu = torch.arange(1, allocator.num_pages + 1, dtype=torch.int64, device="cpu")
        state.publish(PageSnapshot(source, cpu, known=True))
        state.known += 1
        return
    cpu = torch.empty(source.shape, dtype=torch.int64, device="cpu", pin_memory=True)
    event = torch.cuda.Event()
    snapshot = PageSnapshot(source, cpu, event)
    state.publish(snapshot)
    try:
        stream = getattr(allocator, "_l2_page_snapshot_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=source.device)
            allocator._l2_page_snapshot_stream = stream
        stream.wait_stream(torch.cuda.current_stream(source.device))
        with torch.cuda.stream(stream):
            cpu.copy_(source, non_blocking=True)
            snapshot.cpu_version = version(cpu)
            event.record(stream)
        snapshot.recorded = True
        state.captured += 1
    except BaseException as exc:
        state.error = "Free-page snapshot submission ownership unresolved: " + repr(exc)
        raise


def ready_pages(allocator, count):
    state = getattr(allocator, "_l2_page_snapshots", None)
    if state is None or state.active is None:
        return None
    if state.error:
        raise RuntimeError(state.error)
    return state.active.read(allocator.free_pages, count)


def same_allocation_tail(before, after, count):
    return (
        version(before) is not None
        and version(after) == version(before)
        and (storage(before) == storage(after))
        and (after.storage_offset() == before.storage_offset() + count)
        and (after.numel() == before.numel() - count)
    )


def attach_receipt(result, pages, page_size):
    """Optional CPU bookkeeping must not lose an already allocated GPU result."""
    import torch

    try:
        offsets = torch.arange(page_size, dtype=torch.int64, device="cpu")
        cpu_full = (pages[0][:, None] * page_size + offsets).reshape(-1)
        cpu_swa = (pages[1][:, None] * page_size + offsets).reshape(-1)
        result._l2_cpu_slot_receipt = (weakref.ref(result), version(result), cpu_full, cpu_swa)
        return True
    except (MemoryError, RuntimeError, TypeError, AttributeError):
        return False


def install_allocators():
    import torch
    from . import cpu_slots as cpu_slot_ab
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator as Paged
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator as SWA

    if getattr(Paged.clear, "_steady_snapshot_probe", False):
        return

    def wrap_capture(name, known=False):
        original = getattr(Paged, name)

        @wraps(original)
        def call(self, *args, **kwargs):
            if known:
                fence_allocator(self)
            result = original(self, *args, **kwargs)
            capture_pages(self, known_initial=known)
            return result

        call._steady_snapshot_probe = True
        setattr(Paged, name, call)

    wrap_capture("clear", True)
    wrap_capture("merge_and_sort_free")
    wrap_capture("_release_page_ids")
    original = SWA.alloc_aligned_swa_tail

    @wraps(original)
    def aligned(self, need_size, tail_length):
        ps = self.page_size
        pages = None
        before = None
        if (
            enabled()
            and type(self) is SWA
            and (ps > 1)
            and (need_size > 0)
            and (0 <= tail_length <= need_size)
            and (need_size % ps == tail_length % ps == 0)
            and (not self._swa_req_ring)
            and (type(self.full_attn_allocator) is Paged)
            and (type(self.swa_attn_allocator) is Paged)
        ):
            full = self.full_attn_allocator
            swa = self.swa_attn_allocator
            cpu_full = ready_pages(full, need_size // ps)
            cpu_swa = (
                ready_pages(swa, tail_length // ps) if tail_length else torch.empty(0, dtype=torch.int64, device="cpu")
            )
            if cpu_full is not None and cpu_swa is not None:
                pages = (cpu_full, cpu_swa)
                before = (full.free_pages, swa.free_pages)
        result = original(self, need_size, tail_length)
        if (
            pages is None
            or result is None
            or result is NotImplemented
            or hasattr(result, "_l2_cpu_slot_receipt")
            or (version(result) is None)
        ):
            return result
        if not same_allocation_tail(
            before[0], self.full_attn_allocator.free_pages, need_size // ps
        ) or not same_allocation_tail(before[1], self.swa_attn_allocator.free_pages, tail_length // ps):
            return result
        if not attach_receipt(result, pages, ps):
            self._l2_steady_cpu_slot_cpu_fallbacks = getattr(self, "_l2_steady_cpu_slot_cpu_fallbacks", 0) + 1
            return result
        self._l2_cpu_slot_allocations = getattr(self, "_l2_cpu_slot_allocations", 0) + 1
        self._l2_steady_cpu_slot_allocations = getattr(self, "_l2_steady_cpu_slot_allocations", 0) + 1
        return result

    SWA.alloc_aligned_swa_tail = aligned


def install_scheduler(module):
    """Drain metadata DMA before allocator owners can leave Python scope."""
    original = module.Scheduler.release_host_resources

    @wraps(original)
    def release(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            for part in allocator_parts(self.token_to_kv_pool_allocator):
                fence_allocator(part)

    module.Scheduler.release_host_resources = release
