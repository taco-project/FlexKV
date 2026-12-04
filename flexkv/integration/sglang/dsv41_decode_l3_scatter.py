"""Restore packed FULL pages on a dedicated stream. One worker owns the staging tile."""

import ctypes
import ctypes.util
from contextlib import nullcontext

import torch

from .dsv41_decode_l3_common import TILE_BYTES, PageEntry


class _HostEvent:
    """CPU copies complete before the submitter publishes the event."""

    def query(self):
        return True


def _memcpy2d():
    hip = bool(torch.version.hip)
    library = "amdhip64" if hip else "cudart"
    # PyTorch already loaded the runtime. Prefer the process symbols and
    # fall back to the linked soname on wheels with local library visibility.
    for name in (None, ctypes.util.find_library(library), f"lib{library}.so"):
        try:
            fn = getattr(ctypes.CDLL(name), ("hip" if hip else "cuda") + "Memcpy2DAsync")
        except (AttributeError, OSError):
            continue
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        fn.argtypes = [ptr, size, ptr, size, size, size, ctypes.c_int, ptr]
        fn.restype = ctypes.c_int
        return fn
    return None


class PageScatter:
    def __init__(self, layout, backend, wave_pages, slots, slot_pages, *, time_copies=False):
        self.layout = layout
        self.backend = backend
        self.device = layout.buffers[0].device
        self.gpu = self.device.type == "cuda"
        if not 1 <= wave_pages <= slot_pages:
            raise ValueError("wave_pages must fit in one host slot")
        self.stream = None
        if self.gpu:
            priority_range = getattr(torch.cuda, "stream_priority_range", None)
            with torch.cuda.device(self.device):
                least, _ = (priority_range or torch.cuda.current_stream().priority_range)()
                self.stream = torch.cuda.Stream(device=self.device, priority=least)
        self.events = [torch.cuda.Event(enable_timing=time_copies) if self.gpu else _HostEvent() for _ in range(slots)]
        self.copy_starts = (
            [torch.cuda.Event(enable_timing=True) for _ in range(slots)] if self.gpu and time_copies else []
        )
        self.fences = [torch.cuda.Event() if self.gpu else None for _ in range(slots)]
        self.wave_pages = wave_pages
        self.memcpy = _memcpy2d() if self.gpu and backend == "ce" else None
        self.copy_method = "cpu"
        if self.gpu:
            self.copy_method = ("ce_memcpy2d" if self.memcpy else "ce_torch_copy") if backend == "ce" else backend
        if backend == "triton":
            self.stage = torch.empty((wave_pages, layout.size), dtype=torch.uint8, device=self.device)
            self.rows = torch.zeros(wave_pages, dtype=torch.int64, device=self.device)
            self.host_rows = torch.empty((slots, slot_pages), dtype=torch.int64, pin_memory=self.gpu)
        if self.gpu:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                if backend == "triton":
                    self._scatter_wave(self.stage, self.rows)
                else:
                    # Exercise the selected runtime and pitch without touching the KV pool.
                    src = torch.arange(16, dtype=torch.uint8, pin_memory=True).view(2, 8)
                    dst = torch.empty((2, 4), dtype=torch.uint8, device=self.device)
                    scratch = PageEntry("scratch", 1, 0, dst, dst.data_ptr(), 0, 4)
                    self._copy_ce(src, [0, 1], entries=[scratch])
                for event in self.events + self.fences:
                    event.record(self.stream)
            self.stream.synchronize()
            if backend == "ce" and not torch.equal(dst.cpu(), src[:, :4]):
                raise RuntimeError("Decode CE pitched H2D self-test failed")

    def context(self):
        return torch.cuda.stream(self.stream) if self.gpu else nullcontext()

    def _scatter_wave(self, stage, rows):
        if self.gpu:
            from .dsv41_decode_l3_kernels import _scatter_rows

            _scatter_rows[self.layout.total_tiles, len(rows)](
                rows,
                self.layout.ptrs,
                self.layout.capacities,
                self.layout.tile_map,
                stage,
                self.layout.size,
                TILE_BYTES,
            )
        else:
            for buf, offset in zip(self.layout.buffers, self.layout.offsets, strict=True):
                buf.index_copy_(0, rows, stage[:, offset : offset + buf.shape[1]])

    def copy(self, slot, source, dst_pages, fence_event, admit_wave):
        # All D2H page-id readback, coalescing and SDK launches occur off the scheduler.
        if self.gpu and fence_event is not None:
            self.stream.wait_event(fence_event)
        if self.copy_starts:
            self.copy_starts[slot].record(self.stream)
        if isinstance(dst_pages, torch.Tensor):
            dst_pages = dst_pages.tolist()
        if (
            len(dst_pages) != len(source)
            or len(set(dst_pages)) != len(dst_pages)
            or any(not 0 < row < self.layout.capacity for row in dst_pages)
        ):
            raise ValueError("Invalid or aliased FULL destination pages")
        if self.backend == "triton":
            rows = self.host_rows[slot, : len(source)]
            rows.numpy()[:] = dst_pages
        for start in range(0, len(source), self.wave_pages):
            chunk = source[start : start + self.wave_pages]
            n = len(chunk)
            if not admit_wave(chunk.nbytes):
                return False
            if self.backend == "triton":
                self.stage[:n].copy_(chunk, non_blocking=True)
                self.rows[:n].copy_(rows[start : start + n], non_blocking=True)
                self._scatter_wave(self.stage[:n], self.rows[:n])
            else:
                self._copy_ce(chunk, dst_pages[start : start + n])

        return True

    def _copy_ce(self, source, dst_pages, *, entries=None):
        # Consecutive destination rows form one pitched DMA per layer/component.
        entries = self.layout.entries if entries is None else entries
        source_base = source.data_ptr()
        pitch = source.stride(0)  # Source rows are uint8.
        start = 0
        while start < len(dst_pages):
            row = dst_pages[start]
            stop = start + 1
            while stop < len(dst_pages) and dst_pages[stop] == dst_pages[stop - 1] + 1:
                stop += 1
            count = stop - start
            for entry in entries:
                buf, offset, width = entry.buffer, entry.offset, entry.width
                if self.memcpy is not None:
                    code = self.memcpy(
                        entry.base + row * width,
                        width,
                        source_base + start * pitch + offset,
                        pitch,
                        width,
                        count,
                        1,
                        self.stream.cuda_stream,
                    )
                    if code:
                        raise RuntimeError(f"Memcpy2DAsync returned {code}")
                elif self.gpu:
                    for i in range(count):
                        buf[row + i].copy_(source[start + i, offset : offset + width], non_blocking=True)
                else:
                    buf[row : row + count].copy_(source[start : stop, offset : offset + width])
            start = stop
