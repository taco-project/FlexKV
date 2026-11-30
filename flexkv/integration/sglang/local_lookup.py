"""Lock-free node-local /dev/shm ring channel for lookup_kv (task_id, hit_length)."""
from contextlib import suppress
import ctypes
import mmap
import os
import tempfile
import threading
import time

import torch.distributed as dist

from flexkv.common.debug import flexkv_logger

logger = flexkv_logger

try:
    from flexkv.c_ext import (
        shm_ring_bytes,
        shm_ring_close,
        shm_ring_publish,
        shm_ring_wait,
    )
    try:
        from flexkv.c_ext import shm_ring_state
    except ImportError:
        shm_ring_state = None
except ImportError:
    try:
        from flexkv._control_wait import (
            shm_ring_bytes,
            shm_ring_close,
            shm_ring_publish,
            shm_ring_wait,
        )
        try:
            from flexkv._control_wait import shm_ring_state
        except ImportError:
            shm_ring_state = None
    except ImportError:
        shm_ring_bytes = shm_ring_close = shm_ring_publish = shm_ring_wait = shm_ring_state = None


class LocalLookupFallbackError(RuntimeError):
    """Raised at a synchronized seq boundary when shm lookup must fall back to Gloo."""


class LocalLookupChannel:
    def __init__(self, mm, addr, rank, world_size, timeout, path=None, *, warn_interval=None):
        self._mm = mm
        self._addr = addr
        self._lock = threading.Lock()
        self._inflight = 0
        self.rank = rank
        self.world_size = world_size
        self.writer = rank == 0
        self.timeout = float(timeout)
        self.warn_interval = (
            float(os.getenv("FLEXKV_LOCAL_LOOKUP_WARN_INTERVAL_S", "10.0"))
            if warn_interval is None
            else float(warn_interval)
        )
        self.seq = 0
        self.stopped = False
        self.closed = False
        self._path = path

    @property
    def failed(self):
        return self.stopped or self.closed

    @classmethod
    def create(cls, group, timeout, *, writer, enabled=True):
        rank = dist.get_rank(group)
        size = dist.get_world_size(group)
        if size <= 1 or size > 16:
            return None
        # A local opt-out or missing binding must select Gloo on every rank.
        nbytes = shm_ring_bytes() if enabled and shm_ring_bytes is not None else 0
        participants = [(0, False)] * size
        dist.all_gather_object(participants, (nbytes, bool(writer)), group=group)
        if not nbytes or any(
            peer != (nbytes, i == 0) for i, peer in enumerate(participants)
        ):
            return None
        leader = dist.get_global_rank(group, 0)
        path = None
        if rank == 0:
            try:
                fd, path = tempfile.mkstemp(prefix="fkv_lkp_", dir="/dev/shm")
                try:
                    os.ftruncate(fd, nbytes)
                finally:
                    os.close(fd)
            except OSError:
                if path:
                    with suppress(OSError):
                        os.unlink(path)
                path = None
        bcast = [path]
        dist.broadcast_object_list(bcast, src=leader, group=group)
        path = bcast[0]
        if not path:
            return None

        mm = None
        addr = 0
        local_ok = False
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
            buf = ctypes.c_char.from_buffer(mm)
            addr = ctypes.addressof(buf)
            del buf
            if addr != 0 and (addr % 64) == 0:
                local_ok = True
        except Exception:
            local_ok = False

        statuses = [False] * size
        try:
            dist.all_gather_object(statuses, local_ok, group=group)
        finally:
            if rank == 0:
                with suppress(OSError):
                    os.unlink(path)

        if not all(statuses):
            if mm is not None:
                with suppress(Exception):
                    mm.close()
            return None

        return cls(mm, addr, rank, size, timeout)

    def _published_state(self, addr):
        if shm_ring_state is not None and addr:
            with suppress(Exception):
                return shm_ring_state(addr)
        return None, False

    def share(self, task_id, hit_length, *, check_tag: int = 0):
        with self._lock:
            self.seq += 1
            s = self.seq
            if self.closed or not self._addr:
                raise LocalLookupFallbackError("FlexKV shm lookup fallback: channel closed")
            self._inflight += 1
            addr = self._addr
        try:
            warn_iv = self.warn_interval
            if warn_iv <= 0 or self.timeout <= warn_iv:
                if self.writer:
                    shm_ring_publish(
                        addr,
                        self.world_size,
                        s,
                        int(task_id),
                        int(hit_length),
                        self.timeout,
                        int(check_tag),
                    )
                    return task_id, hit_length
                return shm_ring_wait(addr, self.rank, s, self.timeout, int(check_tag))

            # Fast first slice: zero time.monotonic() overhead on normal <warn_iv calls.
            if self.writer:
                if shm_ring_publish(
                    addr,
                    self.world_size,
                    s,
                    int(task_id),
                    int(hit_length),
                    warn_iv,
                    int(check_tag),
                    False,
                ):
                    return task_id, hit_length
            else:
                res = shm_ring_wait(
                    addr, self.rank, s, warn_iv, int(check_tag), False
                )
                if res is not None:
                    return res

            # Slow observability loop for long Gloo-aligned timeouts (e.g. 1800s).
            elapsed = warn_iv
            start_after_first = time.monotonic()
            remaining_budget = max(0.0, self.timeout - warn_iv)
            deadline = start_after_first + remaining_budget
            while True:
                pub_seq, stopped = self._published_state(addr)
                logger.warning(
                    "[FlexKV] local lookup channel rank=%d/%d (writer=%s) waiting on "
                    "seq=%d for %.1fs/%.1fs (published_seq=%s, stopped=%s)",
                    self.rank,
                    self.world_size,
                    self.writer,
                    s,
                    elapsed,
                    self.timeout,
                    pub_seq,
                    stopped,
                )
                rem = max(0.0, deadline - time.monotonic())
                final_slice = rem <= warn_iv
                slice_s = rem if final_slice else warn_iv
                if self.writer:
                    if shm_ring_publish(
                        addr,
                        self.world_size,
                        s,
                        int(task_id),
                        int(hit_length),
                        slice_s,
                        int(check_tag),
                        final_slice,
                    ):
                        return task_id, hit_length
                else:
                    res = shm_ring_wait(
                        addr, self.rank, s, slice_s, int(check_tag), final_slice
                    )
                    if res is not None:
                        return res
                elapsed = warn_iv + (time.monotonic() - start_after_first)
        except LocalLookupFallbackError:
            self.stop()
            raise
        except RuntimeError as exc:
            self.stop()
            if "FlexKV shm lookup fallback:" in str(exc):
                raise LocalLookupFallbackError(str(exc)) from exc
            raise
        except BaseException:
            self.stop()
            raise
        finally:
            mm_to_close = None
            with self._lock:
                self._inflight -= 1
                if self.closed and self._inflight == 0 and self._mm is not None:
                    mm_to_close = self._mm
                    self._mm = None
                    self._addr = 0
            if mm_to_close is not None:
                with suppress(Exception):
                    mm_to_close.close()

    def stop(self):
        with self._lock:
            if not self.stopped:
                self.stopped = True
                if self._addr:
                    shm_ring_close(self._addr)

    def close(self):
        mm_to_close = None
        with self._lock:
            self.closed = True
            if not self.stopped:
                self.stopped = True
                if self._addr:
                    shm_ring_close(self._addr)
            if self._inflight == 0 and self._mm is not None:
                mm_to_close = self._mm
                self._mm = None
                self._addr = 0
        if mm_to_close is not None:
            with suppress(Exception):
                mm_to_close.close()
