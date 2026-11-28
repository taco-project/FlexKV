"""Lock-free node-local /dev/shm ring channel for lookup_kv (task_id, hit_length)."""
from contextlib import suppress
import ctypes
import mmap
import os
import tempfile
import threading

import torch.distributed as dist

try:
    from flexkv.c_ext import (
        shm_ring_bytes,
        shm_ring_close,
        shm_ring_publish,
        shm_ring_wait,
    )
except ImportError:
    try:
        from flexkv._control_wait import (
            shm_ring_bytes,
            shm_ring_close,
            shm_ring_publish,
            shm_ring_wait,
        )
    except ImportError:
        shm_ring_bytes = shm_ring_close = shm_ring_publish = shm_ring_wait = None


class LocalLookupChannel:
    def __init__(self, mm, addr, rank, world_size, timeout, path=None):
        self._mm = mm
        self._addr = addr
        self._lock = threading.Lock()
        self._inflight = 0
        self.rank = rank
        self.world_size = world_size
        self.writer = rank == 0
        self.timeout = float(timeout)
        self.seq = 0
        self.failed = False
        self._path = path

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

    def share(self, task_id, hit_length, *, check_tag: int = 0):
        with self._lock:
            if self.failed or not self._addr:
                raise RuntimeError("FlexKV lookup channel is closed")
            self._inflight += 1
            self.seq += 1
            s = self.seq
            addr = self._addr
        try:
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
        except BaseException:
            self.close()
            raise
        finally:
            mm_to_close = None
            with self._lock:
                self._inflight -= 1
                if self.failed and self._inflight == 0 and self._mm is not None:
                    mm_to_close = self._mm
                    self._mm = None
                    self._addr = 0
            if mm_to_close is not None:
                with suppress(Exception):
                    mm_to_close.close()

    def close(self):
        mm_to_close = None
        with self._lock:
            if not self.failed:
                self.failed = True
                if self._addr:
                    shm_ring_close(self._addr)
            if self._inflight == 0 and self._mm is not None:
                mm_to_close = self._mm
                self._mm = None
                self._addr = 0
        if mm_to_close is not None:
            with suppress(Exception):
                mm_to_close.close()
