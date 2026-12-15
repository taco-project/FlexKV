from __future__ import annotations

import fcntl
import json
import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from radixshmem import RadixClient
from radixshmem.persist import SlotMetaWriter, WriterLock, create_slot_meta

from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout
from flexkv.storage.allocator import SSDAllocator
from flexkv.storage.shared_ssd_files import shared_ssd_files_lock, ssd_files
from flexkv.storage.storage_engine import build_ssd_handles


_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


def _read_boot_id() -> str:
    try:
        boot_id = uuid.UUID(_BOOT_ID_PATH.read_text(encoding="ascii").strip())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot verify SSD cache boot ID from {_BOOT_ID_PATH}") from exc
    if boot_id.int == 0:
        raise RuntimeError("Cannot verify SSD cache with a zero boot ID")
    return str(boot_id)


def _layout_identity(layout: KVCacheLayout) -> dict:
    """Persist the SSD layout independently of KVCacheLayout's internal fields."""
    groups = None
    if layout.layer_groups is not None:
        groups = [
            dict(num_layers=g.num_layers, num_kv_heads=g.num_kv_heads, head_size=g.head_size,
                 layer_indices=list(g.layer_indices), dtype=str(g.dtype), compress_ratio=g.compress_ratio)
            for g in layout.layer_groups
        ]
    return dict(type=str(layout.type), num_layer=layout.num_layer, num_block=layout.num_block,
                tokens_per_block=layout.tokens_per_block, num_head=layout.num_head,
                head_size=layout.head_size, kv_dim=layout.kv_dim, num_kv_heads=layout.num_kv_heads,
                layer_groups=groups, tp_size=layout.tp_size)


@dataclass
class SSDStorage:
    name: str
    marker: str
    storage_id: str
    hash_scheme: str
    handles: dict
    boot_id: str = field(init=False, default_factory=_read_boot_id)
    peer_enabled: bool = False

    @property
    def meta_path(self):
        return self.marker + ".meta"

    @contextmanager
    def reset_lock(self, *, exclusive: bool):
        # Each incoming write needs its own lock until its last page and hash are published.
        with open(self.meta_path, "r+b") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_SH)
            except BlockingIOError as exc:
                raise RuntimeError("SSD reset busy, drain peer writes and retry") from exc
            yield

    def files(self):
        for handle in self.handles.values():
            yield from ssd_files(handle)

    def identity(self):
        layout = {pool.name: [_layout_identity(h.kv_layout), str(h.dtype), h.num_blocks_per_file]
                  for pool, h in self.handles.items()}
        files = []
        for path, size in self.files():
            st = os.stat(path)
            if st.st_size != size:
                raise ValueError(f"Wrong SSD file size: {path}")
            files.append([os.path.abspath(path), st.st_dev, st.st_ino, size])
        return dict(name=self.name, storage_id=self.storage_id, boot_id=self.boot_id,
                    hash_scheme=self.hash_scheme, layout=layout, files=files)

    def check_attachment(self, client) -> None:
        # Another startup may have rebuilt the files between prepare and attach.
        with open(self.marker) as f:
            marker = json.load(f)
        if not isinstance(marker, dict) or marker.get("storage_id") != self.storage_id:
            raise ValueError("SSD storage changed during attach")
        if client.index_changed():
            raise RuntimeError("SSD index changed during attach")
        self.peer_enabled = client.is_distributed()

    def check(self, *, marker=None):
        """Only prepare() can reuse a marker read under the same creation lock."""
        if marker is None:
            with open(self.marker) as f:
                marker = json.load(f)
        # A previous boot may have persisted KV bytes before the matching meta invalidation.
        if marker != self.identity():
            raise ValueError("SSD storage changed, restart FlexKV before reattaching")
        return self._open_meta()

    def _open_meta(self):
        os.stat(self.meta_path)  # Preserve FileNotFoundError before the native open.
        meta = SlotMetaWriter(self.meta_path)
        if meta.storage_id != self.storage_id:
            raise ValueError("SSD marker and slot meta identify different storage")
        return meta


class SSDWriter:
    """Keep index recovery waiting until the worker's last I/O completes."""

    def __init__(self, name: str, storage: SSDStorage | None):
        self._lock = self.meta = None
        self.client = RadixClient(name)
        try:
            # Recovery takes the exclusive lock before publishing READY. Never
            # hold the shared lock while waiting for the server to configure.
            info = self.client.info
            if info.mode != "ready" or info.data_plane or not info.index_id or not info.index_name:
                raise RuntimeError("SSD index is not ready for writes")
            if info.persist_enabled and storage is None:
                raise RuntimeError("Missing persistent SSD storage")
            self._uuid = info.index_id.partition(".")[0]
            # A peer without persistent storage uses the cluster's peer lock.
            lock_name = info.index_name if storage is not None else info.index_name + ".peer"
            self._lock = WriterLock(lock_name)
            now = self.validate(info.index_id)
            if now.index_name != info.index_name or now.persist_enabled != info.persist_enabled:
                raise RuntimeError("SSD index changed during worker startup")
            if storage is not None:
                if now.persist_enabled and (now.geometry["storage_id"] != storage.storage_id
                                            or now.geometry["slot_meta_path"] != storage.meta_path):
                    raise RuntimeError("Wrong SSD storage")
                self.meta = storage.check()
        except BaseException:
            self.close()
            raise

    def validate(self, index_id: str):
        # A reset changes the generation within the same instance. A worker
        # must never follow a replacement server, even if given its new ID.
        info = self.client.status()
        if (info.mode != "ready" or info.data_plane or info.index_id != index_id
                or info.index_id.partition(".")[0] != self._uuid):
            raise RuntimeError("Stale SSD allocation")
        return info

    def close(self) -> None:
        self.meta = self._lock = None
        self.client.close()


def prepare(model, config, info, name, marker, layers, scheme):
    """Prepare SSD files before Configure and return the slot metadata writer."""
    swa = config.swa
    handles = build_ssd_handles(model, config, layers)
    counts = (config.num_ssd_blocks, swa.num_ssd_slots if PoolId.SWA in handles else 0, 0)
    SSDAllocator.ensure_directories(config.ssd_cache_dir)
    with shared_ssd_files_lock(marker):
        try:
            with open(marker) as f:
                previous = json.load(f)
        except (FileNotFoundError, ValueError):
            previous = {}
        sid = previous.get("storage_id") if isinstance(previous, dict) else None
        storage = SSDStorage(name, marker, sid, scheme, handles)
        meta = None
        if sid:
            try:
                meta = storage.check(marker=previous)
                if tuple(meta.num_slots) != counts:
                    meta = None
            except (FileNotFoundError, ValueError):
                meta = None
        if meta is None:
            if info.mode != "waiting":
                raise ValueError("Cannot change SSD storage under a configured index")
            # Rebuilding files requires a coordinated stop of all previous users.
            SSDAllocator.check_capacity(*handles.values())
            storage.storage_id = uuid.uuid4().hex
            # Invalidate old slots before resizing any data file.
            create_slot_meta(storage.meta_path, storage.storage_id, *counts)
            for handle in handles.values():
                SSDAllocator._materialize(handle)
            tmp = f"{marker}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(storage.identity(), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, marker)
            meta = storage._open_meta()
        config._ssd_storage = storage
        return meta
