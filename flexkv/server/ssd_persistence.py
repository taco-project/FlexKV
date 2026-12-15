from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass

from radixshmem.persist import SlotMetaWriter, create_slot_meta

from flexkv.common.pool import PoolId
from flexkv.common.storage import KVCacheLayout
from flexkv.storage.allocator import SSDAllocator
from flexkv.storage.shared_ssd_files import shared_ssd_files_lock, ssd_files
from flexkv.storage.storage_engine import build_ssd_handles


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

    @property
    def meta_path(self):
        return self.marker + ".meta"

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
        return dict(name=self.name, storage_id=self.storage_id, hash_scheme=self.hash_scheme,
                    layout=layout, files=files)

    def bind_index(self, client, timeout):
        # The marker fences old writers even when the server disables checkpointing.
        generation = client.info.index_id.partition(".")[0].encode()
        deadline = time.monotonic() + timeout
        with shared_ssd_files_lock(self.marker), open(self.marker + ".users", "a+b") as users:
            guard = open(self.marker, "rb")
            try:
                # Another startup may have rebuilt the files between prepare and attach.
                marker = json.load(guard)
                if not isinstance(marker, dict) or marker.get("storage_id") != self.storage_id:
                    raise ValueError("SSD storage changed during attach")
                users.seek(0)
                if users.read() != generation:
                    while True:
                        try:
                            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("Old SSD writers have not drained")
                            time.sleep(0.05)
                    users.truncate(0)
                    users.write(generation)
                fcntl.flock(guard, fcntl.LOCK_SH)
                if client.index_changed():
                    raise RuntimeError("SSD index changed during attach")
                return guard
            except BaseException:
                guard.close()
                raise

    def check(self, *, marker=None):
        """Only prepare() can reuse a marker read under the same creation lock."""
        if marker is None:
            with open(self.marker) as f:
                marker = json.load(f)
        expected = self.identity()
        if marker != expected:
            # Older markers also recorded the derived shape. Verify it without rewriting the file.
            for pool, handle in self.handles.items():
                expected["layout"][pool.name][0]["_kv_shape"] = list(handle.kv_layout.kv_shape)
            if marker != expected:
                raise ValueError("SSD storage changed, restart FlexKV before reattaching")
        return self._open_meta()

    def _open_meta(self):
        os.stat(self.meta_path)  # Preserve FileNotFoundError before the native open.
        meta = SlotMetaWriter(self.meta_path)
        if meta.storage_id != self.storage_id:
            raise ValueError("SSD marker and slot meta identify different storage")
        return meta


def prepare(model, config, info, name, marker, layers, scheme):
    """Reuse or create SSD storage before index configuration.

    Save the prepared handles on config and return the slot metadata writer.
    """
    swa = config.swa
    handles = build_ssd_handles(model, config, layers)
    counts = (config.num_ssd_blocks, swa.num_ssd_slots if PoolId.SWA in handles else 0, 0)
    SSDAllocator.ensure_directories(config.ssd_cache_dir)
    with shared_ssd_files_lock(marker), ExitStack() as stack:
        current = None
        try:
            current = stack.enter_context(open(marker))
            previous = json.load(current)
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
            if current is not None:
                # Bound planners and in-flight transfers hold this marker shared.
                fcntl.flock(current, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
