from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import time
import uuid

from radixshmem.persist import SlotMetaWriter, create_slot_meta

from flexkv.common.pool import PoolId
from flexkv.common.transfer import DeviceType
from flexkv.storage.allocator import SSDAllocator, shared_ssd_files_lock
from flexkv.storage.storage_engine import StorageEngine


@dataclasses.dataclass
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
            size = (handle.num_blocks_per_file * handle.kv_layout.get_elements_per_block()
                    * handle.dtype.itemsize)
            for paths in handle.get_file_list().values():
                for path in paths:
                    yield path, size

    def identity(self):
        layout = {pool.name: [dataclasses.asdict(h.kv_layout), str(h.dtype), h.num_blocks_per_file]
                  for pool, h in self.handles.items()}
        files = []
        for path, size in self.files():
            st = os.stat(path)
            if st.st_size != size:
                raise ValueError(f"Wrong SSD file size: {path}")
            files.append([os.path.abspath(path), st.st_dev, st.st_ino, size])
        return dict(name=self.name, storage_id=self.storage_id, hash_scheme=self.hash_scheme,
                    layout=json.loads(json.dumps(layout, default=str)), files=files)

    def bind_index(self, client, timeout):
        # The marker fences old writers even when the server disables checkpointing.
        generation = client.info.index_id.partition(".")[0].encode()
        deadline = time.monotonic() + timeout
        with shared_ssd_files_lock(self.marker), open(self.marker + ".users", "r+b") as users:
            guard = open(self.marker, "rb")
            try:
                if users.read() != generation:
                    while True:
                        try:
                            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("Old SSD writers have not drained")
                            time.sleep(0.05)
                    users.seek(0)
                    users.write(generation)
                    users.truncate()
                fcntl.flock(guard, fcntl.LOCK_SH)
                if client.index_changed():
                    raise RuntimeError("SSD index changed during attach")
                return guard
            except BaseException:
                guard.close()
                raise

    def worker_lease(self):
        # Prevent resizing while a worker still has the files open.
        lease = open(self.marker + ".users", "a+b")
        try:
            fcntl.flock(lease, fcntl.LOCK_SH)
            self.check()
            return lease
        except BaseException:
            lease.close()
            raise

    def check(self):
        with open(self.marker) as f:
            if json.load(f) != self.identity():
                raise ValueError("SSD storage changed, restart FlexKV before reattaching")
        os.stat(self.meta_path)  # Preserve FileNotFoundError before the native open.
        meta = SlotMetaWriter(self.meta_path)
        if meta.storage_id != self.storage_id:
            raise ValueError("SSD marker and slot meta identify different storage")
        return meta


def prepare(model, config, info, name, marker, layers, scheme):
    swa = config.swa
    plan = StorageEngine(model, config, layers, getattr(swa, "layer_groups", None), plan_ssd=True)
    handles = {p: plan.get_storage_handle(DeviceType.SSD, pool_id=p)
               for p in (PoolId.FULL_KV, PoolId.SWA)
               if plan.has_storage_handle(DeviceType.SSD, pool_id=p)}
    counts = (config.num_ssd_blocks, swa.num_ssd_slots if PoolId.SWA in handles else 0, 0)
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
                meta = storage.check()
                if tuple(meta.num_slots) != counts:
                    meta = None
            except (FileNotFoundError, ValueError):
                meta = None
        lease = open(marker + ".users", "a+b")
        try:
            if meta is None:
                if info.mode != "waiting":
                    raise ValueError("Cannot change SSD storage under a configured index")
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                storage.storage_id = uuid.uuid4().hex
                # Invalidate old slots before resizing any data file.
                create_slot_meta(storage.meta_path, storage.storage_id, *counts)
                for path, size in storage.files():
                    SSDAllocator._create_file(path, size)
                tmp = f"{marker}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    json.dump(storage.identity(), f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, marker)
                meta = storage.check()
            fcntl.flock(lease, fcntl.LOCK_SH)
            config._ssd_storage = storage
            return meta, lease
        except BaseException:
            lease.close()
            raise
