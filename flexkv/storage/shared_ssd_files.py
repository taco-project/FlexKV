"""Coordinate access to shared SSD files across FlexKV processes on a node."""

import contextlib
import fcntl
import json
import os
from typing import Iterator, Optional, Tuple

from flexkv.common.storage import StorageHandle


SSD_FILE_PREFIX = "flexkv_rsm_ssd"


def ssd_marker_path(cache_dir) -> str:
    first = cache_dir if isinstance(cache_dir, str) else cache_dir[0]
    return os.path.join(first, f"{SSD_FILE_PREFIX}.json")


def ssd_files(handle: StorageHandle) -> Iterator[Tuple[str, int]]:
    """Yield the paths and sizes of all files, including the padded last file."""
    size = (handle.num_blocks_per_file * handle.kv_layout.get_elements_per_block()
            * handle.dtype.itemsize)
    for paths in handle.get_file_list().values():
        for path in paths:
            yield path, size


def has_persistent_storage(marker: str) -> bool:
    """Either half of a persistent store still requires coordinated recovery."""
    if os.path.exists(marker + ".meta"):
        return True
    try:
        with open(marker) as f:
            previous = json.load(f)
    except (FileNotFoundError, ValueError):
        return False
    return isinstance(previous, dict) and bool(previous.get("storage_id"))


@contextlib.contextmanager
def shared_ssd_files_lock(marker: Optional[str]):
    """Serialize creation and claiming of the shared SSD files on this node."""
    if marker is None:
        yield
        return
    fd = os.open(f"{marker}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def legacy_ssd_files_lock(marker: Optional[str]):
    """Recheck under the lock before ordinary allocation or index claiming."""
    with shared_ssd_files_lock(marker):
        if marker and has_persistent_storage(marker):
            raise RuntimeError(
                f"Persistent SSD storage at {marker} requires prepare_ssd_persistence() "
                "before configuring the SSD index")
        yield


def invalidate_changed_files(marker: str, handle: StorageHandle) -> None:
    """Under the creation lock, invalidate the old index before changing any file.

    Otherwise an interrupted allocation can leave correctly sized, empty files
    next to a marker that still vouches for their old contents.
    """
    if not os.path.exists(marker):
        return
    for path, size in ssd_files(handle):
        try:
            if os.stat(path).st_size == size:
                continue
        except FileNotFoundError:
            pass
        os.unlink(marker)
        return
