import os

import pytest
import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.storage.allocator import SSDAllocator


def test_ssd_file_is_allocated_and_reused(tmp_path):
    path = str(tmp_path / "flexkv_ssd_cache_0_0.bin")
    size = 8 << 20

    SSDAllocator._create_file(path, size)
    st = os.stat(path)
    assert st.st_size == size
    assert st.st_blocks * 512 >= size          # reserved, not sparse

    with open(path, "r+b") as f:
        f.seek(size // 2)
        f.write(b"kept")

    SSDAllocator._create_file(path, size)      # restart with the same size: kept as is
    with open(path, "rb") as f:
        f.seek(size // 2)
        assert f.read(4) == b"kept"

    SSDAllocator._create_file(path, 2 * size)  # resized and reserved again
    st = os.stat(path)
    assert st.st_size == 2 * size and st.st_blocks * 512 >= 2 * size


def _allocate_shared(marker):
    layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=1, num_block=1,
                           tokens_per_block=16, num_head=1, head_size=64, kv_dim=2)
    return SSDAllocator.allocate(layout, torch.float16, cache_dir=str(marker.parent),
                                 file_prefix="shared", marker=str(marker))


@pytest.mark.parametrize("persistent_file", ["meta", "storage_id"])
@pytest.mark.parametrize("existing", [False, True])
def test_shared_allocation_protects_persistent_files(tmp_path, persistent_file, existing):
    marker = tmp_path / "shared.json"
    meta = tmp_path / "shared.json.meta"
    data = tmp_path / "shared_0_0.bin"
    if persistent_file == "meta":
        meta.write_bytes(b"slot metadata")
    else:
        marker.write_text('{"storage_id":"old"}')
    if existing:
        data.write_bytes(b"old KV")

    with pytest.raises(RuntimeError):
        _allocate_shared(marker)

    if existing:
        assert data.read_bytes() == b"old KV"
    else:
        assert not data.exists()
    if persistent_file == "meta":
        assert meta.read_bytes() == b"slot metadata" and not marker.exists()
    else:
        assert marker.read_text() == '{"storage_id":"old"}' and not meta.exists()


@pytest.mark.parametrize("existing", [False, True], ids=["missing", "resize"])
def test_failed_shared_allocation_invalidates_old_marker(tmp_path, monkeypatch, existing):
    marker = tmp_path / "shared.json"
    marker.write_text('{"index_id":"old","layout":{}}')
    data = tmp_path / "shared_0_0.bin"
    if existing:
        data.write_bytes(b"old KV")

    # A retry will see a correctly sized file even though allocation never completed.
    truncate = os.ftruncate

    def fail_after_resize(fd, size):
        assert not marker.exists()
        truncate(fd, size)
        raise OSError("interrupted after resize")

    monkeypatch.setattr(os, "ftruncate", fail_after_resize)
    with pytest.raises((RuntimeError, OSError)):
        _allocate_shared(marker)
    assert data.stat().st_size == 4096
    assert not marker.exists()


def test_shared_allocation_preserves_marker_for_unchanged_files(tmp_path):
    marker = tmp_path / "shared.json"
    _allocate_shared(marker)
    marker.write_text('{"index_id":"old","layout":{}}')
    _allocate_shared(marker)
    assert marker.read_text() == '{"index_id":"old","layout":{}}'


def test_shared_pools_cannot_count_the_same_free_bytes_twice(tmp_path, monkeypatch):
    layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=1, num_block=2,
                           tokens_per_block=16, num_head=1, head_size=64, kv_dim=2)
    dirs = [str(tmp_path / name) for name in ("a", "b")]
    SSDAllocator.ensure_directories(dirs)
    full = SSDAllocator.plan(layout, torch.float16, dirs, "full")
    swa = SSDAllocator.plan(layout, torch.float16, dirs, "swa")
    # Four 4 KiB files spread over two directories on the same filesystem.
    monkeypatch.setattr(SSDAllocator, "get_file_size_limit", staticmethod(lambda _: 12288))
    with pytest.raises(RuntimeError, match="additional bytes needed"):
        SSDAllocator.check_capacity(full, swa)
    SSDAllocator._create_file(full.get_file_list()[0][0], 4096)
    SSDAllocator.check_capacity(full, swa)
