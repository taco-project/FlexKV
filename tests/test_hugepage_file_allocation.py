"""Exercise file ownership and worker sharing on an ordinary test filesystem."""
import errno
import multiprocessing
import os
import stat

import pytest
import torch

from flexkv.storage import allocator


def test_live_allocations_get_distinct_private_files(monkeypatch, tmp_path):
    monkeypatch.setenv("FLEXKV_HUGETLBFS_DIR", str(tmp_path))
    monkeypatch.setattr(allocator, "_ensure_hugetlbfs_mount", lambda _: None)
    files = []
    try:
        for _ in range(64):
            files.append(allocator._create_hugetlbfs_file(4096))
        assert len({os.fstat(fd).st_ino for fd in files}) == 64
        for index, fd in enumerate(files):
            info = os.fstat(fd)
            assert info.st_size == 4096
            assert info.st_nlink == 0
            assert stat.S_IMODE(info.st_mode) == 0o600
            os.pwrite(fd, bytes([index]), 0)
        for index, fd in enumerate(files):
            assert os.pread(fd, 1, 0) == bytes([index])
        assert not list(tmp_path.iterdir())
    finally:
        for fd in files:
            os.close(fd)


def test_failed_resize_releases_reserved_file(monkeypatch, tmp_path):
    monkeypatch.setenv("FLEXKV_HUGETLBFS_DIR", str(tmp_path))
    monkeypatch.setattr(allocator, "_ensure_hugetlbfs_mount", lambda _: None)
    failed = []

    def fail(fd, size):
        assert os.fstat(fd).st_nlink == 0
        failed.append(fd)
        raise OSError(errno.ENOSPC, "injected ftruncate failure")

    monkeypatch.setattr(os, "ftruncate", fail)
    with pytest.raises(OSError, match="ftruncate"):
        allocator._create_hugetlbfs_file(4096)
    assert len(failed) == 1
    with pytest.raises(OSError) as error:
        os.fstat(failed[0])
    assert error.value.errno == errno.EBADF
    assert not list(tmp_path.iterdir())


def _write_shared_tensor(handle, index, ready, release):
    tensor = allocator.materialize_worker_tensor(handle)
    tensor[index] = index + 10
    ready.set()
    try:
        assert release.wait(30)
        assert int(tensor[2]) == 42
    finally:
        allocator.free_hugepage_tensor(tensor)


def test_one_unlinked_handle_starts_multiple_workers(monkeypatch, tmp_path):
    monkeypatch.setenv("FLEXKV_HUGETLBFS_DIR", str(tmp_path))
    monkeypatch.setattr(allocator, "_ensure_hugetlbfs_mount", lambda _: None)
    tensor = allocator.alloc_hugepage_tensor(4096, torch.uint8, shareable=True)
    context = multiprocessing.get_context("spawn")
    release = context.Event()
    workers = []
    try:
        handle = allocator.get_worker_hugepage_handle(tensor, tensor.numel(), tensor.dtype)
        assert handle is not None
        tensor[2] = 42
        ready = [context.Event() for _ in range(2)]
        for index, event in enumerate(ready):
            process = context.Process(target=_write_shared_tensor, args=(handle, index, event, release))
            process.start()
            workers.append(process)
        assert all(event.wait(30) for event in ready)
        assert tensor[:3].tolist() == [10, 11, 42]
        assert not list(tmp_path.iterdir())
        allocator.free_hugepage_tensor(tensor)
        assert handle.backing_file.closed
        release.set()
        for process in workers:
            process.join(timeout=15)
            assert process.exitcode == 0
    finally:
        allocator.free_hugepage_tensor(tensor)
        release.set()
        for process in workers:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)
