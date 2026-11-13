"""File reservation regressions; these tests do not claim HugePage validation."""
import ctypes
import errno
import os
import stat
from pathlib import Path
import pytest
from flexkv.storage import allocator


def test_live_allocations_get_distinct_private_files(monkeypatch, tmp_path):
    monkeypatch.setenv('FLEXKV_HUGETLBFS_DIR', str(tmp_path))
    monkeypatch.setattr(allocator, '_ensure_hugetlbfs_mount', lambda _: None)
    files=[]
    try:
        for _ in range(64):
            path,fd=allocator._create_hugetlbfs_file(4096)
            files.append((path,fd))
        assert len({path for path,_ in files})==64
        for index,(path,fd) in enumerate(files):
            assert os.fstat(fd).st_size==4096
            assert stat.S_IMODE(os.fstat(fd).st_mode)==0o600
            os.write(fd,bytes([index]))
        for index,(path,_) in enumerate(files):
            assert Path(path).read_bytes()[0]==index
    finally:
        for path,fd in files:
            os.close(fd);Path(path).unlink()


def test_failed_resize_releases_reserved_file(monkeypatch,tmp_path):
    monkeypatch.setenv('FLEXKV_HUGETLBFS_DIR',str(tmp_path))
    monkeypatch.setattr(allocator,'_ensure_hugetlbfs_mount',lambda _:None)
    def fail(*_):
        ctypes.set_errno(errno.ENOSPC)
        return -1
    monkeypatch.setattr(allocator._libc,'ftruncate',fail)
    with pytest.raises(RuntimeError,match='ftruncate'):
        allocator._create_hugetlbfs_file(4096)
    assert not list(tmp_path.iterdir())
