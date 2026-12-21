"""Skip conditions shared by every layer."""
import functools

import pytest


@functools.lru_cache(maxsize=None)
def cuda_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


@functools.lru_cache(maxsize=None)
def has_c_ext() -> bool:
    try:
        import flexkv.c_ext  # noqa: F401
    except ImportError:
        return False
    return True


def requires_cuda(n: int = 1):
    return pytest.mark.skipif(cuda_count() < n, reason=f"needs {n} CUDA device(s)")


requires_c_ext = pytest.mark.skipif(not has_c_ext(), reason="needs flexkv.c_ext")
