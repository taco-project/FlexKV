import ctypes
from functools import lru_cache
import time
from typing import NewType, Optional

import numpy as np
import torch

HashType = NewType('HashType', int)
_DTYPE_CACHE: dict[np.dtype, torch.dtype] = {}


def _as_c_tensor_no_warn(array: np.ndarray) -> torch.Tensor:
    """Create a zero-copy CPU tensor view without PyTorch's non-writable UserWarning.

    Callers MUST keep ``array`` alive for the duration of the C++ hash call and
    MUST NOT mutate the returned tensor.
    """
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    if array.flags.writeable:
        return torch.from_numpy(array)
    torch_dtype = _DTYPE_CACHE.get(array.dtype)
    if torch_dtype is None:
        torch_dtype = torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype
        _DTYPE_CACHE[array.dtype] = torch_dtype
    if array.nbytes == 0:
        return torch.empty(array.shape, dtype=torch_dtype)
    buf = (ctypes.c_char * array.nbytes).from_address(array.ctypes.data)
    return torch.frombuffer(buf, dtype=torch_dtype).view(array.shape)


@lru_cache(maxsize=1)
def _native_hash_module():
    from importlib import import_module

    try:
        return import_module("flexkv.c_ext")
    except ModuleNotFoundError as exc:
        if exc.name != "flexkv.c_ext":
            raise
        return None


def get_hash_size() -> int:
    native = _native_hash_module()
    return int(native.get_hash_size()) if native is not None else 8

class Hasher:
    def __init__(self) -> None:
        native = _native_hash_module()
        self.native = native is not None
        if self.native:
            self.hasher = native.Hasher()
        else:
            # CPU-only SDK: identical XXH64(seed=0) over int64 token bytes.
            from xxhash import xxh64

            self.hasher = xxh64(seed=0)

    def reset(self) -> None:
        self.hasher.reset()

    def update(self, array: np.ndarray) -> None:
        self.hasher.update(_as_c_tensor_no_warn(array) if self.native else np.ascontiguousarray(array))

    def digest(self) -> HashType:
        return HashType(self.hasher.digest() if self.native else self.hasher.intdigest())

@lru_cache(maxsize=1)
def _shared_hasher() -> Hasher:
    return Hasher()

def hash_array(array: np.ndarray) -> HashType:
    hasher = _shared_hasher()
    hasher.reset()
    hasher.update(array)
    return hasher.digest()

def hash_array_with_prefix(array: np.ndarray, prefix: int) -> HashType:
    """Hash array with a prefix value (e.g., device type) to avoid collisions."""
    hasher = _shared_hasher()
    hasher.reset()
    # Add prefix as a single-element array to the hash
    hasher.update(np.array([prefix], dtype=np.int64))
    hasher.update(array)
    return hasher.digest()

@lru_cache(maxsize=1)
def _gen_hashes_nogil():
    try:
        from flexkv.c_ext import gen_hashes_nogil
    except ImportError:
        try:
            from flexkv._control_wait import gen_hashes_nogil
        except ImportError:
            from flexkv.c_ext import gen_hashes as gen_hashes_nogil
    return gen_hashes_nogil

def gen_hashes(token_ids: np.ndarray, tokens_per_block: int, hasher: Optional[Hasher] = None) -> np.ndarray:
    c_ext = _native_hash_module()
    block_hashes = np.zeros(token_ids.size // tokens_per_block, dtype=np.uint64)
    if hasher is None:
        hasher = Hasher()
    if c_ext is None:
        for i in range(len(block_hashes)):
            hasher.update(token_ids[i * tokens_per_block:(i + 1) * tokens_per_block])
            block_hashes[i] = hasher.digest()
        return block_hashes
    t_in = _as_c_tensor_no_warn(token_ids)
    hash_blocks = (
        _gen_hashes_nogil()
        if token_ids.size >= 4096 and hasher is not _shared_hasher()
        else c_ext.gen_hashes
    )
    hash_blocks(hasher.hasher, t_in, tokens_per_block, torch.from_numpy(block_hashes))
    return block_hashes

if __name__ == "__main__":
    np.random.seed(0)
    token_ids = np.random.randint(0, 10000, (1000, ), dtype=np.int64)
    print(f"token ids length: {token_ids.shape[0]}")
    result = hash_array(token_ids)
    start = time.time()
    for i in range(1):
        result = hash_array(token_ids)
    end = time.time()
    print(f"array hash: {result}, average time: {(end - start)*1000/5}ms")
    # start = time.time()
    # result2 = gen_hashes(token_ids, 16)
    # end = time.time()
    # print(f"block hashes: {result2}, time: {(end - start)*1000}ms")
