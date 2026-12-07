import ctypes
from functools import lru_cache
import time
from typing import NewType, Optional, Union

import numpy as np
import torch

HashType = NewType('HashType', int)
_DTYPE_CACHE: dict[np.dtype, torch.dtype] = {}
_EMPTY_PRIOR_TENSOR = torch.empty(0, dtype=torch.int64)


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
    return int(native.get_hash_size()) if native is not None else 16


def hash_row_to_int(row: Union[np.ndarray, int]) -> int:
    if isinstance(row, np.ndarray):
        lo = int(row[0]) & 0xFFFFFFFFFFFFFFFF
        hi = int(row[1]) & 0xFFFFFFFFFFFFFFFF
        return (hi << 64) | lo
    return int(row)


def hash_row_to_hex(row: Union[np.ndarray, int, str]) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, np.ndarray):
        lo = int(row[0]) & 0xFFFFFFFFFFFFFFFF
        hi = int(row[1]) & 0xFFFFFFFFFFFFFFFF
        return f"{hi:016x}{lo:016x}"
    val = int(row)
    return f"{val & ((1 << 128) - 1):032x}"


def hashes_to_hex_list(block_hashes: np.ndarray) -> list[str]:
    if block_hashes.size == 0:
        return []
    if (
        block_hashes.ndim == 2
        and block_hashes.shape[1] == 2
        and block_hashes.dtype in (np.uint64, np.int64)
    ):
        raw_hex = block_hashes.view(np.uint64)[:, ::-1].astype(">u8").tobytes().hex()
        return [raw_hex[i : i + 32] for i in range(0, len(raw_hex), 32)]
    if block_hashes.ndim == 2 and block_hashes.shape[1] == 2:
        return [
            f"{int(hi) & 0xFFFFFFFFFFFFFFFF:016x}{int(lo) & 0xFFFFFFFFFFFFFFFF:016x}"
            for lo, hi in block_hashes.tolist()
        ]
    return [f"{int(h) & ((1 << 128) - 1):032x}" for h in block_hashes.tolist()]


class Hasher:
    def __init__(self) -> None:
        native = _native_hash_module()
        self.native = native is not None
        self._chain_state: Optional[bytes] = None
        self._has_stream_data: bool = False
        if self.native:
            self.hasher = native.Hasher()
        else:
            # CPU-only SDK: identical XXH3-128(seed=0) chained hashing as csrc/hash.cpp.
            from xxhash import xxh3_128

            self.hasher = xxh3_128(seed=0)

    def reset(self) -> None:
        self.hasher.reset()
        self._chain_state = None
        self._has_stream_data = False

    def update(self, array: np.ndarray) -> None:
        if self.native:
            self.hasher.update(_as_c_tensor_no_warn(array))
            return
        arr = np.ascontiguousarray(array)
        if arr.nbytes == 0:
            return
        if self._chain_state is not None and not self._has_stream_data:
            self.hasher.reset()
            self.hasher.update(self._chain_state)
            self._chain_state = None
        self.hasher.update(arr)
        self._has_stream_data = True

    def digest(self) -> HashType:
        if self.native:
            return HashType(self.hasher.digest())
        if self._chain_state is not None and not self._has_stream_data:
            return HashType(int.from_bytes(self._chain_state, "little"))
        return HashType(self.hasher.intdigest())

    def _get_chain_state_bytes(self) -> Optional[bytes]:
        if self._chain_state is not None and not self._has_stream_data:
            return self._chain_state
        if self._has_stream_data:
            return self.hasher.intdigest().to_bytes(16, "little")
        return None

    def _set_chain_state_bytes(self, state: bytes) -> None:
        self._chain_state = state
        self._has_stream_data = False
        self.hasher.reset()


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

@lru_cache(maxsize=1)
def _gen_hashes_chained_nogil():
    try:
        from flexkv.c_ext import gen_hashes_chained_nogil
    except ImportError:
        try:
            from flexkv._control_wait import gen_hashes_chained_nogil
        except ImportError:
            from flexkv.c_ext import gen_hashes_chained as gen_hashes_chained_nogil
    return gen_hashes_chained_nogil


def _compute_chained_blocks_py(
    token_ids: np.ndarray,
    tokens_per_block: int,
    prior_bytes: Optional[bytes],
    block_hashes: np.ndarray,
) -> Optional[bytes]:
    from xxhash import xxh3_128

    arr = np.ascontiguousarray(token_ids, dtype=np.int64)
    prior = prior_bytes
    for i in range(len(block_hashes)):
        blk = arr[i * tokens_per_block : (i + 1) * tokens_per_block]
        h = xxh3_128(seed=0)
        if prior is not None:
            h.update(prior)
        if blk.size == 0 or (int(blk.min()) >= 0 and int(blk.max()) <= 0xFFFFFFFF):
            h.update(blk.astype(np.uint32, copy=False).tobytes())
        else:
            h.update(b"\xff")
            h.update(blk.tobytes())
        val = h.intdigest()
        block_hashes[i, 0] = val & 0xFFFFFFFFFFFFFFFF
        block_hashes[i, 1] = (val >> 64) & 0xFFFFFFFFFFFFFFFF
        prior = val.to_bytes(16, "little")
    return prior


def gen_hashes(
    token_ids: np.ndarray,
    tokens_per_block: int,
    hasher: Optional[Hasher] = None,
) -> np.ndarray:
    c_ext = _native_hash_module()
    num_blocks = token_ids.size // tokens_per_block
    block_hashes = np.empty((num_blocks, 2), dtype=np.uint64)
    if num_blocks == 0:
        return block_hashes
    if hasher is None:
        hasher = Hasher()
    if c_ext is None:
        prior = hasher._get_chain_state_bytes()
        final_prior = _compute_chained_blocks_py(
            token_ids, tokens_per_block, prior, block_hashes
        )
        if final_prior is not None:
            hasher._set_chain_state_bytes(final_prior)
        return block_hashes
    t_in = _as_c_tensor_no_warn(token_ids)
    hash_blocks = (
        _gen_hashes_nogil()
        if token_ids.size >= 4096 and hasher is not _shared_hasher()
        else c_ext.gen_hashes
    )
    hash_blocks(
        hasher.hasher,
        t_in,
        tokens_per_block,
        torch.from_numpy(block_hashes.view(np.int64)),
    )
    return block_hashes


def gen_hashes_chained(
    token_ids: np.ndarray,
    tokens_per_block: int,
    prior_hash: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute 128-bit chained block hashes from an optional 16-byte anchor."""
    c_ext = _native_hash_module()
    num_blocks = token_ids.size // tokens_per_block
    block_hashes = np.empty((num_blocks, 2), dtype=np.uint64)
    if num_blocks == 0:
        return block_hashes
    if c_ext is None:
        prior_bytes = (
            None
            if prior_hash is None
            else np.ascontiguousarray(prior_hash, dtype=np.uint64).reshape(2).tobytes()
        )
        _compute_chained_blocks_py(token_ids, tokens_per_block, prior_bytes, block_hashes)
        return block_hashes
    t_in = _as_c_tensor_no_warn(token_ids)
    if prior_hash is None:
        t_prior = _EMPTY_PRIOR_TENSOR
    else:
        prior_arr = np.ascontiguousarray(prior_hash, dtype=np.uint64).reshape(2)
        t_prior = _as_c_tensor_no_warn(prior_arr.view(np.int64))
    hash_blocks = (
        _gen_hashes_chained_nogil()
        if token_ids.size >= 4096
        else c_ext.gen_hashes_chained
    )
    hash_blocks(
        t_in,
        tokens_per_block,
        t_prior,
        torch.from_numpy(block_hashes.view(np.int64)),
    )
    return block_hashes


if __name__ == "__main__":
    np.random.seed(0)
    token_ids = np.random.randint(0, 10000, (1000,), dtype=np.int64)
    print(f"token ids length: {token_ids.shape[0]}")
    result = hash_array(token_ids)
    start = time.time()
    for i in range(1):
        result = hash_array(token_ids)
    end = time.time()
    print(f"array hash: {result}, average time: {(end - start)*1000/5}ms")
