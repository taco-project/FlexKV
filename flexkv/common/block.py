from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, NewType, Optional

import numpy as np
import torch

from flexkv.common.hash_utils import HashType, Hasher, gen_hashes, get_hash_size


def caller_hashes_required() -> bool:
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    return bool(GLOBAL_CONFIG_FROM_ENV.hash_scheme)


_NAMESPACE_MARKER = np.array([-1], dtype=np.int64)
_NEGATIVE_UNSCOPED_MARKER = np.array([-2], dtype=np.int64)


def _get_namespace_hash_key(namespace: Optional[List[str]]) -> Optional[np.ndarray]:
    if not namespace or len(namespace) == 0:
        return None

    # Prefix the component count and length-prefix every component so neither
    # component contents nor leading token ids can stand in for a boundary:
    # ["a\x00b"] vs ["a", "b"], and (["a", "b"], T) vs (["a"], enc("b") + T).
    namespace_bytes = b"".join(
        len(part).to_bytes(4, "little") + part
        for part in (str(component).encode("utf-8") for component in namespace))
    namespace_array = np.frombuffer(namespace_bytes, dtype=np.uint8).astype(np.int64)
    # Namespace header + bytes and token ids share one hash stream; see _stream_prefix.
    return np.concatenate([
        _NAMESPACE_MARKER,
        np.array([len(namespace)], dtype=np.int64),
        namespace_array,
    ])


def _stream_prefix(token_ids: np.ndarray,
                   namespace: Optional[List[str]]) -> Optional[np.ndarray]:
    """What goes into the hash stream ahead of the token ids.

    Streams fall into three classes by their first value, so no two requests
    from different classes can produce the same block hashes: namespaced
    streams start with -1; unscoped streams whose first token id is negative
    (an engine that does not reject negative ids) start with -2; every other
    unscoped stream is the token ids alone, as before.
    """
    if namespace:
        return _get_namespace_hash_key(namespace)
    if token_ids.size and token_ids[0] < 0:
        return _NEGATIVE_UNSCOPED_MARKER
    return None


def hash_token(token_ids: np.ndarray, namespace: Optional[List[str]]) -> HashType:
    hasher = Hasher()
    hasher.reset()

    prefix = _stream_prefix(token_ids, namespace)
    if prefix is not None:
        hasher.update(prefix)

    hasher.update(token_ids)

    return HashType(hasher.digest())


def format_block_hash(value: Optional[int]) -> str:
    """Format signed or unsigned 64-bit hashes as fixed-width hex."""
    if value is None:
        return "-"
    return f"0x{int(value) & ((1 << 64) - 1):016x}"


@dataclass
class SequenceMeta:

    token_ids: np.ndarray

    tokens_per_block: int

    block_hashes: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    _has_hashes: bool = False

    namespace_id: Optional[int] = None

    def __init__(self, token_ids: np.ndarray, tokens_per_block: int, namespace: Optional[List[str]] = None,
                 *, block_hashes: Optional[np.ndarray] = None):
        assert token_ids.ndim == 1
        assert tokens_per_block > 0
        
        self.token_ids = token_ids
        self.tokens_per_block = tokens_per_block
        self.namespace_id = None
        self.block_hashes = np.array([], dtype=np.int64)
        self._has_hashes = False

        self._namespace = namespace

        if block_hashes is not None:
            self._adopt_hashes(block_hashes)
        elif caller_hashes_required():
            raise ValueError("FLEXKV_HASH_SCHEME is set but the request carries no block_hashes")
        else:
            self.gen_hashes()

    @property
    def num_blocks(self) -> int:
        return len(self.token_ids) // self.tokens_per_block

    @property
    def length(self) -> int:
        return len(self.token_ids)

    def has_hashes(self) -> bool:
        return self._has_hashes

    def _create_initialized_hasher(self) -> Hasher:
        hasher = Hasher()
        hasher.reset()
        prefix = _stream_prefix(self.token_ids, self._namespace)
        if prefix is not None:
            hasher.update(prefix)
            if self._namespace:
                self.namespace_id = int(hasher.digest())
        return hasher

    def get_hash(self, block_id: int) -> Optional[HashType]:
        if block_id >= self.num_blocks:
            return None
        assert self._has_hashes, "Hashes should be generated during initialization"
        return HashType(int(self.block_hashes[block_id].item()))

    def _adopt_hashes(self, block_hashes: np.ndarray) -> None:
        # Already prefix-chained (namespace included) by the caller.
        hashes = np.ascontiguousarray(np.asarray(block_hashes).reshape(-1))
        if hashes.dtype not in (np.int64, np.uint64):
            raise TypeError(f"block_hashes must be int64 or uint64, got {hashes.dtype}")
        if hashes.size < self.num_blocks:
            raise ValueError(
                f"block_hashes has {hashes.size} entries for {self.num_blocks} blocks")
        self.block_hashes = hashes[:self.num_blocks].view(np.uint64)
        self._has_hashes = True

    def gen_hashes(self) -> None:
        if self._has_hashes:
            return
        assert self.token_ids.ndim == 1

        hasher = self._create_initialized_hasher()

        self.block_hashes = gen_hashes(self.token_ids, self.tokens_per_block, hasher)

        assert self.block_hashes.ndim == 1
        assert self.block_hashes.size == self.num_blocks
        assert self.block_hashes.itemsize == get_hash_size()
        self._has_hashes = True
