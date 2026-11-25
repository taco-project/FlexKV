from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import Lock
from typing import List, NewType, Optional

import numpy as np
import torch

from flexkv.common.hash_utils import HashType, Hasher, gen_hashes, get_hash_size


def _get_namespace_hash_key(namespace: Optional[List[str]]) -> Optional[np.ndarray]:
    if not namespace or len(namespace) == 0:
        return None
    
    # Use null character as delimiter to prevent ambiguity
    # e.g. ["a:b", "c"] → "a:b\x00c" != ["a", "b:c"] → "a\x00b:c"
    namespace_key = "\x00".join(namespace)
    namespace_bytes = namespace_key.encode('utf-8')
    namespace_array = np.frombuffer(namespace_bytes, dtype=np.uint8).astype(np.int64)
    return namespace_array


def hash_token(token_ids: np.ndarray, namespace: Optional[List[str]]) -> HashType:
    hasher = Hasher()
    hasher.reset()

    if namespace:
        namespace_key = _get_namespace_hash_key(namespace)
        if namespace_key is not None:
            hasher.update(namespace_key)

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

    def __init__(self, token_ids: np.ndarray, tokens_per_block: int, namespace: Optional[List[str]] = None):
        assert token_ids.ndim == 1
        assert tokens_per_block > 0
        
        self.token_ids = token_ids
        self.tokens_per_block = tokens_per_block
        self.namespace_id = None
        self.block_hashes = np.array([], dtype=np.int64)
        self._has_hashes = False

        self._namespace = namespace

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
        if self._namespace and len(self._namespace) > 0:
            namespace_key = _get_namespace_hash_key(self._namespace)
            if namespace_key is not None:
                hasher.update(namespace_key)
                self.namespace_id = int(hasher.digest())
        return hasher

    def get_hash(self, block_id: int) -> Optional[HashType]:
        if block_id >= self.num_blocks:
            return None
        assert self._has_hashes, "Hashes should be generated during initialization"
        return HashType(int(self.block_hashes[block_id].item()))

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


class PreparedPrefix:
    """One owned token key shared by the L2 owner and the L3 query worker."""

    def __init__(self, token_ids, tokens_per_block, namespace, *, cache_remote=False):
        self.tokens = np.array(token_ids, dtype=np.int64, copy=True)
        self.tokens_per_block = tokens_per_block
        self.namespace = tuple(namespace or ())
        self._sequence = None
        self._hash_lock = Lock()
        # Immutable successful metadata from a complete speculative pass.
        self.cache_remote = cache_remote
        self.remote_observation = None

    def sequence(self):
        if self._sequence is None:
            with self._hash_lock:
                if self._sequence is None:
                    self._sequence = SequenceMeta(
                        self.tokens, self.tokens_per_block, self.namespace
                    )
        return self._sequence

    def covers(self, token_ids, tokens_per_block, namespace):
        end = len(token_ids) // tokens_per_block * tokens_per_block
        return (
            tokens_per_block == self.tokens_per_block
            and tuple(namespace or ()) == self.namespace
            and end <= len(self.tokens)
            and np.array_equal(self.tokens[:end], token_ids[:end])
        )

    def match(self, token_ids, tokens_per_block, namespace):
        if not self.covers(token_ids, tokens_per_block, namespace):
            return None
        end = len(token_ids) // tokens_per_block * tokens_per_block
        sequence = self.sequence()
        if end == len(self.tokens):
            return sequence
        prefix = copy(sequence)
        prefix.token_ids = sequence.token_ids[:end]
        prefix.block_hashes = sequence.block_hashes[: end // tokens_per_block]
        return prefix


class RetryPrefixCache:
    """Runtime-owner cache of immutable input snapshots and their block hashes."""

    def __init__(self, max_bytes=64 << 20, min_tokens=65536):
        self._entries = OrderedDict()
        self._bytes = 0
        self.max_bytes = max_bytes
        self.min_tokens = min_tokens

    def match(self, rid, token_ids, tokens_per_block, namespace):
        length = len(token_ids) // tokens_per_block * tokens_per_block
        size = (length + length // tokens_per_block) * np.dtype(np.int64).itemsize
        if length < self.min_tokens or size > self.max_bytes:
            return None
        entry = self._entries.get(rid)
        if entry is not None:
            prepared, old_size = entry
            sequence = prepared.match(token_ids, tokens_per_block, namespace)
            if sequence is not None:
                self._entries.move_to_end(rid)
                return sequence
            self._entries.pop(rid)
            self._bytes -= old_size
        while self._bytes + size > self.max_bytes:
            _, (_, discarded_size) = self._entries.popitem(last=False)
            self._bytes -= discarded_size
        prepared = PreparedPrefix(token_ids[:length], tokens_per_block, namespace)
        sequence = prepared.sequence()
        self._entries[rid] = prepared, size
        self._bytes += size
        return sequence
