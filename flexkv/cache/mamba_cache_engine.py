# SPDX-License-Identifier: Apache-2.0
"""Independent Mamba pools with the Full/SWA tier-management policy.

Each radix tier owns its own checkpoint slots. A checkpoint belongs to one
exact Full prefix; it is never rounded, clamped, or aliased to an SWA slot.
"""
import numpy as np

from flexkv.cache.mempool import Mempool
from flexkv.cache.radixtree import RadixTreeIndex


class MambaSlotPool:
    """Slot allocator with independent capacity and double-free detection."""

    def __init__(self, num_slots: int):
        if num_slots <= 0:
            raise ValueError("Mamba num_cpu_slots must be positive")
        self.num_slots = int(num_slots)
        self._pool = Mempool(self.num_slots)

    @property
    def num_free(self):
        return self._pool.num_free_blocks

    @property
    def num_used(self):
        return self.num_slots - self.num_free

    def allocate(self):
        if self.num_free == 0:
            return None
        return int(self._pool.allocate_blocks(1)[0])

    def free(self, slot):
        self._pool.recycle_blocks(np.array([slot], dtype=np.int64))

    def reset(self):
        self._pool.reset()


class MambaCacheEngineMixin:
    """Same allocator contract for Python and native radix engines."""

    def init_mamba(self, config):
        if not getattr(config, "enabled", False):
            return
        if not callable(getattr(self.index, "set_mamba", None)):
            raise NotImplementedError("Rebuild the native index with independent Mamba support")
        # for_cache_tier resolves the tier's capacity into num_cpu_slots.
        # Each engine has its own tree, so mamba_host_slot stays tier-local.
        self.mamba_pool = MambaSlotPool(config.num_cpu_slots)

    @property
    def mamba_enabled(self):
        return getattr(self, "mamba_pool", None) is not None

    def _pin_mamba_node(self, node):
        self.lock_node(node)
        try:
            node.inc_mamba_lock_ref()
        except Exception:
            self.unlock(node)
            raise

    def _alloc_mamba_slot(self, protected_node=None):
        if not self.mamba_enabled:
            return -1
        slot = self.mamba_pool.allocate()
        if slot is not None:
            return slot
        if protected_node is not None:
            self.lock_node(protected_node)
        try:
            self._evict_mamba_slots(1)
        finally:
            if protected_node is not None:
                self.unlock(protected_node)
        slot = self.mamba_pool.allocate()
        return -1 if slot is None else slot

    def _free_mamba_slot(self, slot):
        self.mamba_pool.free(int(slot))

    def _drain_unmounted_mamba_slots(self):
        if self.mamba_enabled:
            for slot in self.index.drain_freed_mamba_slots():
                self._free_mamba_slot(slot)

    def _evict_mamba_slots(self, count):
        if not self.mamba_enabled:
            return 0
        if isinstance(self.index, RadixTreeIndex):
            blocks, freed = self.index.evict_mamba(count)
        else:
            import torch
            output = torch.empty(0, dtype=torch.int64)
            freed = self.index.evict_mamba(output, count)
            blocks = output.numpy()
        self.mempool.recycle_blocks(blocks)
        self._drain_unmounted_swa_slots()
        return freed
