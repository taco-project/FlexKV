"""Node-mounted SWA on the radix tree: the Python spec (RadixTreeIndex) and the
C++ production index (CRadixTreeIndex) run the same invariants.

I0 SWA sits on a node's trailing page and follows it across split/merge.
I1 freeing a node's Full KV frees its SWA slot.
I2 SWA-only eviction prefers interior nodes; an unlocked leaf losing SWA is deleted.
I3 full lock count >= SWA lock count, released symmetrically.
I4 match reports the deepest fully matched node with a live SWA.
"""
import numpy as np
import pytest
import torch

from _support.env import has_c_ext
from flexkv.cache.radixtree import RadixTreeIndex
from flexkv.common.block import SequenceMeta
from flexkv.common.config import SWAPoolConfig
from flexkv.swa.swa_host_pool import SWAHostPool

TPB = 2
LONG, BRANCH = [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 55, 66, 77, 88]


def _seq(ids, tpb=TPB):
    return SequenceMeta(np.asarray(ids, dtype=np.int64), tokens_per_block=tpb)


class _PyTree:
    def __init__(self):
        self.t = RadixTreeIndex(tokens_per_block=TPB)

    def __getattr__(self, name):
        return getattr(self.t, name)

    def insert(self, ids, base):
        seq = _seq(ids)
        match = self.t.match_prefix(seq, update_cache_info=False)
        new = seq.num_blocks - match.num_matched_blocks
        return self.t.insert(seq, np.arange(base, base + new, dtype=np.int64),
                             match_result=match if match.num_matched_blocks else None)

    def match(self, ids, update=False):
        return self.t.match_prefix(_seq(ids), update_cache_info=update)

    def evict(self, k):
        return self.t.evict(k)[0]

    def dec_lock_ref(self, node, boundary, skip_swa=False):
        self.t.dec_lock_ref(node, swa_boundary=boundary, skip_swa=skip_swa)

    @staticmethod
    def locks(node):
        return node.lock_cnt

    @staticmethod
    def pin_swa(node):
        node.swa_lock_ref += 1


class _CTree(_PyTree):
    def __init__(self):
        from flexkv import c_ext
        self.t = c_ext.CRadixTreeIndex(TPB, 4096, 0, "lru")

    @staticmethod
    def _hashes(ids):
        return torch.from_numpy(_seq(ids).block_hashes.astype(np.int64))

    def insert(self, ids, base):
        n, hashes = len(ids) // TPB, self._hashes(ids)
        match = self.t.match_prefix(hashes, n, False)
        phys = torch.arange(base, base + n, dtype=torch.int64)
        if not match.num_matched_blocks:
            return self.t.insert(phys, hashes, n, -1)
        return self.t.insert(phys, hashes, n, -1, match.last_node,
                             match.num_matched_blocks, match.last_node_matched_length)

    def match(self, ids, update=False):
        return self.t.match_prefix(self._hashes(ids), len(ids) // TPB, update)

    def evict(self, k):
        buf = torch.zeros(k, dtype=torch.int64)
        return buf.numpy()[:self.t.evict(buf, k)]

    def evict_swa(self, k):
        buf = torch.zeros(0, dtype=torch.int64)
        freed = self.t.evict_swa(buf, k)
        return buf.numpy(), freed

    def dec_lock_ref(self, node, boundary, skip_swa=False):
        self.t.dec_lock_ref(node, boundary, skip_swa)

    @staticmethod
    def locks(node):
        return node.get_lock_cnt()

    @staticmethod
    def pin_swa(node):
        node.inc_swa_lock_ref()


_cpp = pytest.mark.skipif(not has_c_ext(), reason="needs flexkv.c_ext")


@pytest.fixture(params=[_PyTree, pytest.param(_CTree, marks=_cpp)], ids=["py", "cpp"])
def tree(request):
    return request.param()


def _split(tree):
    """root -> A(2 blocks) -> {a(2 blocks, SWA 901), b(2 blocks)}."""
    a = tree.insert(LONG, 0)
    tree.set_swa(a, 901)
    tree.insert(BRANCH, 8)
    return a.parent, a


def test_match_reports_deepest_swa_node_only_on_full_node_match(tree):
    node = tree.insert(LONG, 0)
    tree.set_swa(node, 100)
    match = tree.match(LONG)
    assert (match.num_matched_blocks, match.swa_hit_blocks) == (4, 4)
    assert match.last_swa_node.swa_host_slot == 100
    partial = tree.match([1, 2, 3, 4, 5, 6, 99, 98])
    assert partial.num_matched_blocks == 3
    assert partial.last_swa_node is None and partial.swa_hit_blocks == 0
    tree.reset()
    assert tree.is_empty()


def test_split_keeps_swa_on_suffix_half(tree):
    parent, a = _split(tree)
    assert a.swa_host_slot == 901 and not a.swa_tombstone and a.size() == 2
    assert parent.swa_host_slot == -1 and parent.swa_tombstone
    assert tree.drain_freed_swa_slots() == []
    match = tree.match(LONG)
    assert match.last_swa_node is not None and match.swa_hit_blocks == 4


@pytest.mark.parametrize("with_swa", [True, False])
def test_full_evict_frees_swa_slot(tree, with_swa):
    assert len(tree.evict(1)) == 0 and tree.is_empty()
    node = tree.insert([1, 2, 3, 4], 0)
    if with_swa:
        tree.set_swa(node, 300)
    assert len(tree.evict(2)) == 2
    assert tree.drain_freed_swa_slots() == ([300] if with_swa else [])
    assert tree.is_empty()


def test_evict_swa_drops_interior_first_and_keeps_full(tree):
    parent, a = _split(tree)
    tree.set_swa(parent, 401)
    tree.set_swa(a, 901)  # remount == MRU bump, so the interior node is the victim
    evicted, freed = tree.evict_swa(1)
    assert freed == 1 and evicted.size == 0
    assert tree.drain_freed_swa_slots() == [401]
    assert parent.swa_tombstone and parent.size() == 2 and a.has_swa()


@pytest.mark.parametrize("locked", [False, True])
def test_evict_swa_on_leaf(tree, locked):
    leaf = tree.insert([1, 2, 3, 4], 0)
    tree.set_swa(leaf, 500)
    if locked:
        tree.lock(leaf)
    evicted, freed = tree.evict_swa(1)
    assert freed == 1 and tree.drain_freed_swa_slots() == [500]
    assert evicted.size == (0 if locked else 2)
    assert tree.is_empty() is not locked
    if locked:
        assert leaf.swa_tombstone and leaf.size() == 2


@pytest.mark.parametrize("update", [True, False])
def test_only_a_real_match_promotes_swa_lru(tree, update):
    a = tree.insert([1, 2, 3, 4], 0)
    tree.set_swa(a, 10)
    b = tree.insert([5, 6, 7, 8], 4)
    tree.set_swa(b, 11)
    assert tree.match([1, 2, 3, 4], update=update).last_swa_node.swa_host_slot == 10
    assert tree.evict_swa(1)[1] == 1
    assert (a.has_swa(), b.has_swa()) == (update, not update)


def test_lock_ref_pins_full_path_but_only_deepest_swa(tree):
    parent, a = _split(tree)
    tree.set_swa(parent, 11)
    boundary = tree.inc_lock_ref(a)
    assert boundary.swa_host_slot == 901
    assert (a.swa_lock_ref, parent.swa_lock_ref) == (1, 0)
    assert (tree.locks(a), tree.locks(parent)) == (1, 1)
    tree.dec_lock_ref(a, boundary)
    assert (a.swa_lock_ref, tree.locks(a), tree.locks(parent)) == (0, 0, 0)


def test_dec_swa_lock_only_frees_leaf_swa_early(tree):
    node = tree.insert([1, 2, 3, 4], 0)
    tree.set_swa(node, 701)
    boundary = tree.inc_lock_ref(node)
    tree.dec_swa_lock_only(boundary)
    assert node.swa_lock_ref == 0 and node.swa_tombstone and tree.locks(node) == 1
    assert tree.drain_freed_swa_slots() == [701]
    tree.dec_lock_ref(node, boundary, skip_swa=True)
    assert tree.locks(node) == 0


def test_swa_locked_node_is_not_full_evictable(tree):
    node = tree.insert([1, 2, 3, 4], 0)
    tree.set_swa(node, 5)
    tree.pin_swa(node)
    assert len(tree.evict(2)) == 0 and not tree.is_empty()


# Python-spec-only structural helpers.

def test_merge_child_moves_swa_and_frees_stale_slot():
    tree = _PyTree()
    parent, a = _split(tree)
    tree.set_swa(parent, 900)
    sibling = next(c for c in parent.children.values() if c is not a)
    parent.children.pop(sibling.head_hash())
    tree.merge_child(parent)
    assert parent.swa_host_slot == 901 and not parent.swa_tombstone
    assert 900 in tree.drain_freed_swa_slots()


def test_promote_swa_ignores_dead_node():
    tree = _PyTree()
    node = tree.insert([1, 2, 3, 4], 0)
    tree.set_swa(node, 100)
    tree.record_freed_swa_slot(node)
    tree.drain_freed_swa_slots()
    tree.promote_swa(node)
    tree.promote_swa(tree.root_node)
    assert not node.on_swa_lru and not tree.root_node.on_swa_lru
    assert tree.drain_freed_swa_slots() == []


@pytest.mark.parametrize("parent_locked, swa_armed, freed", [
    (False, True, 6),   # parent becomes a tombstone leaf -> cascade-deleted
    (True, True, 4),    # locked tombstone leaf survives
    (False, False, 4),  # no SWA ever mounted -> no cascade
])
def test_full_evict_cascades_tombstone_leaf_parent(parent_locked, swa_armed, freed):
    tree = _PyTree()
    a = tree.insert(LONG, 0)
    if swa_armed:
        tree.set_swa(a, 901)
    tree.insert(BRANCH, 8)
    parent = a.parent
    if parent_locked:
        tree.lock(parent)
    assert len(tree.evict(4)) == freed and tree.total_swa_slots() == 0
    assert tree.is_empty() is (freed == 6)
    if freed == 4:
        assert parent.is_leaf() and parent.size() == 2


def test_swa_host_pool_free_list():
    pool = SWAHostPool(SWAPoolConfig(enabled=True, num_slots=8, num_swa_layers=2,
                                     bytes_per_token_per_layer=8, pin_memory=False))
    slots = [pool.allocate() for _ in range(8)]
    assert sorted(slots) == list(range(8)) and pool.allocate() is None
    pool.free(slots[0])
    pool.free(slots[0])
    assert pool.num_free == 1
    pool.reset()
    assert (pool.num_free, pool.num_used) == (8, 0)
