#include <algorithm>
#include <deque>
#include <errno.h>
#include <memory>
#include <optional>
#include <torch/extension.h>
#include <type_traits>

#include "cache_utils.h"
#include "monitoring/metrics_manager.h"
#include "radix_tree.h"

namespace flexkv {

// Helper function matching Python's get_hash with boundary check and
// _has_hashes branch Returns std::nullopt if block_id is out of bounds (like
// Python returning None) If has_hashes is true, reads from block_hashes_ptr;
// otherwise computes from token_ids
static inline const HashType *block_hashes_as_ptr(const torch::Tensor &t,
                                                  int num_blocks) {
  TORCH_CHECK(t.is_contiguous(), "block_hashes must be contiguous");
  TORCH_CHECK(t.nbytes() >= static_cast<size_t>(num_blocks) * sizeof(HashType),
              "block_hashes buffer too small for 128-bit hashes");
  return reinterpret_cast<const HashType *>(t.data_ptr());
}

static std::optional<HashType>
get_hash_safe(const HashType *block_hashes_ptr,
              int64_t *token_ids_ptr, // Can be nullptr if has_hashes is true
              int block_id, int num_blocks, bool has_hashes,
              int tokens_per_block) {
  if (block_id >= num_blocks) {
    return std::nullopt; // Out of bounds, return None (similar to Python)
  }

  if (has_hashes) {
    // Read from pre-computed block_hashes (matching Python: if
    // self._has_hashes)
    return block_hashes_ptr[block_id];
  } else {
    // Compute hash from token_ids (matching Python:
    // hash_array(self.token_ids[...]))
    if (token_ids_ptr == nullptr) {
      // Cannot compute without token_ids, return nullopt
      return std::nullopt;
    }
    // Compute hash for tokens up to (block_id+1)*tokens_per_block
    // Matching Python:
    // hash_array(self.token_ids[:(block_id+1)*self.tokens_per_block])
    Hasher hasher;
    hasher.reset(); // Reset hasher (matching Python's _HASHER.reset())
    hasher.update(token_ids_ptr,
                  (block_id + 1) * tokens_per_block * sizeof(int64_t));
    return hasher.digest();
  }
}

bool CRadixNode::Compare::operator()(CRadixNode *a, CRadixNode *b) {
  return a->get_index()->get_strategy()->compare(a, b);
}

CRadixNode::CRadixNode(CRadixTreeIndex *index, bool ready, int lock_cnt,
                       bool enable_block_node_ids) {
  assert(index != nullptr);
  assert(lock_cnt >= 0);

  this->on_leaf = false;
  this->parent = nullptr;
  this->index = index;
  this->ready = ready;
  this->lock_cnt = lock_cnt;
  this->lease_meta = nullptr;
  this->block_node_ids = nullptr;
  this->hit_count = 0;

  struct timeval now;
  gettimeofday(&now, nullptr);
  grace_time = (uint64_t)now.tv_sec * 1000000 + (uint64_t)now.tv_usec;
  last_access_time = grace_time;
  creation_time = grace_time;

  if (enable_block_node_ids) {
    this->block_node_ids = new std::deque<uint32_t>();
    assert(this->block_node_ids != nullptr);
  }
  index->inc_node_count();
}

CRadixNode::~CRadixNode() {
  assert(parent == nullptr);
  assert(0 <= path_lock_cnt && path_lock_cnt <= lock_cnt);

  block_hashes.clear();
  physical_blocks.clear();
  children.clear();
  if (block_node_ids != nullptr) {
    delete block_node_ids;
  }
  if (lease_meta != nullptr) {
    // Avoid returning to pool during teardown to prevent double-free on
    // shutdown
    lease_meta = nullptr;
  }
  index->dec_node_count();
}

CRadixNode *CRadixNode::split(int prefix_length) {
  assert(prefix_length < size());
  assert(prefix_length > 0);
  assert(parent != nullptr);
  assert(0 <= path_lock_cnt && path_lock_cnt <= lock_cnt);
  bool enable_block_node_ids = (block_node_ids != nullptr);
  // Only locks released by an ancestor walk also cover the new parent.
  auto new_node = new CRadixNode(index, is_ready(), path_lock_cnt,
                                 enable_block_node_ids);
  new_node->path_lock_cnt = path_lock_cnt;
  if (!ready) {
    new_node->split_prefix = true;
    if (aborted) {
      index->mark_aborted(new_node);
    }
  }
  new_node->set_time(get_time());
  new_node->set_last_access_time(get_last_access_time());
  new_node->set_creation_time(get_creation_time());
  new_node->set_hit_count(get_hit_count());
  new_node->set_parent(parent);
  get_index()->add_node(new_node);

  auto &new_block_hashes = new_node->get_block_hashes();
  auto &new_physical_blocks = new_node->get_physical_blocks();

  new_block_hashes.insert(new_block_hashes.end(), block_hashes.cbegin(),
                          block_hashes.cbegin() + prefix_length);
  new_physical_blocks.insert(new_physical_blocks.end(),
                             physical_blocks.cbegin(),
                             physical_blocks.cbegin() + prefix_length);
  if (enable_block_node_ids) {
    auto old_ids = get_block_node_ids();
    auto new_ids = new_node->get_block_node_ids();
    new_ids->insert(new_ids->end(), old_ids->cbegin(),
                    old_ids->cbegin() + prefix_length);
    // Erase the moved range from the original deque
    old_ids->erase(old_ids->begin(), old_ids->begin() + prefix_length);
  }

  block_hashes.erase(block_hashes.begin(),
                     block_hashes.begin() + prefix_length);
  physical_blocks.erase(physical_blocks.begin(),
                        physical_blocks.begin() + prefix_length);

  parent->set_child(new_node->get_head_hash(), new_node);
  new_node->set_parent(parent);
  new_node->set_child(get_head_hash(), this);

  set_parent(new_node);

  // SWA (node-mount, I0/I4): the SWA snapshot lives on the node's LAST page.
  // After the split, `this` is the SUFFIX half and still owns that original
  // last page, so its SWA (slot / tombstone / lock / SWA-LRU membership) stays
  // exactly where it is — we must NOT free it here (the old behavior did).
  // new_node is the PREFIX half; its trailing page is an interior page of the
  // pre-split node, which never carried a window, so it defaults to no SWA
  // (swa_host_slot=-1, swa_tombstone=true).
  assert(new_node->get_swa_host_slot() == -1 && new_node->get_swa_tombstone());
  return new_node;
}

void CRadixNode::merge_child() {
  assert(get_num_children() == 1);
  auto child = children.begin()->second;
  assert(is_ready() && !in_use());
  assert(child->is_leaf() && child->is_ready() && !child->in_use());

  block_hashes.insert(block_hashes.end(), child->get_block_hashes().cbegin(),
                      child->get_block_hashes().cend());
  physical_blocks.insert(physical_blocks.end(),
                         child->get_physical_blocks().cbegin(),
                         child->get_physical_blocks().cend());

  set_time(std::max(get_time(), child->get_time()));
  set_last_access_time(
      std::max(get_last_access_time(), child->get_last_access_time()));
  set_creation_time(std::min(get_creation_time(), child->get_creation_time()));
  set_hit_count(std::max(get_hit_count(), child->get_hit_count()));
  if (block_node_ids != nullptr) {
    block_node_ids->insert(block_node_ids->end(),
                           child->get_block_node_ids()->cbegin(),
                           child->get_block_node_ids()->cend());
  }
  if (lease_meta != nullptr) {
    auto child_lm = child->get_lease_meta();
    if (child_lm != nullptr) {
      lease_meta->state = child_lm->state;
      lease_meta->lease_time =
          std::min(lease_meta->lease_time, child_lm->lease_time);
    }
  }
  children.clear();

  // SWA (node-mount, I0): after merging, the combined node's LAST page is the
  // child's last page. So the SWA snapshot should follow the child: free the
  // parent's own (now-stale) SWA, then move the child's SWA onto `this`. The
  // child is about to be deleted, so unthread it from the SWA-LRU without
  // buffering its slot for release (the slot is being kept, not freed).
  index->record_freed_swa_slot(this); // release parent's old SWA (if any)
  int child_slot = child->get_swa_host_slot();
  if (child_slot != -1) {
    index->swa_lru_remove(child); // detach child from SWA-LRU
    child->set_swa_host_slot(-1); // child no longer owns it
    child->set_swa_tombstone(true);
    if (!index->is_root(this)) {
      index->set_swa(this, child_slot); // remount on the merged node
    } else {
      // root cannot carry SWA; free the slot rather than leak it.
      index->buffer_freed_swa_slot(child_slot);
    }
  }
  index->record_freed_mamba_slot(this); // release parent's old Mamba (if any)
  int child_mamba_slot = child->get_mamba_host_slot();
  if (child_mamba_slot != -1) {
    index->mamba_lru_remove(child); // detach child from Mamba-LRU
    child->set_mamba_host_slot(-1); // child no longer owns it
    child->set_mamba_tombstone(true);
    if (!index->is_root(this)) {
      index->set_mamba(this, child_mamba_slot); // remount on the merged node
    } else {
      // root cannot carry Mamba; free the slot rather than leak it.
      index->buffer_freed_mamba_slot(child_mamba_slot);
    }
  }

  child->clear_parent();
  index->remove_leaf(child);
  index->remove_node(child);
  if (!index->is_root(this)) {
    index->add_leaf(this);
  }
}

std::pair<std::deque<int64_t> *, std::deque<HashType> *>
CRadixNode::shrink(int length) {
  assert(length < size());
  assert(length > 0);
  assert(is_leaf());
  assert(is_ready() && !in_use());

  auto remaining_length = size() - length;
  auto shrink_blocks = new std::deque<int64_t>();
  auto shrink_hashes = new std::deque<HashType>();

  shrink_blocks->insert(shrink_blocks->end(),
                        physical_blocks.begin() + remaining_length,
                        physical_blocks.end());
  shrink_hashes->insert(shrink_hashes->end(),
                        block_hashes.begin() + remaining_length,
                        block_hashes.end());

  block_hashes.erase(block_hashes.begin() + remaining_length,
                     block_hashes.end());
  physical_blocks.erase(physical_blocks.begin() + remaining_length,
                        physical_blocks.end());
  if (block_node_ids != nullptr) {
    block_node_ids->erase(block_node_ids->begin() + remaining_length,
                          block_node_ids->end());
  }

  return {shrink_blocks, shrink_hashes};
}

std::deque<int64_t> *CRadixNode::shrink_simple(int length) {
  assert(length < size());
  assert(length > 0);
  assert(is_leaf());
  assert(is_ready() && !in_use());

  auto remaining_length = size() - length;
  auto shrink_blocks = new std::deque<int64_t>();

  shrink_blocks->insert(shrink_blocks->end(),
                        physical_blocks.begin() + remaining_length,
                        physical_blocks.end());

  block_hashes.erase(block_hashes.begin() + remaining_length,
                     block_hashes.end());
  physical_blocks.erase(physical_blocks.begin() + remaining_length,
                        physical_blocks.end());
  if (block_node_ids != nullptr) {
    block_node_ids->erase(block_node_ids->begin() + remaining_length,
                          block_node_ids->end());
  }

  return shrink_blocks;
}

void CRadixTreeIndex::validate_insert_target(
    CRadixNode *last_node, torch::Tensor &block_hashes, int num_blocks,
    int num_matched_blocks, int last_node_matched_length) {
  static constexpr const char *stale_match_error =
      "radix insert conflict: stale match result; rematch before retrying";

  if (last_node == nullptr || last_node->get_index() != this ||
      num_matched_blocks < 0 ||
      num_matched_blocks >= num_blocks) {
    throw std::runtime_error(stale_match_error);
  }

  const int node_size = last_node->size();
  const auto *block_hashes_ptr = block_hashes_as_ptr(block_hashes, num_blocks);
  if (is_root(last_node)) {
    if (last_node_matched_length != 0 || num_matched_blocks != 0) {
      throw std::runtime_error(stale_match_error);
    }
  } else {
    CRadixNode *parent = last_node->get_parent();
    const HashType head_hash = last_node->get_head_hash();
    if (parent == nullptr || !parent->lookup_child(head_hash) ||
        parent->get_child(head_hash) != last_node ||
        last_node_matched_length <= 0 ||
        last_node_matched_length > node_size) {
      throw std::runtime_error(stale_match_error);
    }

    const int matched_start =
        num_matched_blocks - last_node_matched_length;
    if (matched_start < 0) {
      throw std::runtime_error(stale_match_error);
    }
    for (int i = 0; i < last_node_matched_length; ++i) {
      if (last_node->get_hash(i) != block_hashes_ptr[matched_start + i]) {
        throw std::runtime_error(stale_match_error);
      }
    }
  }

  const HashType target_hash = block_hashes_ptr[num_matched_blocks];
  if (last_node_matched_length < node_size) {
    // A valid partial match diverges at the split point. Equality means the
    // supplied match result no longer describes this node.
    if (last_node->get_hash(last_node_matched_length) == target_hash) {
      throw std::runtime_error(stale_match_error);
    }
  } else if (last_node->lookup_child(target_hash)) {
    throw std::runtime_error(
        "radix insert conflict: target child already exists; "
        "rematch before retrying");
  }
}

CRadixNode *CRadixTreeIndex::insert(torch::Tensor &physical_block_ids,
                                    torch::Tensor &block_hashes, int num_blocks,
                                    int num_insert_blocks, bool ready,
                                    CRadixNode *last_node,
                                    int num_matched_blocks,
                                    int last_node_matched_length) {
  if (num_insert_blocks == -1) {
    num_insert_blocks = num_blocks;
  }
  assert(num_insert_blocks >= 0);
  assert(num_insert_blocks <= num_blocks);
  assert(physical_block_ids.dim() == 1);

  const bool pruned = aborted_node_count_ > 0 &&
                      prune_aborted_prefix(block_hashes, num_blocks);
  if (last_node == nullptr || pruned) {
    auto match_result = match_prefix(block_hashes, num_blocks, true);
    num_matched_blocks = match_result->num_matched_blocks;
    last_node_matched_length = match_result->last_node_matched_length;
    last_node = match_result->last_node;
  }

  assert(last_node != nullptr);
  if (pruned && physical_block_ids.size(0) != num_insert_blocks - num_matched_blocks) {
    throw std::runtime_error(
        "radix insert conflict: aborted prefix was pruned; rematch before retrying");
  }
  assert(physical_block_ids.size(0) == num_insert_blocks - num_matched_blocks);

  if (num_matched_blocks >= num_insert_blocks) {
    return nullptr;
  }

  // This must run before allocating/splitting/removing leaves: on conflict the
  // tree is unchanged and the caller retains every supplied physical block.
  validate_insert_target(last_node, block_hashes, num_blocks,
                         num_matched_blocks, last_node_matched_length);

  auto new_node = new CRadixNode(this, ready, 0);
  auto &new_block_hashes = new_node->get_block_hashes();
  auto &new_physical_blocks = new_node->get_physical_blocks();

  const auto *block_hashes_ptr = block_hashes_as_ptr(block_hashes, num_blocks);
  auto physical_block_ids_ptr = physical_block_ids.data_ptr<int64_t>();
  for (auto i = 0; i + num_matched_blocks < num_insert_blocks; i++) {
    new_block_hashes.insert(new_block_hashes.end(),
                            block_hashes_ptr[i + num_matched_blocks]);
    new_physical_blocks.insert(new_physical_blocks.end(),
                               physical_block_ids_ptr[i]);
  }

  // Record cache insert operation metrics after actual insertion
  FLEXKV_CACHE_INSERT();
  FLEXKV_BLOCKS_INSERTED(num_insert_blocks - num_matched_blocks);

  if (last_node_matched_length < last_node->size()) {
    last_node->split(last_node_matched_length);
    last_node = last_node->get_parent();
    assert(last_node != nullptr);
  }

  if (last_node->get_leaf_state()) {
    remove_leaf(last_node);
  }

  new_node->set_parent(last_node);
  last_node->set_child(new_node->get_head_hash(), new_node);

  add_node(new_node);
  add_leaf(new_node);
  return new_node;
}

void CRadixTreeIndex::mark_aborted(CRadixNode *node) {
  if (!node->is_ready() && !node->aborted) {
    node->aborted = true;
    ++aborted_node_count_;
  }
}

void CRadixTreeIndex::clear_aborted(CRadixNode *node) {
  if (node->aborted) {
    assert(aborted_node_count_ > 0);
    node->aborted = false;
    --aborted_node_count_;
  }
}

bool CRadixTreeIndex::has_aborted_ancestor(CRadixNode *node) {
  for (; node != nullptr && !is_root(node); node = node->get_parent()) {
    if (node->aborted) {
      return true;
    }
  }
  return false;
}

bool CRadixTreeIndex::subtree_is_dead_and_unlocked(CRadixNode *root) {
  std::vector<CRadixNode *> pending{root};
  while (!pending.empty()) {
    auto node = pending.back();
    pending.pop_back();
    if (node->in_use()) {
      return false;
    }
    node->for_each_child([&](HashType, CRadixNode *child) {
      pending.push_back(child);
    });
  }
  return true;
}

void CRadixTreeIndex::delete_subtree(CRadixNode *root,
                                   std::vector<int64_t> &out_blocks) {
  std::vector<std::pair<CRadixNode *, bool>> pending{{root, false}};
  while (!pending.empty()) {
    auto [node, expanded] = pending.back();
    pending.pop_back();
    if (expanded) {
      detach_leaf_collect(node, out_blocks, nullptr);
    } else {
      pending.emplace_back(node, true);
      node->for_each_child([&](HashType, CRadixNode *child) {
        pending.emplace_back(child, false);
      });
    }
  }
}

// Detach a leaf: remove it from its parent, collect its full blocks (+ hashes
// when out_hashes != nullptr), release any SWA slot, unlink from leaf/node
// lists. Returns the parent. Shared by evict() and evict_swa().
CRadixNode *
CRadixTreeIndex::detach_leaf_collect(CRadixNode *node,
                                     std::vector<int64_t> &out_blocks,
                                     std::vector<HashType> *out_hashes) {
  assert(node->is_leaf() && node->get_lock_cnt() == 0 &&
         node->get_path_lock_cnt() == 0 && node->get_swa_lock_ref() == 0 && node->get_mamba_lock_ref() == 0);
  auto parent = node->get_parent();
  assert(parent != nullptr);
  parent->remove_child(node->get_head_hash());
  auto &blocks = node->get_physical_blocks();
  for (auto b : blocks) {
    out_blocks.push_back(b);
  }
  if (out_hashes != nullptr) {
    auto &hashes = node->get_block_hashes();
    for (auto h : hashes) {
      out_hashes->push_back(h);
    }
  }
  // SWA: node is being deleted; release its slot if any so it is not leaked.
  record_freed_swa_slot(node);
  record_freed_mamba_slot(node);
  node->clear_parent();
  remove_leaf(node);
  remove_node(node);
  if (parent->is_leaf() && !is_root(parent)) {
    add_leaf(parent);
  }
  return parent;
}

CRadixNode *CRadixTreeIndex::cascade_delete_leaves(
    CRadixNode *parent, std::vector<int64_t> &out_blocks,
    std::vector<HashType> *out_hashes, bool swa_enabled) {
  while (parent != nullptr && !is_root(parent) && parent->is_leaf() &&
         !parent->in_use() &&
         (parent->aborted ||
          ((swa_enabled || mamba_enabled_) && parent->is_ready() && !parent->has_swa() && !parent->has_mamba()))) {
    parent = detach_leaf_collect(parent, out_blocks, out_hashes);
  }
  return parent;
}

bool CRadixTreeIndex::prune_aborted_ancestors(
    CRadixNode *node, std::vector<int64_t> &out_blocks) {
  CRadixNode *dead_root = nullptr;
  for (auto cur = node; cur != nullptr && !is_root(cur); cur = cur->get_parent()) {
    if (cur->aborted) {
      if (!subtree_is_dead_and_unlocked(cur)) {
        break;
      }
      dead_root = cur;
    }
  }
  if (dead_root == nullptr) {
    return false;
  }
  auto parent = dead_root->get_parent();
  delete_subtree(dead_root, out_blocks);
  cascade_delete_leaves(parent, out_blocks, nullptr, swa_enabled_);
  return true;
}

bool CRadixTreeIndex::prune_after_unlock(CRadixNode *node) {
  return node != nullptr && !node->in_use() &&
         prune_aborted_ancestors(node, pruned_blocks_);
}

bool CRadixTreeIndex::prune_aborted_prefix(torch::Tensor &block_hashes, int num_blocks) {
  if (aborted_node_count_ == 0) {
    return false;
  }
  auto match = match_prefix(block_hashes, num_blocks, false);
  return prune_after_unlock(match->last_node);
}

int CRadixTreeIndex::evict(torch::Tensor &evicted_blocks, int num_evicted) {
  auto options = torch::TensorOptions()
                     .dtype(torch::kInt64)
                     .device(evicted_blocks.device());
  torch::Tensor dummy_hashes = torch::empty({num_evicted, 2}, options);
  return evict(evicted_blocks, dummy_hashes, num_evicted);
}

int CRadixTreeIndex::evict(torch::Tensor &evicted_blocks,
                           torch::Tensor &evicted_block_hashes,
                           int num_evicted) {
  // A whole SWA leaf and its tombstone ancestors can exceed num_evicted.
  // Accumulate all blocks/hashes, then resize the output tensors as in evict_swa().
  std::vector<int64_t> freed_blocks;
  std::vector<HashType> freed_hashes;
  if (num_evicted > 0) {
    const bool prioritize_aborted = aborted_node_count_ > 0;
    struct Candidate {
      CRadixNode *node;
      bool dead;
    };
    const auto compare = [](const Candidate &a, const Candidate &b) {
      if (a.dead != b.dead) {
        return !a.dead;
      }
      return CRadixNode::Compare()(a.node, b.node);
    };
    const auto make_candidate = [&](CRadixNode *node) {
      return Candidate{node, prioritize_aborted && has_aborted_ancestor(node)};
    };

    // Build the heap in O(number of leaves).
    std::vector<Candidate> leaves;
    leaves.reserve(leaf_list.size());
    for (auto node : leaf_list) {
      if (node->evictable()) {
        leaves.push_back(make_candidate(node));
      }
    }
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(compare)>
        candidates(compare, std::move(leaves));

    while (freed_blocks.size() < static_cast<size_t>(num_evicted) &&
           !candidates.empty()) {
      auto [node, dead] = candidates.top();
      candidates.pop();

      // Shortening a SWA leaf would lose its snapshot. A dead branch can only
      // be reclaimed by removing its leaves and any abandoned prefix.
      const int remaining = num_evicted - static_cast<int>(freed_blocks.size());
      if (!swa_enabled_ && !mamba_enabled_ && node->is_ready() && !dead && node->size() > remaining) {
        auto [blocks, hashes] = node->shrink(remaining);
        freed_blocks.insert(freed_blocks.end(), blocks->begin(), blocks->end());
        freed_hashes.insert(freed_hashes.end(), hashes->begin(), hashes->end());
        delete blocks;
        delete hashes;
        record_freed_swa_slot(node);
        record_freed_mamba_slot(node);
        continue;
      }

      auto parent = detach_leaf_collect(node, freed_blocks, &freed_hashes);
      parent = cascade_delete_leaves(parent, freed_blocks, &freed_hashes, swa_enabled_);
      if (parent != nullptr && parent->evictable()) {
        candidates.push(make_candidate(parent));
      }
    }
  }

  // Publish all freed blocks/hashes into the (resized) output tensors.
  int n = static_cast<int>(freed_blocks.size());
  evicted_blocks.resize_({n});
  evicted_block_hashes.resize_({n, 2});
  if (n > 0) {
    auto *blk = evicted_blocks.data_ptr<int64_t>();
    auto *hsh = reinterpret_cast<HashType *>(evicted_block_hashes.data_ptr());
    for (int i = 0; i < n; ++i) {
      blk[i] = freed_blocks[i];
      hsh[i] = freed_hashes[i];
    }
  }
  // Record eviction metrics
  if (n > 0) {
    FLEXKV_CACHE_EVICT();
    FLEXKV_BLOCKS_EVICTED(n);
  }

  return n;
}

// SWA-only eviction (node-mount, §6.2). Reclaims up to `num_swa_evicted` SWA
// slots by walking the SWA-LRU from the LRU end, WITHOUT touching Full KV where
// possible. Mirrors flexkv/cache/radixtree.py::evict_swa (the executable spec).
//   * internal node  -> free SWA slot + tombstone; Full KV KEPT (multi-turn:
//                       interior-prefix SWA is dropped first).
//   * leaf, full-locked -> free SWA slot + tombstone; leaf stays (Full in use).
//   * leaf, unlocked -> a leaf without SWA is meaningless (I2), delete the
//   whole
//                       node (Full+SWA) and iteratively delete tombstone
//                       leaves.
// Freed SWA slots are buffered in freed_swa_slots (drain to the pool). The
// freed full physical blocks (from leaf/tombstone deletions) are written into
// `evicted_full_blocks` (resized to the count) so the caller can recycle them.
int CRadixTreeIndex::evict_swa(torch::Tensor &evicted_full_blocks,
                               int num_swa_evicted) {
  std::vector<int64_t> freed_full;
  int num_swa_freed = 0;

  while (num_swa_freed < num_swa_evicted) {
    CRadixNode *x = swa_lru_get_lru_unlocked();
    if (x == nullptr) {
      break;
    }
    assert(x->has_swa()); // nodes on the SWA-LRU always carry a live slot
    const auto slots_before = freed_swa_slots.size();
    if (!x->is_leaf() || x->in_use()) {
      record_freed_swa_slot(x);
    } else {
      auto parent = detach_leaf_collect(x, freed_full, nullptr);
      cascade_delete_leaves(parent, freed_full, nullptr, true);
    }
    num_swa_freed += static_cast<int>(freed_swa_slots.size() - slots_before);
  }

  // Publish the freed full blocks into the (resized) output tensor.
  int n = static_cast<int>(freed_full.size());
  evicted_full_blocks.resize_({n});
  if (n > 0) {
    auto *out = evicted_full_blocks.data_ptr<int64_t>();
    for (int i = 0; i < n; ++i) {
      out[i] = freed_full[i];
    }
  }
  if (num_swa_freed > 0) {
    FLEXKV_CACHE_EVICT();
  }
  return num_swa_freed;
}

int CRadixTreeIndex::evict_mamba(torch::Tensor &evicted_full_blocks,
                               int num_mamba_evicted) {
  std::vector<int64_t> freed_full;
  int num_mamba_freed = 0;

  while (num_mamba_freed < num_mamba_evicted) {
    CRadixNode *x = mamba_lru_get_lru_unlocked();
    if (x == nullptr) {
      break;
    }
    assert(x->has_mamba()); // nodes on the Mamba-LRU always carry a live slot
    const auto slots_before = freed_mamba_slots.size();
    if (!x->is_leaf() || x->in_use()) {
      record_freed_mamba_slot(x);
    } else {
      auto parent = detach_leaf_collect(x, freed_full, nullptr);
      cascade_delete_leaves(parent, freed_full, nullptr, true);
    }
    num_mamba_freed += static_cast<int>(freed_mamba_slots.size() - slots_before);
  }

  // Publish the freed full blocks into the (resized) output tensor.
  int n = static_cast<int>(freed_full.size());
  evicted_full_blocks.resize_({n});
  if (n > 0) {
    auto *out = evicted_full_blocks.data_ptr<int64_t>();
    for (int i = 0; i < n; ++i) {
      out[i] = freed_full[i];
    }
  }
  if (num_mamba_freed > 0) {
    FLEXKV_CACHE_EVICT();
  }
  return num_mamba_freed;
}

// ===== dual lock (full + swa), tree-level walk (design §7) =================
CRadixNode *CRadixTreeIndex::inc_lock_ref(CRadixNode *node) {
  CRadixNode *swa_boundary = nullptr;
  CRadixNode *cur = node;
  while (cur != nullptr && !is_root(cur)) {
    cur->lock_path_ref();
    // SWA-lock only the single deepest node carrying a live SWA.
    if (swa_boundary == nullptr && cur->has_swa()) {
      cur->inc_swa_lock_ref();
      assert(cur->get_lock_cnt() >= cur->get_swa_lock_ref()); // I3
      swa_boundary = cur;
    }
    cur = cur->get_parent();
  }
  return swa_boundary;
}

void CRadixTreeIndex::dec_lock_ref(CRadixNode *node, CRadixNode *swa_boundary,
                                   bool skip_swa) {
  CRadixNode *cur = node;
  while (cur != nullptr && !is_root(cur)) {
    cur->unlock_path_ref();
    // Release the SWA lock only on the exact boundary node inc_lock_ref locked.
    if (!skip_swa && cur == swa_boundary && cur->get_swa_lock_ref() > 0) {
      cur->dec_swa_lock_ref();
    }
    assert(cur->get_lock_cnt() >= cur->get_swa_lock_ref()); // I3
    cur = cur->get_parent();
  }
  if (aborted_node_count_ > 0) {
    prune_after_unlock(node);
  }
}

void CRadixTreeIndex::dec_swa_lock_only(CRadixNode *swa_boundary) {
  if (swa_boundary == nullptr) {
    return;
  }
  assert(swa_boundary->get_swa_lock_ref() > 0);
  swa_boundary->dec_swa_lock_ref();
  if (swa_boundary->get_swa_lock_ref() == 0 && swa_boundary->has_swa()) {
    if (swa_boundary->is_leaf()) {
      // Leaf: free SWA now (Full stays until the full lock drops).
      record_freed_swa_slot(swa_boundary);
    }
    // internal: keep SWA, stays evictable on the SWA-LRU
  }
  if (aborted_node_count_ > 0) {
    prune_after_unlock(swa_boundary);
  }
}

std::shared_ptr<CMatchResult>
CRadixTreeIndex::match_prefix(torch::Tensor &block_hashes, int num_blocks,
                              bool update_cache_info) {
  auto current_node = root;
  auto last_ready_node = root;
  auto prefix_blocks_num = 0;
  auto ready_prefix_blocks_num = 0;
  // Readiness is a contiguous-prefix property. Once a matched node is unready,
  // a ready descendant must not be counted until that ancestor becomes ready.
  bool ready_prefix_open = true;
  auto last_node_matched_length = 0;
  // SWA (node-mount): deepest fully-matched ready node carrying a live SWA
  // slot.
  CRadixNode *last_swa_node = nullptr;
  int swa_hit_blocks = 0;
  CRadixNode *last_mamba_node = nullptr;
  int mamba_hit_blocks = 0;
  auto physical_blocks_tensor =
      torch::empty({num_blocks}, torch::dtype(torch::kInt64));
  auto *pb_out = physical_blocks_tensor.data_ptr<int64_t>();
  int64_t pb_write = 0;
  const auto *block_hashes_ptr = block_hashes_as_ptr(block_hashes, num_blocks);
  HashType child_hash;

  // In C++ version, block_hashes is always pre-computed (has_hashes = true)
  // token_ids_ptr is nullptr since we don't have token_ids in this function
  // signature
  bool has_hashes = true;
  int64_t *token_ids_ptr = nullptr;

  while (prefix_blocks_num < num_blocks) {
    if (update_cache_info) {
      current_node->update_time(hit_reward_seconds);
    }

    // Avoid out-of-bounds when the current node already consumes all remaining
    // blocks. Only count the portion that truly matches.
    if (prefix_blocks_num + current_node->size() >= num_blocks) {
      int cmp_len =
          std::min(current_node->size(), num_blocks - prefix_blocks_num);
      int matched_length = 0;
      auto &dq = current_node->get_physical_blocks();
      for (int i = 0; i < cmp_len; ++i) {
        if (current_node->get_hash(i) ==
            block_hashes_ptr[prefix_blocks_num + i]) {
          pb_out[pb_write++] = dq[i];
          matched_length++;
        } else {
          break;
        }
      }
      if (ready_prefix_open && current_node->is_ready()) {
        last_ready_node = current_node;
        ready_prefix_blocks_num += matched_length;
        // SWA hit only when the WHOLE node matched (its trailing page is
        // exposed); a partial match must not claim the node's tail window.
        if (matched_length == current_node->size() && current_node->has_swa()) {
          last_swa_node = current_node;
          swa_hit_blocks = ready_prefix_blocks_num;
        }
        if (matched_length == current_node->size() && current_node->has_mamba()) {
          last_mamba_node = current_node;
          mamba_hit_blocks = ready_prefix_blocks_num;
        }
      } else if (matched_length > 0) {
        ready_prefix_open = false;
      }
      last_node_matched_length = matched_length;
      prefix_blocks_num += matched_length;
      break;
    }

    // Use get_hash_safe (matching Python's get_hash with boundary check and
    // _has_hashes branch)
    auto child_hash_opt =
        get_hash_safe(block_hashes_ptr, token_ids_ptr,
                      prefix_blocks_num + current_node->size(), num_blocks,
                      has_hashes, tokens_per_block);
    if (child_hash_opt.has_value() &&
        current_node->lookup_child(child_hash_opt.value())) {
      child_hash = child_hash_opt.value();
      if (ready_prefix_open && current_node->is_ready()) {
        last_ready_node = current_node;
        ready_prefix_blocks_num += current_node->size();
        // Whole node matched (we are descending into a child): expose its SWA.
        if (current_node->has_swa()) {
          last_swa_node = current_node;
          swa_hit_blocks = ready_prefix_blocks_num;
        }
        if (current_node->has_mamba()) {
          last_mamba_node = current_node;
          mamba_hit_blocks = ready_prefix_blocks_num;
        }
      } else if (current_node->size() > 0) {
        ready_prefix_open = false;
      }
      prefix_blocks_num += current_node->size();
      auto &pbs = current_node->get_physical_blocks();
      for (auto pb : pbs) {
        pb_out[pb_write++] = pb;
      }
      current_node = current_node->get_child(child_hash);
    } else {
      auto matched_length = 0;
      if (is_root(current_node) == false) {
        auto cmp_length =
            std::min(current_node->size(), num_blocks - prefix_blocks_num);
        auto left = 0;
        auto right = cmp_length;

        while (left < right) {
          auto mid = (left + right) / 2;
          // Use get_hash_safe for boundary check (matching Python's get_hash
          // with _has_hashes branch)
          auto hash_opt = get_hash_safe(block_hashes_ptr, token_ids_ptr,
                                        prefix_blocks_num + mid, num_blocks,
                                        has_hashes, tokens_per_block);
          if (hash_opt.has_value() &&
              current_node->get_hash(mid) == hash_opt.value()) {
            left = mid + 1;
          } else {
            right = mid;
          }
        }
        matched_length = left;
        auto &pbs = current_node->get_physical_blocks();
        for (int i = 0; i < matched_length; i++) {
          pb_out[pb_write++] = pbs[i];
        }
      } else {
        matched_length = 0;
      }

      if (ready_prefix_open && current_node->is_ready()) {
        last_ready_node = current_node;
        ready_prefix_blocks_num += matched_length;
        // Only a full node match exposes the trailing page's SWA.
        if (matched_length == current_node->size() && current_node->has_swa()) {
          last_swa_node = current_node;
          swa_hit_blocks = ready_prefix_blocks_num;
        }
        if (matched_length == current_node->size() && current_node->has_mamba()) {
          last_mamba_node = current_node;
          mamba_hit_blocks = ready_prefix_blocks_num;
        }
      } else if (matched_length > 0) {
        ready_prefix_open = false;
      }

      last_node_matched_length = matched_length;
      prefix_blocks_num += matched_length;
      break;
    }
  }

  // Record cache match metrics (HIT/MISS/MATCH are mutually exclusive)
  // - HIT: Full match, all requested blocks found in cache (prefix_blocks_num
  // == num_blocks)
  // - MATCH: Partial match, some blocks found but not all (0 <
  // prefix_blocks_num < num_blocks)
  // - MISS: No match, no blocks found in cache (prefix_blocks_num == 0)
  if (prefix_blocks_num == num_blocks) {
    // Full match - all requested blocks are in cache
    FLEXKV_CACHE_HIT();
    FLEXKV_BLOCKS_MATCHED(prefix_blocks_num);
  } else if (prefix_blocks_num > 0) {
    // Partial match - some blocks found, but not all
    FLEXKV_CACHE_MATCH();
    FLEXKV_BLOCKS_MATCHED(prefix_blocks_num);
  } else {
    // No match - no blocks found in cache
    FLEXKV_CACHE_MISS();
  }

  auto physical_blocks = physical_blocks_tensor.narrow(0, 0, pb_write);
  auto empty_uint32 = torch::Tensor();
  // Read-hit heat update: on a real match (update_cache_info=true), promote the
  // matched SWA node to its SWA-LRU MRU — the SWA peer of the per-node Full-KV
  // update_time() bump above, so a reused SWA copy survives eviction over a
  // never-reused one. last_swa_node is the deepest fully-matched ready node with
  // a live SWA slot (or nullptr); promote_swa no-ops on root / no-SWA. A probe
  // (update_cache_info=false) must NOT touch the SWA-LRU. Mirrors Python
  // RadixTreeIndex.match_prefix.
  if (update_cache_info && last_swa_node != nullptr) {
    promote_swa(last_swa_node);
  }
  if (update_cache_info && last_mamba_node != nullptr) {
    promote_mamba(last_mamba_node);
  }
  return std::make_shared<CMatchResult>(
      ready_prefix_blocks_num, prefix_blocks_num, last_node_matched_length,
      last_ready_node, current_node, physical_blocks, empty_uint32,
      last_swa_node, swa_hit_blocks, last_mamba_node, mamba_hit_blocks);
}

int CRadixTreeIndex::remove_unready_leaf(CRadixNode *node,
                                        torch::Tensor &freed_blocks) {
  if (node == nullptr || is_root(node) || node->is_ready()) {
    freed_blocks.resize_({0});
    return 0;
  }

  mark_aborted(node);
  for (auto parent = node->get_parent();
       parent != nullptr && !is_root(parent) && !parent->is_ready() &&
       parent->split_prefix;
       parent = parent->get_parent()) {
    mark_aborted(parent);
  }
  std::vector<int64_t> freed;
  prune_aborted_ancestors(node, freed);
  int n = static_cast<int>(freed.size());
  freed_blocks.resize_({n});
  if (n > 0) {
    auto *out = freed_blocks.data_ptr<int64_t>();
    for (int i = 0; i < n; ++i) {
      out[i] = freed[i];
    }
  }
  return n;
}

} //  namespace flexkv
