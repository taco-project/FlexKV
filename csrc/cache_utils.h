#pragma once

#include <cstdint>
#include <functional>
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <xxhash.h>

namespace py = pybind11;

namespace flexkv {

struct Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;

  constexpr Hash128() = default;
  constexpr Hash128(uint64_t lo_, uint64_t hi_) : lo(lo_), hi(hi_) {}
  constexpr explicit Hash128(uint64_t lo_) : lo(lo_), hi(0) {}

  constexpr bool operator==(const Hash128 &other) const noexcept {
    return lo == other.lo && hi == other.hi;
  }
  constexpr bool operator!=(const Hash128 &other) const noexcept {
    return !(*this == other);
  }
};

static_assert(sizeof(Hash128) == 16, "Hash128 must be 16 bytes");

using HashType = Hash128;

int get_hash_size();

class Hasher {
private:
  XXH3_state_t *xxhasher;
  Hash128 chain_state;
  bool has_chain_state;
  bool has_stream_data;

public:
  Hasher();
  ~Hasher();
  void reset();
  Hasher &update(const torch::Tensor &input);
  Hasher &update(const void *input, size_t size);
  HashType digest();

  // Anchor/chain helpers for block-chained incremental hashing.
  void set_chain_state(HashType h);
  bool get_chain_state(HashType &out) const;
};

void gen_hashes(Hasher &hasher, const torch::Tensor &token_ids,
                int tokens_per_block, torch::Tensor &block_hashes);

void gen_hashes_chained(const torch::Tensor &token_ids, int tokens_per_block,
                        const torch::Tensor &prior_hash,
                        torch::Tensor &block_hashes);

} // namespace flexkv

namespace std {
template <> struct hash<flexkv::Hash128> {
  size_t operator()(const flexkv::Hash128 &h) const noexcept {
    return static_cast<size_t>(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL));
  }
};
} // namespace std
