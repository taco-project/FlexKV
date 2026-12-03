#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Inline XXH3 implementation so it compiles with target SIMD flags (AVX2/AVX-512)
// inside this translation unit rather than falling back to a generic libxxhash.so.
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <torch/extension.h>

#include "cache_utils.h"

namespace flexkv {

namespace {

// Pack `count` int64_t token IDs into uint32_t using AVX2 when all values fit
// in [0, UINT32_MAX]. Returns false if any token is negative or > UINT32_MAX
// so the caller can fall back to hashing raw int64_t bytes without failing.
inline bool pack_tokens_u32(const int64_t *src, size_t count, uint32_t *dst) {
  size_t i = 0;
#if defined(__AVX2__)
  for (; i + 4 <= count; i += 4) {
    const __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    const __m256i high = _mm256_srli_epi64(v, 32);
    if (!_mm256_testz_si256(high, high)) {
      return false;
    }
    const __m256i low_pairs =
        _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i lane0 = _mm256_castsi256_si128(low_pairs);
    const __m128i lane1 = _mm256_extracti128_si256(low_pairs, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + i), lane0);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + i + 2), lane1);
  }
#endif
  for (; i < count; ++i) {
    const uint64_t u = static_cast<uint64_t>(src[i]);
    if (u > UINT32_MAX) {
      return false;
    }
    dst[i] = static_cast<uint32_t>(u);
  }
  return true;
}

inline Hash128 xxh3_128(const void *data, size_t len) {
  const XXH128_hash_t h = XXH3_128bits(data, len);
  return Hash128(h.low64, h.high64);
}

// Compute chained 128-bit block hashes:
//   H_i = XXH3_128([prev_hash (16B, if has_prior) || packed_tokens_i])
// Returns the final block hash (and updates has_prior = true if num_blocks > 0).
Hash128 compute_chained_blocks(const int64_t *token_ids_ptr, int num_blocks,
                               int tokens_per_block, Hash128 prior,
                               bool &has_prior, HashType *out_ptr) {
  if (num_blocks <= 0) {
    return prior;
  }

  // Stack buffer covers up to 1024 tokens/page (16B prior + 4096B u32 tokens)
  // with zero heap allocation on the hot path.
  constexpr size_t kStackU32Tokens = 1024;
  constexpr size_t kPriorBytes = sizeof(Hash128);
  alignas(32) uint8_t stack_buf[kPriorBytes + kStackU32Tokens * sizeof(uint32_t)];
  std::vector<uint8_t> heap_buf;

  const size_t u32_payload_bytes =
      static_cast<size_t>(tokens_per_block) * sizeof(uint32_t);
  uint8_t *u32_buf = stack_buf;
  if (static_cast<size_t>(tokens_per_block) > kStackU32Tokens) {
    heap_buf.resize(kPriorBytes + u32_payload_bytes);
    u32_buf = heap_buf.data();
  }

  std::vector<uint8_t> i64_fallback_buf;

  for (int i = 0; i < num_blocks; ++i) {
    const int64_t *block_tokens =
        token_ids_ptr + static_cast<size_t>(i) * tokens_per_block;
    const size_t prefix_bytes = has_prior ? kPriorBytes : 0;
    if (has_prior) {
      std::memcpy(u32_buf, &prior, kPriorBytes);
    }

    uint32_t *u32_dst = reinterpret_cast<uint32_t *>(u32_buf + prefix_bytes);
    if (pack_tokens_u32(block_tokens, static_cast<size_t>(tokens_per_block),
                        u32_dst)) {
      prior = xxh3_128(u32_buf, prefix_bytes + u32_payload_bytes);
    } else {
      // Fallback for negative or > UINT32_MAX token IDs with a 1-byte domain tag.
      const size_t raw_bytes =
          static_cast<size_t>(tokens_per_block) * sizeof(int64_t);
      const size_t total = prefix_bytes + 1 + raw_bytes;
      if (i64_fallback_buf.size() < total) {
        i64_fallback_buf.resize(total);
      }
      if (has_prior) {
        std::memcpy(i64_fallback_buf.data(), &prior, kPriorBytes);
      }
      i64_fallback_buf[prefix_bytes] = 0xFF;
      std::memcpy(i64_fallback_buf.data() + prefix_bytes + 1, block_tokens,
                  raw_bytes);
      prior = xxh3_128(i64_fallback_buf.data(), total);
    }

    out_ptr[i] = prior;
    has_prior = true;
  }
  return prior;
}

} // namespace

int get_hash_size() { return static_cast<int>(sizeof(HashType)); }

Hasher::Hasher()
    : xxhasher(nullptr), chain_state(0, 0), has_chain_state(false),
      has_stream_data(false) {
  xxhasher = XXH3_createState();
  if (xxhasher == nullptr) {
    throw std::runtime_error("Failed to create XXH3 state");
  }
  reset();
}

Hasher::~Hasher() {
  if (xxhasher != nullptr) {
    XXH3_freeState(xxhasher);
  }
}

void Hasher::reset() {
  XXH3_128bits_reset(xxhasher);
  chain_state = Hash128(0, 0);
  has_chain_state = false;
  has_stream_data = false;
}

HashType Hasher::digest() {
  if (has_chain_state && !has_stream_data) {
    return chain_state;
  }
  const XXH128_hash_t h = XXH3_128bits_digest(xxhasher);
  return Hash128(h.low64, h.high64);
}

Hasher &Hasher::update(const torch::Tensor &input) {
  TORCH_CHECK(input.dim() == 1, "Hasher::update expects a 1-D tensor");
  const auto contig = input.is_contiguous() ? input : input.contiguous();
  return update(contig.data_ptr(),
                static_cast<size_t>(contig.numel()) * contig.element_size());
}

Hasher &Hasher::update(const void *input, size_t size) {
  if (size == 0) {
    return *this;
  }
  if (has_chain_state && !has_stream_data) {
    XXH3_128bits_reset(xxhasher);
    XXH3_128bits_update(xxhasher, &chain_state, sizeof(chain_state));
    has_chain_state = false;
  }
  XXH3_128bits_update(xxhasher, input, size);
  has_stream_data = true;
  return *this;
}

void Hasher::set_chain_state(HashType h) {
  chain_state = h;
  has_chain_state = true;
  has_stream_data = false;
  XXH3_128bits_reset(xxhasher);
}

bool Hasher::get_chain_state(HashType &out) const {
  if (has_chain_state && !has_stream_data) {
    out = chain_state;
    return true;
  }
  if (has_stream_data) {
    const XXH128_hash_t h = XXH3_128bits_digest(xxhasher);
    out = Hash128(h.low64, h.high64);
    return true;
  }
  return false;
}

void gen_hashes(Hasher &hasher, const torch::Tensor &token_ids,
                int tokens_per_block, torch::Tensor &block_hashes) {
  TORCH_CHECK(token_ids.dim() == 1, "token_ids must be 1-D");
  TORCH_CHECK(token_ids.element_size() == sizeof(int64_t),
              "token_ids must have int64 element size");
  TORCH_CHECK(tokens_per_block > 0, "tokens_per_block must be positive");
  const int num_blocks = static_cast<int>(token_ids.numel() / tokens_per_block);
  TORCH_CHECK(block_hashes.is_contiguous(), "block_hashes must be contiguous");
  TORCH_CHECK(block_hashes.nbytes() ==
                  static_cast<size_t>(num_blocks) * sizeof(HashType),
              "block_hashes byte size mismatch");

  const int64_t *token_ids_ptr = token_ids.data_ptr<int64_t>();
  HashType *block_hashes_ptr =
      reinterpret_cast<HashType *>(block_hashes.data_ptr());

  Hash128 prior(0, 0);
  bool has_prior = hasher.get_chain_state(prior);
  const Hash128 final_hash = compute_chained_blocks(
      token_ids_ptr, num_blocks, tokens_per_block, prior, has_prior,
      block_hashes_ptr);
  if (has_prior) {
    hasher.set_chain_state(final_hash);
  }
}

void gen_hashes_chained(const torch::Tensor &token_ids, int tokens_per_block,
                        const torch::Tensor &prior_hash,
                        torch::Tensor &block_hashes) {
  TORCH_CHECK(token_ids.dim() == 1, "token_ids must be 1-D");
  TORCH_CHECK(token_ids.element_size() == sizeof(int64_t),
              "token_ids must have int64 element size");
  TORCH_CHECK(tokens_per_block > 0, "tokens_per_block must be positive");
  const int num_blocks = static_cast<int>(token_ids.numel() / tokens_per_block);
  TORCH_CHECK(block_hashes.is_contiguous(), "block_hashes must be contiguous");
  TORCH_CHECK(block_hashes.nbytes() ==
                  static_cast<size_t>(num_blocks) * sizeof(HashType),
              "block_hashes byte size mismatch");

  Hash128 prior(0, 0);
  bool has_prior = false;
  if (prior_hash.defined() && prior_hash.numel() > 0) {
    TORCH_CHECK(prior_hash.is_contiguous(), "prior_hash must be contiguous");
    TORCH_CHECK(prior_hash.nbytes() == sizeof(HashType),
                "prior_hash must be 16 bytes");
    std::memcpy(&prior, prior_hash.data_ptr(), sizeof(HashType));
    has_prior = true;
  }

  const int64_t *token_ids_ptr = token_ids.data_ptr<int64_t>();
  HashType *block_hashes_ptr =
      reinterpret_cast<HashType *>(block_hashes.data_ptr());
  compute_chained_blocks(token_ids_ptr, num_blocks, tokens_per_block, prior,
                         has_prior, block_hashes_ptr);
}

} // namespace flexkv
