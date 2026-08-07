#pragma once

#include <cstdint>
#include <memory>

namespace flexkv {

// ROCm classic CTA path: chunked hipHostRegister yields a separate device VA
// per chunk. This registry stores per-chunk device bases so kernels can map
// absolute host offsets without assuming linear device VA.

struct HostBufferChunkMap {
  char *host_base = nullptr;
  int64_t total_bytes = 0;
  int64_t chunk_bytes = 0;
  int64_t num_chunks = 0;
  // Device-side array of length num_chunks; element i is the mapped device VA
  // for host_base + i * chunk_bytes (current HIP/CUDA device at publish time).
  char **device_chunk_bases = nullptr;
  int device = -1;
};

// Publish mapping after a chunked hipHostRegister / cudaHostRegister. A buffer
// registered in one call needs no map: the classic path remaps its base once.
// No-op when total_bytes <= 0. Re-registering the same base replaces the map.
void register_host_buffer_chunks(void *host_base, int64_t total_bytes,
                                 int64_t chunk_bytes);

// Drop the map. Both this and re-registration synchronize every device that owns
// a published table for this buffer, so in-flight classic kernels cannot UAF the
// device pointer table. Callers should still avoid launching new classic work
// against a buffer that is being unregistered.
void unregister_host_buffer_chunks(void *host_base);

// Find the map containing host_ptr. Returns an empty map (host_base == nullptr)
// if unknown. Lazily refreshes device_chunk_bases for the caller's current
// device. Hot path: thread-local cache + O(1) exact host_base hit.
HostBufferChunkMap lookup_host_buffer_chunk_map(const void *host_ptr);

} // namespace flexkv
