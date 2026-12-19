#pragma once

#include "host_registration.h"
#include <cuda_runtime.h>
#include <string>

namespace flexkv {

// Kernel arguments and offsets use the transfer kernels' 8-byte units.
struct SMHostPointer {
  int64_t *direct;
  int64_t **chunks = nullptr;
  int64_t chunk_words = 0;
  int64_t start_word = 0;
  bool chunks_aligned = false;

  __host__ __device__ int64_t *at(int64_t word_offset) const {
    if (!chunks)
      return direct + word_offset;
    const int64_t word = start_word + word_offset;
    return chunks[word / chunk_words] + word % chunk_words;
  }

  __host__ __device__ int64_t contiguous_words(int64_t word_offset,
                                               int64_t remaining_words) const {
    if (!chunks)
      return remaining_words;
    const int64_t available =
        chunk_words - (start_word + word_offset) % chunk_words;
    return available < remaining_words ? available : remaining_words;
  }

  bool aligned_for_float4() const {
    return chunks ? chunks_aligned && start_word % 2 == 0
                  : reinterpret_cast<uintptr_t>(direct) % 16 == 0;
  }
};

struct SMHostPointers {
  SMHostPointer gpu_block_ids;
  SMHostPointer cpu_block_ids;
  SMHostPointer cpu_ptr;

  bool chunked() const {
    return gpu_block_ids.chunks || cpu_block_ids.chunks || cpu_ptr.chunks;
  }
};

inline void check_sm_mapping(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    // Throwing skips the direct binding's final cudaGetLastError() check.
    (void)cudaGetLastError();
    throw std::runtime_error(
        std::string(operation) +
        " failed for SM transfer: " + cudaGetErrorString(status));
  }
}

// One immutable mapping per (registration, device). Only the first lookup
// performs CUDA calls. A failed initialization can be retried by any worker.
struct SMHostMapping {
  explicit SMHostMapping(const HostRegistration &range) : range(range) {}

  ~SMHostMapping() {
    if (base.chunks)
      cudaFreeHost(base.chunks);
  }

  SMHostPointer view(int64_t *ptr) {
    std::call_once(initialized, [this] { initialize(); });
    const size_t offset = reinterpret_cast<uintptr_t>(ptr) - range.base;
    SMHostPointer result = base;
    if (base.chunks) {
      if (offset % sizeof(int64_t))
        throw std::invalid_argument("unaligned SM host view");
      result.start_word = offset / sizeof(int64_t);
    } else {
      result.direct = reinterpret_cast<int64_t *>(
          reinterpret_cast<uintptr_t>(base.direct) + offset);
    }
    return result;
  }

private:
  HostRegistration range;
  std::once_flag initialized;
  SMHostPointer base{nullptr};

  static int64_t *device_pointer(uintptr_t host) {
    void *ptr = nullptr;
    check_sm_mapping(
        cudaHostGetDevicePointer(&ptr, reinterpret_cast<void *>(host), 0),
        "cudaHostGetDevicePointer");
    return static_cast<int64_t *>(ptr);
  }

  void initialize() {
    const size_t step = range.chunk_bytes;
    if (!step || step >= range.bytes) {
      base.direct = device_pointer(range.base);
      return;
    }

    std::vector<int64_t *> addresses(1 + (range.bytes - 1) / step);
    bool contiguous = true;
    bool aligned = step % 16 == 0;
    for (size_t i = 0; i < addresses.size(); ++i) {
      addresses[i] = device_pointer(range.base + i * step);
      const auto ptr = reinterpret_cast<uintptr_t>(addresses[i]);
      contiguous &= ptr == reinterpret_cast<uintptr_t>(addresses[0]) + i * step;
      aligned &= ptr % 16 == 0;
    }
    if (contiguous) {
      base.direct = addresses[0];
      return;
    }

    if (step % sizeof(int64_t))
      throw std::invalid_argument("unaligned SM host registration chunks");
    // Unlike cudaHostRegister, cudaMallocHost gives the table a shared CPU
    // and GPU address under UVA. Keep it alive until the registration ends.
    void *table = nullptr;
    check_sm_mapping(
        cudaMallocHost(&table, addresses.size() * sizeof(int64_t *)),
        "cudaMallocHost");
    base.chunks = static_cast<int64_t **>(table);
    std::copy(addresses.begin(), addresses.end(), base.chunks);
    base.chunk_words = step / sizeof(int64_t);
    base.chunks_aligned = aligned;
  }
};

inline SMHostPointers resolve_sm_host_pointers(int64_t *gpu_block_ids,
                                               int64_t *cpu_block_ids,
                                               int64_t *cpu_ptr) {
  int device;
  check_sm_mapping(cudaGetDevice(&device), "cudaGetDevice");
  // Worker threads normally stay on one device. Direct bindings may switch.
  static thread_local int cached_device = -1;
  static thread_local int can_use_host = 0;
  if (device != cached_device) {
    int supported;
    check_sm_mapping(
        cudaDeviceGetAttribute(
            &supported, cudaDevAttrCanUseHostPointerForRegisteredMem, device),
        "cudaDeviceGetAttribute");
    can_use_host = supported;
    cached_device = device;
  }

  SMHostPointers result{{gpu_block_ids}, {cpu_block_ids}, {cpu_ptr}};
  if (can_use_host)
    return result;

  // Hold the registry lock only for metadata lookups. CUDA calls and waits
  // for concurrent initialization must not block unrelated registrations.
  SMHostPointer *views[] = {&result.gpu_block_ids, &result.cpu_block_ids,
                            &result.cpu_ptr};
  std::shared_ptr<SMHostMapping> mappings[3];
  {
    std::lock_guard<std::mutex> lock(host_registrations_mutex());
    for (int i = 0; i < 3; ++i) {
      auto *range = find_host_registration_locked(
          reinterpret_cast<uintptr_t>(views[i]->direct));
      if (!range)
        continue;
      auto &mapping = range->sm_mappings[device];
      if (!mapping)
        mapping = std::make_shared<SMHostMapping>(*range);
      mappings[i] = mapping;
    }
  }
  for (int i = 0; i < 3; ++i)
    if (mappings[i])
      *views[i] = mappings[i]->view(views[i]->direct);
  return result;
}

} // namespace flexkv
