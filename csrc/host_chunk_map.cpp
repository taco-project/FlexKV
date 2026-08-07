#include "host_chunk_map.h"

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <torch/extension.h>

#include "rocm_utils.h"

namespace flexkv {
namespace {

struct DeviceChunkTable {
  int device = -1;
  char **table = nullptr;

  DeviceChunkTable(int device_id, char **device_table)
      : device(device_id), table(device_table) {}

  DeviceChunkTable(const DeviceChunkTable &) = delete;
  DeviceChunkTable &operator=(const DeviceChunkTable &) = delete;

  ~DeviceChunkTable() {
    if (table == nullptr) {
      return;
    }
    int prev_device = 0;
    const cudaError_t get_err = cudaGetDevice(&prev_device);
    if (get_err != cudaSuccess) {
      cudaFree(table);
      table = nullptr;
      return;
    }
    if (prev_device != device) {
      if (cudaSetDevice(device) != cudaSuccess) {
        cudaFree(table);
        table = nullptr;
        return;
      }
    }
    cudaFree(table);
    table = nullptr;
    if (prev_device != device) {
      cudaSetDevice(prev_device);
    }
  }
};

struct HostBufferChunkMapOwner {
  char *host_base = nullptr;
  int64_t total_bytes = 0;
  int64_t chunk_bytes = 0;
  int64_t num_chunks = 0;
  // device -> device-side pointer table
  std::unordered_map<int, std::shared_ptr<DeviceChunkTable>> device_tables;
};

std::mutex g_mu;
std::unordered_map<uintptr_t, HostBufferChunkMapOwner> g_maps;
// Bumped on register/unregister so thread-local lookup caches invalidate.
std::atomic<uint64_t> g_generation{1};
// Mirrors g_maps.size() so lookups can bail out without taking g_mu. Zero
// whenever nothing is chunk-registered, which is the default configuration.
std::atomic<size_t> g_map_count{0};

struct LookupTlsCache {
  uint64_t generation = 0;
  int device = -1;
  char *host_base = nullptr;
  int64_t total_bytes = 0;
  HostBufferChunkMap map{};
};

thread_local LookupTlsCache tls_lookup_cache;

char **build_device_table(char *host_base, int64_t chunk_bytes,
                          int64_t num_chunks, int64_t total_bytes) {
  std::vector<char *> host_table(static_cast<size_t>(num_chunks), nullptr);
  for (int64_t i = 0; i < num_chunks; ++i) {
    const int64_t offset = i * chunk_bytes;
    TORCH_CHECK(offset < total_bytes,
                "host chunk map offset exceeds total_bytes");
    void *dev = nullptr;
    void *host = host_base + offset;
    TORCH_CHECK(
        cudaHostGetDevicePointer(&dev, host, 0) == cudaSuccess &&
            dev != nullptr,
        "cudaHostGetDevicePointer failed while building host chunk map at "
        "offset ",
        offset);
    host_table[static_cast<size_t>(i)] = static_cast<char *>(dev);
  }

  char **dev_table = nullptr;
  TORCH_CHECK(cudaMalloc(reinterpret_cast<void **>(&dev_table),
                         sizeof(char *) * static_cast<size_t>(num_chunks)) ==
                  cudaSuccess,
              "cudaMalloc failed for host chunk device table");
  TORCH_CHECK(cudaMemcpy(dev_table, host_table.data(),
                         sizeof(char *) * static_cast<size_t>(num_chunks),
                         cudaMemcpyHostToDevice) == cudaSuccess,
              "cudaMemcpy failed for host chunk device table");
  return dev_table;
}

HostBufferChunkMap make_published_view(HostBufferChunkMapOwner &owner,
                                       int device,
                                       const std::shared_ptr<DeviceChunkTable> &table) {
  HostBufferChunkMap view{};
  view.host_base = owner.host_base;
  view.total_bytes = owner.total_bytes;
  view.chunk_bytes = owner.chunk_bytes;
  view.num_chunks = owner.num_chunks;
  view.device_chunk_bases = table->table;
  view.device = device;
  return view;
}

std::shared_ptr<DeviceChunkTable>
publish_for_device(HostBufferChunkMapOwner &owner, int device) {
  auto it = owner.device_tables.find(device);
  if (it == owner.device_tables.end()) {
    int prev_device = 0;
    TORCH_CHECK(cudaGetDevice(&prev_device) == cudaSuccess,
                "cudaGetDevice failed for host chunk map");
    if (prev_device != device) {
      TORCH_CHECK(cudaSetDevice(device) == cudaSuccess,
                  "cudaSetDevice failed for host chunk map");
    }
    char **table = nullptr;
    try {
      table = build_device_table(owner.host_base, owner.chunk_bytes,
                                owner.num_chunks, owner.total_bytes);
    } catch (...) {
      if (prev_device != device) {
        cudaSetDevice(prev_device);
      }
      throw;
    }
    if (prev_device != device) {
      TORCH_CHECK(cudaSetDevice(prev_device) == cudaSuccess,
                  "cudaSetDevice restore failed for host chunk map");
    }
    auto holder = std::make_shared<DeviceChunkTable>(device, table);
    it = owner.device_tables.emplace(device, std::move(holder)).first;
  }
  return it->second;
}

using HeldTables = std::vector<std::pair<int, std::shared_ptr<DeviceChunkTable>>>;

// Detach an owner's device tables without freeing them, so the caller can drop
// g_mu before synchronizing.
HeldTables take_device_tables(HostBufferChunkMapOwner &owner) {
  HeldTables held;
  held.reserve(owner.device_tables.size());
  for (auto &entry : owner.device_tables) {
    held.emplace_back(entry.first, std::move(entry.second));
  }
  owner.device_tables.clear();
  return held;
}

// Classic kernels may still be dereferencing these tables, so drain every owning
// device before the shared_ptrs drop and cudaFree runs. Call without g_mu held.
void sync_and_release(HeldTables &held) {
  if (held.empty()) {
    return;
  }
  int prev_device = 0;
  const bool have_prev = cudaGetDevice(&prev_device) == cudaSuccess;
  for (auto &entry : held) {
    if (cudaSetDevice(entry.first) != cudaSuccess) {
      continue;
    }
    cudaDeviceSynchronize();
  }
  if (have_prev) {
    cudaSetDevice(prev_device);
  }
  held.clear();
}

HostBufferChunkMapOwner *find_owner_unlocked(const char *ptr) {
  // Fast path: exact host_base key (common when cpu_ptr is the buffer base).
  const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
  auto exact = g_maps.find(key);
  if (exact != g_maps.end()) {
    return &exact->second;
  }
  // Multi-group views pass base + group byte offset; fall back to range scan.
  for (auto &entry : g_maps) {
    auto &owner = entry.second;
    if (ptr >= owner.host_base &&
        ptr < owner.host_base + owner.total_bytes) {
      return &owner;
    }
  }
  return nullptr;
}

} // namespace

void register_host_buffer_chunks(void *host_base, int64_t total_bytes,
                                 int64_t chunk_bytes) {
  if (host_base == nullptr || total_bytes <= 0) {
    return;
  }
  if (chunk_bytes <= 0) {
    chunk_bytes = total_bytes;
  }
  const int64_t num_chunks =
      (total_bytes + chunk_bytes - 1) / chunk_bytes;
  TORCH_CHECK(num_chunks > 0, "host chunk map num_chunks must be positive");

  // Re-registering the same base replaces its tables; empty on first register,
  // so the common path never pays the synchronize below.
  HeldTables stale;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    const uintptr_t key = reinterpret_cast<uintptr_t>(host_base);
    auto &owner = g_maps[key];
    stale = take_device_tables(owner);
    owner.host_base = static_cast<char *>(host_base);
    owner.total_bytes = total_bytes;
    owner.chunk_bytes = chunk_bytes;
    owner.num_chunks = num_chunks;
    g_generation.fetch_add(1, std::memory_order_relaxed);
    g_map_count.store(g_maps.size(), std::memory_order_release);

    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      publish_for_device(owner, device);
    }
  }
  sync_and_release(stale);
}

void unregister_host_buffer_chunks(void *host_base) {
  if (host_base == nullptr) {
    return;
  }

  HeldTables held_tables;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    const uintptr_t key = reinterpret_cast<uintptr_t>(host_base);
    auto it = g_maps.find(key);
    if (it == g_maps.end()) {
      return;
    }
    held_tables = take_device_tables(it->second);
    g_maps.erase(it);
    g_generation.fetch_add(1, std::memory_order_relaxed);
    g_map_count.store(g_maps.size(), std::memory_order_release);
  }
  sync_and_release(held_tables);
}

HostBufferChunkMap lookup_host_buffer_chunk_map(const void *host_ptr) {
  HostBufferChunkMap result{};
  if (host_ptr == nullptr ||
      g_map_count.load(std::memory_order_acquire) == 0) {
    return result;
  }

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return result;
  }

  const char *ptr = static_cast<const char *>(host_ptr);
  const uint64_t gen = g_generation.load(std::memory_order_relaxed);
  auto &cache = tls_lookup_cache;
  if (cache.generation == gen && cache.device == device &&
      cache.host_base != nullptr && ptr >= cache.host_base &&
      ptr < cache.host_base + cache.total_bytes &&
      cache.map.device_chunk_bases != nullptr) {
    return cache.map;
  }

  std::lock_guard<std::mutex> lock(g_mu);
  HostBufferChunkMapOwner *found = find_owner_unlocked(ptr);
  if (found == nullptr) {
    cache = LookupTlsCache{};
    return result;
  }
  auto table = publish_for_device(*found, device);
  result = make_published_view(*found, device, table);

  cache.generation = g_generation.load(std::memory_order_relaxed);
  cache.device = device;
  cache.host_base = found->host_base;
  cache.total_bytes = found->total_bytes;
  cache.map = result;
  return result;
}

} // namespace flexkv
