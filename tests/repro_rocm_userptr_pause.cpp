// Standalone HIP / Linux USERPTR invalidation reproducer, no FlexKV or model.
// hipcc -O2 -std=c++17 repro_rocm_userptr_pause.cpp -o userptr_pause
// Run only on an idle owned GPU with adequate ordinary host memory:
//   ./userptr_pause 128 0 3    # whole registration, pool GiB / chunk MiB / rounds
//   ./userptr_pause 128 1024 3 # bounded registration; same single-page trigger
// CAP_SYS_NICE is needed for MPOL_MF_MOVE_ALL on the shared mapping.
// A failed page migration may still invalidate USERPTR: report both outcomes.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP(call) do { auto error = (call); if (error != hipSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error)); \
  throw std::runtime_error("HIP call failed"); } } while (0)

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
__global__ void fill(uint32_t *p, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) p[i] = uint32_t(i) ^ 0x5a3c96e1;
}
__global__ void copy_words(const uint32_t *src, uint32_t *dst, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) dst[i] = src[i];
}

int main(int argc, char **argv) {
  const size_t gib = size_t(1) << 30, mib = size_t(1) << 20;
  const size_t total = (argc > 1 ? std::stoull(argv[1]) : 128) * gib;
  const size_t requested = (argc > 2 ? std::stoull(argv[2]) : 0) * mib;
  const int rounds = argc > 3 ? std::stoi(argv[3]) : 3;
  const size_t chunk = requested ? requested : total;
  const size_t payload = 8 * mib;
  if (!total || !chunk || chunk < payload || rounds < 1) return 2;
  const size_t offset = (total / 2 / payload) * payload;
  if (offset + payload > total) return 2;
  int fd = int(syscall(SYS_memfd_create, "userptr-pause-owned", 1));
  if (fd < 0 || ftruncate(fd, total)) { std::perror("memfd"); return 2; }
  auto *host = static_cast<char *>(mmap(nullptr, total, PROT_READ|PROT_WRITE,
                                      MAP_SHARED, fd, 0));
  close(fd);
  if (host == MAP_FAILED) { std::perror("mmap"); return 2; }
  std::vector<void *> registrations;
  uint32_t *device = nullptr;
  hipStream_t stream = nullptr;
  int exit_code = 0;
  try {
    HIP(hipSetDevice(0));
    auto start = Clock::now();
    for (size_t at = 0; at < total; at += chunk) {
      HIP(hipHostRegister(host + at, std::min(chunk, total-at),
                         hipHostRegisterPortable | hipHostRegisterMapped));
      registrations.push_back(host + at);
    }
    std::printf("{\"registration_s\":%.9f,\"pool_bytes\":%zu,\"chunk_bytes\":%zu,\"registrations\":%zu}\n",
                seconds(start), total, chunk, registrations.size());
    HIP(hipMalloc(&device, payload));
    HIP(hipStreamCreate(&stream));
    auto *cpu = reinterpret_cast<uint32_t *>(host + offset);
    void *mapped = nullptr;
    HIP(hipHostGetDevicePointer(&mapped, cpu, 0));
    auto *gpu_host = static_cast<uint32_t *>(mapped);
    fill<<<64,256,0,stream>>>(device, payload/sizeof(uint32_t));
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(stream));
    for (int round = -1; round < rounds; ++round) {
      long rc = 0;
      int from = -1, target = -1, status = -999;
      double migration_s = 0;
      if (round >= 0) {
        // Establish our PTE and attempt to move one owned 4 KiB page.
        volatile uint32_t byte = cpu[0]; (void)byte;
        void *page = cpu;
        rc = syscall(SYS_move_pages, 0, 1UL, &page, nullptr, &status, 0);
        if (rc || (status != 0 && status != 1))
          throw std::runtime_error("move_pages query failed; requires NUMA nodes 0/1");
        from = status; target = 1-from;
        start = Clock::now();
        rc = syscall(SYS_move_pages, 0, 1UL, &page, &target, &status, 4);
        migration_s = seconds(start);
        if (rc < 0) { std::perror("move_pages"); throw std::runtime_error("migration syscall failed"); }
      }
      start = Clock::now();
      copy_words<<<64,256,0,stream>>>(device, gpu_host, payload/sizeof(uint32_t));
      HIP(hipGetLastError());
      HIP(hipStreamSynchronize(stream));
      double elapsed = seconds(start);
      for (size_t i = 0; i < payload/sizeof(uint32_t); ++i)
        if (cpu[i] != (uint32_t(i) ^ 0x5a3c96e1))
          throw std::runtime_error("D2H byte verification failed");
      std::printf("{\"round\":%d,\"migration_rc\":%ld,\"from\":%d,\"target\":%d,\"status\":%d,\"migration_s\":%.9f,\"d2h_s\":%.9f,\"verified\":true}\n",
                  round, rc, from, target, status, migration_s, elapsed);
      std::fflush(stdout);
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what()); exit_code = 1;
  }
  auto cleanup = [&](hipError_t error) {
    if (error != hipSuccess) {
      std::fprintf(stderr, "cleanup: %s\n", hipGetErrorString(error));
      exit_code = 1;
    }
  };
  if (stream) cleanup(hipStreamDestroy(stream));
  if (device) cleanup(hipFree(device));
  for (auto ptr : registrations) cleanup(hipHostUnregister(ptr));
  munmap(host, total);
  return exit_code;
}
