"""Exercise SM address resolution with distinct CUDA device views on a CPU."""
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_registered_sm_pointers(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    (tmp_path / "cuda_runtime.h").write_text(r'''
#pragma once
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <thread>
#include <utility>
#define __host__
#define __device__
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaDevAttrCanUseHostPointerForRegisteredMem = 42;
thread_local int device = 0, last_error = cudaSuccess;
std::atomic<int> attributes{0}, queries{0}, tables{0};
bool fail_attribute = false, fail_table = false;
std::map<void *, void *> addresses[3];
int cudaGetLastError() { return std::exchange(last_error, cudaSuccess); }
int cudaGetDevice(int *d) { *d = device; return 0; }
int cudaDeviceGetAttribute(int *value, int attr, int d) {
  assert(attr == cudaDevAttrCanUseHostPointerForRegisteredMem && d == device);
  ++attributes;
  *value = d == 0;
  return fail_attribute ? (last_error = 1) : 0;
}
int cudaHostGetDevicePointer(void **out, void *ptr, unsigned flags) {
  assert(!flags);
  ++queries;
  auto found = addresses[device].find(ptr);
  if (found == addresses[device].end()) return last_error = 1;
  *out = found->second;
  return 0;
}
const char *cudaGetErrorString(int) { return "missing mapping"; }
int cudaMallocHost(void **ptr, size_t size) {
  if (fail_table) return last_error = 1;
  *ptr = std::malloc(size);
  ++tables;
  return 0;
}
int cudaFreeHost(void *ptr) { std::free(ptr); --tables; return 0; }
''')
    source = tmp_path / "test.cpp"
    source.write_text(r'''
#include "sm_host_mapping.cuh"
using namespace flexkv;
int main() {
  alignas(16) int64_t host[10], first[20], second[20], pinned[4];
  auto base = reinterpret_cast<uintptr_t>(host);
  register_host_region(base, sizeof(host), 32);
  auto resolve = [&] { return resolve_sm_host_pointers(host + 3, host + 7, host + 2); };
  auto native = resolve();
  assert(!native.chunked() && native.cpu_ptr.direct == host + 2);
  assert(native.gpu_block_ids.direct == host + 3 && native.cpu_block_ids.direct == host + 7);
  assert(resolve().cpu_ptr.direct == host + 2 && attributes == 1);
  assert(queries == 0 && tables == 0);
  assert(host_registrations().at(base).sm_mappings.empty());

  // A failed capability query must not reuse the previous device's result.
  device = 1;
  fail_attribute = true;
  try { resolve(); assert(false); } catch (const std::runtime_error &) {}
  assert(queries == 0 && tables == 0);
  fail_attribute = false;
  addresses[1] = {{host, first}, {host + 4, first + 8}};
  // An incomplete table must not survive a failed lookup.
  try { resolve(); assert(false); } catch (const std::runtime_error &) {}
  assert(attributes == 3 && queries == 3 && tables == 0);
  addresses[1][host + 8] = first + 16;
  fail_table = true;
  try { resolve(); assert(false); } catch (const std::runtime_error &) {}
  assert(tables == 0);
  fail_table = false;

  // Concurrent retries should build exactly one complete mapping.
  int calls = queries;
  std::vector<std::thread> workers;
  std::atomic<int> ready{0};
  for (int i = 0; i < 8; ++i) {
    workers.emplace_back([&] {
      device = 1;
      ++ready;
      while (ready < 8) std::this_thread::yield();
      assert(resolve().cpu_ptr.at(7) == first + 17);
    });
  }
  for (auto &worker : workers) worker.join();
  assert(queries == calls + 3);
  auto split = resolve();
  assert(split.chunked() && tables == 1);
  assert(split.gpu_block_ids.at(0) == first + 3 && split.gpu_block_ids.at(1) == first + 8);
  assert(split.cpu_block_ids.at(0) == first + 11 && split.cpu_block_ids.at(1) == first + 16);
  assert(split.cpu_ptr.aligned_for_float4() && !split.gpu_block_ids.aligned_for_float4());
  assert(split.cpu_ptr.contiguous_words(0, 6) == 2);
  assert(split.cpu_ptr.contiguous_words(2, 3) == 3);
  assert(split.cpu_ptr.at(7) == first + 17);
  calls = queries;
  assert(resolve().cpu_ptr.at(2) == first + 8 && queries == calls);

  // Another device maps these same chunks contiguously.
  device = 2;
  // Retry a failed lookup on the same thread, as in the direct binding.
  try { resolve(); assert(false); } catch (const std::runtime_error &) {}
  addresses[2] = {{host, second}, {host + 4, second + 4}, {host + 8, second + 8}};
  auto linear = resolve_sm_host_pointers(pinned, pinned + 1, host + 2);
  assert(cudaGetLastError() == cudaSuccess);
  assert(!linear.chunked() && linear.cpu_ptr.direct == second + 2);
  assert(linear.cpu_ptr.contiguous_words(0, 8) == 8 && linear.cpu_ptr.at(7) == second + 9);
  assert(linear.gpu_block_ids.direct == pinned && linear.cpu_block_ids.direct == pinned + 1);
  assert(tables == 1);
  device = 0;
  last_error = 2;  // Successful mapping must preserve unrelated errors.
  assert(resolve().cpu_ptr.direct == host + 2);
  assert(cudaGetLastError() == 2);
  device = 1;
  assert(resolve().cpu_ptr.at(2) == first + 8);

  // Block IDs and the KV pool can have independent registrations.
  auto ids = reinterpret_cast<uintptr_t>(pinned);
  register_host_region(ids, sizeof(pinned), 0);
  addresses[1][pinned] = second;
  auto mixed = resolve_sm_host_pointers(pinned, pinned + 1, host + 2);
  assert(mixed.chunked() && mixed.cpu_ptr.at(2) == first + 8);
  assert(mixed.gpu_block_ids.at(0) == second && mixed.cpu_block_ids.at(0) == second + 1);
  unregister_host_region(ids);
  assert(tables == 1);
  unregister_host_region(base);
  assert(tables == 0 && resolve().cpu_ptr.direct == host + 2);

  // A later chunk can be only 8-byte aligned even for an aligned view.
  register_host_region(base, sizeof(host), 32);
  addresses[1][host + 4] = first + 9;
  auto shifted = resolve();
  assert(shifted.cpu_ptr.at(2) == first + 9 && !shifted.cpu_ptr.aligned_for_float4());
  unregister_host_region(base);

  register_host_region(base, sizeof(host), 0);
  addresses[1][host] = second;
  auto reused = resolve();
  assert(!reused.chunked() && reused.cpu_ptr.direct == second + 2);
  assert(reused.cpu_ptr.aligned_for_float4() && !reused.cpu_block_ids.aligned_for_float4());
  assert(reused.gpu_block_ids.direct == second + 3 && reused.cpu_block_ids.direct == second + 7);
  unregister_host_region(base);
  assert(tables == 0);
}
''')
    binary = tmp_path / "test"
    root = Path(__file__).resolve().parents[1]
    subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(tmp_path),
                    "-I", str(root / "csrc"), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=20)
