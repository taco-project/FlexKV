/*
 * SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <chrono>
#include <type_traits>

#include "ce_trace.h"
#include "ce_transfer.h"
#include "logging.h"
#include "monitoring/metrics_manager.h"
#include "sm_host_mapping.cuh"
#include "transfer.cuh"

namespace flexkv {

constexpr int kTransferBlockSize = 1024;
constexpr int kFloat4AlignBytes = 16;

static bool use_float4_kernel_path(int64_t chunk_size_in_bytes,
                                   int64_t gpu_startoff_inside_chunks,
                                   int64_t cpu_startoff_inside_chunks) {
  return (chunk_size_in_bytes % kFloat4AlignBytes == 0) &&
         (gpu_startoff_inside_chunks % kFloat4AlignBytes == 0) &&
         (cpu_startoff_inside_chunks % kFloat4AlignBytes == 0);
}

__device__ inline int block_id_at(const int64_t *ids, int pos) {
  return ids[pos];
}

__device__ inline int block_id_at(const SMHostPointer &ids, int pos) {
  return *ids.at(pos);
}

// Direct mappings use only raw pointers in the kernel. Both overloads take
// offsets and lengths in int64_t words, including for vectorized copies.
template <typename T>
__device__ __forceinline__ void
copy_kv_row(int64_t *cpu_ptr, int64_t cpu_offset, int64_t *gpu_ptr,
            int64_t words, bool is_host_to_device) {
  T *cpu = reinterpret_cast<T *>(cpu_ptr + cpu_offset);
  T *gpu = reinterpret_cast<T *>(gpu_ptr);
  T *src = is_host_to_device ? cpu : gpu;
  T *dst = is_host_to_device ? gpu : cpu;
  const int64_t count = words / (sizeof(T) / sizeof(int64_t));
  for (int64_t idx = threadIdx.x % 32; idx < count; idx += 32) {
    T element;
    if constexpr (std::is_same_v<T, float4>) {
      asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3},[%4];"
                   : "=f"(element.x), "=f"(element.y), "=f"(element.z),
                     "=f"(element.w)
                   : "l"(&src[idx])
                   : "memory");
      asm volatile("st.global.cg.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(&dst[idx]),
                   "f"(element.x), "f"(element.y), "f"(element.z),
                   "f"(element.w)
                   : "memory");
    } else {
      asm volatile("ld.global.nc.u64 %0, [%1];"
                   : "=l"(element)
                   : "l"(&src[idx])
                   : "memory");
      asm volatile("st.global.cg.u64 [%0], %1;" ::"l"(&dst[idx]), "l"(element)
                   : "memory");
    }
  }
}

template <typename T>
__device__ __forceinline__ void
copy_kv_row(const SMHostPointer &cpu_ptr, int64_t cpu_offset, int64_t *gpu_ptr,
            int64_t words, bool is_host_to_device) {
  // Resolve each contiguous span once per warp iteration, outside the lane
  // loop. A KV row can straddle multiple independent registrations.
  while (words > 0) {
    const int64_t span = cpu_ptr.contiguous_words(cpu_offset, words);
    copy_kv_row<T>(cpu_ptr.at(cpu_offset), 0, gpu_ptr, span, is_host_to_device);
    cpu_offset += span;
    gpu_ptr += span;
    words -= span;
  }
}

// 8-byte copies also handle per-TP shard offsets that are not 16-aligned.
template <BackendType Type, typename HostPtr>
__global__ void __launch_bounds__(kTransferBlockSize)
    transfer_kv_blocks_kernel_8b(
        int num_blocks, int start_layer_id, int num_layers,
        HostPtr gpu_block_ids, GTensorHandler gpu_handler,
        int64_t gpu_startoff_inside_chunks, HostPtr cpu_block_ids,
        HostPtr cpu_ptr, int64_t cpu_kv_stride, int64_t cpu_layer_stride,
        int64_t cpu_block_stride, int64_t cpu_startoff_inside_chunks,
        int64_t copy_size, int kv_dim, bool is_host_to_device) {
  int num_chunks = num_layers * kv_dim * num_blocks;

  int warp_id = threadIdx.x / 32;
  int warps_per_block = blockDim.x / 32;
  int total_warps = gridDim.x * warps_per_block;

  for (int chunk_idx = blockIdx.x * warps_per_block + warp_id;
       chunk_idx < num_chunks; chunk_idx += total_warps) {
    int layer_idx = start_layer_id + chunk_idx / (num_blocks * kv_dim);
    int kv_idx = (chunk_idx % (num_blocks * kv_dim)) / num_blocks;
    int block_pos = chunk_idx % num_blocks;
    int gpu_block_idx = block_id_at(gpu_block_ids, block_pos);
    int cpu_block_idx = block_id_at(cpu_block_ids, block_pos);

    int64_t cpu_offset = layer_idx * cpu_layer_stride + kv_idx * cpu_kv_stride +
                         cpu_block_idx * cpu_block_stride +
                         cpu_startoff_inside_chunks;

    int64_t *gpu_ptr =
        ptr_at<Type>(gpu_handler, layer_idx, kv_idx, gpu_block_idx);
    copy_kv_row<int64_t>(cpu_ptr, cpu_offset,
                         gpu_ptr + gpu_startoff_inside_chunks, copy_size,
                         is_host_to_device);
  }
}

// Templated CUDA kernel - backend type determined at compile time
template <BackendType Type, typename HostPtr>
__global__ void __launch_bounds__(kTransferBlockSize) transfer_kv_blocks_kernel(
    int num_blocks, int start_layer_id, int num_layers, HostPtr gpu_block_ids,
    GTensorHandler gpu_handler, int64_t gpu_startoff_inside_chunks,
    HostPtr cpu_block_ids, HostPtr cpu_ptr, int64_t cpu_kv_stride,
    int64_t cpu_layer_stride, int64_t cpu_block_stride,
    int64_t cpu_startoff_inside_chunks, int64_t copy_size, int kv_dim,
    bool is_host_to_device) {
  // Fold kv_dim into an inner loop so each warp iteration processes all KV
  // slots of one (layer, block). For non-MLA this halves the outer iteration
  // count, amortizing setup cost (division, block_ids fetch, layer_idx and
  // cpu_base compute) over 2x the useful work per warp step. For MLA
  // (kv_dim=1) it is equivalent to the original code.
  int num_chunks = num_layers * num_blocks;

  int warp_id = threadIdx.x / 32;
  int warps_per_block = blockDim.x / 32;
  int total_warps = gridDim.x * warps_per_block;

  for (int chunk_idx = blockIdx.x * warps_per_block + warp_id;
       chunk_idx < num_chunks; chunk_idx += total_warps) {
    int layer_idx = start_layer_id + chunk_idx / num_blocks;
    int block_pos = chunk_idx % num_blocks;
    int gpu_block_idx = block_id_at(gpu_block_ids, block_pos);
    int cpu_block_idx = block_id_at(cpu_block_ids, block_pos);

    int64_t cpu_base = layer_idx * cpu_layer_stride +
                       cpu_block_idx * cpu_block_stride +
                       cpu_startoff_inside_chunks;

#pragma unroll
    for (int kv_idx = 0; kv_idx < kv_dim; kv_idx++) {
      int64_t *gpu_ptr =
          ptr_at<Type>(gpu_handler, layer_idx, kv_idx, gpu_block_idx);
      copy_kv_row<float4>(cpu_ptr, cpu_base + kv_idx * cpu_kv_stride,
                          gpu_ptr + gpu_startoff_inside_chunks, copy_size,
                          is_host_to_device);
    }
  }
}

// ============================================================================
// Main host function
// ============================================================================

template <BackendType Type>
void transfer_kv_blocks(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_tensor_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, void *cpu_ptr, int64_t cpu_kv_stride_in_bytes,
    int64_t cpu_layer_stride_in_bytes, int64_t cpu_block_stride_in_bytes,
    int64_t cpu_startoff_inside_chunks, int64_t chunk_size_in_bytes,
    cudaStream_t stream, int transfer_num_cta, bool is_host_to_device,
    bool use_ce_transfer, int kv_dim,
    int64_t gpu_block_stride_in_bytes, bool sync,
    const CETransferConfig &ce_config, bool enable_trace) {

  int64_t *cpu_ptr_int64 = reinterpret_cast<int64_t *>(cpu_ptr);
  int64_t cpu_kv_stride_int64 = cpu_kv_stride_in_bytes / sizeof(int64_t);
  int64_t cpu_block_stride_int64 = cpu_block_stride_in_bytes / sizeof(int64_t);
  int64_t cpu_layer_stride_int64 = cpu_layer_stride_in_bytes / sizeof(int64_t);
  int64_t cpu_startoff_inside_chunks_int64 =
      cpu_startoff_inside_chunks / sizeof(int64_t);
  int64_t gpu_startoff_inside_chunks_int64 =
      gpu_startoff_inside_chunks / sizeof(int64_t);
  int64_t chunk_size_in_int64 = chunk_size_in_bytes / sizeof(int64_t);

  // Capture after rank-sharing/region geometry has been resolved. This one
  // hook also covers direct bindings and legacy TP thread groups.
  const bool trace_on = ce_trace_enabled();
  auto record = [&](CEPath path, const CEAnalysis *analysis) {
    if (!trace_on)
      return;
    int device = -1;
    (void)cudaGetDevice(&device);
    ce_trace_log(static_cast<int>(Type), gpu_tensor_handler, num_blocks,
                 start_layer_id, num_layers, kv_dim, chunk_size_in_bytes,
                 gpu_block_stride_in_bytes, cpu_kv_stride_in_bytes,
                 cpu_layer_stride_in_bytes, cpu_block_stride_in_bytes,
                 gpu_startoff_inside_chunks, cpu_startoff_inside_chunks,
                 transfer_num_cta, is_host_to_device, use_ce_transfer, path,
                 ce_config, analysis, gpu_block_ids, cpu_block_ids, device);
  };

  // CE transfer mode
  if (use_ce_transfer) {
    // Analyze block-id contiguity
    CEAnalysis analysis = analyze_ce_transfer(
        gpu_block_ids, cpu_block_ids, num_blocks,
        cpu_block_stride_in_bytes, chunk_size_in_bytes,
        gpu_block_stride_in_bytes);

    // path_opt_enabled off → PER_BLOCK; else choose_path() picks a strategy.
    if (!ce_config.path_opt_enabled) {
      record(CEPath::PER_BLOCK, &analysis);
      ce_transfer_per_block<Type>(
          num_blocks, start_layer_id, num_layers, kv_dim,
          gpu_block_ids, gpu_tensor_handler,
          gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
          cpu_kv_stride_int64, cpu_layer_stride_int64,
          cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
          chunk_size_in_bytes, stream, is_host_to_device);
    } else {
      // force_path: benchmark only
      CEPath path;
      if (ce_config.force_path >= 0) {
        TORCH_CHECK(ce_config.force_path <= 4,
                    "force_path out of range [0,4]: ", ce_config.force_path);
        path = static_cast<CEPath>(ce_config.force_path);
      } else {
        // is_full_block: all layers*kv_dim in one call (rank0_only).
        // layer_parallel → !full_block; routes bfirst+rank-shared D2H to S_SCT.
        bool is_full_block = ((int64_t)num_layers * kv_dim * chunk_size_in_bytes
                              == cpu_block_stride_in_bytes);
        path = choose_path(analysis, ce_config, chunk_size_in_bytes,
                           is_host_to_device, is_full_block);
      }

      record(path, &analysis);
      switch (path) {
        case CEPath::CONTIG_DIRECT:
          ce_transfer_contig_direct<Type>(
              num_blocks, start_layer_id, num_layers, kv_dim,
              gpu_block_ids, gpu_tensor_handler,
              gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
              cpu_kv_stride_int64, cpu_layer_stride_int64,
              cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
              chunk_size_in_bytes, stream, is_host_to_device);
          break;
        case CEPath::SEGMENT_DIRECT:
          ce_transfer_segment_direct<Type>(
              num_blocks, start_layer_id, num_layers, kv_dim,
              gpu_block_ids, gpu_tensor_handler,
              gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
              cpu_kv_stride_int64, cpu_layer_stride_int64,
              cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
              chunk_size_in_bytes, stream, is_host_to_device, analysis,
              ce_config);
          break;
        case CEPath::SEGMENT_SCATTER:
          ce_transfer_segment_scatter<Type>(
              num_blocks, start_layer_id, num_layers, kv_dim,
              gpu_block_ids, gpu_tensor_handler,
              gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
              cpu_kv_stride_int64, cpu_layer_stride_int64,
              cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
              chunk_size_in_bytes, stream, is_host_to_device, analysis,
              ce_config);
          break;
        case CEPath::GATHER_SCATTER:
          ce_transfer_gather_scatter<Type>(
              num_blocks, start_layer_id, num_layers, kv_dim,
              gpu_block_ids, gpu_tensor_handler,
              gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
              cpu_kv_stride_int64, cpu_layer_stride_int64,
              cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
              chunk_size_in_bytes, stream, is_host_to_device, analysis,
              ce_config);
          break;
        case CEPath::GATHER_DIRECT:
          ce_transfer_gather_direct<Type>(
              num_blocks, start_layer_id, num_layers, kv_dim,
              gpu_block_ids, gpu_tensor_handler,
              gpu_startoff_inside_chunks_int64, cpu_block_ids, cpu_ptr_int64,
              cpu_kv_stride_int64, cpu_layer_stride_int64,
              cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
              chunk_size_in_bytes, stream, is_host_to_device, analysis,
              ce_config);
          break;
      }
    }  // end else (path_opt_enabled)
  } else {
    const auto host =
        resolve_sm_host_pointers(gpu_block_ids, cpu_block_ids, cpu_ptr_int64);
    record(CEPath::PER_BLOCK, nullptr);
    // Each row and each registration boundary must preserve vector alignment.
    const bool float4_path =
        host.cpu_ptr.aligned_for_float4() &&
        use_float4_kernel_path(chunk_size_in_bytes, gpu_startoff_inside_chunks,
                               cpu_startoff_inside_chunks) &&
        (cpu_kv_stride_int64 | cpu_layer_stride_int64 | cpu_block_stride_int64 |
         gpu_tensor_handler.gpu_kv_stride |
         gpu_tensor_handler.gpu_layer_stride |
         gpu_tensor_handler.gpu_block_stride) %
                2 ==
            0;
    dim3 blockDim(kTransferBlockSize);
    dim3 gridDim(transfer_num_cta);
    auto launch = [&](auto gpu_ids, auto cpu_ids, auto pool) {
      if (float4_path) {
        transfer_kv_blocks_kernel<Type><<<gridDim, blockDim, 0, stream>>>(
            num_blocks, start_layer_id, num_layers, gpu_ids, gpu_tensor_handler,
            gpu_startoff_inside_chunks_int64, cpu_ids, pool,
            cpu_kv_stride_int64, cpu_layer_stride_int64, cpu_block_stride_int64,
            cpu_startoff_inside_chunks_int64, chunk_size_in_int64, kv_dim,
            is_host_to_device);
      } else {
        transfer_kv_blocks_kernel_8b<Type><<<gridDim, blockDim, 0, stream>>>(
            num_blocks, start_layer_id, num_layers, gpu_ids, gpu_tensor_handler,
            gpu_startoff_inside_chunks_int64, cpu_ids, pool,
            cpu_kv_stride_int64, cpu_layer_stride_int64, cpu_block_stride_int64,
            cpu_startoff_inside_chunks_int64, chunk_size_in_int64, kv_dim,
            is_host_to_device);
      }
    };
    if (host.chunked()) {
      launch(host.gpu_block_ids, host.cpu_block_ids, host.cpu_ptr);
    } else {
      launch(host.gpu_block_ids.direct, host.cpu_block_ids.direct,
             host.cpu_ptr.direct);
    }
  }
  if (sync) {
    auto sync_t0 = std::chrono::steady_clock::now();
    cudaStreamSynchronize(stream);
    if (enable_trace) {
      auto sync_t1 = std::chrono::steady_clock::now();
      double sync_ms =
          std::chrono::duration<double, std::milli>(sync_t1 - sync_t0).count();
      FLEXKV_LOG_INFO(
          "[XFER] type=%s blocks=%d sync_ms=%.3f",
          is_host_to_device ? "H2D" : "D2H", num_blocks, sync_ms);
    }
  }
}

// Explicit template instantiations
template void transfer_kv_blocks<BackendType::VLLM>(
    int, int, int, int64_t *, GTensorHandler, int64_t, int64_t *, void *,
    int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t, int, bool, bool,
    int, int64_t, bool, const CETransferConfig &, bool);

template void transfer_kv_blocks<BackendType::TRTLLM>(
    int, int, int, int64_t *, GTensorHandler, int64_t, int64_t *, void *,
    int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t, int, bool, bool,
    int, int64_t, bool, const CETransferConfig &, bool);

template void transfer_kv_blocks<BackendType::SGLANG>(
    int, int, int, int64_t *, GTensorHandler, int64_t, int64_t *, void *,
    int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t, int, bool, bool,
    int, int64_t, bool, const CETransferConfig &, bool);

} // namespace flexkv
