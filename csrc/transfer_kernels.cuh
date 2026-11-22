/*
 * SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Classic KV-block transfer kernels shared by CUDA (transfer.cu) and ROCm
 * (ce_transfer_dispatch.cu) for use_ce_transfer=false.
 *
 * CUDA builds use PTX ld.global.nc / st.global.cg so D2H can write pinned host
 * memory. ROCm builds use __builtin_nontemporal_load/store for the same intent.
 * Loop structure, CTA shape (transfer_num_cta x 1024), and float4 vs 8b
 * selection match the historical CUDA classic path.
 */
#pragma once

#include "gtensor_handler.cuh"
#include "rocm_utils.h"

namespace flexkv {

#define FLEXKV_FLOAT4_PTR(ptr) reinterpret_cast<float4 *>(ptr)

constexpr int kClassicFloat4AlignBytes = 16;

#if defined(FLEXKV_USE_ROCM)
using ClassicCopyVec = uint32_t __attribute__((ext_vector_type(4)));
#endif

inline bool use_float4_kernel_path(int64_t chunk_size_in_bytes,
                                   int64_t gpu_startoff_inside_chunks,
                                   int64_t cpu_startoff_inside_chunks) {
  return (chunk_size_in_bytes % kClassicFloat4AlignBytes == 0) &&
         (gpu_startoff_inside_chunks % kClassicFloat4AlignBytes == 0) &&
         (cpu_startoff_inside_chunks % kClassicFloat4AlignBytes == 0);
}

// ---- Device load/store with host-pinned-safe semantics ----

__device__ __forceinline__ int64_t classic_load_u64(const int64_t *addr) {
#if defined(FLEXKV_USE_ROCM)
  return __builtin_nontemporal_load(addr);
#else
  int64_t element;
  asm volatile("ld.global.nc.u64 %0, [%1];"
               : "=l"(element)
               : "l"(addr)
               : "memory");
  return element;
#endif
}

__device__ __forceinline__ void classic_store_u64(int64_t *addr, int64_t value) {
#if defined(FLEXKV_USE_ROCM)
  __builtin_nontemporal_store(value, addr);
#else
  asm volatile("st.global.cg.u64 [%0], %1;" ::"l"(addr), "l"(value) : "memory");
#endif
}

__device__ __forceinline__ float4 classic_load_f4(const float4 *addr) {
#if defined(FLEXKV_USE_ROCM)
  float4 element;
  const float *p = reinterpret_cast<const float *>(addr);
  element.x = __builtin_nontemporal_load(p + 0);
  element.y = __builtin_nontemporal_load(p + 1);
  element.z = __builtin_nontemporal_load(p + 2);
  element.w = __builtin_nontemporal_load(p + 3);
  return element;
#else
  float4 element;
  asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3},[%4];"
               : "=f"(element.x), "=f"(element.y), "=f"(element.z),
                 "=f"(element.w)
               : "l"(addr)
               : "memory");
  return element;
#endif
}

__device__ __forceinline__ void classic_store_f4(float4 *addr, float4 value) {
#if defined(FLEXKV_USE_ROCM)
  float *p = reinterpret_cast<float *>(addr);
  __builtin_nontemporal_store(value.x, p + 0);
  __builtin_nontemporal_store(value.y, p + 1);
  __builtin_nontemporal_store(value.z, p + 2);
  __builtin_nontemporal_store(value.w, p + 3);
#else
  asm volatile("st.global.cg.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(addr),
               "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w)
               : "memory");
#endif
}

// Resolve classic CPU address. kChunked=true is a separate compile-time path for
// chunked hipHostRegister (no runtime null/≤0 branch on the hot path).
//
// Invariant when kChunked (enforced by cudaHostRegister(align_bytes=block_stride)):
// register chunks are a multiple of the CPU block stride, so each transfer lies
// in one register chunk and needs only a single base translation.
template <bool kChunked>
__device__ __forceinline__ int64_t *classic_cpu_ptr_at(
    int64_t *cpu_ptr, char *const *cpu_device_chunk_bases,
    int64_t cpu_reg_chunk_bytes, int64_t cpu_host_view_byte_offset,
    int64_t elem_offset) {
  if constexpr (kChunked) {
    const int64_t abs_byte =
        cpu_host_view_byte_offset +
        elem_offset * static_cast<int64_t>(sizeof(int64_t));
    const int64_t chunk_idx = abs_byte / cpu_reg_chunk_bytes;
    const int64_t within = abs_byte - chunk_idx * cpu_reg_chunk_bytes;
    return reinterpret_cast<int64_t *>(cpu_device_chunk_bases[chunk_idx] +
                                      within);
  } else {
    return cpu_ptr + elem_offset;
  }
}

// 8-byte (int64) copy path for rank-shared D2H where per-TP shard offsets are
// 8-aligned but not 16-aligned (e.g. DSv4 bytes_per_page_padded=37440, TP=8).
template <BackendType Type, bool kChunked>
__global__ void transfer_kv_blocks_kernel_8b(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, int64_t *cpu_ptr, int64_t cpu_kv_stride,
    int64_t cpu_layer_stride, int64_t cpu_block_stride,
    int64_t cpu_startoff_inside_chunks, int64_t copy_size, int kv_dim,
    bool is_host_to_device, char *const *cpu_device_chunk_bases,
    int64_t cpu_reg_chunk_bytes, int64_t cpu_host_view_byte_offset) {
  int num_chunks = num_layers * kv_dim * num_blocks;

  int warp_id = threadIdx.x / 32;
  int lane_id = threadIdx.x % 32;
  int warps_per_block = blockDim.x / 32;
  int total_warps = gridDim.x * warps_per_block;

  for (int chunk_idx = blockIdx.x * warps_per_block + warp_id;
       chunk_idx < num_chunks; chunk_idx += total_warps) {
    int layer_idx = start_layer_id + chunk_idx / (num_blocks * kv_dim);
    int kv_idx = (chunk_idx % (num_blocks * kv_dim)) / num_blocks;
    int gpu_block_idx = gpu_block_ids[chunk_idx % num_blocks];
    int cpu_block_idx = cpu_block_ids[chunk_idx % num_blocks];

    const int64_t cpu_elem_base =
        layer_idx * cpu_layer_stride + kv_idx * cpu_kv_stride +
        cpu_block_idx * cpu_block_stride + cpu_startoff_inside_chunks;

    int64_t *cpu_chunk_ptr = classic_cpu_ptr_at<kChunked>(
        cpu_ptr, cpu_device_chunk_bases, cpu_reg_chunk_bytes,
        cpu_host_view_byte_offset, cpu_elem_base);

    int64_t *gpu_ptr =
        ptr_at<Type>(gpu_handler, layer_idx, kv_idx, gpu_block_idx);
    int64_t *gpu_chunk_ptr =
        reinterpret_cast<int64_t *>(gpu_ptr) + gpu_startoff_inside_chunks;

    int64_t *src_chunk_ptr = is_host_to_device ? cpu_chunk_ptr : gpu_chunk_ptr;
    int64_t *dst_chunk_ptr = is_host_to_device ? gpu_chunk_ptr : cpu_chunk_ptr;

    for (int64_t idx = lane_id; idx < copy_size; idx += 32) {
      int64_t element = classic_load_u64(&src_chunk_ptr[idx]);
      classic_store_u64(&dst_chunk_ptr[idx], element);
    }
  }
}

// float4 (16B) classic path — backend type determined at compile time.
template <BackendType Type, bool kChunked>
__global__ void transfer_kv_blocks_kernel(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, int64_t *cpu_ptr, int64_t cpu_kv_stride,
    int64_t cpu_layer_stride, int64_t cpu_block_stride,
    int64_t cpu_startoff_inside_chunks, int64_t copy_size, int kv_dim,
    bool is_host_to_device, char *const *cpu_device_chunk_bases,
    int64_t cpu_reg_chunk_bytes, int64_t cpu_host_view_byte_offset) {
  // Fold kv_dim into an inner loop so each warp iteration processes all KV
  // slots of one (layer, block). For kv_dim=2 this halves the outer iteration
  // count, amortizing setup cost over 2x the useful work per warp step.
  int num_chunks = num_layers * num_blocks;
  int64_t copy_size_in_float4 = copy_size * sizeof(int64_t) / sizeof(float4);

  int warp_id = threadIdx.x / 32;
  int lane_id = threadIdx.x % 32;
  int warps_per_block = blockDim.x / 32;
  int total_warps = gridDim.x * warps_per_block;

  for (int chunk_idx = blockIdx.x * warps_per_block + warp_id;
       chunk_idx < num_chunks; chunk_idx += total_warps) {
    int layer_idx = start_layer_id + chunk_idx / num_blocks;
    int block_pos = chunk_idx % num_blocks;
    int gpu_block_idx = gpu_block_ids[block_pos];
    int cpu_block_idx = cpu_block_ids[block_pos];

    const int64_t cpu_elem_base = layer_idx * cpu_layer_stride +
                                  cpu_block_idx * cpu_block_stride +
                                  cpu_startoff_inside_chunks;

#pragma unroll
    for (int kv_idx = 0; kv_idx < kv_dim; kv_idx++) {
      const int64_t cpu_elem_kv = cpu_elem_base + kv_idx * cpu_kv_stride;

      int64_t *cpu_chunk_ptr = classic_cpu_ptr_at<kChunked>(
          cpu_ptr, cpu_device_chunk_bases, cpu_reg_chunk_bytes,
          cpu_host_view_byte_offset, cpu_elem_kv);

      int64_t *gpu_ptr =
          ptr_at<Type>(gpu_handler, layer_idx, kv_idx, gpu_block_idx);
      int64_t *gpu_chunk_ptr =
          reinterpret_cast<int64_t *>(gpu_ptr) + gpu_startoff_inside_chunks;

      int64_t *src_chunk_ptr =
          is_host_to_device ? cpu_chunk_ptr : gpu_chunk_ptr;
      int64_t *dst_chunk_ptr =
          is_host_to_device ? gpu_chunk_ptr : cpu_chunk_ptr;

#if defined(FLEXKV_USE_ROCM)
      // HIP host-pool views and GPU block strides can make a chunk unaligned,
      // even when the supplied transfer size and offsets are multiples of 16.
      const uintptr_t endpoints = reinterpret_cast<uintptr_t>(src_chunk_ptr) |
                                  reinterpret_cast<uintptr_t>(dst_chunk_ptr);
      if (endpoints % alignof(ClassicCopyVec) == 0) {
        const auto *src = reinterpret_cast<const ClassicCopyVec *>(src_chunk_ptr);
        auto *dst = reinterpret_cast<ClassicCopyVec *>(dst_chunk_ptr);
        for (int64_t idx = lane_id; idx < copy_size_in_float4; idx += 32) {
          const ClassicCopyVec value = __builtin_nontemporal_load(src + idx);
          __builtin_nontemporal_store(value, dst + idx);
        }
        continue;
      }
#endif
      for (int64_t idx = lane_id; idx < copy_size_in_float4; idx += 32) {
        float4 element =
            classic_load_f4(&FLEXKV_FLOAT4_PTR(src_chunk_ptr)[idx]);
        classic_store_f4(&FLEXKV_FLOAT4_PTR(dst_chunk_ptr)[idx], element);
      }
    }
  }
}

// Host launcher: CTA model matches CUDA classic (1024 threads x transfer_num_cta).
// gpu/cpu startoff arguments are in bytes (same as transfer_kv_blocks).
//
// On ROCm with chunked hipHostRegister, pass device_chunk_bases / reg_chunk_bytes
// / host_view_byte_offset to select the kChunked=true kernel specialization.
// Register chunks must be a multiple of cpu_block_stride (see host-side align).
template <BackendType Type, bool kChunked>
inline void launch_classic_transfer_kv_blocks_impl(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_tensor_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, int64_t *cpu_ptr_int64,
    int64_t cpu_kv_stride_int64, int64_t cpu_layer_stride_int64,
    int64_t cpu_block_stride_int64, int64_t cpu_startoff_inside_chunks,
    int64_t chunk_size_in_bytes, cudaStream_t stream, int transfer_num_cta,
    int kv_dim, bool is_host_to_device, char *const *cpu_device_chunk_bases,
    int64_t cpu_reg_chunk_bytes, int64_t cpu_host_view_byte_offset) {
  const int block_size = 1024;
  const int block_count = transfer_num_cta;
  const int64_t chunk_size_in_int64 =
      chunk_size_in_bytes / static_cast<int64_t>(sizeof(int64_t));
  const int64_t gpu_startoff_inside_chunks_int64 =
      gpu_startoff_inside_chunks / static_cast<int64_t>(sizeof(int64_t));
  const int64_t cpu_startoff_inside_chunks_int64 =
      cpu_startoff_inside_chunks / static_cast<int64_t>(sizeof(int64_t));

  dim3 blockDim(block_size);
  dim3 gridDim(block_count);

  // Choose the float4 (16B) vs int64 (8B) copy path based on alignment; the
  // 8b path handles rank-shared D2H where per-TP shard offsets are 8-aligned
  // but not 16-aligned (e.g. DSv4).
  const bool float4_path = use_float4_kernel_path(
      chunk_size_in_bytes, gpu_startoff_inside_chunks,
      cpu_startoff_inside_chunks);

  if (float4_path) {
    transfer_kv_blocks_kernel<Type, kChunked>
        <<<gridDim, blockDim, 0, stream>>>(
            num_blocks, start_layer_id, num_layers, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_int64, kv_dim, is_host_to_device,
            cpu_device_chunk_bases, cpu_reg_chunk_bytes,
            cpu_host_view_byte_offset);
  } else {
    transfer_kv_blocks_kernel_8b<Type, kChunked>
        <<<gridDim, blockDim, 0, stream>>>(
            num_blocks, start_layer_id, num_layers, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_int64, kv_dim, is_host_to_device,
            cpu_device_chunk_bases, cpu_reg_chunk_bytes,
            cpu_host_view_byte_offset);
  }
}

template <BackendType Type>
inline void launch_classic_transfer_kv_blocks(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_tensor_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, int64_t *cpu_ptr_int64,
    int64_t cpu_kv_stride_int64, int64_t cpu_layer_stride_int64,
    int64_t cpu_block_stride_int64, int64_t cpu_startoff_inside_chunks,
    int64_t chunk_size_in_bytes, cudaStream_t stream, int transfer_num_cta,
    int kv_dim, bool is_host_to_device,
    char *const *cpu_device_chunk_bases = nullptr,
    int64_t cpu_reg_chunk_bytes = 0,
    int64_t cpu_host_view_byte_offset = 0) {
  if (cpu_device_chunk_bases != nullptr && cpu_reg_chunk_bytes > 0) {
    launch_classic_transfer_kv_blocks_impl<Type, /*kChunked=*/true>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids,
        gpu_tensor_handler, gpu_startoff_inside_chunks, cpu_block_ids,
        cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
        cpu_block_stride_int64, cpu_startoff_inside_chunks, chunk_size_in_bytes,
        stream, transfer_num_cta, kv_dim, is_host_to_device,
        cpu_device_chunk_bases, cpu_reg_chunk_bytes, cpu_host_view_byte_offset);
  } else {
    launch_classic_transfer_kv_blocks_impl<Type, /*kChunked=*/false>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids,
        gpu_tensor_handler, gpu_startoff_inside_chunks, cpu_block_ids,
        cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
        cpu_block_stride_int64, cpu_startoff_inside_chunks, chunk_size_in_bytes,
        stream, transfer_num_cta, kv_dim, is_host_to_device,
        /*cpu_device_chunk_bases=*/nullptr, /*cpu_reg_chunk_bytes=*/0,
        /*cpu_host_view_byte_offset=*/0);
  }
}

} // namespace flexkv
