/*
 * SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "tp_transfer_thread_group.h"
#include "logging.h"
#include "transfer.cuh"
#ifdef FLEXKV_ENABLE_NVCOMP
#include "compression/ans/nvcomp_ans_tp.h"
#endif
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace flexkv {

TPTransferThreadGroup::TPTransferThreadGroup(
    int num_gpus, const std::vector<int64_t> &gpu_block_ptrs_flat,
    int num_tensors_per_gpu, int64_t cpu_blocks_ptr,
    int num_layers, const std::vector<int64_t> &gpu_kv_strides_in_bytes,
    const std::vector<int64_t> &gpu_block_strides_in_bytes,
    const std::vector<int64_t> &gpu_layer_strides_in_bytes,
    const std::vector<int64_t> &gpu_chunk_sizes_in_bytes,
    const std::vector<int64_t> &gpu_device_ids,
    bool enable_nvcomp, int nvcomp_batch_size, int nvcomp_data_type,
    CETransferConfig ce_config)
    : ce_config_(ce_config) {
  const c10::cuda::CUDAGuard restore_device_on_exit(c10::cuda::current_device());

  num_gpus_ = num_gpus;
  num_tensors_per_gpu_ = num_tensors_per_gpu;

  gpu_kv_strides_in_bytes_ = new int64_t[num_gpus];
  gpu_block_strides_in_bytes_ = new int64_t[num_gpus];
  gpu_layer_strides_in_bytes_ = new int64_t[num_gpus];
  gpu_chunk_sizes_in_bytes_ = new int64_t[num_gpus];
  for (int i = 0; i < num_gpus; i++) {
    gpu_kv_strides_in_bytes_[i] = gpu_kv_strides_in_bytes[i];
    gpu_block_strides_in_bytes_[i] = gpu_block_strides_in_bytes[i];
    gpu_layer_strides_in_bytes_[i] = gpu_layer_strides_in_bytes[i];
    gpu_chunk_sizes_in_bytes_[i] = gpu_chunk_sizes_in_bytes[i];
  }

  queues_.resize(num_gpus_);
  mtxs_ = std::vector<std::mutex>(num_gpus_);
  cvs_ = std::vector<std::condition_variable>(num_gpus_);

  cudaError_t malloc_err = cudaMallocHost(
      (void **)&gpu_blocks_, num_gpus_ * num_tensors_per_gpu_ * sizeof(void *));
  if (malloc_err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMallocHost failed: ") +
                             cudaGetErrorString(malloc_err));
  }
  for (size_t i = 0; i < gpu_block_ptrs_flat.size(); ++i) {
    gpu_blocks_[i] = reinterpret_cast<void *>(gpu_block_ptrs_flat[i]);
  }

  if (num_tensors_per_gpu_ == 1) {
    backend_type_ = BackendType::TRTLLM;
  } else if (num_tensors_per_gpu_ == num_layers) {
    backend_type_ = BackendType::VLLM;
  } else if (num_tensors_per_gpu_ == num_layers * 2) {
    backend_type_ = BackendType::SGLANG;
  } else {
    throw std::runtime_error("Unsupported GPU block type: " +
                             std::to_string(num_tensors_per_gpu_));
  }

  gpu_tensor_handlers_.reserve(num_gpus_);
  for (int i = 0; i < num_gpus_; i++) {
    int64_t **gpu_blocks_ptr =
        reinterpret_cast<int64_t **>(gpu_blocks_ + i * num_tensors_per_gpu_);
    gpu_tensor_handlers_.emplace_back(
        backend_type_, gpu_blocks_ptr, num_layers, gpu_kv_strides_in_bytes_[i],
        gpu_block_strides_in_bytes_[i], gpu_layer_strides_in_bytes_[i]);
  }

  cpu_blocks_ = reinterpret_cast<void *>(cpu_blocks_ptr);

  gpu_device_ids_.resize(num_gpus_);
  for (int i = 0; i < num_gpus_; ++i) {
    gpu_device_ids_[i] = static_cast<int>(gpu_device_ids[i]);
  }

  streams_.resize(num_gpus_);
  for (int i = 0; i < num_gpus_; i += 1) {
    cudaError_t err = cudaSetDevice(gpu_device_ids_[i]);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("cudaSetDevice failed: ") +
                               cudaGetErrorString(err));
    err = cudaStreamCreate(&streams_[i]);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("cudaStreamCreate failed: ") +
                               cudaGetErrorString(err));
  }
  // create the thread pool
  stop_pool_ = false;
  for (int i = 0; i < num_gpus_; ++i) {
    threads_.emplace_back([this, i]() {
      int device_id = gpu_device_ids_[i];
      cudaSetDevice(device_id); // only once

      while (true) {
        Task task;
        {
          std::unique_lock<std::mutex> lk(mtxs_[i]);
          cvs_[i].wait(lk, [&] { return stop_pool_ || !queues_[i].empty(); });
          if (stop_pool_ && queues_[i].empty())
            return;

          task = std::move(queues_[i].front());
          queues_[i].pop();
        }
        task(); //
      }
    });
  }

#ifdef FLEXKV_ENABLE_NVCOMP
  if (enable_nvcomp) {
    init_nvcomp(nvcomp_batch_size, nvcomp_data_type);
  }
#endif

}

void TPTransferThreadGroup::update_gpu_block_ptrs(
    const std::vector<int64_t> &gpu_block_ptrs_flat) {
  const size_t expected =
      static_cast<size_t>(num_gpus_) * num_tensors_per_gpu_;
  if (gpu_block_ptrs_flat.size() != expected) {
    throw std::invalid_argument("GPU pointer count does not match transfer group");
  }
  for (int i = 0; i < num_gpus_; ++i) {
    cudaError_t err = cudaSetDevice(gpu_device_ids_[i]);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaSetDevice failed: ") +
                               cudaGetErrorString(err));
    }
    err = cudaStreamSynchronize(streams_[i]);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaStreamSynchronize failed: ") +
                               cudaGetErrorString(err));
    }
  }
  for (size_t i = 0; i < expected; ++i) {
    gpu_blocks_[i] = reinterpret_cast<void *>(gpu_block_ptrs_flat[i]);
  }
}

TPTransferThreadGroup::~TPTransferThreadGroup() {
  const c10::cuda::CUDAGuard restore_device_on_exit(c10::cuda::current_device());

  stop_pool_ = true;
  for (auto &cv : cvs_)
    cv.notify_all();
  for (auto &t : threads_)
    if (t.joinable())
      t.join();

  cudaFreeHost(gpu_blocks_);

#ifdef FLEXKV_ENABLE_NVCOMP
  destroy_nvcomp_state();
#endif

  gpu_tensor_handlers_.clear();
  delete[] gpu_kv_strides_in_bytes_;
  delete[] gpu_block_strides_in_bytes_;
  delete[] gpu_layer_strides_in_bytes_;
  delete[] gpu_chunk_sizes_in_bytes_;
}

std::future<void> TPTransferThreadGroup::enqueue_for_gpu(int gpu_idx,
                                                         Task task) {
  auto pkg = std::make_shared<std::packaged_task<void()>>(std::move(task));
  auto fut = pkg->get_future();
  {
    std::lock_guard<std::mutex> lk(mtxs_[gpu_idx]);
    queues_[gpu_idx].emplace([pkg] { (*pkg)(); });
  }
  cvs_[gpu_idx].notify_one();
  return fut;
}

void TPTransferThreadGroup::tp_group_transfer(
    const torch::Tensor &gpu_block_id_tensor,
    const torch::Tensor &cpu_block_id_tensor,
    const int64_t cpu_kv_stride_in_bytes,
    const int64_t cpu_layer_stride_in_bytes,
    const int64_t cpu_block_stride_in_bytes,
    const int64_t cpu_tp_stride_in_bytes,     const int transfer_num_cta,
    const bool is_host_to_device, const bool use_ce_transfer,
    const int layer_id, const int layer_granularity, const int kv_dim,
    const int num_kv_heads,
    const std::string &kv_shared_across_ranks_mode,
    const int designated_rank) {

  // Each GPU owns one error slot, so worker threads never mutate the same
  // std::string concurrently. Futures are tagged with their GPU so every
  // submitted task can be drained before an aggregated error is raised.
  std::vector<std::string> gpu_errors(num_gpus_);
  std::vector<std::pair<int, std::future<void>>> futures;
  futures.reserve(num_gpus_);
  auto append_gpu_error = [&](int gpu, const std::string &message) {
    std::string &slot = gpu_errors[gpu];
    if (!slot.empty()) {
      slot += "; ";
    }
    slot += message;
  };
  auto enqueue_task = [&](int gpu, Task task) {
    try {
      auto future = enqueue_for_gpu(gpu, std::move(task));
      futures.emplace_back(gpu, std::move(future));
    } catch (const std::exception &e) {
      append_gpu_error(gpu, "enqueue failed: " + std::string(e.what()));
    } catch (...) {
      append_gpu_error(gpu, "enqueue failed: unknown exception");
    }
  };

  // Validate kv_shared_across_ranks_mode parameter (only meaningful for shared KV)
  std::string mode = kv_shared_across_ranks_mode;
  if (num_kv_heads == 1 && mode != "sharded" && mode != "all_write" && mode != "rank0_only"
      && mode != "layer_parallel" && mode != "rank_rotate" && mode != "layer_sharded") {
    FLEXKV_LOG_WARNING(
        "operation=transfer_config act=fallback status=degraded "
        "field=kv_shared_across_ranks_mode value=\"%s\" fallback=sharded",
        mode.c_str());
    mode = "sharded";
  }

  if (mode == "layer_sharded") {
    if (kv_dim != 1 || num_kv_heads != 1 || layer_id < 0 ||
        layer_granularity < 0 || layer_id + layer_granularity > num_tensors_per_gpu_) {
      throw std::runtime_error("layer_sharded requires per-layer single-head combined KV");
    }
    for (int layer = layer_id; layer < layer_id + layer_granularity; ++layer) {
      int owners = 0;
      for (int gpu = 0; gpu < num_gpus_; ++gpu) {
        owners += gpu_blocks_[gpu * num_tensors_per_gpu_ + layer] != nullptr;
      }
      if (owners != 1) {
        throw std::runtime_error("layer_sharded requires exactly one GPU owner per layer");
      }
    }
  }

  // In sharded D2H mode, chunk_size is divided by num_gpus_ and used as both
  // the per-rank transfer size and the stride between ranks. If chunk_size
  // is not divisible by num_gpus_, the integer division drops trailing bytes,
  // leaving a hole in the assembled KV on CPU.
  // All ranks share the same chunk_size (num_kv_heads==1 = identical KV), so check [0] once.
  if (num_kv_heads == 1 && !is_host_to_device && mode == "sharded" && num_gpus_ > 1) {
    if (gpu_chunk_sizes_in_bytes_[0] % num_gpus_ != 0) {
      throw std::runtime_error(
          "sharded kv_shared_across_ranks D2H mode requires gpu_chunk_size divisible by "
          "num_gpus, but chunk_size=" +
          std::to_string(gpu_chunk_sizes_in_bytes_[0]) + " and num_gpus=" +
          std::to_string(num_gpus_) + ". Use 'all_write' or 'rank0_only' "
          "mode, or adjust head_dim/tokens_per_block so chunk_size is "
          "divisible.");
    }
  }

  // rank_rotate: resolve designated rank from round-robin counter, treat as rank0_only.
  int eff_designated_rank = designated_rank;
  if (num_kv_heads == 1 && !is_host_to_device && mode == "rank_rotate") {
    eff_designated_rank = rotate_counter_;
    rotate_counter_ = (rotate_counter_ + 1) % num_gpus_;
  }

  for (int i = 0; i < num_gpus_; ++i) {
    // For rank0_only / rank_rotate mode in D2H: only the designated rank performs transfer
    if (num_kv_heads == 1 && !is_host_to_device && (mode == "rank0_only" || mode == "rank_rotate")
        && i != eff_designated_rank) {
      // Skip D2H transfer for non-designated GPUs
      enqueue_task(i, [i]() {
        // Empty task - non-designated GPUs do nothing in rank0_only D2H mode
      });
      continue;
    }

    // round_robin D2H: skip ranks with 0 layers (layer_granularity < num_gpus_)
    if (num_kv_heads == 1 && !is_host_to_device && mode == "layer_parallel") {
      int L_rotate = layer_granularity, N_rotate = num_gpus_;
      int layers_per_rank_rotate = L_rotate / N_rotate;
      int remainder_rotate = L_rotate % N_rotate;
      int my_count_rotate = (i < remainder_rotate) ? (layers_per_rank_rotate + 1)
                                           : layers_per_rank_rotate;
      if (my_count_rotate == 0) {
        enqueue_task(i, [i]() {});
        continue;
      }
    }

    enqueue_task(i, [&, i]() {
      try {
        int num_blocks = gpu_block_id_tensor.numel();

        int64_t *gpu_block_ids =
            static_cast<int64_t *>(gpu_block_id_tensor.data_ptr());
        int64_t *cpu_block_ids =
            static_cast<int64_t *>(cpu_block_id_tensor.data_ptr());
        void *cpu_ptr = cpu_blocks_;
        int64_t cpu_startoff_inside_chunks = 0;
        int64_t gpu_startoff_inside_chunks = 0;
        int64_t chunk_size = gpu_chunk_sizes_in_bytes_[i];

        if (mode == "layer_sharded") {
          // GPU KV is already partitioned by layer. Each owner transfers the
          // entire page; splitting its bytes across CP ranks would lose data.
          for (int layer = layer_id; layer < layer_id + layer_granularity; ++layer) {
            if (gpu_blocks_[i * num_tensors_per_gpu_ + layer] == nullptr) {
              continue;
            }
            flexkv::transfer_kv_blocks<BackendType::VLLM>(
                num_blocks, layer, 1, gpu_block_ids,
                gpu_tensor_handlers_[i], 0, cpu_block_ids, cpu_ptr,
                cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
                cpu_block_stride_in_bytes, 0, chunk_size, streams_[i],
                transfer_num_cta, is_host_to_device, use_ce_transfer,
                kv_dim, gpu_block_strides_in_bytes_[i], false, ce_config_);
          }
          cudaError_t err = cudaStreamSynchronize(streams_[i]);
          if (err != cudaSuccess) {
            append_gpu_error(i, cudaGetErrorString(err));
          }
          return;
        }

        if (num_kv_heads > 1) {
          cpu_startoff_inside_chunks = i * cpu_tp_stride_in_bytes;
        } else if (mode == "sharded" && !is_host_to_device) {
          // sharded D2H: per-rank shard
          int64_t shard = gpu_chunk_sizes_in_bytes_[i] / num_gpus_;
          cpu_startoff_inside_chunks = i * shard;
          gpu_startoff_inside_chunks = i * shard;
          chunk_size = shard;
        } else if (mode == "all_write") {
          // per-rank full-KV region
          cpu_startoff_inside_chunks = i * num_blocks * cpu_block_stride_in_bytes;
        }
        
        // Effective layer range: round_robin assigns subset; else full (layer_id, layer_granularity).
        int eff_start_layer = layer_id;
        int eff_num_layers = layer_granularity;
        if (num_kv_heads == 1 && !is_host_to_device && mode == "layer_parallel") {
          int L_rotate = layer_granularity, N_rotate = num_gpus_;
          int layers_per_rank_rotate = L_rotate / N_rotate;
          int remainder_rotate = L_rotate % N_rotate;
          int my_start_rotate;
          if (i < remainder_rotate) {
            my_start_rotate = i * (layers_per_rank_rotate + 1);
          } else {
            my_start_rotate = remainder_rotate * (layers_per_rank_rotate + 1) +
                          (i - remainder_rotate) * layers_per_rank_rotate;
          }
          eff_start_layer = layer_id + my_start_rotate;
          eff_num_layers = (i < remainder_rotate) ? (layers_per_rank_rotate + 1)
                                              : layers_per_rank_rotate;
        }

        // Dispatch to the appropriate template based on backend type
        switch (backend_type_) {
        case BackendType::VLLM:
          flexkv::transfer_kv_blocks<BackendType::VLLM>(
              num_blocks, eff_start_layer, eff_num_layers, gpu_block_ids,
              gpu_tensor_handlers_[i], gpu_startoff_inside_chunks,
              cpu_block_ids, cpu_ptr, cpu_kv_stride_in_bytes,
              cpu_layer_stride_in_bytes, cpu_block_stride_in_bytes,
              cpu_startoff_inside_chunks, chunk_size, streams_[i],
              transfer_num_cta, is_host_to_device, use_ce_transfer,
              kv_dim, gpu_block_strides_in_bytes_[i], true,
              ce_config_);
          break;
        case BackendType::TRTLLM:
          flexkv::transfer_kv_blocks<BackendType::TRTLLM>(
              num_blocks, eff_start_layer, eff_num_layers, gpu_block_ids,
              gpu_tensor_handlers_[i], gpu_startoff_inside_chunks,
              cpu_block_ids, cpu_ptr, cpu_kv_stride_in_bytes,
              cpu_layer_stride_in_bytes, cpu_block_stride_in_bytes,
              cpu_startoff_inside_chunks, chunk_size, streams_[i],
              transfer_num_cta, is_host_to_device, use_ce_transfer,
              kv_dim, gpu_block_strides_in_bytes_[i], true,
              ce_config_);
          break;
        case BackendType::SGLANG:
          flexkv::transfer_kv_blocks<BackendType::SGLANG>(
              num_blocks, eff_start_layer, eff_num_layers, gpu_block_ids,
              gpu_tensor_handlers_[i], gpu_startoff_inside_chunks,
              cpu_block_ids, cpu_ptr, cpu_kv_stride_in_bytes,
              cpu_layer_stride_in_bytes, cpu_block_stride_in_bytes,
              cpu_startoff_inside_chunks, chunk_size, streams_[i],
              transfer_num_cta, is_host_to_device, use_ce_transfer,
              kv_dim, gpu_block_strides_in_bytes_[i], true,
              ce_config_);
          break;
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          append_gpu_error(i, cudaGetErrorString(err));
        }
      } catch (const std::exception &e) {
        append_gpu_error(i, e.what());
      } catch (...) {
        append_gpu_error(i, "unknown worker exception");
      }
    });
  }

  for (auto &entry : futures) {
    try {
      entry.second.get();
    } catch (const std::exception &e) {
      append_gpu_error(entry.first,
                       "worker future failed: " + std::string(e.what()));
    } catch (...) {
      append_gpu_error(entry.first, "worker future failed: unknown exception");
    }
  }

  std::string combined_error;
  for (int gpu = 0; gpu < num_gpus_; ++gpu) {
    if (gpu_errors[gpu].empty()) {
      continue;
    }
    if (!combined_error.empty()) {
      combined_error += "; ";
    }
    combined_error +=
        "GPU " + std::to_string(gpu_device_ids_[gpu]) + ": " + gpu_errors[gpu];
  }
  if (!combined_error.empty()) {
    throw std::runtime_error("tp_group_transfer failed: " + combined_error);
  }
}

} // namespace flexkv
