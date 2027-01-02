#include "tp_gds_transfer_thread_group.h"
#include "gds_manager.h"
#include "../transfer_backend.h"
#include <stdexcept>

namespace flexkv {

TPGDSTransferThreadGroup::TPGDSTransferThreadGroup(
    int num_gpus,
    const std::vector<int64_t> &gpu_block_ptrs_flat,
    int num_tensors_per_gpu,
    std::map<int, std::vector<std::string>> &ssd_files, 
    int num_layers,
    const std::vector<int64_t> &gpu_kv_strides_in_bytes,
    const std::vector<int64_t> &gpu_block_strides_in_bytes,
    const std::vector<int64_t> &gpu_layer_strides_in_bytes,
    const std::vector<int64_t> &gpu_chunk_sizes_in_bytes,
    const std::vector<int64_t> &gpu_device_ids) {
  
  num_gpus_ = num_gpus;
  num_tensors_per_gpu_ = num_tensors_per_gpu;
  
  // per-GPU layout parameters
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
  
  // Allocate and copy GPU block pointers (already extracted in Python)
  cudaError_t malloc_err = cudaMallocHost((void **)&gpu_blocks_, num_gpus_ * num_tensors_per_gpu_ * sizeof(void *));
  if (malloc_err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMallocHost failed: ") + cudaGetErrorString(malloc_err));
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
    throw std::runtime_error("Unsupported GPU block type: " + std::to_string(num_tensors_per_gpu_));
  }
  
  // Create GTensorHandler for each GPU
  gpu_tensor_handlers_.reserve(num_gpus_);
  for (int i = 0; i < num_gpus_; i++) {
    int64_t **gpu_blocks_ptr = reinterpret_cast<int64_t**>(gpu_blocks_ + i * num_tensors_per_gpu_);
    gpu_tensor_handlers_.emplace_back(
        backend_type_,
        gpu_blocks_ptr,
        num_layers,
        gpu_kv_strides_in_bytes_[i],
        gpu_block_strides_in_bytes_[i],
        gpu_layer_strides_in_bytes_[i]
    );
  }

  // Create GDS managers for each GPU thread
  gds_managers_.resize(num_gpus_);
  for (int i = 0; i < num_gpus_; ++i) {
    gds_managers_[i] = new GDSManager(ssd_files, ssd_files.size(), 1);
    if (!gds_managers_[i]->is_ready()) {
      throw std::runtime_error("Failed to initialize GDS Manager for GPU " + std::to_string(i) + 
                              ": " + gds_managers_[i]->get_last_error());
    }
  }

  // Use device IDs passed from Python (already extracted there)
  gpu_device_ids_.resize(num_gpus_);
  for (int i = 0; i < num_gpus_; ++i) {
    gpu_device_ids_[i] = static_cast<int>(gpu_device_ids[i]);
  }

  // Threads and streams: one per rank, device bound once. The pool owns both
  // and destroys the streams after joining its threads, which is what the
  // hand-rolled version here had to remember to do in the right order.
  pool_ = std::make_unique<DeviceThreadPool>(gpu_device_ids_);
}

TPGDSTransferThreadGroup::~TPGDSTransferThreadGroup() {
  // Save/restore the current device around the teardown below: a leaked
  // current-device makes device-keyed caches elsewhere in the process (CE
  // staging buffers, event pools) bind to the wrong GPU. layerwise.cpp guards
  // its destructor the same way.
  int prev_device = 0;
  cudaGetDevice(&prev_device);

  // Destroying the pool joins its threads, then syncs and destroys every
  // stream. It must happen before the GDS managers go away: an in-flight
  // cuFile op still holds one.
  pool_.reset();

  // Clean up GDS managers
  for (auto* manager : gds_managers_) {
    delete manager;
  }

  cudaSetDevice(prev_device);
  // Do not let a teardown error surface as the next transfer's failure.
  cudaGetLastError();

  // Clean up GPU blocks pointers
  if (gpu_blocks_) {
    cudaFreeHost(gpu_blocks_);
  }
  
  gpu_tensor_handlers_.clear();
  
  // Clean up per-GPU layout parameters
  delete[] gpu_kv_strides_in_bytes_;
  delete[] gpu_block_strides_in_bytes_;
  delete[] gpu_layer_strides_in_bytes_;
  delete[] gpu_chunk_sizes_in_bytes_;
}

std::future<void> TPGDSTransferThreadGroup::enqueue_for_gpu(int gpu_idx, Task task) {
  return pool_->enqueue(gpu_idx, std::move(task));
}

void TPGDSTransferThreadGroup::tp_group_transfer(
    const torch::Tensor &gpu_block_id_tensor,
    const torch::Tensor &ssd_block_id_tensor,
    const int64_t ssd_layer_stride_in_bytes,
    const int64_t ssd_kv_stride_in_bytes,
    const int64_t ssd_block_stride_in_bytes,
    const int64_t ssd_tp_stride_in_bytes,
    const int64_t num_blocks_per_file,
    const bool is_read,
    const int layer_id,
    const int layer_granularity,
    const int kv_dim,
    const int num_kv_heads,
    const int64_t ssd_group_offset_in_bytes,
    const int64_t ssd_group_size_in_bytes) {
  // Ungrouped callers transfer the whole rank slot. A grouped transfer
  // stages only its own contiguous layers, even if the slot is padded.
  const bool grouped = ssd_group_size_in_bytes != 0;
  const int64_t transfer_bytes =
      grouped ? ssd_group_size_in_bytes : ssd_tp_stride_in_bytes;
  if (ssd_group_offset_in_bytes < 0 || transfer_bytes <= 0 ||
      transfer_bytes > ssd_tp_stride_in_bytes ||
      ssd_group_offset_in_bytes > ssd_tp_stride_in_bytes - transfer_bytes) {
    throw std::invalid_argument("GDS group exceeds its SSD rank slot");
  }
  if (grouped) {
    // The layout kernel starts at the group's layer zero and addresses
    // layer_granularity consecutive layers of kv_dim contiguous chunks.
    if (layer_id != 0 || layer_granularity <= 0 || kv_dim <= 0 ||
        transfer_bytes % layer_granularity != 0 ||
        transfer_bytes / layer_granularity != ssd_layer_stride_in_bytes ||
        ssd_layer_stride_in_bytes % kv_dim != 0 ||
        ssd_layer_stride_in_bytes / kv_dim != ssd_kv_stride_in_bytes) {
      throw std::invalid_argument("Invalid BLOCKFIRST GDS group layout");
    }
    // Check every rank before any rank can start writing.
    for (int i = 0; i < num_gpus_; ++i) {
      if (gpu_chunk_sizes_in_bytes_[i] != ssd_kv_stride_in_bytes) {
        throw std::invalid_argument("GDS group chunk and KV stride differ");
      }
    }
  }

  std::atomic<bool> failed{false};
  // See tp_transfer_thread_group.cpp: error_msg is written by up to num_gpus_
  // worker threads, so it needs a lock, not just the atomic flag next to it.
  std::mutex error_mtx;
  std::string error_msg;
  auto record_error = [&](const std::string &msg) {
    std::lock_guard<std::mutex> lk(error_mtx);
    failed = true;
    if (error_msg.empty()) {
      error_msg = msg;
    }
  };
  std::vector<std::future<void>> futures;
  futures.reserve(num_gpus_);

  for (int i = 0; i < num_gpus_; ++i) {
    futures.emplace_back(enqueue_for_gpu(i, [&, i]() {
      try {
        // Prepare layer ID list for this specific layer range
        torch::Tensor layer_id_list = torch::arange(layer_id, layer_id + layer_granularity, 
                                                    torch::TensorOptions().dtype(torch::kInt32));
        // MLA ranks share one slot. Sharded KV keeps one slot per rank.
        const int64_t rank_offset =
            num_kv_heads == 1 ? 0 : i * ssd_tp_stride_in_bytes;
        const int64_t chunk_size = gpu_chunk_sizes_in_bytes_[i];
        // Same tag dispatch as the host-device path (transfer_backend.h): the
        // layout is a template parameter, so it is one arm here rather than
        // three spelled out at every call site.
        flexkv::with_tensor_kind(backend_type_, [&](auto tag) {
          flexkv::transfer_kv_blocks_gds<decltype(tag)::value>(
              *gds_managers_[i], layer_id_list, gpu_tensor_handlers_[i],
              ssd_block_id_tensor, gpu_block_id_tensor, ssd_layer_stride_in_bytes,
              ssd_block_stride_in_bytes, ssd_kv_stride_in_bytes, chunk_size,
              rank_offset + ssd_group_offset_in_bytes, transfer_bytes,
              gpu_device_ids_[i], num_blocks_per_file, layer_granularity,
              is_read, false, kv_dim);
        });


        // Check for CUDA errors
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          record_error(std::string("rank ") + std::to_string(i) + ": " +
                       cudaGetErrorString(err));
        }
      } catch (const std::exception &e) {
        record_error(std::string("rank ") + std::to_string(i) + ": " + e.what());
      } catch (...) {
        record_error(std::string("rank ") + std::to_string(i) +
                     ": unknown exception");
      }
    }));
  }

  // Wait on every future even after a failure: the lambdas capture local
  // state by reference, so an early return would leave live threads reading
  // destroyed objects.
  for (auto &f : futures) {
    try {
      f.get();
    } catch (const std::exception &e) {
      record_error(std::string("future: ") + e.what());
    } catch (...) {
      record_error("future: unknown exception");
    }
  }

  if (failed) {
    std::string msg;
    {
      std::lock_guard<std::mutex> lk(error_mtx);
      msg = error_msg;
    }
    throw std::runtime_error("tp_gds_group_transfer failed: " + msg);
  }
}

} // namespace flexkv 