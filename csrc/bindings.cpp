#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include "rocm_utils.h"
#include <fcntl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <torch/extension.h>
#include <unistd.h>

#include "cache_utils.h"
#include "ce_trace.h"
#include "host_chunk_map.h"
#ifdef FLEXKV_ENABLE_GDS
#include "gds/gds_manager.h"
#include "gds/tp_gds_transfer_thread_group.h"
#endif
#include "pcfs/pcfs.h"
#include "radix_tree.h"
#include "tp_transfer_thread_group.h"
#include "transfer.cuh"
#include "transfer_ssd.h"

#ifndef FLEXKV_GIT_COMMIT
#define FLEXKV_GIT_COMMIT "unknown"
#endif

#ifdef FLEXKV_ENABLE_P2P
#include "dist/block_meta.h"
#include "dist/distributed_radix_tree.h"
#include "dist/lease_meta_mempool.h"
#include "dist/local_radix_tree.h"
#include "dist/lock_free_q.h"
#include "dist/redis_meta_channel.h"
#endif
#include "layerwise.h"
#ifdef FLEXKV_USE_ROCM
#include "layerwise_hsa.h"
#endif
#include "monitoring/metrics_manager.h"
#include <deque>

namespace py = pybind11;

namespace flexkv {
void register_control_wait_bindings(pybind11::module_& m);
#ifdef FLEXKV_ENABLE_NVCOMP
void register_common_compression_bindings(pybind11::module_& m);
void register_ans_bindings(pybind11::module_& m);
#endif
} // namespace flexkv

void transfer_kv_blocks_binding(
    torch::Tensor &gpu_block_id_tensor, torch::Tensor &gpu_tensor_ptrs_tensor,
    int64_t gpu_kv_stride_in_bytes, int64_t gpu_block_stride_in_bytes,
    int64_t gpu_layer_stride_in_bytes, torch::Tensor &cpu_block_id_tensor,
    torch::Tensor &cpu_tensor, int64_t cpu_kv_stride_in_bytes,
    int64_t cpu_layer_stride_in_bytes, int64_t cpu_block_stride_in_bytes,
    int64_t chunk_size_in_bytes, int start_layer_id, int num_layers,
    int transfer_num_cta = 4, bool is_host_to_device = true,
    bool use_ce_transfer = false, int kv_dim = 2,
    int num_kv_heads = 1,
    int gpu_block_type = 0,
    bool sync = true,
    bool ce_path_opt = false,
    int ce_segment_threshold = 8, int ce_force_path = -1,
    bool ce_enable_memcpy2d = false, bool is_blockfirst = false,
    int ce_gather_threads = 4, bool ce_gather_nt = true,
    bool enable_transfer_trace = false) {
  TORCH_CHECK(gpu_block_id_tensor.device().is_cpu() &&
                  cpu_block_id_tensor.device().is_cpu() &&
                  gpu_tensor_ptrs_tensor.device().is_cpu() &&
                  cpu_tensor.device().is_cpu(),
              "CE transfer metadata and CPU cache tensor must reside on CPU");
  TORCH_CHECK(gpu_block_id_tensor.scalar_type() == torch::kInt64 &&
                  cpu_block_id_tensor.scalar_type() == torch::kInt64 &&
                  gpu_tensor_ptrs_tensor.scalar_type() == torch::kInt64,
              "block-id and GPU pointer tensors must use int64");
  TORCH_CHECK(gpu_block_id_tensor.is_contiguous() &&
                  cpu_block_id_tensor.is_contiguous() &&
                  gpu_tensor_ptrs_tensor.is_contiguous() &&
                  cpu_tensor.is_contiguous(),
              "CE transfer tensors must be contiguous");
  TORCH_CHECK(gpu_block_id_tensor.numel() == cpu_block_id_tensor.numel(),
              "GPU and CPU block-id tensors must have equal length");
  TORCH_CHECK(start_layer_id >= 0 && num_layers > 0 &&
                  chunk_size_in_bytes > 0 && gpu_kv_stride_in_bytes > 0 &&
                  gpu_block_stride_in_bytes > 0 &&
                  gpu_layer_stride_in_bytes > 0 &&
                  cpu_kv_stride_in_bytes > 0 && cpu_layer_stride_in_bytes > 0 &&
                  cpu_block_stride_in_bytes > 0,
              "transfer strides, chunk size, and layer count must be positive");
  TORCH_CHECK(ce_segment_threshold > 0 && ce_force_path >= -1 &&
                  ce_force_path <= 4,
              "invalid CE path configuration");
  TORCH_CHECK(kv_dim == 1 || kv_dim == 2,
              "kv_dim must be 1 (packed K/V) or 2 (separate K/V)");
  TORCH_CHECK(num_kv_heads > 0, "num_kv_heads must be positive");
  TORCH_CHECK(chunk_size_in_bytes <=
                  std::numeric_limits<int64_t>::max() / kv_dim,
              "transfer size overflows int64");
  const int64_t bytes_per_layer = kv_dim * chunk_size_in_bytes;
  TORCH_CHECK(num_layers <=
                  std::numeric_limits<int64_t>::max() / bytes_per_layer,
              "transfer size overflows int64");
  TORCH_CHECK(gpu_block_id_tensor.numel() <=
                  std::numeric_limits<int>::max(),
              "number of transfer blocks exceeds the supported range");
  int num_blocks = gpu_block_id_tensor.numel();

  int64_t *gpu_block_ids =
      static_cast<int64_t *>(gpu_block_id_tensor.data_ptr());
  void **gpu_tensor_ptrs = static_cast<void **>(
      gpu_tensor_ptrs_tensor.data_ptr()); // must be contiguous
  int64_t *cpu_block_ids =
      static_cast<int64_t *>(cpu_block_id_tensor.data_ptr());
  void *cpu_ptr = static_cast<void *>(cpu_tensor.data_ptr());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Determine backend type from gpu_block_type parameter
  flexkv::BackendType backend_type;
  if (gpu_block_type == 0) {
    backend_type = flexkv::BackendType::VLLM;
  } else if (gpu_block_type == 1) {
    backend_type = flexkv::BackendType::TRTLLM;
  } else if (gpu_block_type == 2) {
    backend_type = flexkv::BackendType::SGLANG;
  } else {
    throw std::runtime_error("Unsupported gpu_block_type: " +
                             std::to_string(gpu_block_type));
  }
  const int64_t required_tensor_ptrs =
      backend_type == flexkv::BackendType::TRTLLM
          ? 1
          : static_cast<int64_t>(num_layers) *
                (backend_type == flexkv::BackendType::SGLANG ? 2 : 1);
  TORCH_CHECK(gpu_tensor_ptrs_tensor.numel() >= required_tensor_ptrs,
              "gpu_tensor_ptrs_tensor is too small for the selected backend");

  // Build CE config from kwargs.
  flexkv::CETransferConfig ce_config;
  ce_config.path_opt_enabled = ce_path_opt;
  ce_config.segment_threshold = ce_segment_threshold;
  ce_config.force_path = ce_force_path;
  ce_config.enable_memcpy2d = ce_enable_memcpy2d;
  ce_config.is_blockfirst = is_blockfirst;
  ce_config.num_kv_heads = num_kv_heads;
  ce_config.gather_threads = ce_gather_threads;
  ce_config.gather_nt = ce_gather_nt;

  // Create GTensorHandler
  flexkv::GTensorHandler handler(
      backend_type, reinterpret_cast<int64_t **>(gpu_tensor_ptrs), num_layers,
      gpu_kv_stride_in_bytes, gpu_block_stride_in_bytes,
      gpu_layer_stride_in_bytes);

  // Dispatch to appropriate template instantiation
  switch (backend_type) {
  case flexkv::BackendType::VLLM:
    flexkv::transfer_kv_blocks<flexkv::BackendType::VLLM>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids, handler,
        /*gpu_startoff_inside_chunks=*/0, cpu_block_ids, cpu_ptr,
        cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
        cpu_block_stride_in_bytes, /*cpu_startoff_inside_chunks=*/0,
        chunk_size_in_bytes, stream, transfer_num_cta, is_host_to_device,
        use_ce_transfer, kv_dim,
        gpu_block_stride_in_bytes, sync, ce_config, enable_transfer_trace);
    break;
  case flexkv::BackendType::TRTLLM:
    flexkv::transfer_kv_blocks<flexkv::BackendType::TRTLLM>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids, handler,
        /*gpu_startoff_inside_chunks=*/0, cpu_block_ids, cpu_ptr,
        cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
        cpu_block_stride_in_bytes, /*cpu_startoff_inside_chunks=*/0,
        chunk_size_in_bytes, stream, transfer_num_cta, is_host_to_device,
        use_ce_transfer, kv_dim,
        gpu_block_stride_in_bytes, sync, ce_config, enable_transfer_trace);
    break;
  case flexkv::BackendType::SGLANG:
    flexkv::transfer_kv_blocks<flexkv::BackendType::SGLANG>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids, handler,
        /*gpu_startoff_inside_chunks=*/0, cpu_block_ids, cpu_ptr,
        cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
        cpu_block_stride_in_bytes, /*cpu_startoff_inside_chunks=*/0,
        chunk_size_in_bytes, stream, transfer_num_cta, is_host_to_device,
        use_ce_transfer, kv_dim,
        gpu_block_stride_in_bytes, sync, ce_config, enable_transfer_trace);
    break;
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
}

void transfer_kv_blocks_ssd_binding(
    flexkv::SSDIOCTX &ioctx, const torch::Tensor &cpu_layer_id_list,
    int64_t cpu_tensor_ptr, const torch::Tensor &ssd_block_ids,
    const torch::Tensor &cpu_block_ids, int64_t cpu_layer_stride_in_bytes,
    int64_t cpu_kv_stride_in_bytes, int64_t ssd_layer_stride_in_bytes,
    int64_t ssd_kv_stride_in_bytes, int64_t chunk_size_in_bytes,
    int64_t block_stride_in_bytes, bool is_read, int num_blocks_per_file,
    int round_robin = 1, int num_threads_per_device = 8,
    int kv_dim = 2, bool ssd_io_opt = true) {
  TORCH_CHECK(ssd_block_ids.dtype() == torch::kInt64,
              "ssd_block_ids must be int64");
  TORCH_CHECK(cpu_block_ids.dtype() == torch::kInt64,
              "cpu_block_ids must be int64");

  flexkv::transfer_kv_blocks_ssd(
      ioctx, cpu_layer_id_list, cpu_tensor_ptr, ssd_block_ids, cpu_block_ids,
      cpu_layer_stride_in_bytes, cpu_kv_stride_in_bytes,
      ssd_layer_stride_in_bytes, ssd_kv_stride_in_bytes, chunk_size_in_bytes,
      block_stride_in_bytes, is_read, num_blocks_per_file, round_robin,
      num_threads_per_device, kv_dim, ssd_io_opt);
}

#ifdef FLEXKV_ENABLE_CFS
void transfer_kv_blocks_remote(
    const py::list &file_nodeid_list, const torch::Tensor &cpu_layer_id_list,
    int64_t cpu_tensor_ptr, const torch::Tensor &remote_block_ids,
    const torch::Tensor &cpu_block_ids, int64_t cpu_layer_stride_in_bytes,
    int64_t cpu_kv_stride_in_bytes, int64_t remote_layer_stride_in_bytes,
    int64_t remote_block_stride_in_bytes, int64_t remote_kv_stride_in_bytes,
    int64_t block_size_in_bytes, int64_t total_layers, bool is_read,
    int partition_block_type, int round_robin,
    int64_t num_remote_blocks_per_file, bool use_mmap = false,
    int num_threads_per_file = 8, int kv_dim = 2) {
  TORCH_CHECK(remote_block_ids.dtype() == torch::kInt64,
              "remote_block_ids must be int64");
  TORCH_CHECK(cpu_block_ids.dtype() == torch::kInt64,
              "cpu_block_ids must be int64");
  std::vector<std::uint64_t> file_nodeids;
  for (const auto &file_nodeid : file_nodeid_list) {
    file_nodeids.push_back(file_nodeid.cast<std::uint64_t>());
  }
  flexkv::transfer_kv_blocks_cfs_mmap_multi_thread(
      file_nodeids, cpu_layer_id_list, cpu_tensor_ptr, remote_block_ids,
      cpu_block_ids, cpu_layer_stride_in_bytes, cpu_kv_stride_in_bytes,
      remote_layer_stride_in_bytes, remote_block_stride_in_bytes,
      remote_kv_stride_in_bytes, block_size_in_bytes, total_layers, is_read,
      partition_block_type, round_robin, num_remote_blocks_per_file, use_mmap,
      num_threads_per_file, kv_dim);
}

void shared_transfer_kv_blocks_remote_read_binding(
    const py::list &file_nodeid_list, const py::list &cfs_blocks_partition_list,
    const py::list &cpu_blocks_partition_list,
    const torch::Tensor &cpu_layer_id_list, int64_t cpu_tensor_ptr,
    int64_t cpu_layer_stride_in_bytes, int64_t cpu_kv_stride_in_bytes,
    int64_t cfs_layer_stride_in_bytes, int64_t cfs_block_stride_in_bytes,
    int64_t cfs_kv_stride_in_bytes, int64_t block_size_in_bytes,
    int64_t total_layers, int kv_dim = 2,
    int num_threads_per_file = 8) {

  // convert file_nodeids
  std::vector<std::uint64_t> file_nodeids;
  for (const auto &file_nodeid : file_nodeid_list) {
    file_nodeids.push_back(file_nodeid.cast<std::uint64_t>());
  }

  // convert cfs_blocks_partition
  std::vector<std::vector<int64_t>> cfs_blocks_partition;
  for (const auto &block_list : cfs_blocks_partition_list) {
    std::vector<int64_t> blocks;
    for (const auto &block_id : block_list) {
      blocks.push_back(block_id.cast<int64_t>());
    }
    cfs_blocks_partition.push_back(std::move(blocks));
  }

  // convert cpu_blocks_partition
  std::vector<std::vector<int64_t>> cpu_blocks_partition;
  for (const auto &block_list : cpu_blocks_partition_list) {
    std::vector<int64_t> blocks;
    for (const auto &block_id : block_list) {
      blocks.push_back(block_id.cast<int64_t>());
    }
    cpu_blocks_partition.push_back(std::move(blocks));
  }

  // call C++ implementation
  flexkv::shared_transfer_kv_blocks_remote_read(
      file_nodeids, cfs_blocks_partition, cpu_blocks_partition,
      cpu_layer_id_list, cpu_tensor_ptr, cpu_layer_stride_in_bytes,
      cpu_kv_stride_in_bytes, cfs_layer_stride_in_bytes,
      cfs_block_stride_in_bytes,       cfs_kv_stride_in_bytes, block_size_in_bytes,
      total_layers, kv_dim, num_threads_per_file);
}
#endif

#ifdef FLEXKV_ENABLE_GDS
void transfer_kv_blocks_gds_binding(
    GDSManager &gds_manager, const torch::Tensor &gpu_layer_id_list,
    const torch::Tensor &gpu_layer_ptrs_tensor,
    const torch::Tensor &ssd_block_ids, const torch::Tensor &gpu_block_ids,
    int64_t gpu_kv_stride_in_bytes, int64_t gpu_block_stride_in_bytes,
    int64_t gpu_layer_stride_in_bytes, int64_t ssd_layer_stride_in_bytes,
    int64_t ssd_block_stride_in_bytes, int64_t ssd_kv_stride_in_bytes,
    int64_t block_size_in_bytes, int64_t ssd_copy_off_inside_chunks,
    int num_blocks_per_file, int64_t total_layers, bool is_read,
    bool verbose = false, int kv_dim = 2,
    int gpu_block_type = 0,
    int gpu_device_id = 0) {
  TORCH_CHECK(gpu_layer_ptrs_tensor.dtype() == torch::kInt64,
              "gpu_layer_ptrs must be int64");
  TORCH_CHECK(ssd_block_ids.dtype() == torch::kInt64,
              "ssd_block_ids must be int64");
  TORCH_CHECK(gpu_block_ids.dtype() == torch::kInt64,
              "gpu_block_ids must be int64");
  TORCH_CHECK(gpu_layer_id_list.dtype() == torch::kInt32,
              "gpu_layer_id_list must be int32");

  flexkv::BackendType backend_type;
  if (gpu_block_type == 0) {
    backend_type = flexkv::BackendType::VLLM;
  } else if (gpu_block_type == 1) {
    backend_type = flexkv::BackendType::TRTLLM;
  } else if (gpu_block_type == 2) {
    backend_type = flexkv::BackendType::SGLANG;
  } else {
    throw std::runtime_error("Unsupported gpu_block_type: " +
                             std::to_string(gpu_block_type));
  }

  // Create GTensorHandler
  void **gpu_tensor_ptrs =
      static_cast<void **>(gpu_layer_ptrs_tensor.data_ptr());
  flexkv::GTensorHandler handler(
      backend_type, reinterpret_cast<int64_t **>(gpu_tensor_ptrs), total_layers,
      gpu_kv_stride_in_bytes, gpu_block_stride_in_bytes,
      gpu_layer_stride_in_bytes);

  switch (backend_type) {
  case flexkv::BackendType::VLLM:
    flexkv::transfer_kv_blocks_gds<flexkv::BackendType::VLLM>(
        gds_manager, gpu_layer_id_list, handler, ssd_block_ids, gpu_block_ids,
        ssd_layer_stride_in_bytes, ssd_block_stride_in_bytes,
        ssd_kv_stride_in_bytes, block_size_in_bytes, ssd_copy_off_inside_chunks,
        ssd_block_stride_in_bytes, gpu_device_id, num_blocks_per_file,
        total_layers, is_read, verbose, kv_dim);
    break;
  case flexkv::BackendType::TRTLLM:
    flexkv::transfer_kv_blocks_gds<flexkv::BackendType::TRTLLM>(
        gds_manager, gpu_layer_id_list, handler, ssd_block_ids, gpu_block_ids,
        ssd_layer_stride_in_bytes, ssd_block_stride_in_bytes,
        ssd_kv_stride_in_bytes, block_size_in_bytes, ssd_copy_off_inside_chunks,
        ssd_block_stride_in_bytes, gpu_device_id, num_blocks_per_file,
        total_layers, is_read, verbose, kv_dim);
    break;
  case flexkv::BackendType::SGLANG:
    flexkv::transfer_kv_blocks_gds<flexkv::BackendType::SGLANG>(
        gds_manager, gpu_layer_id_list, handler, ssd_block_ids, gpu_block_ids,
        ssd_layer_stride_in_bytes, ssd_block_stride_in_bytes,
        ssd_kv_stride_in_bytes, block_size_in_bytes, ssd_copy_off_inside_chunks,
        ssd_block_stride_in_bytes, gpu_device_id, num_blocks_per_file,
        total_layers, is_read, verbose, kv_dim);
    break;
  }
}

// GDS Manager Python bindings
py::list gds_batch_write_binding(GDSManager &manager,
                                 py::list operations_list) {
  size_t batch_size = operations_list.size();
  std::vector<BatchWriteOp> operations(batch_size);
  std::vector<ssize_t> results(batch_size);

  for (size_t i = 0; i < batch_size; ++i) {
    py::dict op_dict = operations_list[i].cast<py::dict>();
    operations[i].filename = op_dict["filename"].cast<std::string>().c_str();
    operations[i].gpu_data =
        op_dict["gpu_data"].cast<torch::Tensor>().data_ptr();
    operations[i].size = op_dict["size"].cast<size_t>();
    operations[i].file_offset = op_dict["file_offset"].cast<size_t>();
    operations[i].result = &results[i];
  }

  int batch_id = manager.batch_write(operations.data(), batch_size);

  py::list result_list;
  result_list.append(batch_id);
  for (size_t i = 0; i < batch_size; ++i) {
    result_list.append(results[i]);
  }

  return result_list;
}

py::list gds_batch_read_binding(GDSManager &manager, py::list operations_list) {
  size_t batch_size = operations_list.size();
  std::vector<BatchReadOp> operations(batch_size);
  std::vector<ssize_t> results(batch_size);

  for (size_t i = 0; i < batch_size; ++i) {
    py::dict op_dict = operations_list[i].cast<py::dict>();
    operations[i].filename = op_dict["filename"].cast<std::string>().c_str();
    operations[i].gpu_buffer =
        op_dict["gpu_buffer"].cast<torch::Tensor>().data_ptr();
    operations[i].size = op_dict["size"].cast<size_t>();
    operations[i].file_offset = op_dict["file_offset"].cast<size_t>();
    operations[i].result = &results[i];
  }

  int batch_id = manager.batch_read(operations.data(), batch_size);

  py::list result_list;
  result_list.append(batch_id);
  for (size_t i = 0; i < batch_size; ++i) {
    result_list.append(results[i]);
  }

  return result_list;
}

ssize_t gds_write_binding(GDSManager &manager, const std::string &filename,
                          torch::Tensor gpu_data, size_t file_offset = 0) {
  return manager.write(filename.c_str(), gpu_data.data_ptr(),
                       gpu_data.numel() * gpu_data.element_size(), file_offset);
}

ssize_t gds_read_binding(GDSManager &manager, const std::string &filename,
                         torch::Tensor gpu_buffer, size_t file_offset = 0) {
  return manager.read(filename.c_str(), gpu_buffer.data_ptr(),
                      gpu_buffer.numel() * gpu_buffer.element_size(),
                      file_offset);
}

ssize_t gds_write_async_binding(GDSManager &manager,
                                const std::string &filename,
                                torch::Tensor gpu_data,
                                size_t file_offset = 0) {
  return manager.write_async(filename.c_str(), gpu_data.data_ptr(),
                             gpu_data.numel() * gpu_data.element_size(),
                             file_offset);
}

ssize_t gds_read_async_binding(GDSManager &manager, const std::string &filename,
                               torch::Tensor gpu_buffer,
                               size_t file_offset = 0) {
  return manager.read_async(filename.c_str(), gpu_buffer.data_ptr(),
                            gpu_buffer.numel() * gpu_buffer.element_size(),
                            file_offset);
}

// Helper function to create and initialize a GDS file with specified size
bool create_gds_file_binding(GDSManager &manager, const std::string &filename,
                             size_t file_size) {
  // First create/truncate the file to the desired size
  int fd = open(filename.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
  if (fd < 0) {
    return false;
  }

  // Pre-allocate the file to the specified size
  if (ftruncate(fd, file_size) != 0) {
    close(fd);
    return false;
  }

  // Ensure data is written to disk
  fsync(fd);
  close(fd);

  // Now add the file to GDS manager (this will open it with O_DIRECT and
  // register with cuFile)
  return manager.add_file(filename.c_str());
}
#endif

PYBIND11_MODULE(c_ext, m) {
#ifdef FLEXKV_USE_ROCM
  py::class_<flexkv::LayerwiseHsaTransfer>(m, "LayerwiseHsaTransfer")
      .def(py::init<const std::vector<int> &>())
      .def("run", &flexkv::LayerwiseHsaTransfer::run,
           py::arg("rectangles"), py::arg("eventfds"), py::arg("layers"),
           py::arg("timeout_ms"), py::call_guard<py::gil_scoped_release>())
      .def("cancel", &flexkv::LayerwiseHsaTransfer::cancel)
      .def("close", &flexkv::LayerwiseHsaTransfer::close,
           py::call_guard<py::gil_scoped_release>());
#endif
  m.attr("supports_layer_sharded_kv") = true;
  m.attr("__git_commit__") = FLEXKV_GIT_COMMIT;

  // Metrics configuration function - allows Python to configure C++ metrics
  m.def(
      "configure_cpp_metrics",
      [](bool enabled, int port) {
        flexkv::monitoring::MetricsManager::Instance().Configure(enabled, port);
      },
      "Configure C++ metrics from Python", py::arg("enabled"), py::arg("port"));

  // CE trace control — runtime toggle for structured transfer logging.
  m.def(
      "ce_trace_enabled",
      []() { return flexkv::ce_trace_enabled(); },
      "Check if CE transfer tracing is enabled");
  m.def(
      "ce_trace_set_enabled",
      [](bool enabled) { flexkv::ce_trace_set_enabled(enabled); },
      "Enable or disable CE transfer tracing at runtime",
      py::arg("enabled"));
  m.def(
      "ce_trace_shutdown",
      []() { flexkv::ce_trace_shutdown(); },
      "Flush and shut down the CE trace logger (call before exit)");
  m.def(
      "ce_trace_file_path",
      []() { return flexkv::ce_trace_file_path(); },
      "Get the CE trace output file path");
  m.def(
      "ce_trace_max_blocks",
      []() { return flexkv::ce_trace_max_blocks(); },
      "Get the max block IDs logged per trace entry (0 = no limit)");

  m.def(
      "register_host_buffer_chunks",
      [](int64_t host_ptr, int64_t total_bytes, int64_t chunk_bytes) {
        flexkv::register_host_buffer_chunks(
            reinterpret_cast<void *>(host_ptr), total_bytes, chunk_bytes);
      },
      "Publish per-chunk device VAs for a hipHostRegister'd / cudaHostRegister'd "
      "CPU buffer so classic CTA kernels can address across chunk boundaries",
      py::arg("host_ptr"), py::arg("total_bytes"), py::arg("chunk_bytes"));
  m.def(
      "unregister_host_buffer_chunks",
      [](int64_t host_ptr) {
        flexkv::unregister_host_buffer_chunks(reinterpret_cast<void *>(host_ptr));
      },
      "Drop the published host-buffer chunk map for a CPU buffer",
      py::arg("host_ptr"));
  m.def("transfer_kv_blocks", &transfer_kv_blocks_binding,
        "Transfer multi-layer KV-cache between CPU and GPU",
        py::arg("gpu_block_id_tensor"), py::arg("gpu_tensor_ptrs_tensor"),
        py::arg("gpu_kv_stride_in_bytes"), py::arg("gpu_block_stride_in_bytes"),
        py::arg("gpu_layer_stride_in_bytes"), py::arg("cpu_block_id_tensor"),
        py::arg("cpu_tensor"), py::arg("cpu_kv_stride_in_bytes"),
        py::arg("cpu_layer_stride_in_bytes"),
        py::arg("cpu_block_stride_in_bytes"), py::arg("chunk_size_in_bytes"),
        py::arg("start_layer_id"), py::arg("num_layers"),
        py::arg("transfer_num_cta") = 4, py::arg("is_host_to_device") = true,
        py::arg("use_ce_transfer") = false,
        py::arg("kv_dim") = 2,
        py::arg("num_kv_heads") = 1,
        py::arg("gpu_block_type") = 0, py::arg("sync") = true,
        py::arg("ce_path_opt") = false,
        py::arg("ce_segment_threshold") = 8, py::arg("ce_force_path") = -1,
        py::arg("ce_enable_memcpy2d") = false,
        py::arg("is_blockfirst") = false,
        py::arg("ce_gather_threads") = 4,
        py::arg("ce_gather_nt") = true,
        py::arg("enable_transfer_trace") = false);
  m.def("transfer_kv_blocks_ssd", &transfer_kv_blocks_ssd_binding,
        "Transfer KV blocks between SSD and CPU memory", py::arg("ioctx"),
        py::arg("cpu_layer_id_list"), py::arg("cpu_tensor_ptr"),
        py::arg("ssd_block_ids"), py::arg("cpu_block_ids"),
        py::arg("cpu_layer_stride_in_bytes"), py::arg("cpu_kv_stride_in_bytes"),
        py::arg("ssd_layer_stride_in_bytes"), py::arg("ssd_kv_stride_in_bytes"),
        py::arg("chunk_size_in_bytes"), py::arg("block_stride_in_bytes"),
        py::arg("is_read"), py::arg("num_blocks_per_file"),
        py::arg("round_robin") = 1, py::arg("num_threads_per_device") = 16,
        py::arg("kv_dim") = 2,
        py::arg("ssd_io_opt") = true);
  py::class_<flexkv::LayerwiseTransferGroup>(m, "LayerwiseTransferGroup")
      .def(py::init([](int num_gpus,
                       const std::vector<std::vector<torch::Tensor>> &gpu_blocks,
                       torch::Tensor &cpu_blocks,
                       std::map<int, std::vector<std::string>> &ssd_files,
                       int num_layers, torch::Tensor &gpu_kv_strides_tensor,
                       torch::Tensor &gpu_block_strides_tensor,
                       torch::Tensor &gpu_layer_strides_tensor,
                       torch::Tensor &gpu_chunk_sizes_tensor, int iouring_entries,
                       int iouring_flags, torch::Tensor &layer_eventfds_tensor,
                       int tp_size,
                       bool has_swa,
                       const std::vector<std::vector<torch::Tensor>> &swa_gpu_blocks,
                       torch::Tensor swa_cpu_blocks,
                       std::map<int, std::vector<std::string>> swa_ssd_files,
                       torch::Tensor swa_gpu_kv_strides_tensor,
                       torch::Tensor swa_gpu_block_strides_tensor,
                       torch::Tensor swa_gpu_layer_strides_tensor,
                       torch::Tensor swa_gpu_chunk_sizes_tensor,
                       int64_t ce_segment_threshold,
                       bool ce_path_opt,
                       int ce_force_path,
                       bool ce_enable_memcpy2d,
                       bool is_blockfirst,
                       int num_kv_heads,
                       int ce_gather_threads,
                       bool ce_gather_nt, bool ssd_io_opt) {
            flexkv::CETransferConfig cfg;
            cfg.segment_threshold = ce_segment_threshold;
            cfg.path_opt_enabled = ce_path_opt;
            cfg.force_path = ce_force_path;
            cfg.enable_memcpy2d = ce_enable_memcpy2d;
            cfg.is_blockfirst = is_blockfirst;
            cfg.num_kv_heads = num_kv_heads;
            cfg.gather_threads = ce_gather_threads;
            cfg.gather_nt = ce_gather_nt;
             return new flexkv::LayerwiseTransferGroup(
                 num_gpus, gpu_blocks, cpu_blocks, ssd_files, num_layers,
                 gpu_kv_strides_tensor, gpu_block_strides_tensor,
                 gpu_layer_strides_tensor, gpu_chunk_sizes_tensor,
                 iouring_entries, iouring_flags, layer_eventfds_tensor,
                 tp_size, has_swa, swa_gpu_blocks, swa_cpu_blocks,
                 swa_ssd_files, swa_gpu_kv_strides_tensor,
                 swa_gpu_block_strides_tensor, swa_gpu_layer_strides_tensor,
                 swa_gpu_chunk_sizes_tensor, ssd_io_opt, cfg);
           }),
           py::arg("num_gpus"), py::arg("gpu_blocks"), py::arg("cpu_blocks"),
           py::arg("ssd_files"), py::arg("num_layers"),
           py::arg("gpu_kv_strides_tensor"),
           py::arg("gpu_block_strides_tensor"),
           py::arg("gpu_layer_strides_tensor"),
           py::arg("gpu_chunk_sizes_tensor"), py::arg("iouring_entries"),
           py::arg("iouring_flags"), py::arg("layer_eventfds_tensor"),
           py::arg("tp_size"),
           py::arg("has_swa") = false,
           py::arg("swa_gpu_blocks") =
               std::vector<std::vector<torch::Tensor>>(),
           py::arg("swa_cpu_blocks") = torch::empty({0}),
           py::arg("swa_ssd_files") =
               std::map<int, std::vector<std::string>>(),
           py::arg("swa_gpu_kv_strides_tensor") = torch::empty({0}),
           py::arg("swa_gpu_block_strides_tensor") = torch::empty({0}),
           py::arg("swa_gpu_layer_strides_tensor") = torch::empty({0}),
           py::arg("swa_gpu_chunk_sizes_tensor") = torch::empty({0}),
           py::arg("ce_segment_threshold") = 8,
           py::arg("ce_path_opt") = true,
           py::arg("ce_force_path") = -1,
           py::arg("ce_enable_memcpy2d") = false,
           py::arg("is_blockfirst") = false,
           py::arg("num_kv_heads") = 1,
           py::arg("ce_gather_threads") = 4,
           py::arg("ce_gather_nt") = true, py::arg("ssd_io_opt") = true)
      .def(py::init([](
          int num_gpus,
          const std::vector<std::vector<std::vector<torch::Tensor>>>
              &gpu_blocks_per_group,
          torch::Tensor &cpu_blocks,
          std::map<int, std::vector<std::string>> &ssd_files,
          int num_original_layers,
          const std::vector<std::vector<std::pair<int, int>>> &layer_members,
          const std::vector<int> &group_num_layers,
          const std::vector<int64_t> &group_cpu_offset_bytes,
          const std::vector<int64_t> &group_ssd_offset_bytes,
          const std::vector<int64_t> &group_cpu_layer_strides,
          const std::vector<int64_t> &group_cpu_kv_strides,
          const std::vector<int64_t> &group_ssd_layer_strides,
          const std::vector<int64_t> &group_ssd_kv_strides,
          const std::vector<int64_t> &group_chunk_sizes,
          const std::vector<int64_t> &group_h2d_cpu_kv_strides,
          const std::vector<int64_t> &group_h2d_cpu_layer_strides,
          const std::vector<int64_t> &group_cpu_block_strides,
          const std::vector<int64_t> &group_cpu_tp_strides,
          const std::vector<int64_t> &group_gpu_kv_strides,
          const std::vector<int64_t> &group_gpu_block_strides,
          const std::vector<int64_t> &group_gpu_layer_strides,
          const std::vector<int64_t> &group_gpu_chunk_sizes,
          int iouring_entries, int iouring_flags,
          torch::Tensor &layer_eventfds_tensor, int tp_size, bool has_swa,
          const std::vector<std::vector<torch::Tensor>> &swa_gpu_blocks,
          torch::Tensor swa_cpu_blocks,
          std::map<int, std::vector<std::string>> swa_ssd_files,
          torch::Tensor swa_gpu_kv_strides_tensor,
          torch::Tensor swa_gpu_block_strides_tensor,
          torch::Tensor swa_gpu_layer_strides_tensor,
          torch::Tensor swa_gpu_chunk_sizes_tensor,
          int64_t ce_segment_threshold, bool ce_path_opt, int ce_force_path,
          bool ce_enable_memcpy2d, bool is_blockfirst, int num_kv_heads = 1,
          int ce_gather_threads, bool ce_gather_nt, bool ssd_io_opt) {
            flexkv::CETransferConfig cfg;
            cfg.segment_threshold = ce_segment_threshold;
            cfg.path_opt_enabled = ce_path_opt;
            cfg.force_path = ce_force_path;
            cfg.enable_memcpy2d = ce_enable_memcpy2d;
            cfg.is_blockfirst = is_blockfirst;
            cfg.num_kv_heads = num_kv_heads;
            cfg.gather_threads = ce_gather_threads;
            cfg.gather_nt = ce_gather_nt;
            return new flexkv::LayerwiseTransferGroup(
                num_gpus, gpu_blocks_per_group, cpu_blocks, ssd_files,
                num_original_layers, layer_members, group_num_layers,
                group_cpu_offset_bytes, group_ssd_offset_bytes,
                group_cpu_layer_strides, group_cpu_kv_strides,
                group_ssd_layer_strides, group_ssd_kv_strides,
                group_chunk_sizes, group_h2d_cpu_kv_strides,
                group_h2d_cpu_layer_strides, group_cpu_block_strides,
                group_cpu_tp_strides, group_gpu_kv_strides,
                group_gpu_block_strides, group_gpu_layer_strides,
                group_gpu_chunk_sizes, iouring_entries, iouring_flags,
                layer_eventfds_tensor, tp_size, has_swa, swa_gpu_blocks,
                swa_cpu_blocks, swa_ssd_files, swa_gpu_kv_strides_tensor,
                swa_gpu_block_strides_tensor, swa_gpu_layer_strides_tensor,
                swa_gpu_chunk_sizes_tensor, ssd_io_opt, cfg);
          }),
          py::arg("num_gpus"), py::arg("gpu_blocks_per_group"),
          py::arg("cpu_blocks"), py::arg("ssd_files"),
          py::arg("num_original_layers"), py::arg("layer_members"),
          py::arg("group_num_layers"), py::arg("group_cpu_offset_bytes"),
          py::arg("group_ssd_offset_bytes"), py::arg("group_cpu_layer_strides"),
          py::arg("group_cpu_kv_strides"), py::arg("group_ssd_layer_strides"),
          py::arg("group_ssd_kv_strides"), py::arg("group_chunk_sizes"),
          py::arg("group_h2d_cpu_kv_strides"),
          py::arg("group_h2d_cpu_layer_strides"),
          py::arg("group_cpu_block_strides"), py::arg("group_cpu_tp_strides"),
          py::arg("group_gpu_kv_strides"), py::arg("group_gpu_block_strides"),
          py::arg("group_gpu_layer_strides"), py::arg("group_gpu_chunk_sizes"),
          py::arg("iouring_entries"), py::arg("iouring_flags"),
          py::arg("layer_eventfds_tensor"), py::arg("tp_size"),
          py::arg("has_swa") = false,
          py::arg("swa_gpu_blocks") =
              std::vector<std::vector<torch::Tensor>>(),
          py::arg("swa_cpu_blocks") = torch::empty({0}),
          py::arg("swa_ssd_files") =
              std::map<int, std::vector<std::string>>(),
          py::arg("swa_gpu_kv_strides_tensor") = torch::empty({0}),
          py::arg("swa_gpu_block_strides_tensor") = torch::empty({0}),
          py::arg("swa_gpu_layer_strides_tensor") = torch::empty({0}),
          py::arg("swa_gpu_chunk_sizes_tensor") = torch::empty({0}),
          py::arg("ce_segment_threshold") = 8,
          py::arg("ce_path_opt") = true,
          py::arg("ce_force_path") = -1,
          py::arg("ce_enable_memcpy2d") = false,
          py::arg("is_blockfirst") = false,
          py::arg("num_kv_heads") = 1,
          py::arg("ce_gather_threads") = 4,
          py::arg("ce_gather_nt") = true, py::arg("ssd_io_opt") = true)
      .def("init_swa_multi_group",
           &flexkv::LayerwiseTransferGroup::init_swa_multi_group,
           py::arg("swa_gpu_blocks_per_group"), py::arg("swa_cpu_blocks"),
           py::arg("swa_ssd_files"), py::arg("swa_layer_members"),
           py::arg("swa_group_num_layers"),
           py::arg("swa_group_cpu_offset_bytes"),
           py::arg("swa_group_ssd_offset_bytes"),
           py::arg("swa_group_cpu_layer_strides"),
           py::arg("swa_group_cpu_kv_strides"),
           py::arg("swa_group_ssd_layer_strides"),
           py::arg("swa_group_ssd_kv_strides"),
           py::arg("swa_group_chunk_sizes"),
           py::arg("swa_group_h2d_cpu_kv_strides"),
           py::arg("swa_group_h2d_cpu_layer_strides"),
           py::arg("swa_group_cpu_block_strides"),
           py::arg("swa_group_cpu_tp_strides"),
           py::arg("swa_group_gpu_kv_strides"),
           py::arg("swa_group_gpu_block_strides"),
           py::arg("swa_group_gpu_layer_strides"),
           py::arg("swa_group_gpu_chunk_sizes"),
           py::arg("iouring_entries") = 512, py::arg("iouring_flags") = 0,
           py::arg("rank_sharded_state") = false)
      .def("layerwise_transfer",
           &flexkv::LayerwiseTransferGroup::layerwise_transfer,
           py::arg("ssd_block_ids"), py::arg("cpu_block_ids_d2h"),
           py::arg("ssd_layer_stride_in_bytes"),
           py::arg("ssd_kv_stride_in_bytes"), py::arg("num_blocks_per_file"),
           py::arg("round_robin"), py::arg("num_threads_per_device"),
           py::arg("gpu_block_id_tensor"), py::arg("cpu_block_id_tensor"),
           py::arg("cpu_kv_stride_in_bytes"),
           py::arg("cpu_layer_stride_in_bytes"),
           py::arg("cpu_block_stride_in_bytes"),
           py::arg("cpu_chunk_size_in_bytes"),
           py::arg("h2d_cpu_kv_stride_in_bytes"),
           py::arg("h2d_cpu_layer_stride_in_bytes"),
           py::arg("cpu_tp_stride_in_bytes"), py::arg("transfer_cta_num"),
           py::arg("use_ce_transfer"), py::arg("num_layers"),
           py::arg("layer_granularity"), py::arg("kv_dim"),
           py::arg("num_kv_heads"),
           py::arg("counter_id") = 0,
           py::arg("swa_h2d_src") = torch::empty({0}),
           py::arg("swa_h2d_dst") = torch::empty({0}),
           py::arg("swa_disk2h_src") = torch::empty({0}),
           py::arg("swa_disk2h_dst") = torch::empty({0}),
           py::arg("swa_cpu_kv_stride_in_bytes") = 0,
           py::arg("swa_cpu_layer_stride_in_bytes") = 0,
           py::arg("swa_cpu_block_stride_in_bytes") = 0,
           py::arg("swa_cpu_chunk_size_in_bytes") = 0,
           py::arg("swa_h2d_cpu_kv_stride_in_bytes") = 0,
           py::arg("swa_h2d_cpu_layer_stride_in_bytes") = 0,
           py::arg("swa_cpu_tp_stride_in_bytes") = 0,
           py::arg("swa_ssd_layer_stride_in_bytes") = 0,
           py::arg("swa_ssd_kv_stride_in_bytes") = 0,
           py::arg("swa_num_blocks_per_file") = 0,
           py::arg("kv_shared_across_ranks_mode") = "sharded",
           py::arg("notify_mode") = "hostfunc",
           py::arg("enable_trace") = false)
      .def("layerwise_transfer_multi_group",
           &flexkv::LayerwiseTransferGroup::layerwise_transfer_multi_group,
           py::arg("ssd_block_ids"), py::arg("cpu_block_ids_d2h"),
           py::arg("num_blocks_per_file"), py::arg("round_robin"),
           py::arg("num_threads_per_device"), py::arg("gpu_block_id_tensor"),
           py::arg("cpu_block_id_tensor"), py::arg("transfer_cta_num"),
           py::arg("use_ce_transfer"), py::arg("kv_dim"),
           py::arg("num_kv_heads"),
           py::arg("counter_id") = 0,
           py::arg("swa_h2d_src") = torch::empty({0}),
           py::arg("swa_h2d_dst") = torch::empty({0}),
           py::arg("swa_disk2h_src") = torch::empty({0}),
           py::arg("swa_disk2h_dst") = torch::empty({0}),
           py::arg("swa_cpu_kv_stride_in_bytes") = 0,
           py::arg("swa_cpu_layer_stride_in_bytes") = 0,
           py::arg("swa_cpu_block_stride_in_bytes") = 0,
           py::arg("swa_cpu_chunk_size_in_bytes") = 0,
           py::arg("swa_h2d_cpu_kv_stride_in_bytes") = 0,
           py::arg("swa_h2d_cpu_layer_stride_in_bytes") = 0,
           py::arg("swa_cpu_tp_stride_in_bytes") = 0,
           py::arg("swa_ssd_layer_stride_in_bytes") = 0,
           py::arg("swa_ssd_kv_stride_in_bytes") = 0,
           py::arg("swa_num_blocks_per_file") = 0,
           py::arg("kv_shared_across_ranks_mode") = "sharded",
           py::arg("notify_mode") = "hostfunc",
           py::arg("enable_trace") = false);

#ifdef FLEXKV_ENABLE_CFS
  m.def("transfer_kv_blocks_remote", &transfer_kv_blocks_remote,
        "Transfer KV blocks between remote and CPU memory",
        py::arg("file_nodeid_list"), py::arg("cpu_layer_id_list"),
        py::arg("cpu_tensor_ptr"), py::arg("remote_block_ids"),
        py::arg("cpu_block_ids"), py::arg("cpu_layer_stride_in_bytes"),
        py::arg("cpu_kv_stride_in_bytes"),
        py::arg("remote_layer_stride_in_bytes"),
        py::arg("remote_block_stride_in_bytes"),
        py::arg("remote_kv_stride_in_bytes"), py::arg("block_size_in_bytes"),
        py::arg("total_layers"), py::arg("is_read"),
        py::arg("partition_block_type"), py::arg("round_robin"),
        py::arg("num_remote_blocks_per_file"), py::arg("use_mmap") = false,
        py::arg("num_threads_per_file") = 16,
        py::arg("kv_dim") = 2);
#endif
#ifdef FLEXKV_ENABLE_GDS
  m.def(
      "transfer_kv_blocks_gds", &transfer_kv_blocks_gds_binding,
      "Transfer KV blocks between GPU and GDS storage", py::arg("gds_manager"),
      py::arg("gpu_layer_id_list"), py::arg("gpu_layer_ptrs_tensor"),
      py::arg("ssd_block_ids"), py::arg("gpu_block_ids"),
      py::arg("gpu_kv_stride_in_bytes"), py::arg("gpu_block_stride_in_bytes"),
      py::arg("gpu_layer_stride_in_bytes"),
      py::arg("ssd_layer_stride_in_bytes"),
      py::arg("ssd_block_stride_in_bytes"), py::arg("ssd_kv_stride_in_bytes"),
      py::arg("block_size_in_bytes"), py::arg("ssd_copy_off_inside_chunks"),
      py::arg("num_blocks_per_file"), py::arg("total_layers"),
      py::arg("is_read"), py::arg("verbose") = false,
      py::arg("kv_dim") = 2,
      py::arg("gpu_block_type") = 0, py::arg("gpu_device_id") = 0);
#endif
  m.def("get_hash_size", &flexkv::get_hash_size,
        "Get the size of the hash result");
  m.def("gen_hashes", &flexkv::gen_hashes, "Generate hashes for a tensor",
        py::arg("hasher"), py::arg("token_ids"), py::arg("tokens_per_block"),
        py::arg("block_hashes"));
  m.def("gen_hashes_chained", &flexkv::gen_hashes_chained,
        "Generate 128-bit chained block hashes from an optional 16-byte prior hash",
        py::arg("token_ids"), py::arg("tokens_per_block"),
        py::arg("prior_hash"), py::arg("block_hashes"));

  py::class_<flexkv::SSDIOCTX>(m, "SSDIOCTX")
      .def(
          py::init<std::map<int, std::vector<std::string>> &, int, int, int>());

  py::class_<flexkv::TPTransferThreadGroup> tp_thread_group(
      m, "TPTransferThreadGroup");
  tp_thread_group
      .def(py::init([](int num_gpus, const std::vector<int64_t> &gpu_block_ptrs_flat,
                       int num_tensors_per_gpu, int64_t cpu_blocks_ptr,
                       int num_layers,
                       const std::vector<int64_t> &gpu_kv_strides_in_bytes,
                       const std::vector<int64_t> &gpu_block_strides_in_bytes,
                       const std::vector<int64_t> &gpu_layer_strides_in_bytes,
                       const std::vector<int64_t> &gpu_chunk_sizes_in_bytes,
                       const std::vector<int64_t> &gpu_device_ids,
                       bool enable_nvcomp, int nvcomp_batch_size,
                       int nvcomp_data_type,
                       int64_t ce_segment_threshold,
                       bool ce_path_opt,
                       int ce_force_path,
                       bool ce_enable_memcpy2d,
                       bool is_blockfirst,
                       int num_kv_heads = 1,
                       int ce_gather_threads,
                       bool ce_gather_nt) {
            flexkv::CETransferConfig cfg;
            cfg.segment_threshold = ce_segment_threshold;
            cfg.path_opt_enabled = ce_path_opt;
            cfg.force_path = ce_force_path;
            cfg.enable_memcpy2d = ce_enable_memcpy2d;
            cfg.is_blockfirst = is_blockfirst;
            cfg.num_kv_heads = num_kv_heads;
            cfg.gather_threads = ce_gather_threads;
            cfg.gather_nt = ce_gather_nt;
             return new flexkv::TPTransferThreadGroup(
                 num_gpus, gpu_block_ptrs_flat, num_tensors_per_gpu,
                 cpu_blocks_ptr, num_layers, gpu_kv_strides_in_bytes,
                 gpu_block_strides_in_bytes, gpu_layer_strides_in_bytes,
                 gpu_chunk_sizes_in_bytes, gpu_device_ids, enable_nvcomp,
                 nvcomp_batch_size, nvcomp_data_type, cfg);
           }),
           py::arg("num_gpus"), py::arg("gpu_block_ptrs_flat"),
           py::arg("num_tensors_per_gpu"), py::arg("cpu_blocks_ptr"),
           py::arg("num_layers"),
           py::arg("gpu_kv_strides_in_bytes"),
           py::arg("gpu_block_strides_in_bytes"),
           py::arg("gpu_layer_strides_in_bytes"),
           py::arg("gpu_chunk_sizes_in_bytes"), py::arg("gpu_device_ids"),
           py::arg("enable_nvcomp") = false,
           py::arg("nvcomp_batch_size") = 0,
           py::arg("nvcomp_data_type") = 0,
           py::arg("ce_segment_threshold") = 8,
           py::arg("ce_path_opt") = true,
           py::arg("ce_force_path") = -1,
           py::arg("ce_enable_memcpy2d") = false,
           py::arg("is_blockfirst") = false,
           py::arg("num_kv_heads") = 1,
           py::arg("ce_gather_threads") = 4,
           py::arg("ce_gather_nt") = true)
      .def("update_gpu_block_ptrs",
           &flexkv::TPTransferThreadGroup::update_gpu_block_ptrs,
           py::arg("gpu_block_ptrs_flat"))
      .def("tp_group_transfer",
           &flexkv::TPTransferThreadGroup::tp_group_transfer,
           py::arg("gpu_block_id_tensor"), py::arg("cpu_block_id_tensor"),
           py::arg("cpu_kv_stride_in_bytes"),
           py::arg("cpu_layer_stride_in_bytes"),
           py::arg("cpu_block_stride_in_bytes"),
           py::arg("cpu_tp_stride_in_bytes"), py::arg("transfer_num_cta"),
           py::arg("is_host_to_device"), py::arg("use_ce_transfer"),
           py::arg("layer_id"), py::arg("layer_granularity"),
           py::arg("kv_dim"), py::arg("num_kv_heads"),
           py::arg("kv_shared_across_ranks_mode") = "sharded",
           py::arg("designated_rank") = 0);
#ifdef FLEXKV_ENABLE_NVCOMP
  // nvcomp ANS variant: tp_group_transfer_ans() lazily initializes from the
  // constructor config and returns total compressed bytes across ranks.
  tp_thread_group
      .def("init_nvcomp", &flexkv::TPTransferThreadGroup::init_nvcomp,
           py::arg("nvcomp_batch_size"), py::arg("nvcomp_data_type"))
      .def("tp_group_transfer_ans",
           &flexkv::TPTransferThreadGroup::tp_group_transfer_ans,
           py::arg("gpu_block_id_tensor"), py::arg("cpu_block_id_tensor"),
           py::arg("cpu_kv_stride_in_bytes"),
           py::arg("cpu_layer_stride_in_bytes"),
           py::arg("cpu_block_stride_in_bytes"),
           py::arg("cpu_tp_stride_in_bytes"), py::arg("transfer_num_cta"),
           py::arg("is_host_to_device"), py::arg("use_ce_transfer"),
           py::arg("layer_id"), py::arg("layer_granularity"), py::arg("kv_dim"),
           py::arg("num_kv_heads"),
           py::arg("cpu_size_table_tp_ptr"),
           py::arg("cpu_size_table_tp_rank_stride"),
           py::arg("cpu_size_table_block_stride"),
           py::arg("cpu_size_table_layer_stride"));
#endif // FLEXKV_ENABLE_NVCOMP

#ifdef FLEXKV_ENABLE_GDS
  py::class_<flexkv::TPGDSTransferThreadGroup>(m, "TPGDSTransferThreadGroup")
      .def(py::init<int, const std::vector<int64_t> &, int,
                    std::map<int, std::vector<std::string>> &, int,
                    const std::vector<int64_t> &, const std::vector<int64_t> &,
                    const std::vector<int64_t> &, const std::vector<int64_t> &,
                    const std::vector<int64_t> &>(),
           py::arg("num_gpus"), py::arg("gpu_block_ptrs_flat"),
           py::arg("num_tensors_per_gpu"), py::arg("ssd_files"),
           py::arg("num_layers"),
           py::arg("gpu_kv_strides_in_bytes"),
           py::arg("gpu_block_strides_in_bytes"),
           py::arg("gpu_layer_strides_in_bytes"),
           py::arg("gpu_chunk_sizes_in_bytes"), py::arg("gpu_device_ids"))
      .def("tp_group_transfer",
           &flexkv::TPGDSTransferThreadGroup::tp_group_transfer,
           py::arg("gpu_block_id_tensor"), py::arg("ssd_block_id_tensor"),
           py::arg("ssd_layer_stride_in_bytes"),
           py::arg("ssd_kv_stride_in_bytes"),
           py::arg("ssd_block_stride_in_bytes"),
           py::arg("ssd_tp_stride_in_bytes"), py::arg("num_blocks_per_file"),
           py::arg("is_read"), py::arg("layer_id"),
           py::arg("layer_granularity"), py::arg("kv_dim"),
           py::arg("num_kv_heads") = 1);
#endif

  // Add Hasher class binding
  py::class_<flexkv::Hasher>(m, "Hasher")
      .def(py::init<>())
      .def("reset", &flexkv::Hasher::reset)
      .def("update",
           py::overload_cast<const torch::Tensor &>(&flexkv::Hasher::update),
           "Update the hasher with a tensor", py::arg("input"))
      .def("update",
           py::overload_cast<const void *, size_t>(&flexkv::Hasher::update),
           "Update the hasher with pointer and size", py::arg("input"),
           py::arg("size"))
      .def("digest", [](flexkv::Hasher &self) -> py::int_ {
        const flexkv::HashType h = self.digest();
        uint64_t words[2] = {h.lo, h.hi};
        PyObject *obj = _PyLong_FromByteArray(
            reinterpret_cast<const unsigned char *>(words), sizeof(words),
            /*little_endian=*/1, /*is_signed=*/0);
        if (obj == nullptr) {
          throw py::error_already_set();
        }
        return py::reinterpret_steal<py::int_>(obj);
      }, "Return the 128-bit hash value as an unsigned Python int");
#ifdef FLEXKV_ENABLE_CFS
  py::class_<flexkv::Pcfs>(m, "Pcfs")
      .def(py::init<const std::string &, uint32_t, const std::string &, bool,
                    const uint64_t>())
      .def("init", &flexkv::Pcfs::init)
      .def("destroy", &flexkv::Pcfs::destroy)
      .def("lookup_or_create_file", &flexkv::Pcfs::lookup_or_create_file,
           py::arg("filename"), py::arg("file_size"), py::arg("need_create"),
           py::call_guard<py::gil_scoped_release>())
      .def("open", &flexkv::Pcfs::open)
      .def("close", &flexkv::Pcfs::close)
      .def("write", &flexkv::Pcfs::write)
      .def("read", &flexkv::Pcfs::read);
  // .def("mkdir", &flexkv::Pcfs::mkdir)
  // .def("lookup", &flexkv::Pcfs::lookup);
  m.def("set_pcfs_instance", &flexkv::set_pcfs_instance,
        "Set the global Pcfs instance from a pointer", py::arg("pcfs"));

  m.def("call_pcfs_read", &flexkv::call_pcfs_read, "Call Pcfs::read from C++",
        py::arg("file_nodeid"), py::arg("offset"), py::arg("buffer"),
        py::arg("size"), py::arg("thread_id"));

  m.def("call_pcfs_write", &flexkv::call_pcfs_write,
        "Call Pcfs::write from C++", py::arg("file_nodeid"), py::arg("offset"),
        py::arg("buffer"), py::arg("size"), py::arg("thread_id"));

  m.def("shared_transfer_kv_blocks_remote_read",
        &shared_transfer_kv_blocks_remote_read_binding,
        "Shared transfer KV blocks from remote PCFS to CPU memory",
        py::arg("file_nodeid_list"), py::arg("cfs_blocks_partition_list"),
        py::arg("cpu_blocks_partition_list"), py::arg("cpu_layer_id_list"),
        py::arg("cpu_tensor_ptr"), py::arg("cpu_layer_stride_in_bytes"),
        py::arg("cpu_kv_stride_in_bytes"), py::arg("cfs_layer_stride_in_bytes"),
        py::arg("cfs_block_stride_in_bytes"), py::arg("cfs_kv_stride_in_bytes"),
        py::arg("block_size_in_bytes"),         py::arg("total_layers"),
        py::arg("kv_dim") = 2,
        py::arg("num_threads_per_file") = 8);
#endif

  py::class_<flexkv::CRadixTreeIndex>(m, "CRadixTreeIndex")
      .def(py::init([](int tokens_per_block, unsigned int max_num_blocks,
                       int hit_reward_seconds, std::string eviction_policy,
                       int protected_threshold) {
             auto policy = flexkv::parse_eviction_policy(eviction_policy);
             return new flexkv::CRadixTreeIndex(
                 tokens_per_block, max_num_blocks, hit_reward_seconds, policy,
                 protected_threshold);
           }),
           py::arg("tokens_per_block"), py::arg("max_num_blocks") = 1000000,
           py::arg("hit_reward_seconds") = 0,
           py::arg("eviction_policy") = "lru",
           py::arg("protected_threshold") = 2)
      .def("is_empty", &flexkv::CRadixTreeIndex::is_empty)
      .def("reset", &flexkv::CRadixTreeIndex::reset)
      .def("lock", &flexkv::CRadixTreeIndex::lock, py::arg("node"))
      .def("unlock", &flexkv::CRadixTreeIndex::unlock, py::arg("node"))
      .def("unlock_and_prune", &flexkv::CRadixTreeIndex::unlock_and_prune, py::arg("node"))
      .def("prune_aborted_prefix", &flexkv::CRadixTreeIndex::prune_aborted_prefix,
           py::arg("block_hashes"), py::arg("num_blocks"))
      .def("drain_pruned_blocks", &flexkv::CRadixTreeIndex::drain_pruned_blocks)
      .def("set_ready", &flexkv::CRadixTreeIndex::set_ready, py::arg("node"),
           py::arg("ready"), py::arg("ready_length"))
      .def("insert", &flexkv::CRadixTreeIndex::insert,
           py::return_value_policy::reference, py::arg("physical_block_ids"),
           py::arg("block_hashes"), py::arg("num_blocks"),
           py::arg("num_insert_blocks"), py::arg("ready") = true,
           py::arg("node") = nullptr, py::arg("num_matched_blocks") = -1,
           py::arg("last_node_matched_length") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("evict",
           py::overload_cast<torch::Tensor &, int>(
               &flexkv::CRadixTreeIndex::evict),
           py::arg("evicted_blocks"), py::arg("num_evicted"),
           py::call_guard<py::gil_scoped_release>())
      .def("evict",
           py::overload_cast<torch::Tensor &, torch::Tensor &, int>(
               &flexkv::CRadixTreeIndex::evict),
           py::arg("evicted_blocks"), py::arg("evicted_block_hashes"),
           py::arg("num_evicted"), py::call_guard<py::gil_scoped_release>())
      .def("remove_unready_leaf",
           &flexkv::CRadixTreeIndex::remove_unready_leaf, py::arg("node"),
           py::arg("freed_blocks"), py::call_guard<py::gil_scoped_release>())
      .def("total_cached_blocks", &flexkv::CRadixTreeIndex::total_cached_blocks)
      .def("total_unready_blocks",
           &flexkv::CRadixTreeIndex::total_unready_blocks)
      .def("total_ready_blocks", &flexkv::CRadixTreeIndex::total_ready_blocks)
      .def("match_prefix", &flexkv::CRadixTreeIndex::match_prefix,
           py::arg("block_hashes"), py::arg("num_blocks"),
           py::arg("update_cache_info"),
           py::call_guard<py::gil_scoped_release>())
      .def("drain_freed_mamba_slots",
           &flexkv::CRadixTreeIndex::drain_freed_mamba_slots)
      .def("set_mamba", &flexkv::CRadixTreeIndex::set_mamba,
           py::arg("node"), py::arg("slot"))
      .def("promote_mamba", &flexkv::CRadixTreeIndex::promote_mamba,
           py::arg("node"))
      .def("evict_mamba", &flexkv::CRadixTreeIndex::evict_mamba,
           py::arg("evicted_full_blocks"), py::arg("num_mamba_evicted"),
           py::call_guard<py::gil_scoped_release>())
      .def("drain_freed_swa_slots",
           &flexkv::CRadixTreeIndex::drain_freed_swa_slots)
      // ===== SWA node-mount: store-side mount + SWA-only eviction =====
      .def("set_swa", &flexkv::CRadixTreeIndex::set_swa, py::arg("node"),
           py::arg("slot"))
      .def("promote_swa", &flexkv::CRadixTreeIndex::promote_swa,
           py::arg("node"))
      .def("evict_swa", &flexkv::CRadixTreeIndex::evict_swa,
           py::arg("evicted_full_blocks"), py::arg("num_swa_evicted"),
           py::call_guard<py::gil_scoped_release>())
      // ===== SWA dual lock (full + swa), tree-level walk (design §7) =====
      .def("inc_lock_ref", &flexkv::CRadixTreeIndex::inc_lock_ref,
           py::arg("node"), py::return_value_policy::reference)
      .def("dec_lock_ref", &flexkv::CRadixTreeIndex::dec_lock_ref,
           py::arg("node"), py::arg("swa_boundary") = nullptr,
           py::arg("skip_swa") = false)
      .def("dec_swa_lock_only", &flexkv::CRadixTreeIndex::dec_swa_lock_only,
           py::arg("swa_boundary"));

  py::class_<flexkv::CRadixNode>(m, "CRadixNode")
      .def(py::init<flexkv::CRadixTreeIndex *, bool, int>())
      .def(py::init<flexkv::CRadixTreeIndex *, bool, int, bool>())
      .def("size", &flexkv::CRadixNode::size)
      .def("split", &flexkv::CRadixNode::split, py::arg("prefix_length"),
           py::return_value_policy::reference)
      .def("has_block_node_ids", &flexkv::CRadixNode::has_block_node_ids)
      // Structural / lock accessors — needed to assert the node-mount SWA
      // invariants (I1/I2/I3) from Python against the production CRadixTreeIndex
      // path (see tests/test_swa_node_mount.py). Previously only bound for
      // the P2P LocalRadixTree, so the non-P2P DSv4 build had no way to read
      // them and the C++ node-mount SWA path went untested.
      .def("is_leaf", &flexkv::CRadixNode::is_leaf)
      .def("num_children", &flexkv::CRadixNode::get_num_children)
      .def("get_lock_cnt", &flexkv::CRadixNode::get_lock_cnt)
      .def("lock", &flexkv::CRadixNode::lock)
      .def("unlock", &flexkv::CRadixNode::unlock)
      .def("has_swa", &flexkv::CRadixNode::has_swa)
      .def("has_mamba", &flexkv::CRadixNode::has_mamba)
      .def_property("mamba_host_slot", &flexkv::CRadixNode::get_mamba_host_slot,
                    &flexkv::CRadixNode::set_mamba_host_slot)
      .def_property("mamba_tombstone", &flexkv::CRadixNode::get_mamba_tombstone,
                    &flexkv::CRadixNode::set_mamba_tombstone)
      .def_property_readonly("mamba_lock_ref",
                            &flexkv::CRadixNode::get_mamba_lock_ref)
      .def("inc_mamba_lock_ref", &flexkv::CRadixNode::inc_mamba_lock_ref)
      .def("dec_mamba_lock_ref", &flexkv::CRadixNode::dec_mamba_lock_ref)
      .def_property_readonly("parent", &flexkv::CRadixNode::get_parent,
                             py::return_value_policy::reference)
      // ===== SWA accessors (node-attached SWA state) =====
      .def_property("swa_host_slot", &flexkv::CRadixNode::get_swa_host_slot,
                    &flexkv::CRadixNode::set_swa_host_slot)
      .def_property("swa_tombstone", &flexkv::CRadixNode::get_swa_tombstone,
                    &flexkv::CRadixNode::set_swa_tombstone)
      .def_property_readonly("swa_lock_ref",
                             &flexkv::CRadixNode::get_swa_lock_ref)
      .def("inc_swa_lock_ref", &flexkv::CRadixNode::inc_swa_lock_ref)
      .def("dec_swa_lock_ref", &flexkv::CRadixNode::dec_swa_lock_ref);

  py::class_<flexkv::CMatchResult, std::shared_ptr<flexkv::CMatchResult>>(
      m, "CMatchResult")
      .def(py::init<int, int, int, flexkv::CRadixNode *, flexkv::CRadixNode *,
                    torch::Tensor, torch::Tensor>())
      .def_readonly("last_ready_node", &flexkv::CMatchResult::last_ready_node)
      .def_readonly("last_node", &flexkv::CMatchResult::last_node)
      .def_readonly("physical_blocks", &flexkv::CMatchResult::physical_blocks)
      .def_readonly("block_node_ids", &flexkv::CMatchResult::block_node_ids)
      .def_readonly("num_ready_matched_blocks",
                    &flexkv::CMatchResult::num_ready_matched_blocks)
      .def_readonly("num_matched_blocks",
                    &flexkv::CMatchResult::num_matched_blocks)
      .def_readonly("last_node_matched_length",
                    &flexkv::CMatchResult::last_node_matched_length)
      // ===== SWA node-mount: deepest ready node carrying a live SWA slot =====
      .def_readonly("last_swa_node", &flexkv::CMatchResult::last_swa_node,
                    py::return_value_policy::reference)
      .def_readonly("swa_hit_blocks", &flexkv::CMatchResult::swa_hit_blocks)
      .def_readonly("last_mamba_node", &flexkv::CMatchResult::last_mamba_node,
                    py::return_value_policy::reference)
      .def_readonly("mamba_hit_blocks", &flexkv::CMatchResult::mamba_hit_blocks);
#ifdef FLEXKV_ENABLE_GDS
  // Add GDS Manager class binding
  py::class_<GDSManager>(m, "GDSManager")
      .def(py::init<std::map<int, std::vector<std::string>> &, int, int>(),
           "Initialize GDS Manager with device-organized files",
           py::arg("ssd_files"), py::arg("num_devices"),
           py::arg("round_robin") = 1)
      .def("is_ready", &GDSManager::is_ready,
           "Check if GDS manager is ready for operations")
      .def("get_last_error", &GDSManager::get_last_error,
           "Get the last error message")
      .def("add_file", &GDSManager::add_file,
           "Add and register a file with GDS (creates with O_DIRECT)",
           py::arg("filename"))
      .def("remove_file", &GDSManager::remove_file,
           "Remove and unregister a file from GDS", py::arg("filename"))
      .def("write", &gds_write_binding, "Write data from GPU memory to file",
           py::arg("filename"), py::arg("gpu_data"), py::arg("file_offset") = 0)
      .def("read", &gds_read_binding, "Read data from file to GPU memory",
           py::arg("filename"), py::arg("gpu_buffer"),
           py::arg("file_offset") = 0)
      .def("write_async", &gds_write_async_binding,
           "Write data from GPU memory to file asynchronously",
           py::arg("filename"), py::arg("gpu_data"), py::arg("file_offset") = 0)
      .def("read_async", &gds_read_async_binding,
           "Read data from file to GPU memory asynchronously",
           py::arg("filename"), py::arg("gpu_buffer"),
           py::arg("file_offset") = 0)
      .def("batch_write", &gds_batch_write_binding, "Batch write operations",
           py::arg("operations"))
      .def("batch_read", &gds_batch_read_binding, "Batch read operations",
           py::arg("operations"))
      .def("batch_synchronize", &GDSManager::batch_synchronize,
           "Wait for batch operations to complete", py::arg("batch_id"))
      .def("synchronize", &GDSManager::synchronize,
           "Synchronize all internal CUDA streams")
      .def("get_file_count", &GDSManager::get_file_count,
           "Get number of files currently managed")
      .def("get_num_devices", &GDSManager::get_num_devices,
           "Get number of devices")
      .def("get_num_files_per_device", &GDSManager::get_num_files_per_device,
           "Get number of files per device")
      .def("get_round_robin", &GDSManager::get_round_robin,
           "Get round-robin granularity")
      .def("get_file_paths", &GDSManager::get_file_paths,
           "Get file paths for a specific device", py::arg("device_id"))
      .def("create_gds_file", &create_gds_file_binding,
           "Create and register a GDS file with specified size",
           py::arg("filename"), py::arg("file_size"));
#endif

#ifdef FLEXKV_ENABLE_P2P
  // Distributed KV cache (P2P/Redis): BlockMeta, RedisMetaChannel,
  // LocalRadixTree, DistributedRadixTree, RefRadixTree
  py::class_<flexkv::BlockMeta>(m, "BlockMeta")
      .def(py::init<>())
      .def_readwrite("ph", &flexkv::BlockMeta::ph)
      .def_readwrite("pb", &flexkv::BlockMeta::pb)
      .def_readwrite("nid", &flexkv::BlockMeta::nid)
      .def_readwrite("hash", &flexkv::BlockMeta::hash)
      .def_readwrite("lt", &flexkv::BlockMeta::lt)
      .def_readwrite("state", &flexkv::BlockMeta::state);

  py::class_<flexkv::LockFreeQueue<int>>(m, "IntQueue")
      .def(py::init<>())
      .def(
          "push",
          [](flexkv::LockFreeQueue<int> &q, int value) { q.push(value); },
          py::arg("value"))
      .def("pop", [](flexkv::LockFreeQueue<int> &q) {
        int value = 0;
        bool ok = q.pop(value);
        return py::make_tuple(ok, value);
      });

  py::class_<flexkv::RedisMetaChannel>(m, "RedisMetaChannel")
      .def(py::init<const std::string &, int, uint32_t, const std::string &,
                    const std::string &, const std::string &>(),
           py::arg("host"), py::arg("port"), py::arg("node_id"),
           py::arg("local_ip"), py::arg("blocks_key") = std::string("blocks"),
           py::arg("password") = std::string(""))
      .def("connect", &flexkv::RedisMetaChannel::connect)
      .def("get_node_id", &flexkv::RedisMetaChannel::get_node_id)
      .def("get_local_ip", &flexkv::RedisMetaChannel::get_local_ip)
      .def("make_block_key", &flexkv::RedisMetaChannel::make_block_key,
           py::arg("node_id"), py::arg("hash"))
      .def("publish_one",
           [](flexkv::RedisMetaChannel &ch, const flexkv::BlockMeta &m) {
             return ch.publish(m);
           })
      .def(
          "publish_batch",
          [](flexkv::RedisMetaChannel &ch,
             const std::vector<flexkv::BlockMeta> &metas,
             size_t batch_size) { return ch.publish(metas, batch_size); },
          py::arg("metas"), py::arg("batch_size") = 100)
      .def(
          "load",
          [](flexkv::RedisMetaChannel &ch, size_t max_items) {
            std::vector<flexkv::BlockMeta> out;
            ch.load(out, max_items);
            return out;
          },
          py::arg("max_items"))
      .def("renew_node_leases",
           py::overload_cast<uint32_t, uint64_t, size_t>(
               &flexkv::RedisMetaChannel::renew_node_leases),
           py::arg("node_id"), py::arg("new_lt"), py::arg("batch_size") = 200)
      .def(
          "renew_node_leases_with_hashes",
          [](flexkv::RedisMetaChannel &ch, uint32_t node_id, uint64_t new_lt,
             const std::vector<int64_t> &hashes, size_t batch_size) {
            std::list<int64_t> l(hashes.begin(), hashes.end());
            return ch.renew_node_leases(node_id, new_lt, l, batch_size);
          },
          py::arg("node_id"), py::arg("new_lt"), py::arg("hashes"),
          py::arg("batch_size") = 200)
      .def(
          "list_keys",
          [](flexkv::RedisMetaChannel &ch, const std::string &pattern) {
            std::vector<std::string> keys;
            ch.list_keys(pattern, keys);
            return keys;
          },
          py::arg("pattern"))
      .def("list_node_keys",
           [](flexkv::RedisMetaChannel &ch) {
             std::vector<std::string> keys;
             ch.list_node_keys(keys);
             return keys;
           })
      .def(
          "list_block_keys",
          [](flexkv::RedisMetaChannel &ch, uint32_t node_id) {
            std::vector<std::string> keys;
            ch.list_block_keys(node_id, keys);
            return keys;
          },
          py::arg("node_id"))
      .def(
          "hmget_field_for_keys",
          [](flexkv::RedisMetaChannel &ch, const std::vector<std::string> &keys,
             const std::string &field) {
            std::vector<std::string> values;
            ch.hmget_field_for_keys(keys, field, values);
            return values;
          },
          py::arg("keys"), py::arg("field"))
      .def(
          "hmget_two_fields_for_keys",
          [](flexkv::RedisMetaChannel &ch, const std::vector<std::string> &keys,
             const std::string &f1, const std::string &f2) {
            std::vector<std::pair<std::string, std::string>> out;
            ch.hmget_two_fields_for_keys(keys, f1, f2, out);
            return out;
          },
          py::arg("keys"), py::arg("field1"), py::arg("field2"))
      .def(
          "load_metas_by_keys",
          [](flexkv::RedisMetaChannel &ch,
             const std::vector<std::string> &keys) {
            std::vector<flexkv::BlockMeta> out;
            ch.load_metas_by_keys(keys, out);
            return out;
          },
          py::arg("keys"))
      .def(
          "update_block_state_batch",
          [](flexkv::RedisMetaChannel &ch, uint32_t node_id,
             const std::vector<int64_t> &hashes, int state, size_t batch_size) {
            std::deque<int64_t> dq(hashes.begin(), hashes.end());
            return ch.update_block_state_batch(node_id, &dq, state, batch_size);
          },
          py::arg("node_id"), py::arg("hashes"), py::arg("state"),
          py::arg("batch_size") = 200)
      .def(
          "delete_blockmeta_batch",
          [](flexkv::RedisMetaChannel &ch, uint32_t node_id,
             const std::vector<int64_t> &hashes, size_t batch_size) {
            std::deque<int64_t> dq(hashes.begin(), hashes.end());
            return ch.delete_blockmeta_batch(node_id, &dq, batch_size);
          },
          py::arg("node_id"), py::arg("hashes"), py::arg("batch_size") = 200)
      .def("delete_node_blocks", &flexkv::RedisMetaChannel::delete_node_blocks,
           py::arg("node_id"), py::arg("batch_size") = 200)
      .def("has_any_block_keys", [](flexkv::RedisMetaChannel &ch) {
        bool has_keys = false;
        if (!ch.has_any_block_keys(has_keys)) {
          throw std::runtime_error("Failed to scan Redis block metadata");
        }
        return has_keys;
      })
      .def("begin_reset_barrier", [](flexkv::RedisMetaChannel &ch,
                                      uint64_t ttl_ms) {
        uint64_t epoch = 0;
        if (!ch.begin_reset_barrier(ttl_ms, epoch)) {
          throw std::runtime_error("Failed to begin Redis reset barrier");
        }
        return epoch;
      }, py::arg("ttl_ms"))
      .def("mark_reset_barrier_arrival",
           &flexkv::RedisMetaChannel::mark_reset_barrier_arrival,
           py::arg("epoch"), py::arg("ttl_ms"))
      .def("is_reset_barrier_ready", [](flexkv::RedisMetaChannel &ch,
                                         uint64_t epoch) {
        bool ready = false;
        if (!ch.is_reset_barrier_ready(epoch, ready)) {
          throw std::runtime_error("Failed to inspect Redis reset barrier");
        }
        return ready;
      }, py::arg("epoch"))
      .def("finish_reset_barrier",
           &flexkv::RedisMetaChannel::finish_reset_barrier,
           py::arg("epoch"));

  py::class_<flexkv::LocalRadixTree, flexkv::CRadixTreeIndex>(m,
                                                              "LocalRadixTree")
      .def(py::init<int, unsigned int, uint32_t, uint32_t, uint32_t, uint32_t,
                    uint32_t, uint32_t, uint32_t, std::string, int>(),
           py::arg("tokens_per_block"), py::arg("max_num_blocks") = 1000000u,
           py::arg("lease_ttl_ms") = 100000, py::arg("renew_lease_ms") = 0,
           py::arg("refresh_batch_size") = 256, py::arg("idle_sleep_ms") = 10,
           py::arg("safety_ttl_ms") = 100,
           py::arg("swap_block_threshold") = 1024,
           py::arg("hit_reward_seconds") = 0,
           py::arg("eviction_policy") = "lru",
           py::arg("protected_threshold") = 2)
      .def("set_meta_channel", &flexkv::LocalRadixTree::set_meta_channel,
           py::arg("channel"))
      .def("start", &flexkv::LocalRadixTree::start, py::arg("channel"))
      .def("stop", &flexkv::LocalRadixTree::stop)
      .def("insert_and_publish", &flexkv::LocalRadixTree::insert_and_publish,
           py::arg("node"))
      .def("insert", &flexkv::LocalRadixTree::insert,
           py::return_value_policy::reference, py::arg("physical_block_ids"),
           py::arg("block_hashes"), py::arg("num_blocks"),
           py::arg("num_insert_blocks"), py::arg("ready") = true,
           py::arg("node") = nullptr, py::arg("num_matched_blocks") = -1,
           py::arg("last_node_matched_length") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("evict",
           py::overload_cast<torch::Tensor &, int>(
               &flexkv::LocalRadixTree::evict),
           py::arg("evicted_blocks"), py::arg("num_evicted"),
           py::call_guard<py::gil_scoped_release>())
      .def("evict",
           py::overload_cast<torch::Tensor &, torch::Tensor &, int>(
               &flexkv::LocalRadixTree::evict),
           py::arg("evicted_blocks"), py::arg("evicted_block_hashes"),
           py::arg("num_evicted"), py::call_guard<py::gil_scoped_release>())
      .def("match_prefix", &flexkv::LocalRadixTree::match_prefix,
           py::arg("block_hashes"), py::arg("num_blocks"),
           py::arg("update_cache_info") = true,
           py::call_guard<py::gil_scoped_release>())
      .def("total_unready_blocks",
           &flexkv::LocalRadixTree::total_unready_blocks)
      .def("total_ready_blocks", &flexkv::LocalRadixTree::total_ready_blocks)
      .def("total_cached_blocks", &flexkv::LocalRadixTree::total_cached_blocks)
      .def("total_node_num", &flexkv::LocalRadixTree::total_node_num)
      .def("reset", &flexkv::LocalRadixTree::reset,
           py::call_guard<py::gil_scoped_release>())
      .def("is_root", &flexkv::LocalRadixTree::is_root, py::arg("node"))
      .def("remove_node", &flexkv::LocalRadixTree::remove_node, py::arg("node"))
      .def("remove_leaf", &flexkv::LocalRadixTree::remove_leaf, py::arg("node"))
      .def("add_node", &flexkv::LocalRadixTree::add_node, py::arg("node"))
      .def("add_leaf", &flexkv::LocalRadixTree::add_leaf, py::arg("node"))
      .def("lock", &flexkv::LocalRadixTree::lock, py::arg("node"))
      .def("unlock", &flexkv::LocalRadixTree::unlock, py::arg("node"))
      .def("is_empty", &flexkv::LocalRadixTree::is_empty)
      .def("inc_node_count", &flexkv::LocalRadixTree::inc_node_count)
      .def("dec_node_count", &flexkv::LocalRadixTree::dec_node_count)
      .def("lease_pool_capacity", &flexkv::LocalRadixTree::lease_pool_capacity)
      .def("lease_pool_free_size", &flexkv::LocalRadixTree::lease_pool_free_size)
      .def("pending_queue_size", &flexkv::LocalRadixTree::pending_queue_size)
      .def("set_ready", &flexkv::LocalRadixTree::set_ready, py::arg("node"),
           py::arg("ready"), py::arg("ready_length") = -1);
  m.attr("LocalRadixTree")
      .cast<py::class_<flexkv::LocalRadixTree, flexkv::CRadixTreeIndex>>()
      .def("drain_pending_queues",
           &flexkv::LocalRadixTree::drain_pending_queues);

  py::class_<flexkv::DistributedRadixTree>(m, "DistributedRadixTree")
      .def(py::init<int, unsigned int, uint32_t, size_t, uint32_t, uint32_t,
                    uint32_t, uint32_t>(),
           py::arg("tokens_per_block"), py::arg("max_num_blocks"),
           py::arg("node_id"), py::arg("refresh_batch_size") = 128,
           py::arg("rebuild_interval_ms") = 1000, py::arg("idle_sleep_ms") = 10,
           py::arg("lease_renew_ms") = 5000, py::arg("hit_reward_seconds") = 0)
      .def("start", &flexkv::DistributedRadixTree::start, py::arg("channel"))
      .def("stop", &flexkv::DistributedRadixTree::stop)
      .def("reset", &flexkv::DistributedRadixTree::reset,
           py::call_guard<py::gil_scoped_release>())
      .def("remote_tree_refresh",
           &flexkv::DistributedRadixTree::remote_tree_refresh,
           py::return_value_policy::reference)
      .def("match_prefix", &flexkv::DistributedRadixTree::match_prefix,
           py::arg("block_hashes"), py::arg("num_blocks"),
           py::arg("update_cache_info") = true,
           py::call_guard<py::gil_scoped_release>())
      .def("lock", &flexkv::DistributedRadixTree::lock, py::arg("node"))
      .def("unlock", &flexkv::DistributedRadixTree::unlock, py::arg("node"))
      .def("is_empty", &flexkv::DistributedRadixTree::is_empty)
      .def("set_ready", &flexkv::DistributedRadixTree::set_ready,
           py::arg("node"), py::arg("ready") = true,
           py::arg("ready_length") = -1);

  py::class_<flexkv::RefRadixTree, flexkv::CRadixTreeIndex>(m, "RefRadixTree")
      .def(py::init<int, unsigned int, uint32_t, uint32_t,
                    flexkv::LockFreeQueue<flexkv::QueuedNode> *,
                    flexkv::LeaseMetaMemPool *, uint64_t>(),
           py::arg("tokens_per_block"), py::arg("max_num_blocks") = 1000000u,
           py::arg("lease_renew_ms") = 5000, py::arg("hit_reward_seconds") = 0,
           py::arg("renew_lease_queue") = nullptr, py::arg("lt_pool") = nullptr,
           py::arg("generation") = 0)
      .def("dec_ref_cnt", &flexkv::RefRadixTree::dec_ref_cnt)
      .def("inc_ref_cnt", &flexkv::RefRadixTree::inc_ref_cnt)
      .def("get_generation", &flexkv::RefRadixTree::get_generation);
#endif

  flexkv::register_control_wait_bindings(m);

#ifdef FLEXKV_ENABLE_NVCOMP
  flexkv::register_common_compression_bindings(m);
  flexkv::register_ans_bindings(m);
#endif // FLEXKV_ENABLE_NVCOMP
}
