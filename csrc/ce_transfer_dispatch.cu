#include "transfer.cuh"

#include <torch/extension.h>

#include "ce_trace.h"
#include "ce_transfer.h"
#include "host_chunk_map.h"
#include "rocm_utils.h"
#include "transfer_kernels.cuh"

namespace flexkv {

// ROCm entry for transfer_kv_blocks. CE (SDMA) remains the default product path;
// use_ce_transfer=false launches the classic CTA kernel shared with CUDA
// (transfer_kernels.cuh).
template <BackendType Type>
void transfer_kv_blocks(
    int num_blocks, int start_layer_id, int num_layers, int64_t *gpu_block_ids,
    GTensorHandler gpu_tensor_handler, int64_t gpu_startoff_inside_chunks,
    int64_t *cpu_block_ids, void *cpu_ptr, int64_t cpu_kv_stride_in_bytes,
    int64_t cpu_layer_stride_in_bytes, int64_t cpu_block_stride_in_bytes,
    int64_t cpu_startoff_inside_chunks, int64_t chunk_size_in_bytes,
    cudaStream_t stream, int transfer_num_cta, bool is_host_to_device,
    bool use_ce_transfer, int kv_dim, int64_t gpu_block_stride_in_bytes,
    bool sync, const CETransferConfig &ce_config, bool enable_trace) {
  TORCH_CHECK(num_blocks >= 0 && num_layers >= 0,
              "num_blocks and num_layers must be non-negative");
  TORCH_CHECK(chunk_size_in_bytes > 0 &&
                  chunk_size_in_bytes % static_cast<int64_t>(sizeof(int64_t)) == 0,
              "chunk_size_in_bytes must be a positive multiple of 8");
  TORCH_CHECK(gpu_startoff_inside_chunks % static_cast<int64_t>(sizeof(int64_t)) == 0 &&
                  cpu_startoff_inside_chunks % static_cast<int64_t>(sizeof(int64_t)) == 0,
              "GPU and CPU transfer offsets must be multiples of 8");
  TORCH_CHECK(cpu_kv_stride_in_bytes % static_cast<int64_t>(sizeof(int64_t)) == 0 &&
                  cpu_layer_stride_in_bytes % static_cast<int64_t>(sizeof(int64_t)) == 0 &&
                  cpu_block_stride_in_bytes % static_cast<int64_t>(sizeof(int64_t)) == 0,
              "CPU strides must be multiples of 8");

  if (num_blocks == 0 || num_layers == 0) {
    return;
  }
  TORCH_CHECK(gpu_block_ids != nullptr && cpu_block_ids != nullptr && cpu_ptr != nullptr,
              "transfer buffers must not be null");
  TORCH_CHECK(kv_dim == 1 || kv_dim == 2,
              "kv_dim must be 1 (packed K/V) or 2 (separate K/V)");

  int64_t *cpu_ptr_int64 = reinterpret_cast<int64_t *>(cpu_ptr);
  const int64_t cpu_kv_stride_int64 =
      cpu_kv_stride_in_bytes / static_cast<int64_t>(sizeof(int64_t));
  const int64_t cpu_block_stride_int64 =
      cpu_block_stride_in_bytes / static_cast<int64_t>(sizeof(int64_t));
  const int64_t cpu_layer_stride_int64 =
      cpu_layer_stride_in_bytes / static_cast<int64_t>(sizeof(int64_t));
  const int64_t cpu_startoff_inside_chunks_int64 =
      cpu_startoff_inside_chunks / static_cast<int64_t>(sizeof(int64_t));
  const int64_t gpu_startoff_inside_chunks_int64 =
      gpu_startoff_inside_chunks / static_cast<int64_t>(sizeof(int64_t));

  if (!use_ce_transfer) {
    CEAnalysis analysis = analyze_ce_transfer(
        gpu_block_ids, cpu_block_ids, num_blocks, cpu_block_stride_in_bytes,
        chunk_size_in_bytes, gpu_block_stride_in_bytes);
    ce_trace_log(static_cast<int>(Type), is_host_to_device, num_blocks,
                 start_layer_id, num_layers, kv_dim,
                 chunk_size_in_bytes,
                 gpu_tensor_handler.gpu_kv_stride * (int64_t)sizeof(int64_t),
                 gpu_block_stride_in_bytes,
                 gpu_tensor_handler.gpu_layer_stride * (int64_t)sizeof(int64_t),
                 cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
                 cpu_block_stride_in_bytes, gpu_startoff_inside_chunks,
                 cpu_startoff_inside_chunks, ce_config, analysis,
                 false, CEPath::PER_BLOCK, gpu_block_ids, cpu_block_ids);
#if defined(FLEXKV_USE_ROCM)
    // Classic CTA kernels dereference host VAs from the CU. On MI3xx with
    // XNACK off, hipHostRegister'd pageable buffers are only GPU-visible via
    // the mapped device VA from hipHostGetDevicePointer (host VA != device VA).
    // pin_memory / hipHostMallocMapped typically return the same pointer.
    // CE/SDMA keeps using the original host pointers above.
    //
    // Chunked hipHostRegister makes each chunk's device VA independent (not
    // one linear mapping). When a chunk map is published for this CPU buffer,
    // pass the per-chunk device bases into the kernel; otherwise remap the
    // buffer base once and use linear addressing.
    auto map_host_for_classic = [](void *host_ptr, const char *name) -> void * {
      TORCH_CHECK(host_ptr != nullptr, "classic kernel null ", name);
      void *device_ptr = nullptr;
      TORCH_CHECK(
          cudaHostGetDevicePointer(&device_ptr, host_ptr, 0) == cudaSuccess &&
              device_ptr != nullptr,
          "cudaHostGetDevicePointer failed for ", name,
          ": host memory must be pinned or registered with Mapped");
      return device_ptr;
    };
    int64_t *classic_gpu_block_ids = reinterpret_cast<int64_t *>(
        map_host_for_classic(gpu_block_ids, "gpu_block_ids"));
    int64_t *classic_cpu_block_ids = reinterpret_cast<int64_t *>(
        map_host_for_classic(cpu_block_ids, "cpu_block_ids"));
    TORCH_CHECK(gpu_tensor_handler.gpu_tensor_ptrs != nullptr,
                "classic kernel null gpu_tensor_ptrs");
    int64_t **classic_gpu_tensor_ptrs = reinterpret_cast<int64_t **>(
        map_host_for_classic(gpu_tensor_handler.gpu_tensor_ptrs,
                             "gpu_tensor_ptrs"));
    GTensorHandler classic_handler = gpu_tensor_handler;
    classic_handler.gpu_tensor_ptrs = classic_gpu_tensor_ptrs;

    int64_t *classic_cpu_ptr = nullptr;
    char *const *cpu_device_chunk_bases = nullptr;
    int64_t cpu_reg_chunk_bytes = 0;
    int64_t cpu_host_view_byte_offset = 0;
    // Lookup is TLS-cached; device tables stay alive until unregister, which
    // device-synchronizes before freeing (no per-launch host-func keep-alive).
    const HostBufferChunkMap chunk_map =
        lookup_host_buffer_chunk_map(cpu_ptr_int64);
    if (chunk_map.host_base != nullptr && chunk_map.num_chunks > 1 &&
        chunk_map.device_chunk_bases != nullptr) {
      // Chunked mapping: kernel translates absolute host offsets via the table.
      // cpu_ptr is unused for CPU addressing in this mode (pass nullptr).
      // align_bytes=block_stride at register time makes each block (and thus each
      // transfer) fit in one register chunk, so the kernel needs no segment split.
      TORCH_CHECK(
          cpu_block_stride_in_bytes > 0 &&
              chunk_map.chunk_bytes % cpu_block_stride_in_bytes == 0,
          "chunked host-register size (", chunk_map.chunk_bytes,
          ") must be a multiple of cpu_block_stride (",
          cpu_block_stride_in_bytes,
          "); pass align_bytes=block_stride to cudaHostRegister");
      cpu_device_chunk_bases = chunk_map.device_chunk_bases;
      cpu_reg_chunk_bytes = chunk_map.chunk_bytes;
      cpu_host_view_byte_offset =
          reinterpret_cast<const char *>(cpu_ptr_int64) - chunk_map.host_base;
      TORCH_CHECK(cpu_host_view_byte_offset >= 0 &&
                      cpu_host_view_byte_offset < chunk_map.total_bytes,
                  "cpu_ptr is outside registered host buffer chunk map");

      // The kernel resolves one device base per transfer, so [start, start+copy)
      // must not cross a register-chunk boundary. chunk_bytes is a multiple of
      // the block stride, so it suffices that every (layer, kv) offset the
      // kernel can form stays inside a single block-stride window. Reducing the
      // layer/kv strides modulo the block stride covers both supported CPU
      // layouts: BLOCKFIRST keeps them inside a block, LAYERFIRST makes them
      // exact multiples of it.
      const int64_t block_span = cpu_block_stride_in_bytes;
      const int64_t max_layer_id =
          static_cast<int64_t>(start_layer_id) + num_layers - 1;
      const int64_t window_high =
          (cpu_host_view_byte_offset + cpu_startoff_inside_chunks) % block_span +
          max_layer_id * (cpu_layer_stride_in_bytes % block_span) +
          static_cast<int64_t>(kv_dim - 1) *
              (cpu_kv_stride_in_bytes % block_span) +
          chunk_size_in_bytes;
      TORCH_CHECK(
          window_high <= block_span,
          "classic transfer over a chunked host register would cross a register "
          "boundary: reaches byte ", window_high, " of a ", block_span,
          "-byte block window (cpu_layer_stride=", cpu_layer_stride_in_bytes,
          ", cpu_kv_stride=", cpu_kv_stride_in_bytes,
          ", start_layer_id=", start_layer_id, ", num_layers=", num_layers,
          ", kv_dim=", kv_dim, ", cpu_startoff=", cpu_startoff_inside_chunks,
          ", view_offset=", cpu_host_view_byte_offset,
          ", copy=", chunk_size_in_bytes, ")");
    } else {
      classic_cpu_ptr = reinterpret_cast<int64_t *>(
          map_host_for_classic(cpu_ptr_int64, "cpu_ptr"));
    }
    launch_classic_transfer_kv_blocks<Type>(
        num_blocks, start_layer_id, num_layers, classic_gpu_block_ids,
        classic_handler, gpu_startoff_inside_chunks, classic_cpu_block_ids,
        classic_cpu_ptr, cpu_kv_stride_int64, cpu_layer_stride_int64,
        cpu_block_stride_int64, cpu_startoff_inside_chunks, chunk_size_in_bytes,
        stream, transfer_num_cta, kv_dim, is_host_to_device,
        cpu_device_chunk_bases, cpu_reg_chunk_bytes,
        cpu_host_view_byte_offset);
    if (sync) {
      TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess,
                  "ROCm classic-kernel stream synchronization failed");
    }
    return;
#else
    launch_classic_transfer_kv_blocks<Type>(
        num_blocks, start_layer_id, num_layers, gpu_block_ids,
        gpu_tensor_handler, gpu_startoff_inside_chunks, cpu_block_ids,
        cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
        cpu_block_stride_int64, cpu_startoff_inside_chunks, chunk_size_in_bytes,
        stream, transfer_num_cta, kv_dim, is_host_to_device);
    if (sync) {
      TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess,
                  "ROCm classic-kernel stream synchronization failed");
    }
    return;
#endif
  }

  CETransferConfig rocm_ce_config = ce_config;
  // The CUDA memcpy2D fast path is intentionally disabled on ROCm until
  // independently tuned.
  rocm_ce_config.enable_memcpy2d = false;

  const CEAnalysis analysis = analyze_ce_transfer(
      gpu_block_ids, cpu_block_ids, num_blocks, cpu_block_stride_in_bytes,
      chunk_size_in_bytes, gpu_block_stride_in_bytes);

  if (!rocm_ce_config.path_opt_enabled) {
    ce_trace_log(static_cast<int>(Type), is_host_to_device,
                 num_blocks, start_layer_id, num_layers, kv_dim,
                 chunk_size_in_bytes,
                 gpu_tensor_handler.gpu_kv_stride * (int64_t)sizeof(int64_t),
                 gpu_block_stride_in_bytes,
                 gpu_tensor_handler.gpu_layer_stride * (int64_t)sizeof(int64_t),
                 cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
                 cpu_block_stride_in_bytes,
                 gpu_startoff_inside_chunks, cpu_startoff_inside_chunks,
                 rocm_ce_config, analysis, true, CEPath::PER_BLOCK,
                 gpu_block_ids, cpu_block_ids);
    ce_transfer_per_block<Type>(
        num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
        gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
        cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
        cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
        chunk_size_in_bytes, stream, is_host_to_device);
  } else {
    CEPath path;
    if (rocm_ce_config.force_path >= 0) {
      TORCH_CHECK(rocm_ce_config.force_path <= 4,
                  "force_path out of range [0,4]: ",
                  rocm_ce_config.force_path);
      path = static_cast<CEPath>(rocm_ce_config.force_path);
    } else {
      const bool is_full_block =
          static_cast<int64_t>(num_layers) * kv_dim * chunk_size_in_bytes ==
          cpu_block_stride_in_bytes;
      path = choose_path(analysis, rocm_ce_config, chunk_size_in_bytes,
                         is_host_to_device, is_full_block);
    }

    ce_trace_log(static_cast<int>(Type), is_host_to_device,
                 num_blocks, start_layer_id, num_layers, kv_dim,
                 chunk_size_in_bytes,
                 gpu_tensor_handler.gpu_kv_stride * (int64_t)sizeof(int64_t),
                 gpu_block_stride_in_bytes,
                 gpu_tensor_handler.gpu_layer_stride * (int64_t)sizeof(int64_t),
                 cpu_kv_stride_in_bytes, cpu_layer_stride_in_bytes,
                 cpu_block_stride_in_bytes,
                 gpu_startoff_inside_chunks, cpu_startoff_inside_chunks,
                 rocm_ce_config, analysis, true, path,
                 gpu_block_ids, cpu_block_ids);

    switch (path) {
      case CEPath::CONTIG_DIRECT:
        ce_transfer_contig_direct<Type>(
            num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_bytes, stream, is_host_to_device);
        break;
      case CEPath::SEGMENT_DIRECT:
        ce_transfer_segment_direct<Type>(
            num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_bytes, stream, is_host_to_device, analysis,
            rocm_ce_config);
        break;
      case CEPath::SEGMENT_SCATTER:
        ce_transfer_segment_scatter<Type>(
            num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_bytes, stream, is_host_to_device, analysis,
            rocm_ce_config);
        break;
      case CEPath::GATHER_SCATTER:
        ce_transfer_gather_scatter<Type>(
            num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_bytes, stream, is_host_to_device, analysis,
            rocm_ce_config);
        break;
      case CEPath::GATHER_DIRECT:
        ce_transfer_gather_direct<Type>(
            num_blocks, start_layer_id, num_layers, kv_dim, gpu_block_ids,
            gpu_tensor_handler, gpu_startoff_inside_chunks_int64, cpu_block_ids,
            cpu_ptr_int64, cpu_kv_stride_int64, cpu_layer_stride_int64,
            cpu_block_stride_int64, cpu_startoff_inside_chunks_int64,
            chunk_size_in_bytes, stream, is_host_to_device, analysis,
            rocm_ce_config);
        break;
      default:
        break;
    }
  }

  if (sync) {
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess,
                "ROCm CE stream synchronization failed");
  }
  (void)enable_trace;
}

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
