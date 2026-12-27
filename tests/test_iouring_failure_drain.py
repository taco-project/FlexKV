"""Regression tests for io_uring error-path drain and SQE/iovec lifetime.

Compiles a small C++ probe against csrc/transfer_ssd.{h,cpp} (no GPU needed) so
we can deterministically hold io_uring in-flight slots with streaming FIFO
reads (pread offset = -1) and then drive transfer_kv_blocks_ssd down its
fallback-and-throw error paths.
"""
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def iouring_drain_probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    try:
        import torch
        import torch.utils.cpp_extension as cpp_ext
    except Exception as exc:  # pragma: no cover - torch missing
        pytest.skip(f"torch C++ headers unavailable: {exc}")

    root = Path(__file__).resolve().parents[1]
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    py_inc = sysconfig.get_path("include")
    py_libdir = sysconfig.get_config_var("LIBDIR")
    py_ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    py_lib = (
        py_ldlib[3:-3]
        if py_ldlib.startswith("lib") and py_ldlib.endswith(".so")
        else None
    )

    directory = tmp_path_factory.mktemp("iouring-drain")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

namespace {
constexpr size_t kIoBytes = 4096;
constexpr int kRingEntries = 16;
constexpr int kPreloadReads = 15;  // leaves exactly 1 SQE slot of headroom

void fill_file(const std::string &path, size_t size) {
  int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  if (fd < 0) { perror("open data"); std::abort(); }
  std::vector<char> buf(8192);
  for (size_t off = 0; off < size; off += buf.size()) {
    size_t n = size - off < buf.size() ? size - off : buf.size();
    memset(buf.data(), int(0x40 + (off / 8192)) & 0xFF, n);
    if (write(fd, buf.data(), n) != (ssize_t)n) { perror("write data"); std::abort(); }
  }
  close(fd);
}

void preload_fifo_reads(flexkv::IOUring &ring, int fifo_fd, void **fifo_buf) {
  if (posix_memalign(fifo_buf, 4096, kPreloadReads * kIoBytes) != 0) {
    std::fprintf(stderr, "posix_memalign failed\n"); std::abort();
  }
  for (int i = 0; i < kPreloadReads; ++i) {
    // offset = -1 => streaming read on pipe, blocks until data arrives.
    int rc = ring.prep_read(fifo_fd, static_cast<char *>(*fifo_buf) + i * kIoBytes,
                            kIoBytes, static_cast<uint64_t>(-1));
    if (rc != 0) {
      std::fprintf(stderr, "preload prep_read %d failed rc=%d\n", i, rc);
      std::abort();
    }
  }
  if (ring.submit() != 0) { std::fprintf(stderr, "preload submit failed\n"); std::abort(); }
}

bool check_bytes(const torch::Tensor &t, int64_t offset, size_t len, unsigned char expected) {
  const unsigned char *p = static_cast<const unsigned char *>(t.data_ptr()) + offset;
  for (size_t i = 0; i < len; ++i) {
    if (p[i] != expected) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(20);  // never hang forever: fail hard if drain leaks an inflight wait

  if (argc != 3) return 2;
  std::string mode = argv[1];
  std::string dir = argv[2];
  const std::string data_path = dir + "/data.bin";
  const std::string fifo_path = dir + "/pipe.fifo";
  const size_t file_size = (mode == "iov-arena") ? 4096 : 32768;
  fill_file(data_path, file_size);
  if (mkfifo(fifo_path.c_str(), 0600) != 0) { perror("mkfifo"); return 2; }

  int fifo_fd = open(fifo_path.c_str(), O_RDWR);
  if (fifo_fd < 0) { perror("open fifo"); return 2; }

  std::map<int, std::vector<std::string>> files;
  files[0] = {data_path};
  flexkv::SSDIOCTX ioctx(files, 1, kRingEntries, 0);
  flexkv::IOUring &ring = ioctx.get_iouring();
  if (!ring.enabled()) {
    std::fprintf(stderr, "io_uring unavailable\n");
    return 77;
  }

  void *fifo_buf = nullptr;
  preload_fifo_reads(ring, fifo_fd, &fifo_buf);

  // Feed exactly kPreloadReads * 4096 bytes after a delay so the FIFO reads
  // stay uncompleted while transfer_kv_blocks_ssd runs and fails.
  std::thread writer([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    std::vector<char> payload(kPreloadReads * kIoBytes, 0x55);
    size_t off = 0;
    while (off < payload.size()) {
      ssize_t w = write(fifo_fd, payload.data() + off, payload.size() - off);
      if (w <= 0) { perror("fifo write"); break; }
      off += static_cast<size_t>(w);
    }
  });

  torch::Tensor cpu_tensor = torch::zeros({8 * 8192}, torch::kUInt8);
  torch::Tensor layer_ids = torch::tensor({int32_t(0)}, torch::kInt32);

  bool threw = false;
  try {
    if (mode == "stale-sqe") {
      // Block-first path: block 0 (ssd_off 0) preps into ring; block 4
      // (ssd_off 32768 == EOF) finds ring full, falls back to pread which hits
      // EOF and throws with 1 SQE already sitting in prepared[].
      torch::Tensor ssd_ids = torch::tensor({int64_t(0), int64_t(4)}, torch::kInt64);
      torch::Tensor cpu_ids = torch::tensor({int64_t(0), int64_t(1)}, torch::kInt64);
      flexkv::transfer_kv_blocks_ssd(
          ioctx, layer_ids, reinterpret_cast<int64_t>(cpu_tensor.data_ptr()),
          ssd_ids, cpu_ids, /*cpu_layer_stride=*/4096, /*cpu_kv_stride=*/4096,
          /*ssd_layer_stride=*/4096, /*ssd_kv_stride=*/4096,
          /*chunk_size=*/4096, /*block_stride=*/8192, /*is_read=*/true,
          /*num_blocks_per_file=*/4, /*round_robin=*/1, /*num_threads=*/1,
          /*kv_dim=*/1, /*ssd_io_opt=*/true);
    } else if (mode == "iov-arena") {
      // Fragmented layer-first path: segment 1 (ssd_off 0) preps readv into
      // iov_arena; segment 2 (ssd_off 8192 > EOF 4096) fails fallback preadv.
      torch::Tensor ssd_ids = torch::tensor({int64_t(0), int64_t(2)}, torch::kInt64);
      torch::Tensor cpu_ids = torch::tensor({int64_t(0), int64_t(2)}, torch::kInt64);
      flexkv::transfer_kv_blocks_ssd(
          ioctx, layer_ids, reinterpret_cast<int64_t>(cpu_tensor.data_ptr()),
          ssd_ids, cpu_ids, /*cpu_layer_stride=*/4096, /*cpu_kv_stride=*/4096,
          /*ssd_layer_stride=*/4096, /*ssd_kv_stride=*/4096,
          /*chunk_size=*/4096, /*block_stride=*/4096, /*is_read=*/true,
          /*num_blocks_per_file=*/4, /*round_robin=*/1, /*num_threads=*/1,
          /*kv_dim=*/1, /*ssd_io_opt=*/true);
    } else {
      return 2;
    }
  } catch (const std::exception &e) {
    threw = true;
    std::fprintf(stderr, "expected transfer exception: %s\n", e.what());
  }

  writer.join();
  if (!threw) {
    std::fprintf(stderr, "expected transfer_kv_blocks_ssd to throw\n");
    return 1;
  }

  // Poison freed iovec storage so a stale readv SQE left behind by the failed
  // call will point its target buffer at decoy, making any later submit of the
  // stale SQE observable without relying on wild addresses.
  char decoy[8192];
  memset(decoy, 0xAA, sizeof(decoy));
  std::vector<void *> spray;
  for (int i = 0; i < 2000; ++i) {
    void *chunk = malloc(128);
    struct { void *base; size_t len; } pair = {decoy, kIoBytes};
    for (int j = 0; j < 8; ++j)
      memcpy(static_cast<char *>(chunk) + j * 16, &pair, sizeof(pair));
    spray.push_back(chunk);
  }

  memset(cpu_tensor.data_ptr(), 0xAA, 8 * 8192);

  // A subsequent, completely valid transfer on the same SSDIOCTX must succeed
  // and must not flush SQEs/iovecs left over from the failed call.
  torch::Tensor ok_ssd = torch::tensor({int64_t(0)}, torch::kInt64);
  torch::Tensor ok_cpu = torch::tensor({int64_t(3)}, torch::kInt64);
  bool second_failed = false;
  try {
    flexkv::transfer_kv_blocks_ssd(
        ioctx, layer_ids, reinterpret_cast<int64_t>(cpu_tensor.data_ptr()),
        ok_ssd, ok_cpu, /*cpu_layer_stride=*/4096, /*cpu_kv_stride=*/4096,
        /*ssd_layer_stride=*/4096, /*ssd_kv_stride=*/4096,
        /*chunk_size=*/4096, /*block_stride=*/8192, /*is_read=*/true,
        /*num_blocks_per_file=*/4, /*round_robin=*/1, /*num_threads=*/1,
        /*kv_dim=*/1, /*ssd_io_opt=*/true);
  } catch (const std::exception &e) {
    second_failed = true;
    std::fprintf(stderr, "subsequent transfer failed: %s\n", e.what());
  }

  for (void *p : spray) free(p);
  free(fifo_buf);
  close(fifo_fd);
  unlink(fifo_path.c_str());
  unlink(data_path.c_str());

  if (second_failed) return 1;
  if (!check_bytes(cpu_tensor, 3 * 8192, kIoBytes, 0x40)) {
    std::fprintf(stderr, "new transfer data mismatch at block 3\n");
    return 1;
  }
  if (!check_bytes(cpu_tensor, 0, kIoBytes, 0xAA)) {
    std::fprintf(stderr, "stale SQE from failed transfer overwrote block 0\n");
    return 1;
  }
  for (size_t i = 0; i < sizeof(decoy); ++i) {
    if (static_cast<unsigned char>(decoy[i]) != 0xAA) {
      std::fprintf(stderr, "stale readv SQE wrote into decoy buffer\n");
      return 1;
    }
  }
  return 0;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    # FLEXKV_PROBE_CXXFLAGS lets a sanitizer run (-fsanitize=address,undefined)
    # reuse this probe without editing the test.
    extra_flags = os.environ.get("FLEXKV_PROBE_CXXFLAGS", "").split()
    cmd = [
        compiler, "-std=c++17", "-O2", "-pthread", *extra_flags,
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-I", str(root / "csrc"),
        "-I", str(root / "third_party/spdlog/include"),
        "-I", py_inc,
        *[flag for inc in torch_includes for flag in ("-I", inc)],
        str(source),
        "-o", str(binary),
        str(root / "csrc/transfer_ssd.cpp"),
        str(root / "csrc/logging.cpp"),
        "-L", torch_lib, f"-Wl,-rpath,{torch_lib}",
        "-L", py_libdir,
        "-ltorch", "-ltorch_cpu", "-lc10", "-luring",
    ]
    if py_lib:
        cmd.append(f"-l{py_lib}")
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return binary


@pytest.mark.parametrize("mode", ["stale-sqe", "iov-arena"])
def test_io_uring_failed_transfer_drains_before_rethrow(iouring_drain_probe, tmp_path, mode):
    result = subprocess.run(
        [str(iouring_drain_probe), mode, str(tmp_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 77, f"io_uring not supported in this environment:\n{result.stderr}"
    assert result.returncode == 0, (
        f"probe failed with rc={result.returncode}:\n{result.stderr}"
    )
