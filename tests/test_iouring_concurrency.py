"""Concurrency tests for SSDIOCTX io_uring ring sharding.

transfer_kv_blocks_ssd releases the Python GIL, so multiple threads sharing one
SSDIOCTX may run the io_uring engine concurrently. These tests compile a small
C++ probe (no GPU required) for deterministic concurrency invariants and also
drive the pybind binding from Python threads to verify end-to-end behaviour.
"""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def iouring_concurrency_probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    try:
        import torch
        import torch.utils.cpp_extension as cpp_ext
    except Exception as exc:  # pragma: no cover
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

    directory = tmp_path_factory.mktemp("iouring-concurrency")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

namespace {
constexpr size_t kBlockBytes = 8192;
constexpr size_t kChunk = 4096;
constexpr int kFiles = 16;
constexpr int kBlocksPerFile = 128;

void fill_files(const std::string &dir, std::map<int, std::vector<std::string>> &files) {
  std::vector<std::string> paths;
  for (int i = 0; i < kFiles; ++i) {
    std::string p = dir + "/file_" + std::to_string(i) + ".bin";
    paths.push_back(p);
    int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) { perror("open file"); std::abort(); }
    std::vector<char> buf(kBlockBytes * kBlocksPerFile);
    // Each 8-byte word holds (file_id << 16 | block_id) so a wrong fd OR a wrong
    // SSD offset shows up immediately.
    for (int b = 0; b < kBlocksPerFile; ++b) {
      char *blk = buf.data() + b * kBlockBytes;
      for (size_t j = 0; j < kBlockBytes; j += 8) {
        uint32_t meta = (uint32_t(i) << 16) | uint32_t(b);
        memcpy(blk + j, &meta, sizeof(meta));
      }
    }
    if (write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) {
      perror("write file"); std::abort();
    }
    close(fd);
  }
  files[0] = paths;
}

bool verify_block(const torch::Tensor &cpu, int64_t cpu_bid, int file_idx,
                  int infile_blk, uint32_t override_meta = 0xFFFFFFFF) {
  const char *p = static_cast<const char *>(cpu.data_ptr()) + cpu_bid * kBlockBytes;
  uint32_t expected = override_meta != 0xFFFFFFFF
                          ? override_meta
                          : ((uint32_t(file_idx) << 16) | uint32_t(infile_blk));
  for (size_t off = 0; off < kChunk; off += 8) {
    uint32_t meta;
    memcpy(&meta, p + off, sizeof(meta));
    if (meta != expected) return false;
  }
  return true;
}

void cleanup_files(const std::string &dir) {
  for (int i = 0; i < kFiles; ++i) {
    unlink((dir + "/file_" + std::to_string(i) + ".bin").c_str());
  }
  rmdir(dir.c_str());
}
}  // namespace

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(40);

  if (argc != 2) return 2;
  std::string mode = argv[1];

  char dir_tmpl[] = "/tmp/iou-conc-XXXXXX";
  if (!mkdtemp(dir_tmpl)) return 2;
  const std::string dir(dir_tmpl);

  std::map<int, std::vector<std::string>> files;
  fill_files(dir, files);
  torch::Tensor layer_ids = torch::tensor({int32_t(0)}, torch::kInt32);

#ifdef FLEXKV_TEST_RING_POOL_API
  if (mode == "lazy-growth") {
    flexkv::SSDIOCTX ioctx(files, 1, 64, 0);
    if (!ioctx.get_iouring().enabled()) return 77;
    for (int it = 0; it < 20; ++it) {
      torch::Tensor cpu = torch::zeros({8 * 8192}, torch::kUInt8);
      torch::Tensor ssd_ids = torch::tensor({int64_t(0), int64_t(16)}, torch::kInt64);
      torch::Tensor cpu_ids = torch::tensor({int64_t(0), int64_t(1)}, torch::kInt64);
      flexkv::transfer_kv_blocks_ssd(
          ioctx, layer_ids, reinterpret_cast<int64_t>(cpu.data_ptr()),
          ssd_ids, cpu_ids, 4096, 4096, 4096, 4096, 4096, 8192, true, kBlocksPerFile, 1, 1, 1, true);
    }
    cleanup_files(dir);
    return ioctx.num_iouring_rings() == 1 ? 0 : 1;
  }

  if (mode == "distinct-shards") {
    flexkv::SSDIOCTX ioctx(files, 1, 64, 0);
    if (!ioctx.get_iouring().enabled()) return 77;
    const int kThreads = 8;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<IOUring *> leased(kThreads, nullptr);
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
      ts.emplace_back([&, t]() {
        auto lease = ioctx.acquire_iouring();
        leased[t] = lease.get();
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto &th : ts) th.join();
    cleanup_files(dir);

    std::set<IOUring *> distinct(leased.begin(), leased.end());
    std::fprintf(stderr, "distinct leased rings=%zu num_iouring_rings=%d\n",
                 distinct.size(), ioctx.num_iouring_rings());
    return distinct.size() == kThreads && ioctx.num_iouring_rings() == kThreads ? 0 : 1;
  }

  if (mode == "cap-bound") {
    flexkv::SSDIOCTX ioctx(files, 1, 64, 0, /*max_iouring_rings=*/3);
    const int kThreads = 8;
    std::atomic<int> active{0}, peak{0}, done{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
      ts.emplace_back([&]() {
        for (int it = 0; it < 20; ++it) {
          auto lease = ioctx.acquire_iouring();
          int now = active.fetch_add(1, std::memory_order_acq_rel) + 1;
          int prev = peak.load(std::memory_order_relaxed);
          while (now > prev && !peak.compare_exchange_weak(prev, now)) {}
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          active.fetch_sub(1, std::memory_order_acq_rel);
        }
        done.fetch_add(1, std::memory_order_acq_rel);
      });
    }
    for (auto &th : ts) th.join();
    cleanup_files(dir);
    std::fprintf(stderr, "cap-bound rings=%d peak_active=%d done=%d\n",
                 ioctx.num_iouring_rings(), peak.load(), done.load());
    return ioctx.num_iouring_rings() == 3 && peak.load() <= 3 && done.load() == kThreads ? 0 : 1;
  }
#endif  // FLEXKV_TEST_RING_POOL_API

  if (mode == "stress-mixed" || mode == "concurrent-errors") {
    const bool inject_errors = (mode == "concurrent-errors");
    flexkv::SSDIOCTX ioctx(files, 1, 64, 0);
    if (!ioctx.get_iouring().enabled()) return 77;
    const int kThreads = 8;
    const int kIters = 80;
    std::atomic<int> failures{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
      ts.emplace_back([&, t]() {
        torch::Tensor cpu = torch::zeros({16 * 8192}, torch::kUInt8);
        const bool error_thread = inject_errors && (t % 4 == 0);
        for (int it = 0; it < kIters; ++it) {
          std::vector<int64_t> ssd_v, cpu_v;
          for (int b = 0; b < 6; ++b) {
            int file_idx = (t + (b % 2) * 8) % kFiles;  // thread uses files {t, t+8}
            int infile = (it * 7 + b * 3) % 48;         // read-only region [0, 48)
            ssd_v.push_back(int64_t(file_idx + kFiles * infile));
            cpu_v.push_back(int64_t((5 - b) * 2));      // non-contiguous cpu blocks
          }

          if (error_thread) {
            // Valid block 0 plus an infile index past EOF -> io_uring short read
            // or fallback EOF throws mid-batch while other threads transfer.
            ssd_v = {int64_t(t), int64_t(t + kFiles * 200)};
            cpu_v = {0, 1};
          }

          torch::Tensor ssd_ids = torch::from_blob(ssd_v.data(), {static_cast<int64_t>(ssd_v.size())}, torch::kInt64).clone();
          torch::Tensor cpu_ids = torch::from_blob(cpu_v.data(), {static_cast<int64_t>(cpu_v.size())}, torch::kInt64).clone();
          // vectored path: cpu_layer_stride == block_stride disables block-first,
          // so non-contiguous blocks take the fragmented do_iov (readv) branch.
          // Both paths read [infile*8192, infile*8192 + 4096) of the same file.
          const bool vectored = (it % 3 == 1) && !error_thread;
          const size_t cpu_layer_stride = vectored ? 8192 : 4096;

          try {
            flexkv::transfer_kv_blocks_ssd(
                ioctx, layer_ids, reinterpret_cast<int64_t>(cpu.data_ptr()),
                ssd_ids, cpu_ids, /*cpu_layer_stride=*/cpu_layer_stride,
                /*cpu_kv_stride=*/4096, /*ssd_layer_stride=*/4096,
                /*ssd_kv_stride=*/4096, /*chunk_size=*/kChunk,
                /*block_stride=*/kBlockBytes,
                /*is_read=*/true, kBlocksPerFile, /*round_robin=*/1,
                /*num_threads=*/1, /*kv_dim=*/1, /*ssd_io_opt=*/true);
          } catch (const std::exception &e) {
            if (!error_thread) {
              std::fprintf(stderr, "unexpected throw in thread %d iter %d: %s\n",
                           t, it, e.what());
              failures.fetch_add(1);
            }
            continue;
          }

          if (error_thread) {
            // Note: vectored=false for error_thread. Past-EOF block must fail
            // either during sync fallback or io_uring wait_completion.
            failures.fetch_add(1);
            std::fprintf(stderr, "error thread %d expected throw did not happen\n", t);
            continue;
          }

          for (size_t b = 0; b < ssd_v.size(); ++b) {
            int s = int(ssd_v[b]);
            int fd_idx = s % kFiles;
            int infile = s / kFiles;
            if (!verify_block(cpu, cpu_v[b], fd_idx, infile)) {
              std::fprintf(stderr, "CORRUPTION thread %d iter %d b %zu\n", t, it, b);
              failures.fetch_add(1);
            }
          }
        }
      });
    }
    for (auto &th : ts) th.join();
    cleanup_files(dir);
    std::fprintf(stderr, "mode=%s failures=%d\n", mode.c_str(), failures.load());
    return failures.load() == 0 ? 0 : 1;
  }

  return 2;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    cmd = [
        compiler, "-std=c++17", "-O1", "-pthread", "-DFLEXKV_TEST_RING_POOL_API=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-I", str(root / "csrc"),
        "-I", str(root / "third_party/spdlog/include"),
        "-I", py_inc,
        *[flag for inc in torch_includes for flag in ("-I", inc)],
        str(source), "-o", str(binary),
        str(root / "csrc/transfer_ssd.cpp"),
        str(root / "csrc/logging.cpp"),
        "-L", torch_lib, f"-Wl,-rpath,{torch_lib}",
        "-L", py_libdir,
        "-ltorch", "-ltorch_cpu", "-lc10", "-luring",
    ]
    if py_lib:
        cmd.append(f"-l{py_lib}")
    subprocess.run(cmd, check=True)
    return binary


@pytest.mark.parametrize(
    "mode",
    [
        "lazy-growth",
        "distinct-shards",
        "cap-bound",
        "stress-mixed",
        "concurrent-errors",
    ],
)
def test_iouring_ring_pool_concurrency(iouring_concurrency_probe, mode):
    result = subprocess.run(
        [str(iouring_concurrency_probe), mode],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 77, f"io_uring unsupported:\n{result.stderr}"
    assert result.returncode == 0, f"mode={mode} rc={result.returncode}:\n{result.stderr}"


def test_python_threads_share_ioctx_safely(tmp_path):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from flexkv import c_ext

    n_files, blocks_per_file = 8, 128
    paths = []
    for i in range(n_files):
        p = tmp_path / f"ssd_{i}.bin"
        data = bytearray()
        for b in range(blocks_per_file):
            meta = (i << 16) | b
            data.extend(meta.to_bytes(4, "little") * 1024)
            data.extend(b"\x00" * 4096)
        p.write_bytes(data)
        paths.append(str(p))
    files = {0: paths}

    ioctx = c_ext.SSDIOCTX(files, 1, 128, 0)
    if not hasattr(ioctx, "num_iouring_rings"):
        pytest.fail("SSDIOCTX is missing ring-pool introspection methods")
    if ioctx.num_iouring_rings() != 1:
        pytest.fail("expected exactly one primary ring initially")

    layer_ids = torch.tensor([0], dtype=torch.int32)
    n_threads, n_iters = 8, 40

    def worker(tid):
        cpu = torch.zeros(64 * 8192, dtype=torch.uint8)
        for it in range(n_iters):
            cpu_blocks = [((tid * 7 + b * 3 + it) % 32) for b in range(8)]
            # num_files_per_device = 8: ssd_block_id = file_idx + 8 * infile_block.
            ssd_blocks = [tid + n_files * ((it * 3 + b) % 64) for b in range(8)]
            ssd_ids = torch.tensor(ssd_blocks, dtype=torch.int64)
            cpu_ids = torch.tensor(cpu_blocks, dtype=torch.int64)
            c_ext.transfer_kv_blocks_ssd(
                ioctx, layer_ids, cpu.data_ptr(), ssd_ids, cpu_ids,
                4096, 4096, 4096, 4096, 4096, 8192,
                True, blocks_per_file, 1, 1, 1, True,
            )
            raw = cpu.numpy().tobytes()
            for b, ssd_b in enumerate(ssd_blocks):
                fidx, blk = ssd_b % n_files, ssd_b // n_files
                expected = ((fidx << 16) | blk).to_bytes(4, "little")
                cb = cpu_blocks[b]
                chunk = raw[cb * 8192 : cb * 8192 + 4]
                if chunk != expected:
                    return f"thread {tid} iter {it}: got {chunk!r} expected {expected!r}"
        return None

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        errors = list(pool.map(worker, range(n_threads)))
    assert all(e is None for e in errors), [e for e in errors if e][:3]
