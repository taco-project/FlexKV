"""ThreadSanitizer harness for the io_uring ring pool and the fallback pool.

Skipped by default: a TSAN build is several times slower than the normal one.
Run it explicitly with ``FLEXKV_TSAN=1 pytest tests/test_iouring_thread_safety.py``.

The probe drives 8 caller threads over a 4-ring SSDIOCTX (so the pool grows and
then blocks on lease handoff), a monitor thread taking ``get_io_stats()``
snapshots while that happens, and four callers sharing one ``SSDWorkerPool``.
"""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("FLEXKV_TSAN"),
    reason="set FLEXKV_TSAN=1 to run the ThreadSanitizer probe",
)


@pytest.fixture(scope="module")
def tsan_probe(tmp_path_factory):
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
    directory = tmp_path_factory.mktemp("tsan")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

static constexpr size_t kBlock = 64 * 1024;
static constexpr int kFiles = 4;
static constexpr int kThreads = 8;   // more callers than rings on purpose
static constexpr int kIters = 40;

int main(int argc, char **argv) {
  alarm(300);
  if (argc != 2) return 2;
  const std::string dir = argv[1];

  std::map<int, std::vector<std::string>> files;
  for (int i = 0; i < kFiles; ++i) {
    const std::string p = dir + "/tsan_" + std::to_string(i) + ".bin";
    int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) return 2;
    std::vector<char> buf(kBlock * 8, static_cast<char>(0x40 + i));
    if (write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) return 2;
    close(fd);
    files[0].push_back(p);
  }

  SSDIOCTX ioctx(files, 1, 64, 0, 4);
  if (!ioctx.iouring_enabled()) {
    std::fprintf(stderr, "io_uring unavailable\n");
    return 77;
  }

  std::vector<int> fds(kFiles);
  for (int i = 0; i < kFiles; ++i) {
    fds[i] = open(files[0][i].c_str(), O_RDONLY);
    if (fds[i] < 0) return 2;
  }

  std::atomic<long> failures{0};
  std::atomic<bool> stop{false};

  std::thread monitor([&]() {
    const int max_rings = ioctx.max_iouring_rings();
    int prev = 0;
    while (!stop.load()) {
      // One snapshot only. Rings and counters must be compared inside the same
      // get_io_stats() result: a second num_iouring_rings() call can legally
      // observe the pool one grow later, and an aggregate built from two
      // independently-timed atomic reads can invert submitted/completed.
      const auto stats = ioctx.get_io_stats();
      if (stats.rings < 1 || stats.rings > max_rings) failures.fetch_add(1);
      if (stats.rings < prev) failures.fetch_add(1);
      if (stats.submitted < stats.completed) failures.fetch_add(1);
      (void)ioctx.iouring_enabled();
      prev = stats.rings;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      std::vector<char> storage(kBlock + 4096);
      char *const buf = reinterpret_cast<char *>(
          (reinterpret_cast<uintptr_t>(storage.data()) + 4095) & ~uintptr_t{4095});
      for (int it = 0; it < kIters; ++it) {
        auto lease = ioctx.acquire_iouring();
        if (!lease) { failures.fetch_add(1); continue; }
        const int fd = fds[(t + it) % kFiles];
        const uint64_t off = static_cast<uint64_t>(((t * 7 + it) % 8) * kBlock);
        if (lease->prep_read(fd, buf, kBlock, off) != 0) {
          failures.fetch_add(1);
          continue;
        }
        if (lease->submit() != 0) { failures.fetch_add(1); continue; }
        if (lease->wait_completion() != 0) failures.fetch_add(1);
      }
    });
  }
  for (auto &th : threads) th.join();
  stop.store(true);
  monitor.join();

  {
    SSDWorkerPool pool(4);
    std::vector<std::thread> callers;
    for (int c = 0; c < 4; ++c) {
      callers.emplace_back([&, c]() {
        for (int it = 0; it < 8; ++it) {
          std::vector<std::function<void()>> tasks;
          for (int k = 0; k < 4; ++k) {
            tasks.push_back([&, k]() {
              std::vector<char> own(kBlock);
              const int fd = fds[(c + k) % kFiles];
              const off_t off = static_cast<off_t>(((c + it + k) % 8) * kBlock);
              if (pread(fd, own.data(), kBlock, off) != (ssize_t)kBlock) {
                failures.fetch_add(1);
              }
            });
          }
          pool.run(tasks);
        }
      });
    }
    for (auto &th : callers) th.join();
    if (pool.completed_batches() != 32) failures.fetch_add(1);
    if (pool.completed_tasks() != 128) failures.fetch_add(1);
  }

  const auto stats = ioctx.get_io_stats();
  std::fprintf(stderr,
               "rings=%d submitted=%llu completed=%llu failures=%ld\n",
               stats.rings, (unsigned long long)stats.submitted,
               (unsigned long long)stats.completed, failures.load());
  for (int fd : fds) close(fd);
  if (stats.rings < 2) return 1;   // the grow path must actually run
  if (stats.submitted < stats.completed) return 1;
  return failures.load() == 0 ? 0 : 1;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    py_inc = sysconfig.get_path("include")
    py_libdir = sysconfig.get_config_var("LIBDIR")
    py_ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    py_lib = (
        py_ldlib[3:-3]
        if py_ldlib.startswith("lib") and py_ldlib.endswith(".so")
        else None
    )
    cmd = [
        compiler, "-std=c++17", "-O1", "-g", "-pthread",
        "-fsanitize=thread", "-fno-omit-frame-pointer",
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
        "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_python", "-luring",
    ]
    if py_lib:
        cmd.append(f"-l{py_lib}")
    subprocess.run(cmd, check=True)
    return binary


def test_ring_pool_and_worker_pool_are_race_free(tsan_probe, tmp_path):
    env = dict(os.environ)
    env["TSAN_OPTIONS"] = "halt_on_error=0 exitcode=66 report_bugs=1"
    result = subprocess.run(
        [str(tsan_probe), str(tmp_path)],
        capture_output=True, text=True, timeout=900, env=env,
    )
    if result.returncode == 77:
        pytest.skip("io_uring unavailable in this environment")
    assert result.returncode == 0, (
        f"tsan rc={result.returncode}\n{result.stderr[-6000:]}"
    )
    assert "WARNING: ThreadSanitizer" not in result.stderr, result.stderr[-6000:]
