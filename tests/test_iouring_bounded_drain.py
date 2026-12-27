"""Bounded drain (timeout + async cancel) and thread-ioprio side-effect tests."""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def bounded_drain_probe(tmp_path_factory):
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

    directory = tmp_path_factory.mktemp("bounded-drain")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <unistd.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "transfer_ssd.h"

using namespace flexkv;

static constexpr unsigned long kExpectedIoprio = (2UL << 13) | 2;  // BE prio 2

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(8);  // unpatched unbounded drain hangs here and fails via SIGALRM

  if (argc != 3) return 2;
  std::string mode = argv[1];
  std::string dir = argv[2];
  const std::string fifo_path = dir + "/hang.fifo";
  const std::string file_path = dir + "/ok.bin";
  if (mkfifo(fifo_path.c_str(), 0600) != 0) { perror("mkfifo"); return 2; }

  const std::string payload(4096, '\x3c');
  {
    int fd = open(file_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) { perror("open ok file"); return 2; }
    if (write(fd, payload.data(), payload.size()) != (ssize_t)payload.size()) {
      perror("write ok file"); return 2;
    }
    close(fd);
  }

  int fifo_fd = open(fifo_path.c_str(), O_RDWR);
  if (fifo_fd < 0) { perror("open fifo"); return 2; }

  if (mode == "ioprio-restore") {
    // Set a known thread io priority and ensure IOUring construction restores it.
    const long set_rc = syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0,
                                kExpectedIoprio);
    if (set_rc != 0) { std::fprintf(stderr, "ioprio_set unsupported\n"); return 77; }
    {
      IOUring ring(16, 0);
      (void)ring;
      if (!ring.enabled()) return 77;
    }
    const long after = syscall(SYS_ioprio_get, 1, 0);
    std::fprintf(stderr, "ioprio before=%lu after=%ld\n", kExpectedIoprio, after);
    close(fifo_fd);
    unlink(fifo_path.c_str());
    unlink(file_path.c_str());
    return after == static_cast<long>(kExpectedIoprio) ? 0 : 1;
  }

  static char bufs[4][4096];

  if (mode == "stuck-drain") {
    IOUring ring(16, 0);
    if (!ring.enabled()) return 77;
    for (int i = 0; i < 4; ++i) {
      // offset = -1 streaming reads on an idle FIFO: never complete on their own.
      if (ring.prep_read(fifo_fd, bufs[i], 4096, static_cast<uint64_t>(-1)) != 0) {
        std::fprintf(stderr, "prep_read failed\n");
        return 2;
      }
    }
    if (ring.submit() != 0) return 2;

    const auto t0 = std::chrono::steady_clock::now();
    ring.drain();
    const long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    // Ring must be immediately reusable with clean counters and no stale CQEs.
    char okbuf[4096];
    memset(okbuf, 0, sizeof(okbuf));
    // Ring must be immediately reusable for a clean regular-file read.
    int ok_fd = open(file_path.c_str(), O_RDONLY);
    int rc_prep = ring.prep_read(ok_fd, okbuf, 4096, 0);
    ring.submit();
    int rc_wait = ring.wait_completion();
    close(ok_fd);
    bool content_ok = (memcmp(okbuf, payload.data(), 4096) == 0);

    std::fprintf(stderr, "drain elapsed_ms=%ld reuse_prep=%d wait=%d content_ok=%d\n",
                 elapsed_ms, rc_prep, rc_wait, int(content_ok));
    close(fifo_fd);
    unlink(fifo_path.c_str());
    unlink(file_path.c_str());
    if (elapsed_ms >= 6000) return 1;
    if (rc_prep != 0 || rc_wait != 0 || !content_ok) return 1;
    return 0;
  }

  if (mode == "stuck-dtor") {
    const auto t0 = std::chrono::steady_clock::now();
    {
      auto ring = std::make_unique<IOUring>(16, 0);
      if (!ring->enabled()) return 77;
      for (int i = 0; i < 3; ++i) {
        ring->prep_read(fifo_fd, bufs[i], 4096, static_cast<uint64_t>(-1));
      }
      ring->submit();
      ring.reset();  // destructor must drain/cancel, not hang
    }
    const long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "dtor elapsed_ms=%ld\n", elapsed_ms);
    close(fifo_fd);
    unlink(fifo_path.c_str());
    unlink(file_path.c_str());
    return elapsed_ms < 6000 ? 0 : 1;
  }

  return 2;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    # FLEXKV_PROBE_CXXFLAGS lets a sanitizer run (-fsanitize=address,undefined)
    # reuse this probe without editing the test.
    extra_flags = os.environ.get("FLEXKV_PROBE_CXXFLAGS", "").split()
    cmd = [
        compiler, "-std=c++17", "-O1", "-pthread", *extra_flags,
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


@pytest.mark.parametrize("mode", ["stuck-drain", "stuck-dtor", "ioprio-restore"])
def test_bounded_drain_and_ioprio(bounded_drain_probe, tmp_path, mode):
    result = subprocess.run(
        [str(bounded_drain_probe), mode, str(tmp_path)],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stderr}"
    assert result.returncode == 0, f"mode={mode} rc={result.returncode}:\n{result.stderr}"
