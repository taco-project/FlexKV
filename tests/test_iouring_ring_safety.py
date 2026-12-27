"""io_uring unavailability fallback and drain-cancel CQE accounting.

Two regressions are covered:

* A ring whose ``io_uring_queue_init`` failed (container seccomp,
  ``kernel.io_uring_disabled=2``, old kernel) must refuse SQEs and send the
  transfer down the synchronous fallback instead of peeking at the
  uninitialized SQ/CQ pointers (NULL ``khead`` dereference).
* A cancel-control CQE that lands after ``drain()`` returned must not be
  counted as a user completion by the next batch, otherwise that batch stops
  waiting one completion early and reports a spurious failure.
"""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def ring_safety_probe(tmp_path_factory):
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

    directory = tmp_path_factory.mktemp("ring-safety")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <unistd.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

static constexpr size_t kBlock = 4096;

static bool make_files(const std::string &dir,
                       std::map<int, std::vector<std::string>> &files) {
  for (int i = 0; i < 2; ++i) {
    std::string p = dir + "/safe_" + std::to_string(i) + ".bin";
    int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) return false;
    std::vector<char> buf(kBlock * 32, static_cast<char>(0x30 + i));
    if (write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) {
      close(fd);
      return false;
    }
    close(fd);
    files[0].push_back(p);
  }
  return true;
}

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(120);
  if (argc != 3) return 2;
  const std::string mode = argv[1];
  const std::string dir = argv[2];

  std::map<int, std::vector<std::string>> files;
  if (!make_files(dir, files)) return 2;

  if (mode == "unavailable") {
    // entries == 0 models a failed io_uring_setup: SQEs must be refused, never
    // handed to io_uring_get_sqe() on an uninitialized ring.
    IOUring ring(0, 0);
    char buf[kBlock];
    memset(buf, 0, sizeof(buf));
    const bool enabled = ring.enabled();
    const int prep_r = ring.prep_read(0, buf, kBlock, 0);
    const int prep_w = ring.prep_write(0, buf, kBlock, 0);
    const int submit = ring.submit();
    const int wait = ring.wait_completion();
    std::fprintf(stderr, "ring enabled=%d prep_r=%d prep_w=%d submit=%d wait=%d\n",
                 int(enabled), prep_r, prep_w, submit, wait);

    // io_uring_setup rejected through the public constructor (1 << 30 is a
    // valid int32 flag value that the kernel still refuses with -EINVAL).
    SSDIOCTX ioctx(files, 1, 64, 1 << 30, 4);
    const bool ready = ioctx.iouring_enabled();
    const auto st = ioctx.get_io_stats();
    std::fprintf(stderr, "ioctx ready=%d rings=%d\n", int(ready), st.rings);
    if (enabled || prep_r != -1 || prep_w != -1 || submit != 0 || wait != 0)
      return 1;
    return (!ready && st.rings == 1) ? 0 : 1;
  }

  if (mode == "stale-cancel") {
    IOUring ring(64, 0);
    if (!ring.enabled()) return 77;

    const std::string ok_path = dir + "/ok.bin";
    std::vector<char> payload(kBlock, '\x5a');
    {
      int fd = open(ok_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
      if (fd < 0) return 2;
      if (write(fd, payload.data(), payload.size()) != (ssize_t)payload.size())
        return 2;
      close(fd);
    }
    int ok_fd = open(ok_path.c_str(), O_RDONLY);
    if (ok_fd < 0) return 2;

    // Race the async cancel inside drain(0) against a read that completes at
    // the same time: when the kernel finds nothing left to cancel it posts a
    // cancel-control CQE that can outlive the drain loop.
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> delay_us(0, 40);
    int failures = 0;
    for (int it = 0; it < 300 && failures == 0; ++it) {
      int p[2];
      if (pipe(p) != 0) return 2;
      char rbuf[kBlock];
      char wbuf[kBlock];
      memset(wbuf, 0x11, sizeof(wbuf));
      if (ring.prep_read(p[0], rbuf, kBlock, static_cast<uint64_t>(-1)) != 0)
        return 2;
      if (ring.submit() != 0) return 2;
      std::thread writer([&]() {
        std::this_thread::sleep_for(
            std::chrono::microseconds(delay_us(rng)));
        ssize_t n = write(p[1], wbuf, kBlock);
        (void)n;
      });
      ring.drain(0);
      writer.join();
      close(p[0]);
      close(p[1]);

      // Any leftover control CQE must not leak into this clean batch.
      char cbuf[kBlock];
      memset(cbuf, 0, sizeof(cbuf));
      if (ring.prep_read(ok_fd, cbuf, kBlock, 0) != 0) { failures = 1; break; }
      if (ring.submit() != 0) { failures = 1; break; }
      if (ring.wait_completion() != 0) { failures = 1; break; }
      if (memcmp(cbuf, payload.data(), kBlock) != 0) { failures = 1; break; }
    }
    close(ok_fd);
    std::fprintf(stderr, "stale-cancel failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
  }

  return 2;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    cmd = [
        compiler, "-std=c++17", "-O1", "-g", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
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


def _make_files(tmp_path, n_files=2, blocks_per_file=32):
    paths = []
    for i in range(n_files):
        p = tmp_path / f"safe_ssd_{i}.bin"
        data = bytearray()
        for b in range(blocks_per_file):
            data.extend(((i << 16) | b).to_bytes(4, "little") * 1024)
            data.extend(b"\x00" * 4096)
        p.write_bytes(data)
        paths.append(str(p))
    return {0: paths}, n_files, blocks_per_file


@pytest.mark.parametrize("mode", ["unavailable", "stale-cancel"])
def test_cpp_probe_ring_safety(ring_safety_probe, tmp_path, mode):
    env = dict(os.environ)
    # The probe is built with ASAN/UBSAN: a NULL khead dereference or an
    # out-of-range counter access must fail the run instead of being squashed.
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    result = subprocess.run(
        [str(ring_safety_probe), mode, str(tmp_path)],
        capture_output=True, text=True, timeout=180, env=env,
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stderr}"
    assert result.returncode == 0, (
        f"mode={mode} rc={result.returncode}:\n{result.stderr[-4000:]}"
    )


def test_unavailable_ring_falls_back_to_worker_pool(tmp_path):
    """A rejected io_uring_setup must still move data, via the sync pool."""
    torch = pytest.importorskip("torch")
    from flexkv import c_ext

    files, n_files, blocks_per_file = _make_files(tmp_path)
    ioctx = c_ext.SSDIOCTX(files, 1, 128, 1 << 30, 1)

    layer_ids = torch.tensor([0], dtype=torch.int32)
    n_blocks = 8
    cpu_blocks = list(range(n_blocks))
    ssd_blocks = [(b * 3) % blocks_per_file * n_files + (b % n_files)
                  for b in range(n_blocks)]
    read_buf = torch.zeros(n_blocks * 8192, dtype=torch.uint8)
    c_ext.transfer_kv_blocks_ssd(
        ioctx, layer_ids, read_buf.data_ptr(),
        torch.tensor(ssd_blocks, dtype=torch.int64),
        torch.tensor(cpu_blocks, dtype=torch.int64),
        4096, 4096, 4096, 4096, 4096, 8192,
        True, blocks_per_file, 1, 1, 1, True,
    )

    stats = ioctx.get_io_stats()
    assert stats["submitted"] == 0 and stats["completed"] == 0
    assert stats["async_bytes"] == 0
    assert stats["cqe_errors"] == 0
    # The synchronous pool did the work instead of a dead ring. One call is one
    # batch of one task per (thread, device) slice, not one task per block.
    assert stats["sync_tasks"] == 1
    assert stats["sync_batches"] == 1
    assert stats["sync_workers"] > 0

    raw = read_buf.numpy().tobytes()
    for cb, sb in zip(cpu_blocks, ssd_blocks):
        fidx, blk = sb % n_files, sb // n_files
        expected = ((fidx << 16) | blk).to_bytes(4, "little")
        assert raw[cb * 8192: cb * 8192 + 4] == expected
