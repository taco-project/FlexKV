"""Aggregate I/O statistics across sharded io_uring rings and fallback paths."""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def io_stats_probe(tmp_path_factory):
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

    directory = tmp_path_factory.mktemp("io-stats")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <unistd.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(15);
  if (argc != 2) return 2;
  std::string dir = argv[1];

  const int kFiles = 4;
  const size_t kBlock = 4096;
  const int kBlocksPerFile = 32;
  std::map<int, std::vector<std::string>> files;
  for (int i = 0; i < kFiles; ++i) {
    std::string p = dir + "/s_" + std::to_string(i) + ".bin";
    int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) { perror("open"); return 2; }
    std::vector<char> buf(kBlock * kBlocksPerFile, static_cast<char>(0x20 + i));
    if (write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) return 2;
    close(fd);
    files[0].push_back(p);
  }

  // Max 4 shards; pin 4 concurrent leases on distinct shards so we can verify
  // get_io_stats() really sums non-primary rings too.
  SSDIOCTX ioctx(files, 1, 64, 0, 4);
  std::vector<IOUringLease> leases;
  for (int i = 0; i < 4; ++i) leases.push_back(ioctx.acquire_iouring());
  bool distinct = true;
  for (size_t i = 0; i < leases.size(); ++i)
    for (size_t j = i + 1; j < leases.size(); ++j)
      if (leases[i].get() == leases[j].get()) distinct = false;

  int fds[4];
  for (int i = 0; i < 4; ++i) {
    fds[i] = open(files[0][i].c_str(), O_RDONLY);
    if (fds[i] < 0) return 2;
  }

  // Do I/O directly on each leased shard in parallel; each ring serves 8 reads
  // of 4096 bytes from its own file.
  std::vector<std::vector<char>> bufs(4, std::vector<char>(8 * kBlock, 0));
  std::vector<std::thread> ths;
  for (int t = 0; t < 4; ++t) {
    ths.emplace_back([&, t]() {
      IOUring &r = *leases[t];
      for (int b = 0; b < 8; ++b) {
        if (r.prep_read(fds[t], bufs[t].data() + b * kBlock, kBlock, b * kBlock) != 0)
          std::abort();
      }
      r.submit();
      r.wait_completion();
    });
  }
  for (auto &th : ths) th.join();

  for (int i = 0; i < 4; ++i) close(fds[i]);
  leases.clear();

  const auto st = ioctx.get_io_stats();
  bool content_ok = true;
  for (int t = 0; t < 4; ++t)
    for (size_t k = 0; k < bufs[t].size(); ++k)
      if (bufs[t][k] != static_cast<char>(0x20 + t)) content_ok = false;

  // sync fallback accounting on the primary ring.
  ioctx.get_iouring().record_sync_fallback(8192);
  const auto st2 = ioctx.get_io_stats();

  std::fprintf(stderr,
               "distinct=%d rings=%d sub=%lu comp=%lu bytes=%lu err=%lu "
               "fb=%lu fb_bytes=%lu\n",
               int(distinct), st.rings, st.submitted, st.completed,
               st.async_bytes, st.cqe_errors, st2.sync_fallbacks,
               st2.sync_fallback_bytes);
  return (distinct && st.rings == 4 && st.submitted == 32 &&
          st.completed == 32 && st.async_bytes == 32 * kBlock &&
          st.cqe_errors == 0 && content_ok &&
          st2.sync_fallbacks == 1 && st2.sync_fallback_bytes == 8192 &&
          st2.submitted == 32 && st2.completed == 32) ? 0 : 1;
}
''')
    binary = directory / "probe"
    torch_includes = cpp_ext.include_paths()
    cmd = [
        compiler, "-std=c++17", "-O1", "-pthread",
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


def _make_files(tmp_path, n_files=4, blocks_per_file=128):
    paths = []
    for i in range(n_files):
        p = tmp_path / f"stat_ssd_{i}.bin"
        data = bytearray()
        for b in range(blocks_per_file):
            data.extend(((i << 16) | b).to_bytes(4, "little") * 1024)
            data.extend(b"\x00" * 4096)
        p.write_bytes(data)
        paths.append(str(p))
    return {0: paths}, n_files, blocks_per_file


def _expected_stats():
    return {
        "rings", "submitted", "completed", "async_bytes", "over_limit",
        "cqe_errors", "sync_fallbacks", "sync_fallback_bytes",
        "sync_workers", "sync_batches", "sync_tasks", "grow_failures",
    }


def test_cpp_probe_aggregates_all_shards(io_stats_probe, tmp_path):
    result = subprocess.run(
        [str(io_stats_probe), str(tmp_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"probe rc={result.returncode}:\n{result.stderr}"
    )


def test_python_io_stats_roundtrip_and_monotonic(tmp_path):
    torch = pytest.importorskip("torch")
    from flexkv import c_ext

    files, n_files, blocks_per_file = _make_files(tmp_path)
    ioctx = c_ext.SSDIOCTX(files, 1, 128, 0, 8)
    if not hasattr(ioctx, "get_io_stats"):
        pytest.fail("SSDIOCTX is missing get_io_stats()")

    s0 = ioctx.get_io_stats()
    assert set(s0) == _expected_stats()
    assert s0["rings"] == ioctx.num_iouring_rings() == 1
    assert s0["submitted"] == 0 and s0["completed"] == 0
    assert s0["async_bytes"] == 0 and s0["cqe_errors"] == 0
    assert s0["sync_fallbacks"] == 0 and s0["sync_fallback_bytes"] == 0
    assert s0["sync_workers"] == 0 and s0["sync_batches"] == 0
    assert s0["sync_tasks"] == 0

    layer_ids = torch.tensor([0], dtype=torch.int32)
    n_blocks = 8
    cpu_blocks = list(range(n_blocks))
    ssd_blocks = [(b * 5) % blocks_per_file * n_files + (b % n_files)
                  for b in range(n_blocks)]
    ssd_ids = torch.tensor(ssd_blocks, dtype=torch.int64)
    cpu_ids = torch.tensor(cpu_blocks, dtype=torch.int64)
    block_bytes = 4096  # one 4096-byte layer per 8192-byte block

    read_buf = torch.zeros(n_blocks * 8192, dtype=torch.uint8)
    c_ext.transfer_kv_blocks_ssd(
        ioctx, layer_ids, read_buf.data_ptr(), ssd_ids, cpu_ids,
        4096, 4096, 4096, 4096, 4096, 8192,
        True, blocks_per_file, 1, 1, 1, True,
    )
    s1 = ioctx.get_io_stats()
    assert s1["submitted"] == n_blocks
    assert s1["completed"] == n_blocks
    assert s1["async_bytes"] == n_blocks * block_bytes
    assert s1["cqe_errors"] == 0

    # Every SSD block has its (file, block) id in the first 4 bytes.
    raw = read_buf.numpy().tobytes()
    for cb, sb in zip(cpu_blocks, ssd_blocks):
        fidx, blk = sb % n_files, sb // n_files
        expected = ((fidx << 16) | blk).to_bytes(4, "little")
        assert raw[cb * 8192: cb * 8192 + 4] == expected

    # Write the buffer back to a different SSD range, then read it back.
    dst_blocks = [100 + b for b in range(n_blocks)]
    dst_ssd_ids = torch.tensor(
        [(b % 3) * blocks_per_file + b for b in range(n_blocks)],
        dtype=torch.int64,
    )
    # Write to a separate ioctx? Same ioctx is fine: one caller at a time.
    c_ext.transfer_kv_blocks_ssd(
        ioctx, layer_ids, read_buf.data_ptr(), dst_ssd_ids, cpu_ids,
        4096, 4096, 4096, 4096, 4096, 8192,
        False, blocks_per_file, 1, 1, 1, True,
    )
    s2 = ioctx.get_io_stats()
    assert s2["submitted"] == 2 * n_blocks
    assert s2["completed"] == 2 * n_blocks
    assert s2["async_bytes"] == 2 * n_blocks * block_bytes
    for key in ("submitted", "completed", "async_bytes"):
        assert s2[key] >= s1[key] >= s0[key]

    # Concurrent callers: counters aggregate across pooled shards and all
    # submitted SQEs complete once calls return.
    from concurrent.futures import ThreadPoolExecutor

    n_threads, n_iters = 8, 16

    def worker(tid):
        cpu = torch.zeros(64 * 8192, dtype=torch.uint8)
        for it in range(n_iters):
            cbs = [(tid * 3 + it + b) % 32 for b in range(n_blocks)]
            sbs = [(b * 7 + tid + it) % blocks_per_file * n_files + (b % n_files)
                   for b in range(n_blocks)]
            c_ext.transfer_kv_blocks_ssd(
                ioctx, layer_ids, cpu.data_ptr(),
                torch.tensor(sbs, dtype=torch.int64),
                torch.tensor(cbs, dtype=torch.int64),
                4096, 4096, 4096, 4096, 4096, 8192,
                True, blocks_per_file, 1, 1, 1, True,
            )

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(worker, range(n_threads)))

    s3 = ioctx.get_io_stats()
    added = n_threads * n_iters * n_blocks
    assert s3["submitted"] == s2["submitted"] + added
    assert s3["completed"] == s2["completed"] + added
    assert s3["async_bytes"] == s2["async_bytes"] + added * block_bytes
    assert s3["rings"] == ioctx.num_iouring_rings()
    assert 1 <= s3["rings"] <= ioctx.max_iouring_rings() <= 8
    assert s3["cqe_errors"] == 0
    # io_uring-only callers never create the synchronous fallback pool.
    assert s3["sync_workers"] == 0 and s3["sync_batches"] == 0
    assert s3["sync_tasks"] == 0
    # Counters never decrease.
    for key in ("submitted", "completed", "async_bytes"):
        assert s3[key] >= s2[key] >= s1[key] >= s0[key]
