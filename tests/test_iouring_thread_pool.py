"""Persistent worker pool for the non-io_uring SSD transfer fallback path."""
import os
import shutil
import subprocess
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def worker_pool_probe(tmp_path_factory):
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

    directory = tmp_path_factory.mktemp("worker-pool")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <sys/resource.h>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

int main() {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(15);

  SSDWorkerPool pool(4);
  std::atomic<int> ran{0};

  // 1) Basic batch.
  {
    std::vector<std::function<void()>> tasks;
    for (int i = 0; i < 16; ++i) tasks.emplace_back([&]() { ran++; });
    pool.run(tasks);
  }
  if (ran.load() != 16 || pool.completed_batches() != 1 ||
      pool.completed_tasks() != 16)
    return 1;

  // 2) One task throws: every task must still run, then run() rethrows.
  bool caught = false;
  try {
    std::vector<std::function<void()>> tasks;
    for (int i = 0; i < 24; ++i) {
      tasks.emplace_back([&, i]() {
        ran++;
        if (i == 7) throw std::runtime_error("boom");
      });
    }
    pool.run(tasks);
  } catch (const std::runtime_error &) {
    caught = true;
  }
  if (!caught || ran.load() != 40 || pool.completed_batches() != 2 ||
      pool.completed_tasks() != 40)
    return 2;

  // 3) Pool remains usable after a throwing batch.
  {
    std::vector<std::function<void()>> tasks;
    for (int i = 0; i < 8; ++i) tasks.emplace_back([&]() { ran++; });
    pool.run(tasks);
  }
  if (ran.load() != 48 || pool.completed_batches() != 3 ||
      pool.completed_tasks() != 48)
    return 3;

  // 4) Concurrent callers each wait only for their own batch.
  std::vector<std::thread> callers;
  for (int c = 0; c < 8; ++c) {
    callers.emplace_back([&]() {
      std::vector<std::function<void()>> tasks;
      for (int i = 0; i < 16; ++i) tasks.emplace_back([&]() { ran++; });
      pool.run(tasks);
    });
  }
  for (auto &t : callers) t.join();
  if (ran.load() != 176 || pool.completed_batches() != 11 ||
      pool.completed_tasks() != 176)
    return 4;

  // 5) Empty batch is a no-op.
  std::vector<std::function<void()>> empty;
  pool.run(empty);
  if (pool.completed_batches() != 11) return 5;

  std::fprintf(stderr, "ran=%d batches=%lu tasks=%lu workers=%zu\n",
               ran.load(), pool.completed_batches(), pool.completed_tasks(),
               pool.num_workers());
  return 0;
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
        str(root / "csrc/logging.cpp"),
        "-L", torch_lib, f"-Wl,-rpath,{torch_lib}",
        "-L", py_libdir,
        "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_python", "-luring",
    ]
    if py_lib:
        cmd.append(f"-l{py_lib}")
    subprocess.run(cmd, check=True)
    return binary


def _write_files(directory, n_files, blocks_per_file):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n_files):
        p = directory / f"pool_ssd_{i}.bin"
        data = bytearray()
        for b in range(blocks_per_file):
            data.extend(((i << 16) | b).to_bytes(4, "little") * 1024)
            data.extend(b"\x00" * 4096)
        p.write_bytes(data)
        paths.append(str(p))
    return {0: paths}


def test_worker_pool_unit(worker_pool_probe):
    result = subprocess.run(
        [str(worker_pool_probe)], capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, (
        f"probe rc={result.returncode}:\n{result.stderr}"
    )


def test_fallback_pool_reused_and_stats(tmp_path):
    torch = pytest.importorskip("torch")
    from flexkv import c_ext

    n_files, blocks_per_file = 4, 16
    files = _write_files(tmp_path, n_files, blocks_per_file)
    ioctx = c_ext.SSDIOCTX(files, 1, 0, 0)  # io_uring disabled

    s0 = ioctx.get_io_stats()
    assert s0["sync_workers"] == 0 and s0["sync_batches"] == 0
    assert s0["sync_tasks"] == 0 and s0["submitted"] == 0

    layer_ids = torch.tensor([0], dtype=torch.int32)
    cpu = torch.zeros(64 * 8192, dtype=torch.uint8)

    def read_blocks(ssd_blocks, cpu_blocks, n_threads):
        c_ext.transfer_kv_blocks_ssd(
            ioctx, layer_ids, cpu.data_ptr(),
            torch.tensor(ssd_blocks, dtype=torch.int64),
            torch.tensor(cpu_blocks, dtype=torch.int64),
            4096, 4096, 4096, 4096, 4096, 8192,
            True, blocks_per_file, 1, n_threads, 1, True,
        )

    # First fallback call lazily creates the pool and runs one task.
    read_blocks([0], [0], 1)
    s1 = ioctx.get_io_stats()
    assert s1["sync_workers"] >= 4
    assert s1["sync_batches"] == 1
    assert s1["sync_tasks"] == 1
    assert s1["submitted"] == 0 and s1["completed"] == 0
    assert s1["async_bytes"] == 0
    assert cpu[:4].numpy().tobytes() == (0).to_bytes(4, "little")
    workers = s1["sync_workers"]

    # 4 blocks split across 2 worker slices -> 2 tasks, same pool.
    read_blocks([1, 5, 9, 13], [0, 1, 2, 3], 2)
    s2 = ioctx.get_io_stats()
    assert s2["sync_workers"] == workers
    assert s2["sync_batches"] == 2
    assert s2["sync_tasks"] == 3
    for cb, sb in enumerate([1, 5, 9, 13]):
        fidx, blk = sb % n_files, sb // n_files
        got = cpu[cb * 8192: cb * 8192 + 4].numpy().tobytes()
        assert got == ((fidx << 16) | blk).to_bytes(4, "little")

    # Concurrent callers share the pool without interfering.
    n_threads, n_iters = 8, 8

    def worker(tid):
        buf = torch.zeros(64 * 8192, dtype=torch.uint8)
        for it in range(n_iters):
            cbs = [(tid + it + b) % 16 for b in range(4)]
            sbs = [((tid + it + b) % blocks_per_file) * n_files + (b % n_files)
                   for b in range(4)]
            c_ext.transfer_kv_blocks_ssd(
                ioctx, layer_ids, buf.data_ptr(),
                torch.tensor(sbs, dtype=torch.int64),
                torch.tensor(cbs, dtype=torch.int64),
                4096, 4096, 4096, 4096, 4096, 8192,
                True, blocks_per_file, 1, 2, 1, True,
            )
        return None

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        errors = list(ex.map(worker, range(n_threads)))
    assert all(e is None for e in errors)

    s3 = ioctx.get_io_stats()
    calls = n_threads * n_iters
    assert s3["sync_workers"] == workers
    assert s3["sync_batches"] == s2["sync_batches"] + calls
    assert s3["sync_tasks"] == s2["sync_tasks"] + calls * 2
    assert s3["sync_batches"] >= s2["sync_batches"] >= s1["sync_batches"]
    del ioctx


def test_fallback_error_propagates_and_pool_survives(tmp_path):
    torch = pytest.importorskip("torch")
    from flexkv import c_ext

    files = _write_files(tmp_path / "one_block", 1, 1)
    ioctx = c_ext.SSDIOCTX(files, 1, 0, 0)
    layer_ids = torch.tensor([0], dtype=torch.int32)
    cpu = torch.zeros(4 * 8192, dtype=torch.uint8)

    def call(ssd_block):
        c_ext.transfer_kv_blocks_ssd(
            ioctx, layer_ids, cpu.data_ptr(),
            torch.tensor([ssd_block], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            4096, 4096, 4096, 4096, 4096, 8192,
            True, 1, 1, 1, 1, True,
        )

    call(0)
    after_ok = ioctx.get_io_stats()
    assert after_ok["sync_batches"] == 1 and after_ok["sync_tasks"] == 1

    # Block 5 is past EOF: the worker must surface its error to the caller.
    with pytest.raises(RuntimeError):
        call(5)
    after_err = ioctx.get_io_stats()
    assert after_err["sync_batches"] == 2 and after_err["sync_tasks"] == 2
    assert after_err["sync_workers"] == after_ok["sync_workers"]

    # The pool must remain healthy for later transfers.
    cpu.zero_()
    call(0)
    after_recover = ioctx.get_io_stats()
    assert after_recover["sync_batches"] == 3
    assert after_recover["sync_tasks"] == 3
    assert cpu[0:4].numpy().tobytes() == b"\x00\x00\x00\x00"


def test_io_uring_path_does_not_create_worker_pool(tmp_path):
    torch = pytest.importorskip("torch")
    from flexkv import c_ext

    n_files, blocks_per_file = 4, 16
    files = _write_files(tmp_path, n_files, blocks_per_file)
    ioctx = c_ext.SSDIOCTX(files, 1, 128, 0)
    cpu = torch.zeros(8 * 8192, dtype=torch.uint8)
    c_ext.transfer_kv_blocks_ssd(
        ioctx, torch.tensor([0], dtype=torch.int32), cpu.data_ptr(),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        4096, 4096, 4096, 4096, 4096, 8192,
        True, blocks_per_file, 1, 1, 1, True,
    )
    stats = ioctx.get_io_stats()
    assert stats["submitted"] == 1 and stats["completed"] == 1
    assert stats["sync_workers"] == 0
    assert stats["sync_batches"] == 0 and stats["sync_tasks"] == 0
