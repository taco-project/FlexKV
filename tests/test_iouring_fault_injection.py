"""Fault-injection coverage for the io_uring ring pool and fallback pool.

Four failure modes that cannot be produced by ordinary I/O:

* ``grow-fail``      - a lazily grown ring fails ``io_uring_queue_init`` (fd
                       budget squeezed with ``RLIMIT_NOFILE``). The dead ring
                       must not occupy a pool slot, growth must be counted, and
                       growth must work again once the budget is restored.
* ``cancel-abort``   - the drain-time async cancel is injected to fail
                       (``FLEXKV_IOURING_TEST_CANCEL=fail``) and the stuck policy
                       is ``abort``: drain must terminate by killing the process
                       instead of returning into freed buffers or hanging.
* ``cancel-recover`` - same injected cancel failure, default ``wait`` policy:
                       requests that complete late must still be reaped and the
                       ring must be reusable afterwards.
* ``pool-reentry``   - a fallback-pool task that calls ``run()`` on its own pool
                       must raise ``std::logic_error`` instead of deadlocking.
"""
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def fault_probe(tmp_path_factory):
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

    directory = tmp_path_factory.mktemp("iouring-fault")
    source = directory / "probe.cpp"
    source.write_text(r'''
#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "transfer_ssd.h"

using namespace flexkv;

static constexpr size_t kIoBytes = 4096;

static void fill_file(const std::string &path, size_t size) {
  int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  if (fd < 0) { perror("open data"); std::abort(); }
  std::vector<char> buf(4096, 0x61);
  for (size_t off = 0; off < size; off += buf.size()) {
    size_t n = size - off < buf.size() ? size - off : buf.size();
    if (write(fd, buf.data(), n) != (ssize_t)n) { perror("write data"); std::abort(); }
  }
  close(fd);
}

// Number of descriptors currently open in this process (digit-named entries of
// /proc/self/fd, including the directory handle). Setting RLIMIT_NOFILE to this
// value leaves no room for a new descriptor, so io_uring_setup must fail with
// EMFILE. No floor is applied: a floor would hand the grow path a free fd and
// make the injection silently succeed.
static int count_open_fds() {
  DIR *d = opendir("/proc/self/fd");
  if (d == nullptr) return -1;
  int count = 0;
  while (struct dirent *entry = readdir(d)) {
    if (entry->d_name[0] >= '0' && entry->d_name[0] <= '9') ++count;
  }
  closedir(d);
  return count - 1;  // the DIR handle itself is closed again
}

static int run_grow_fail(const std::string &dir) {
  const std::string path = dir + "/grow.bin";
  fill_file(path, 64 * 1024);

  std::map<int, std::vector<std::string>> files;
  files[0] = {path};

  SSDIOCTX ioctx(files, 1, 16, 0, 4);
  if (!ioctx.iouring_enabled()) {
    std::fprintf(stderr, "io_uring unavailable\n");
    return 77;
  }

  auto held = ioctx.acquire_iouring();  // occupy the only shard
  if (!held) return 2;

  rlimit original;
  if (getrlimit(RLIMIT_NOFILE, &original) != 0) return 2;
  const int open_now = count_open_fds();
  if (open_now < 0) return 2;
  rlimit squeezed = original;
  squeezed.rlim_cur = static_cast<rlim_t>(open_now);
  if (squeezed.rlim_cur >= original.rlim_cur) {
    std::fprintf(stderr, "cannot squeeze fd budget\n");
    return 77;
  }
  if (setrlimit(RLIMIT_NOFILE, &squeezed) != 0) return 2;

  std::atomic<int> acquired{0};
  std::thread grower([&]() {
    auto lease = ioctx.acquire_iouring();
    if (lease) acquired.fetch_add(1);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  const int rings_after_failure = ioctx.num_iouring_rings();
  const uint64_t failures = ioctx.grow_failures();
  const auto stats = ioctx.get_io_stats();

  if (setrlimit(RLIMIT_NOFILE, &original) != 0) return 2;
  held = IOUringLease();  // let the waiting caller take the existing shard
  grower.join();

  // With the fd budget restored, the pool must be able to grow again: this is
  // the degradation path that keeps working after a transient failure.
  auto held_again = ioctx.acquire_iouring();
  std::atomic<int> regrown{0};
  std::thread regrow([&]() {
    auto lease = ioctx.acquire_iouring();
    if (lease) regrown.fetch_add(1);
  });
  regrow.join();
  const int rings_after_recovery = ioctx.num_iouring_rings();
  held_again = IOUringLease();

  std::fprintf(stderr,
               "rings_fail=%d failures=%llu stat_failures=%llu "
               "rings_recover=%d acquired=%d regrown=%d\n",
               rings_after_failure, (unsigned long long)failures,
               (unsigned long long)stats.grow_failures, rings_after_recovery,
               acquired.load(), regrown.load());

  if (rings_after_failure != 1) return 1;   // dead ring must not be published
  if (failures < 1) return 1;               // failure must be observable
  if (stats.grow_failures != failures) return 1;
  if (acquired.load() != 1) return 1;       // caller fell back to slot 0
  if (rings_after_recovery != 2) return 1;  // growth recovers
  if (regrown.load() != 1) return 1;
  return 0;
}

static int run_cancel(bool expect_abort, const std::string &dir) {
  const std::string fifo_path = dir + "/block.fifo";
  const std::string ok_path = dir + "/ok.bin";
  fill_file(ok_path, 8192);
  if (mkfifo(fifo_path.c_str(), 0600) != 0) { perror("mkfifo"); return 2; }
  int fifo_fd = open(fifo_path.c_str(), O_RDWR);
  if (fifo_fd < 0) { perror("open fifo"); return 2; }

  static char bufs[4][kIoBytes];
  IOUring ring(16, 0);
  if (!ring.enabled()) {
    std::fprintf(stderr, "io_uring unavailable\n");
    return 77;
  }
  for (int i = 0; i < 4; ++i) {
    // offset = -1 streaming reads on an idle FIFO: pending until data arrives.
    if (ring.prep_read(fifo_fd, bufs[i], kIoBytes, static_cast<uint64_t>(-1)) != 0) {
      std::fprintf(stderr, "prep_read failed\n");
      return 2;
    }
  }
  if (ring.submit() != 0) { std::fprintf(stderr, "submit failed\n"); return 2; }

  std::thread feeder;
  if (!expect_abort) {
    // The cancel is injected to fail, so the only way drain() can finish is the
    // requests completing on their own: unblock the FIFO after two slices.
    feeder = std::thread([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
      std::vector<char> payload(4 * kIoBytes, 0x5a);
      size_t off = 0;
      while (off < payload.size()) {
        ssize_t w = write(fifo_fd, payload.data() + off, payload.size() - off);
        if (w <= 0) break;
        off += static_cast<size_t>(w);
      }
    });
  }

  const auto t0 = std::chrono::steady_clock::now();
  ring.drain(0);
  const long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  if (feeder.joinable()) feeder.join();

  if (expect_abort) {
    std::fprintf(stderr, "drain returned after %ld ms despite abort policy\n",
                 elapsed_ms);
    close(fifo_fd);
    return 1;
  }

  // Requests completed late, so drain must have reaped them and left the ring
  // clean: a normal file read has to work immediately.
  char okbuf[kIoBytes];
  memset(okbuf, 0, sizeof(okbuf));
  int ok_fd = open(ok_path.c_str(), O_RDONLY);
  const int rc_prep = ring.prep_read(ok_fd, okbuf, kIoBytes, 0);
  const int rc_submit = ring.submit();
  const int rc_wait = ring.wait_completion();
  close(ok_fd);
  bool content_ok = true;
  for (size_t i = 0; i < kIoBytes; ++i) {
    if (okbuf[i] != 0x61) { content_ok = false; break; }
  }
  std::fprintf(stderr,
               "drain_ms=%ld prep=%d submit=%d wait=%d content_ok=%d\n",
               elapsed_ms, rc_prep, rc_submit, rc_wait, int(content_ok));
  close(fifo_fd);
  if (elapsed_ms > 6000) return 1;
  if (rc_prep != 0 || rc_submit != 0 || rc_wait != 0 || !content_ok) return 1;
  return 0;
}

// FLEXKV_IOURING_TEST_WAIT_ERROR makes every drain-time wait fail with a
// non-retryable errno. drain must then stop waiting but keep reaping: it may
// not return while requests are still in flight (their buffers would be freed).
static int run_wait_error(const std::string &dir, bool expect_abort) {
  const std::string fifo_path = dir + "/wait_error.fifo";
  const std::string ok_path = dir + "/wait_error_ok.bin";
  fill_file(ok_path, 8192);
  if (mkfifo(fifo_path.c_str(), 0600) != 0) { perror("mkfifo"); return 2; }
  int fifo_fd = open(fifo_path.c_str(), O_RDWR);
  if (fifo_fd < 0) { perror("open fifo"); return 2; }

  static char bufs[4][kIoBytes];
  IOUring ring(16, 0);
  if (!ring.enabled()) {
    std::fprintf(stderr, "io_uring unavailable\n");
    return 77;
  }
  for (int i = 0; i < 4; ++i) {
    if (ring.prep_read(fifo_fd, bufs[i], kIoBytes, static_cast<uint64_t>(-1)) != 0) {
      std::fprintf(stderr, "prep_read failed\n");
      return 2;
    }
  }
  if (ring.submit() != 0) return 2;

  if (expect_abort) {
    // No data ever arrives and cancellation is injected to fail, so the only
    // conforming outcome is termination by the stuck policy.
    ring.drain(0);
    std::fprintf(stderr, "drain returned despite the abort policy\n");
    close(fifo_fd);
    return 1;
  }

  std::thread feeder([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    std::vector<char> payload(4 * kIoBytes, 0x37);
    size_t off = 0;
    while (off < payload.size()) {
      ssize_t w = write(fifo_fd, payload.data() + off, payload.size() - off);
      if (w <= 0) break;
      off += static_cast<size_t>(w);
    }
  });

  const auto t0 = std::chrono::steady_clock::now();
  ring.drain(0);  // every wait fails: must fall back to polling, not return
  const long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  // Sampled before the feeder is joined: if drain returned while the reads were
  // still pending, these buffers are untouched, which is precisely the
  // use-after-free window this test forbids.
  const bool data_present = bufs[0][0] == 0x37 && bufs[3][kIoBytes - 1] == 0x37;
  feeder.join();

  const int flags = fcntl(fifo_fd, F_GETFL, 0);
  fcntl(fifo_fd, F_SETFL, flags | O_NONBLOCK);
  char probe_byte = 0;
  const ssize_t left = read(fifo_fd, &probe_byte, 1);

  // The ring must be clean enough to reuse immediately.
  char okbuf[kIoBytes];
  memset(okbuf, 0, sizeof(okbuf));
  int ok_fd = open(ok_path.c_str(), O_RDONLY);
  const int rc_prep = ring.prep_read(ok_fd, okbuf, kIoBytes, 0);
  const int rc_submit = ring.submit();
  const int rc_wait = ring.wait_completion();
  close(ok_fd);
  bool content_ok = true;
  for (size_t i = 0; i < kIoBytes; ++i) {
    if (okbuf[i] != 0x61) { content_ok = false; break; }
  }

  std::fprintf(stderr,
               "drain_ms=%ld data_present=%d pipe_left=%zd prep=%d submit=%d "
               "wait=%d content_ok=%d\n",
               elapsed_ms, int(data_present), left, rc_prep, rc_submit, rc_wait,
               int(content_ok));
  close(fifo_fd);
  unlink(fifo_path.c_str());
  unlink(ok_path.c_str());
  if (!data_present) return 1;
  if (elapsed_ms > 8000) return 1;
  if (rc_prep != 0 || rc_submit != 0 || rc_wait != 0 || !content_ok) return 1;
  return 0;
}

static int run_pool_reentry() {
  SSDWorkerPool pool(2);
  SSDWorkerPool other(2);
  bool caught = false;
  bool wrong_type = false;
  bool cross_pool_failed = false;

  std::vector<std::function<void()>> outer;
  outer.push_back([&]() {
    // Same pool: rejected (this is the batch that would deadlock).
    std::vector<std::function<void()>> inner;
    inner.push_back([]() {});
    try {
      pool.run(inner);
    } catch (const std::logic_error &) {
      caught = true;
    } catch (...) {
      wrong_type = true;
    }

    // A different pool: legal, and its tasks must actually run.
    std::vector<std::function<void()>> nested;
    for (int i = 0; i < 4; ++i) nested.push_back([]() {});
    try {
      other.run(nested);
    } catch (...) {
      cross_pool_failed = true;
    }
  });
  pool.run(outer);  // must neither deadlock nor surface the inner error

  if (!caught || wrong_type || cross_pool_failed) {
    std::fprintf(stderr, "reentry caught=%d wrong_type=%d cross_pool_failed=%d\n",
                 int(caught), int(wrong_type), int(cross_pool_failed));
    return 1;
  }
  if (other.completed_batches() != 1 || other.completed_tasks() != 4) {
    std::fprintf(stderr, "cross pool batches=%llu tasks=%llu\n",
                 (unsigned long long)other.completed_batches(),
                 (unsigned long long)other.completed_tasks());
    return 1;
  }

  // Both pools must still be fully usable after the rejected reentry.
  std::atomic<int> ran{0};
  std::vector<std::function<void()>> again;
  for (int i = 0; i < 8; ++i) again.push_back([&]() { ran.fetch_add(1); });
  pool.run(again);
  std::fprintf(stderr,
               "reentry_caught=1 tasks=%d batches=%llu other_batches=%llu "
               "other_tasks=%llu\n",
               ran.load(), (unsigned long long)pool.completed_batches(),
               (unsigned long long)other.completed_batches(),
               (unsigned long long)other.completed_tasks());
  if (ran.load() != 8) return 1;
  if (pool.completed_batches() != 2) return 1;
  if (pool.completed_tasks() != 9) return 1;  // 1 outer + 8
  return 0;
}

int main(int argc, char **argv) {
  rlimit core_lim{0, 0};
  setrlimit(RLIMIT_CORE, &core_lim);
  alarm(25);  // a hang in any injected path fails via SIGALRM

  if (argc != 3) return 2;
  const std::string mode = argv[1];
  const std::string dir = argv[2];

  if (mode == "grow-fail") return run_grow_fail(dir);
  if (mode == "cancel-abort") return run_cancel(true, dir);
  if (mode == "cancel-recover") return run_cancel(false, dir);
  if (mode == "wait-error-recover") return run_wait_error(dir, false);
  if (mode == "wait-error-abort") return run_wait_error(dir, true);
  if (mode == "pool-reentry") return run_pool_reentry();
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
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return binary


def _run(probe, mode, tmp_path, env=None, timeout=40):
    full_env = dict(os.environ)
    full_env.pop("FLEXKV_IOURING_TEST_CANCEL", None)
    full_env.pop("FLEXKV_IOURING_TEST_WAIT_ERROR", None)
    full_env.pop("FLEXKV_IOURING_STUCK_POLICY", None)
    full_env.pop("FLEXKV_IOURING_STUCK_MS", None)
    if env:
        full_env.update(env)
    return subprocess.run(
        [str(probe), mode, str(tmp_path)],
        capture_output=True, text=True, timeout=timeout, env=full_env,
    )


def test_unrecoverable_wait_error_keeps_reaping(fault_probe, tmp_path):
    """A broken wait must not turn into "return with requests in flight".

    Cancellation is injected to fail as well, otherwise the pending FIFO reads
    would be cancelled in microseconds and drain would never need to poll.
    """
    result = _run(
        fault_probe, "wait-error-recover", tmp_path,
        env={
            "FLEXKV_IOURING_TEST_WAIT_ERROR": "9",  # -EBADF on every wait
            "FLEXKV_IOURING_TEST_CANCEL": "fail",   # nothing gets cancelled
        },
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stdout}{result.stderr}"
    assert result.returncode == 0, (
        f"wait-error-recover rc={result.returncode}:\n{result.stdout}{result.stderr}"
    )
    logs = result.stdout + result.stderr
    assert "fallback=poll" in logs, logs[-4000:]


def test_grow_failure_does_not_occupy_a_pool_slot(fault_probe, tmp_path):
    result = _run(fault_probe, "grow-fail", tmp_path)
    assert result.returncode != 77, f"unsupported in environment: {result.stderr}"
    assert result.returncode == 0, (
        f"grow-fail rc={result.returncode}:\n{result.stderr}"
    )


def test_cancel_failure_aborts_instead_of_returning_unsafe(fault_probe, tmp_path):
    result = _run(
        fault_probe, "cancel-abort", tmp_path,
        env={
            "FLEXKV_IOURING_TEST_CANCEL": "fail",
            "FLEXKV_IOURING_STUCK_POLICY": "abort",
            "FLEXKV_IOURING_STUCK_MS": "400",
        },
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stderr}"
    # Bounded termination: SIGABRT, not a hang and not a normal return.
    assert result.returncode == -6, (
        f"expected SIGABRT, got rc={result.returncode}:\n"
        f"{result.stdout}{result.stderr}"
    )
    logs = result.stdout + result.stderr
    assert "policy=abort" in logs, logs[-4000:]


def test_cancel_failure_recovers_when_io_completes(fault_probe, tmp_path):
    result = _run(
        fault_probe, "cancel-recover", tmp_path,
        env={"FLEXKV_IOURING_TEST_CANCEL": "fail"},
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stderr}"
    assert result.returncode == 0, (
        f"cancel-recover rc={result.returncode}:\n{result.stderr}"
    )


def test_worker_pool_reentry_raises_instead_of_deadlocking(fault_probe, tmp_path):
    result = _run(fault_probe, "pool-reentry", tmp_path)
    assert result.returncode == 0, (
        f"pool-reentry rc={result.returncode}:\n{result.stdout}{result.stderr}"
    )


def test_wait_error_abort_policy_terminates(fault_probe, tmp_path):
    """The abort policy must also cover the poll fallback, not just -ETIME."""
    result = _run(
        fault_probe, "wait-error-abort", tmp_path,
        env={
            "FLEXKV_IOURING_TEST_WAIT_ERROR": "9",
            "FLEXKV_IOURING_TEST_CANCEL": "fail",
            "FLEXKV_IOURING_STUCK_POLICY": "abort",
            "FLEXKV_IOURING_STUCK_MS": "300",
        },
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stdout}{result.stderr}"
    assert result.returncode == -6, (
        f"expected SIGABRT, got rc={result.returncode}:\n"
        f"{result.stdout}{result.stderr}"
    )
    logs = result.stdout + result.stderr
    assert "policy=abort" in logs, logs[-4000:]


def test_wait_policy_keeps_waiting_past_the_deadline(fault_probe, tmp_path):
    """`wait` must neither abort nor return early, and must log that choice."""
    result = _run(
        fault_probe, "cancel-recover", tmp_path,
        env={
            "FLEXKV_IOURING_TEST_CANCEL": "fail",
            "FLEXKV_IOURING_STUCK_POLICY": "wait",
            "FLEXKV_IOURING_STUCK_MS": "200",
        },
    )
    assert result.returncode != 77, f"unsupported in environment: {result.stdout}{result.stderr}"
    assert result.returncode == 0, (
        f"cancel-recover rc={result.returncode}:\n{result.stdout}{result.stderr}"
    )
    logs = result.stdout + result.stderr
    assert "status=stuck" in logs and "policy=wait" in logs, logs[-4000:]
