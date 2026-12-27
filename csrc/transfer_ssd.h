#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <errno.h>
#include <liburing.h>
#include <memory>
#include <mutex>
#include <thread>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <stdlib.h>
#include <torch/extension.h>
#include <unistd.h>
#include <vector>

#include "logging.h"

#ifndef IOPRIO_CLASS_SHIFT
#define IOPRIO_CLASS_SHIFT 13
#define IOPRIO_PRIO_MASK ((1UL << IOPRIO_CLASS_SHIFT) - 1)
#define IOPRIO_PRIO_VALUE(class, data) (((class) << IOPRIO_CLASS_SHIFT) | data)
#define IOPRIO_CLASS_RT 1
#define IOPRIO_CLASS_BE 2
#define IOPRIO_CLASS_IDLE 3
#endif

namespace flexkv {

class IOUring {
public:
  IOUring(int _entries, int flags) {
    entries = 0;
    prepared = 0;
    inflight = 0;
    cqe_err = 0;
    total_cqe_err = 0;
    total_over_limit = 0;
    total_submitted = 0;
    total_completed = 0;
    total_bytes = 0;
    total_sync_fallbacks = 0;
    total_sync_fallback_bytes = 0;

    if (_entries > 0) {
      // io_uring_queue_init reports failure as -errno in its return value.
      const int rc = io_uring_queue_init(_entries, &ring, flags);
      if (rc == 0) {
        entries = _entries;
      } else {
        FLEXKV_LOG_ERROR(
            "operation=io_uring_init act=complete status=failed "
            "entries=%d flags=%d errno=%d fallback=threaded_pread "
            "hint=\"container seccomp may block io_uring_setup; run with "
            "--security-opt seccomp=unconfined\"",
            _entries, flags, -rc);
      }
    }

    // Probe whether RT ioprio is permitted without leaving a permanent change
    // on the calling thread's io priority; SQEs carry their own ioprio.
    const long saved_ioprio =
        syscall(SYS_ioprio_get, 1 /* IOPRIO_WHO_PROCESS */, 0);
    rt_supported = (syscall(SYS_ioprio_set, 1, 0,
                            IOPRIO_PRIO_VALUE(IOPRIO_CLASS_RT, 0)) == 0);
    if (saved_ioprio >= 0) {
      syscall(SYS_ioprio_set, 1, 0, static_cast<unsigned long>(saved_ioprio));
    }
    if (rt_supported) {
      read_ioprio = IOPRIO_PRIO_VALUE(IOPRIO_CLASS_RT, 0);
    } else {
      read_ioprio = IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 0);
    }
    write_ioprio = IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 4);

    FLEXKV_LOG_DEBUG(
        "operation=io_uring_priority act=configure status=success "
        "rt_ioprio=%s",
        rt_supported ? "supported" : "unsupported fallback=best_effort");
  }

  ~IOUring() {
    if (entries > 0) {
      drain();
      io_uring_queue_exit(&ring);
    }

    dump(0);
  }

  bool enabled() { return entries > 0; }

  struct Stats {
    uint64_t submitted;
    uint64_t completed;
    uint64_t bytes;
    uint64_t over_limit;
    uint64_t cqe_errors;
    uint64_t sync_fallbacks;
    uint64_t sync_fallback_bytes;
  };

  // Snapshot of one ring's lifetime counters; safe to read even while another
  // thread owns a lease. Lifetime counters never decrease.
  //
  // The completed<=submitted invariant is a *cross-variable* one, so relaxed
  // loads on both are not enough: a reader could observe a fresh `completed`
  // while the matching `submitted` store (a different object) is still not
  // visible. x86's TSO makes that impossible in practice, but ARM/POWER are
  // free to do it. Completions are therefore published with release and read
  // here with acquire: observing completion C synchronizes-with the writer that
  // produced it, so every submission that C refers to is visible to this
  // thread, and the following load of `submitted` cannot be below C.
  Stats stats() const {
    const auto rel = std::memory_order_relaxed;
    const uint64_t completed =
        total_completed.load(std::memory_order_acquire);
    const uint64_t submitted = total_submitted.load(rel);
    return {submitted, completed,
            total_bytes.load(rel), total_over_limit.load(rel),
            total_cqe_err.load(rel), total_sync_fallbacks.load(rel),
            total_sync_fallback_bytes.load(rel)};
  }

  void record_sync_fallback(uint64_t bytes) {
    total_sync_fallbacks.fetch_add(1, std::memory_order_relaxed);
    total_sync_fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }

  int submit() {
    while (prepared > 0) {
      const int rc = io_uring_submit(&ring);
      if (rc < 0) {
        if (rc == -EINTR || rc == -EAGAIN) {
          continue;
        }
        return -1;
      }
      if (rc == 0) {
        // No forward progress without new completions; report failure so
        // callers drain instead of silently leaving SQEs unsubmitted.
        return -1;
      }

      prepared -= rc;
      inflight += rc;
      total_submitted += rc;
    }
    return 0;
  }

  // Drop unsubmitted SQEs and reap all in-flight requests so the ring is
  // quiescent and clean for reuse. Never throws: safe on exception paths and
  // in ~IOUring().
  //
  // Bounded, but deliberately not allowed to *give up*: an SQE that reached the
  // kernel keeps reading/writing the caller's buffer (and the caller's iovec
  // array for vectored I/O) until its CQE is reaped. Returning on a timeout
  // would hand freed memory back to the kernel, i.e. a use-after-free the
  // process cannot detect or recover from. The deadline therefore only decides
  // *how* we keep waiting:
  //   * wait  (default): keep waiting in kDrainSliceMs slices, warn every 10 s;
  //   * abort (FLEXKV_IOURING_STUCK_POLICY=abort): log diagnostics and
  //     std::abort(), which is bounded and never returns into a caller whose
  //     buffers may already be gone.
  // Requests still pending after cancel_after_ms are cancelled via io_uring
  // async cancellation. The cancel is re-armed every slice, so a cancel that
  // failed to submit, or raced with a request that was not yet cancellable, is
  // retried instead of leaving drain() blocked forever in a single wait.
  // Callers must keep user buffers alive until drain() returns.
  void drain(uint64_t cancel_after_ms = 1000) noexcept {
    if (entries <= 0) {
      return;
    }

    // Unsubmitted SQEs have not been published to the kernel SQ tail yet.
    // Rewinding sqe_tail back to the kernel-consumed head discards them
    // without ever submitting them.
    ring.sq.sqe_tail = io_uring_load_sq_head(&ring);
    prepared = 0;

    const auto start = std::chrono::steady_clock::now();
    auto next_cancel =
        start + std::chrono::milliseconds(cancel_after_ms);
    const long stuck_ms = drain_stuck_ms();
    const bool abort_when_stuck = drain_stuck_aborts();
    const int injected_wait_error = drain_wait_injected_error();
    bool cancel_attempted = false;
    // Set once the kernel can no longer be waited on (unrecoverable wait
    // error). Reaping switches to polling: returning here would free buffers
    // that in-flight requests may still read/write.
    bool poll_only = false;
    long last_warn_ms = -10000;

    constexpr int MAX_CQES = 32;
    io_uring_cqe *cqes[MAX_CQES];
    while (inflight > 0) {
      // Single enforcement point for the stuck policy. It runs on *every*
      // retry path - -ETIME, -EINTR/-EAGAIN/-EBUSY, a failed cancel submission,
      // and the poll fallback - so no error loop can bypass it. The clock is
      // monotonic and measured from the moment cancellation started.
      if (cancel_attempted) {
        check_drain_stuck(elapsed_ms_since(start), cancel_after_ms, stuck_ms,
                          abort_when_stuck, last_warn_ms);
      }

      unsigned count = io_uring_peek_batch_cqe(&ring, cqes, MAX_CQES);
      if (count == 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_cancel) {
          if (!drain_cancel_injected_failure()) {
            submit_drain_cancel(&ring, kCancelUserData);
          }
          cancel_attempted = true;
          next_cancel = now + std::chrono::milliseconds(kDrainSliceMs);
        }

        // Always a timeout wait: drain must never sit in a single unbounded
        // wait, otherwise it cannot log, retry the cancel, or enforce the
        // stuck policy. The slice is capped so liveness checks stay periodic.
        if (poll_only) {
          // No wait can succeed any more, but completions that already landed
          // are still in the CQ ring. Poll slowly instead of returning (which
          // would be a use-after-free) or spinning (which would burn a CPU).
          std::this_thread::sleep_for(std::chrono::milliseconds(kDrainPollMs));
          continue;
        }
        const long remain_ms = std::max<long>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(
                   next_cancel - std::chrono::steady_clock::now()).count());
        const long slice_ms = std::min<long>(remain_ms, kDrainSliceMs);
        struct __kernel_timespec ts {};
        ts.tv_sec = slice_ms / 1000;
        ts.tv_nsec = (slice_ms % 1000) * 1000000L;

        io_uring_cqe *one = nullptr;
        const int rc = injected_wait_error != 0
                           ? -injected_wait_error
                           : io_uring_wait_cqe_timeout(&ring, &one, &ts);
        if (rc == -ETIME) {
          continue;  // normal slice expiry; the loop top applies the policy
        }
        if (rc < 0) {
          if (rc == -EINTR || rc == -EAGAIN || rc == -EBUSY) {
            // A signal storm can make the wait return immediately, forever.
            // Back off a hair so the retry loop cannot burn a core; the policy
            // at the loop top still bounds total time under the abort policy.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
          }
          // The wait itself failed permanently (e.g. -EBADF/-EINVAL on a ring
          // whose fd is gone). No future completion can be waited for, but
          // requests may still be in flight, so drain must not return here: it
          // polls for completions that already landed and lets the stuck policy
          // decide how to terminate.
          FLEXKV_LOG_ERROR(
              "operation=io_uring act=drain status=wait_failed rc=%d "
              "inflight=%d fallback=poll",
              rc, inflight);
          poll_only = true;
          continue;
        }
        count = 1;
        cqes[0] = one;
      }

      int user_cqes = 0;
      for (unsigned i = 0; i < count; i++) {
        if (is_cancel_marker(cqes[i])) {
          continue;  // cancel-control CQE, not a user I/O completion
        }
        if (failed(cqes[i])) {
          cqe_err++;
        }
        if (cqes[i]->res > 0) {
          total_bytes.fetch_add(static_cast<uint64_t>(cqes[i]->res),
                                std::memory_order_relaxed);
        }
        user_cqes++;
      }
      io_uring_cq_advance(&ring, count);
      total_completed.fetch_add(user_cqes, std::memory_order_release);
      inflight -= user_cqes;
    }

    // Fold errors from the drained requests into lifetime stats without
    // leaking them into the next batch's wait_completion() result.
    total_cqe_err += cqe_err;
    cqe_err = 0;
    if (inflight == 0) {
      total_completed.store(total_submitted.load(std::memory_order_relaxed),
                            std::memory_order_release);
    }
  }

  int wait_completion() {
    constexpr int MAX_CQES = 32;
    io_uring_cqe *cqes[MAX_CQES];
    while (total_completed < total_submitted) {
      unsigned count = io_uring_peek_batch_cqe(&ring, cqes, MAX_CQES);
      if (count == 0) {
        const int rc = io_uring_wait_cqe(&ring, &cqe);
        if (rc < 0) {
          if (rc == -EINTR || rc == -EAGAIN)
            continue;
          return -1;
        }
        count = 1;
        cqes[0] = cqe;
      }

      // A drain() whose async cancel failed can leave the cancel-control CQE
      // behind after the drain loop already saw inflight == 0. It is not a user
      // I/O completion: counting it would overrun total_completed, so this
      // batch would stop waiting one completion early and report a spurious
      // failure.
      int user_cqes = 0;
      for (unsigned i = 0; i < count; i++) {
        if (is_cancel_marker(cqes[i])) {
          continue;
        }
        if (failed(cqes[i])) {
          cqe_err++;
        }
        if (cqes[i]->res > 0) {
          total_bytes.fetch_add(static_cast<uint64_t>(cqes[i]->res),
                                std::memory_order_relaxed);
        }
        user_cqes++;
      }
      io_uring_cq_advance(&ring, count);
      total_completed.fetch_add(user_cqes, std::memory_order_release);
      inflight -= user_cqes;
    }

    if (cqe_err) {
      total_cqe_err += cqe_err;
      cqe_err = 0;
      return -1;
    }
    return 0;
  }

  int prep_read(int fd, void *ptr, uint64_t size, uint64_t offset) {
    if (prepare()) {
      total_over_limit++;
      return -1;
    }

    sqe = io_uring_get_sqe(&ring);
    if (!sqe) {
      return -1;
    }

    // Single-segment I/O: io_uring_prep_read takes (buf, len) directly, so we
    // avoid a per-I/O heap iovec (and the matching delete on completion).
    io_uring_prep_read(sqe, fd, ptr, size, offset);
    io_uring_sqe_set_data(sqe, reinterpret_cast<void *>(size));

    sqe->ioprio = read_ioprio;

    prepared++;
    return 0;
  }

  int prep_write(int fd, void *ptr, uint64_t size, uint64_t offset) {
    if (prepare()) {
      total_over_limit++;
      return -1;
    }

    sqe = io_uring_get_sqe(&ring);
    if (!sqe) {
      return -1;
    }

    // Single-segment I/O: io_uring_prep_write takes (buf, len) directly, so we
    // avoid a per-I/O heap iovec (and the matching delete on completion).
    io_uring_prep_write(sqe, fd, ptr, size, offset);
    io_uring_sqe_set_data(sqe, reinterpret_cast<void *>(size));

    sqe->ioprio = write_ioprio;

    prepared++;
    return 0;
  }

  // Vectored I/O: readv/writev from a single offset into multiple buffers
  int prep_readv(int fd, const struct iovec *iovs, int iovcnt, uint64_t offset,
                 uint64_t size) {
    if (prepare()) {
      total_over_limit++;
      return -1;
    }
    sqe = io_uring_get_sqe(&ring);
    if (!sqe) return -1;
    io_uring_prep_readv(sqe, fd, iovs, iovcnt, offset);
    io_uring_sqe_set_data(sqe, reinterpret_cast<void *>(size));
    sqe->ioprio = read_ioprio;
    prepared++;
    return 0;
  }

  int prep_writev(int fd, const struct iovec *iovs, int iovcnt, uint64_t offset,
                  uint64_t size) {
    if (prepare()) {
      total_over_limit++;
      return -1;
    }
    sqe = io_uring_get_sqe(&ring);
    if (!sqe) return -1;
    io_uring_prep_writev(sqe, fd, iovs, iovcnt, offset);
    io_uring_sqe_set_data(sqe, reinterpret_cast<void *>(size));
    sqe->ioprio = write_ioprio;
    prepared++;
    return 0;
  }

  void dump(int force) {
    if (force || total_cqe_err.load(std::memory_order_relaxed) ||
        total_over_limit.load(std::memory_order_relaxed)) {
      const char *status =
          (total_cqe_err.load(std::memory_order_relaxed) ||
           total_over_limit.load(std::memory_order_relaxed))
              ? "degraded"
              : "success";
      if (total_cqe_err || total_over_limit) {
        FLEXKV_LOG_WARNING(
            "operation=io_uring act=summary status=%s entries=%d "
            "inflight=%d prepared=%d submitted=%lu completed=%lu "
            "over_limit=%lu cqe_errors=%lu",
            status, entries, inflight, prepared, total_submitted.load(),
            total_completed.load(), total_over_limit.load(), total_cqe_err.load());
      } else {
        FLEXKV_LOG_DEBUG(
            "operation=io_uring act=summary status=%s entries=%d "
            "inflight=%d prepared=%d submitted=%lu completed=%lu "
            "over_limit=%lu cqe_errors=%lu",
            status, entries, inflight, prepared, total_submitted.load(),
            total_completed.load(), total_over_limit.load(), total_cqe_err.load());
      }
    }
  }

private:
  // user_data of the drain-time async cancel control request. No user I/O can
  // carry it: every SQE stores its own expected byte count as user_data.
  static constexpr uint64_t kCancelUserData = ~uint64_t{0};

  static bool is_cancel_marker(const io_uring_cqe *c) {
    return io_uring_cqe_get_data64(c) == kCancelUserData;
  }

  // Longest single wait inside drain(); also the cancel re-arm period.
  static constexpr long kDrainSliceMs = 1000;

  // Polling cadence once the ring can no longer be waited on (unrecoverable
  // wait error). CQEs that already landed are still reapable, so drain keeps
  // polling instead of returning or spinning.
  static constexpr long kDrainPollMs = 100;

  // io_uring_submit attempts for one cancel SQE before giving up until the next
  // slice: a submit that keeps returning -EINTR must not stall drain inside an
  // unbounded retry loop.
  static constexpr int kCancelSubmitAttempts = 3;

  static long elapsed_ms_since(
      std::chrono::steady_clock::time_point start) noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
  }

  // Applies the stuck policy. Called from the drain loop head so every retry
  // path shares one monotonic-clock decision: either keep waiting (and warn
  // periodically) or terminate without returning into a caller whose buffers
  // the kernel may still own.
  void check_drain_stuck(long elapsed_ms, uint64_t cancel_after_ms,
                         long stuck_ms, bool abort_when_stuck,
                         long &last_warn_ms) noexcept {
    if (elapsed_ms - static_cast<long>(cancel_after_ms) < stuck_ms) {
      return;
    }
    if (abort_when_stuck) {
      FLEXKV_LOG_ERROR(
          "operation=io_uring act=drain status=unrecoverable "
          "inflight=%d elapsed_ms=%ld stuck_ms=%ld policy=abort "
          "reason=\"cancelled requests never completed; returning would free "
          "buffers the kernel still owns\"",
          inflight, elapsed_ms, stuck_ms);
      std::abort();
    }
    if (elapsed_ms - last_warn_ms >= 10000) {
      FLEXKV_LOG_WARNING(
          "operation=io_uring act=drain status=stuck inflight=%d "
          "elapsed_ms=%ld policy=wait hint=\"set "
          "FLEXKV_IOURING_STUCK_POLICY=abort to fail fast\"",
          inflight, elapsed_ms);
      last_warn_ms = elapsed_ms;
    }
  }

  // Fault-injection seam (tests only): FLEXKV_IOURING_TEST_CANCEL=fail makes
  // every drain-time cancel attempt fail without submitting, so the retry and
  // stuck-policy paths can be exercised without a wedged block device.
  static bool drain_cancel_injected_failure() {
    static const bool inject = []() {
      const char *v = ::getenv("FLEXKV_IOURING_TEST_CANCEL");
      return v != nullptr && std::strcmp(v, "fail") == 0;
    }();
    return inject;
  }

  // Fault-injection seam (tests only): FLEXKV_IOURING_TEST_WAIT_ERROR=<errno>
  // makes every drain-time wait fail with -errno without blocking, so the
  // unrecoverable-wait path is reachable without a broken ring fd.
  static int drain_wait_injected_error() {
    static const int err = []() {
      const char *v = ::getenv("FLEXKV_IOURING_TEST_WAIT_ERROR");
      const long parsed = v != nullptr ? ::strtol(v, nullptr, 10) : 0;
      return parsed > 0 && parsed < 4096 ? static_cast<int>(parsed) : 0;
    }();
    return err;
  }

  // How long a cancelled-but-unreaped request may block before the stuck policy
  // applies. Default 30 s: long enough to ride out a slow device, short enough
  // that an abort-policy deployment fails fast instead of hanging for hours.
  static long drain_stuck_ms() {
    static const long ms = []() {
      const char *v = ::getenv("FLEXKV_IOURING_STUCK_MS");
      const long parsed = v != nullptr ? ::strtol(v, nullptr, 10) : 30000;
      return parsed > 0 ? parsed : 30000;
    }();
    return ms;
  }

  // wait (default) keeps waiting safely; abort terminates the process rather
  // than returning into a caller whose buffers the kernel still owns.
  static bool drain_stuck_aborts() {
    static const bool abort_policy = []() {
      const char *v = ::getenv("FLEXKV_IOURING_STUCK_POLICY");
      return v != nullptr && std::strcmp(v, "abort") == 0;
    }();
    return abort_policy;
  }

  // Every SQE carries its expected byte count: a short read/write is as much a
  // failure as a negative result (the kernel caps one I/O at ~2 GiB, and a
  // network filesystem may return early).
  // Submit one async cancel covering every remaining request on the ring.
  // Bypasses IOUring's prepared/inflight counters; SKIP_SUCCESS suppresses
  // its success CQE and marker user_data identifies any failure CQE.
  // Retries are bounded: drain re-arms the cancel on its next slice anyway, so
  // a hostile/stuck submit can never trap it in an endless retry loop.
  static bool submit_drain_cancel(io_uring *ring, uint64_t marker) {
    io_uring_sqe *cs = io_uring_get_sqe(ring);
    if (!cs) return false;
    io_uring_prep_cancel(cs, 0,
                         IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY);
    cs->user_data = marker;
    cs->flags |= IOSQE_CQE_SKIP_SUCCESS;
    for (int attempt = 0; attempt < kCancelSubmitAttempts; ++attempt) {
      const int rc = io_uring_submit(ring);
      if (rc > 0) return true;  // the cancel SQE reached the kernel
      if (rc != -EINTR && rc != -EAGAIN) return false;
    }
    return false;
  }

  static bool failed(const io_uring_cqe *c) {
    return c->res < 0 ||
           static_cast<uint64_t>(c->res) !=
               reinterpret_cast<uint64_t>(io_uring_cqe_get_data(c));
  }

  int prepare() {
    // A ring whose io_uring_queue_init failed has no SQ/CQ to touch. Report the
    // failure so callers fall back to synchronous I/O instead of peeking at an
    // uninitialized ring (a NULL khead dereference).
    if (entries <= 0) {
      return -1;
    }

    if (prepared >= entries / 2) {
      if (submit() < 0) {
        return -1;
      }
    }

    if (inflight + prepared == entries) {
      // Discard a stale cancel-control CQE (see wait_completion): it does not
      // correspond to an entry in inflight, so reaping it as one would shift
      // the accounting.
      for (;;) {
        if (io_uring_peek_cqe(&ring, &cqe)) {
          return -1;
        }
        if (!is_cancel_marker(cqe)) {
          break;
        }
        io_uring_cqe_seen(&ring, cqe);
      }

      if (failed(cqe)) {
        cqe_err++;
      }

      if (cqe->res > 0) {
        total_bytes.fetch_add(static_cast<uint64_t>(cqe->res),
                              std::memory_order_relaxed);
      }
      io_uring_cqe_seen(&ring, cqe);
      total_completed.fetch_add(1, std::memory_order_release);
      inflight--;
    }
    return 0;
  }

  io_uring ring;
  io_uring_sqe *sqe;
  io_uring_cqe *cqe;

  bool rt_supported;
  uint16_t read_ioprio;
  uint16_t write_ioprio;

  int cqe_err;
  int entries;
  int inflight;
  int prepared;
  std::atomic<uint64_t> total_submitted;
  std::atomic<uint64_t> total_completed;
  std::atomic<uint64_t> total_over_limit;
  std::atomic<uint64_t> total_cqe_err;
  std::atomic<uint64_t> total_bytes;
  std::atomic<uint64_t> total_sync_fallbacks;
  std::atomic<uint64_t> total_sync_fallback_bytes;
};

// RAII lease over one shard of an SSDIOCTX ring pool. Holding the lease
// guarantees exclusive access to that IOUring for the caller; releasing the
// lease (on return or exception unwinding) returns the ring to the pool.
class IOUringLease {
public:
  IOUringLease() = default;
  IOUringLease(IOUring *ring, std::unique_lock<std::mutex> lock)
      : ring_(ring), lock_(std::move(lock)) {}

  IOUringLease(const IOUringLease &) = delete;
  IOUringLease &operator=(const IOUringLease &) = delete;
  IOUringLease(IOUringLease &&) = default;
  IOUringLease &operator=(IOUringLease &&) = default;

  IOUring *get() const { return ring_; }
  IOUring &operator*() const { return *ring_; }
  IOUring *operator->() const { return ring_; }
  explicit operator bool() const { return ring_ != nullptr; }

private:
  IOUring *ring_ = nullptr;
  std::unique_lock<std::mutex> lock_;
};


// Persistent worker threads for the non-io_uring SSD fallback path. Created
// lazily on the first fallback transfer so io_uring users pay no thread
// overhead, and reused across calls instead of spawning/joining
// num_threads_per_device * num_devices threads per transfer.
class SSDWorkerPool {
public:
  explicit SSDWorkerPool(size_t num_workers)
      : num_workers_(num_workers == 0 ? 1 : num_workers) {
    workers_.reserve(num_workers_);
    for (size_t i = 0; i < num_workers_; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~SSDWorkerPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (auto &w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  SSDWorkerPool(const SSDWorkerPool &) = delete;
  SSDWorkerPool &operator=(const SSDWorkerPool &) = delete;

  size_t num_workers() const { return num_workers_; }

  uint64_t completed_batches() const {
    return completed_batches_.load(std::memory_order_relaxed);
  }

  uint64_t completed_tasks() const {
    return completed_tasks_.load(std::memory_order_relaxed);
  }

  // Run all tasks on the pool and wait for them to finish. Every task runs to
  // completion even if one throws; the first exception is then rethrown on the
  // caller. Safe for concurrent callers: each call has its own batch state.
  void run(std::vector<std::function<void()>> &tasks) {
    if (tasks.empty()) return;
    if (worker_pool_of_thread() == this) {
      // A task that waits on the pool it is running on can never be scheduled:
      // once every worker sits inside run(), nothing is left to execute the
      // queued tasks. Fail fast instead of deadlocking the whole batch.
      // (Waiting on a *different* pool stays legal; a cycle across two pools is
      // still a deadlock, which only a work-stealing or caller-runs executor
      // could avoid, so it is documented rather than detected.)
      throw std::logic_error(
          "SSDWorkerPool::run() called from one of its own worker threads");
    }

    struct BatchState {
      std::mutex mutex;
      std::condition_variable cv;
      size_t remaining;
      std::exception_ptr error;
    };
    auto state = std::make_shared<BatchState>();
    state->remaining = tasks.size();

    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto &task : tasks) {
        queue_.emplace_back([state, task = std::move(task)]() mutable {
          std::exception_ptr err;
          try {
            task();
          } catch (...) {
            err = std::current_exception();
          }
          bool last = false;
          {
            std::lock_guard<std::mutex> sl(state->mutex);
            if (err && !state->error) state->error = err;
            last = (--state->remaining == 0);
          }
          if (last) state->cv.notify_one();
        });
      }
    }
    work_cv_.notify_all();

    std::exception_ptr error;
    {
      std::unique_lock<std::mutex> lock(state->mutex);
      state->cv.wait(lock, [&]() { return state->remaining == 0; });
      error = state->error;
    }
    completed_batches_.fetch_add(1, std::memory_order_relaxed);
    if (error) std::rethrow_exception(error);
  }

private:
  // Pool instance this thread is a worker of, if any (reentry guard). Tracking
  // the instance rather than a bool keeps "wait on another pool" legal while
  // still rejecting the self-referential case that always deadlocks.
  static const SSDWorkerPool *&worker_pool_of_thread() {
    static thread_local const SSDWorkerPool *owner = nullptr;
    return owner;
  }

  void worker_loop() {
    worker_pool_of_thread() = this;
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [&]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      task();
      completed_tasks_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  const size_t num_workers_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::deque<std::function<void()>> queue_;
  bool stop_ = false;
  std::atomic<uint64_t> completed_batches_{0};
  std::atomic<uint64_t> completed_tasks_{0};
};

class SSDIOCTX {
public:
  // max_iouring_rings <= 0 selects an automatic cap based on CPU count.
  // Rings beyond the primary one are created lazily on contention.
  SSDIOCTX(std::map<int, std::vector<std::string>> &ssd_files, int num_devices,
           int iouring_entries, int iouring_flags, int max_iouring_rings = 0)
      : fds_buffer_io(num_devices), fds_direct_io(num_devices),
        iouring_entries_(iouring_entries), iouring_flags_(iouring_flags),
        max_rings_(resolve_max_rings(max_iouring_rings)),
        next_slot_(0) {

    // Always keep the primary ring (slot 0) initialized eagerly so get_iouring()
    // and io_uring availability probing behave as before.
    {
      std::unique_ptr<RingSlot> primary =
          std::make_unique<RingSlot>(iouring_entries, iouring_flags);
      slots_.push_back(std::move(primary));
    }
    iouring_ready_ = slots_.front()->ring->enabled();

    int i, j, fd_buffer_io, fd_direct_io;

    this->num_devices = num_devices;
    this->num_files_per_device = ssd_files[0].size();

    for (i = 0; i < num_devices; i++) {
      for (j = 0; j < num_files_per_device; j++) {
        fd_buffer_io = open(ssd_files[i][j].c_str(), O_RDWR);
        fd_direct_io = open(ssd_files[i][j].c_str(), O_RDWR | O_DIRECT);

        if (fd_buffer_io < 0 || fd_direct_io < 0) {
          FLEXKV_LOG_ERROR(
              "operation=ssd_file_open act=complete status=failed "
              "path=\"%s\" buffered_fd=%d direct_fd=%d errno=%d",
              ssd_files[i][j].c_str(), fd_buffer_io, fd_direct_io, errno);
          throw std::runtime_error("Failed to open file");
        } else {
          posix_fadvise(fd_buffer_io, 0, 0, POSIX_FADV_SEQUENTIAL);
          posix_fadvise(fd_buffer_io, 0, 0, POSIX_FADV_WILLNEED);
        }

        fds_buffer_io[i].push_back(fd_buffer_io);
        fds_direct_io[i].push_back(fd_direct_io);
        direct_align = std::max(direct_align, probe_direct_align(fd_direct_io));
      }
    }
  }

  ~SSDIOCTX() {
    // Stop and join fallback worker threads before closing file descriptors.
    std::unique_ptr<SSDWorkerPool> pool;
    {
      std::lock_guard<std::mutex> lock(worker_pool_mutex_);
      pool = std::move(worker_pool_);
    }
    pool.reset();

    // Destroy ring shards (draining any leftover in-flight I/O and exiting the
    // rings) before closing the file descriptors they reference.
    slots_.clear();

    for (const auto &fd_list : fds_buffer_io) {
      for (const auto &fd : fd_list) {
        if (fd >= 0) {
          close(fd);
        }
      }
    }

    for (const auto &fd_list : fds_direct_io) {
      for (const auto &fd : fd_list) {
        if (fd >= 0) {
          close(fd);
        }
      }
    }
  }

  int get_num_devices() { return num_devices; }

  // Offset/length/address alignment an O_DIRECT read or write needs on these
  // files: the device's logical block size (512 on most NVMe), else 4096.
  int64_t get_direct_align() const { return direct_align; }

  int get_num_files_per_device() { return num_files_per_device; }

  // Primary ring (slot 0) for legacy single-threaded callers. Concurrent
  // callers should go through transfer_kv_blocks_ssd (which acquires a lease)
  // or acquire_iouring() directly.
  IOUring &get_iouring() { return *slots_.front()->ring; }

  // Lease an exclusive io_uring shard for the duration of a transfer. Uses
  // try_lock on existing shards first so concurrent threads spread across
  // separate rings without blocking each other; only grows a new ring when
  // every current shard is busy and the cap has not been reached.
  IOUringLease acquire_iouring() {
    std::vector<RingSlot *> slots = snapshot_slots();
    const size_t n = slots.size();
    const size_t start = start_hint(n);  // rotating start spreads callers

    for (size_t i = 0; i < n; ++i) {
      RingSlot *s = slots[(start + i) % n];
      if (s->mutex.try_lock()) {
        return IOUringLease(
            s->ring.get(),
            std::unique_lock<std::mutex>(s->mutex, std::adopt_lock));
      }
    }

    // Every existing shard is busy. Grow lazily if below the cap.
    {
      std::lock_guard<std::mutex> grow(grow_mutex_);
      size_t current;
      {
        std::lock_guard<std::mutex> sl(slots_mutex_);
        current = slots_.size();
      }
      if (current < static_cast<size_t>(max_rings_)) {
        std::unique_ptr<RingSlot> fresh =
            std::make_unique<RingSlot>(iouring_entries_, iouring_flags_);
        if (!fresh->ring->enabled()) {
          // A ring that failed io_uring_queue_init must not enter the pool: it
          // would hold one of the max_rings_ slots (and steal leases) while
          // every SQE on it fails immediately, silently degrading concurrency
          // to the synchronous fallback. Drop it, count the failure, and fall
          // through to a lease on an existing healthy shard.
          grow_failures_.fetch_add(1, std::memory_order_relaxed);
          FLEXKV_LOG_WARNING(
              "operation=io_uring_grow act=complete status=failed rings=%zu "
              "max_rings=%d fallback=existing_ring "
              "hint=\"raise RLIMIT_NOFILE / check kernel.io_uring_disabled\"",
              current, max_rings_);
        } else {
          std::unique_lock<std::mutex> lock(fresh->mutex);
          RingSlot *raw = fresh.get();
          {
            std::lock_guard<std::mutex> sl(slots_mutex_);
            slots_.push_back(std::move(fresh));
          }
          return IOUringLease(raw->ring.get(), std::move(lock));
        }
      }
    }

    // Pool at capacity: block until one shard becomes available. Re-snapshot
    // in case another thread grew the pool while we were waiting on grow_mutex_.
    slots = snapshot_slots();
    RingSlot *s = slots[start % slots.size()];
    std::unique_lock<std::mutex> lock(s->mutex);
    return IOUringLease(s->ring.get(), std::move(lock));
  }

  int num_iouring_rings() {
    std::lock_guard<std::mutex> sl(slots_mutex_);
    return static_cast<int>(slots_.size());
  }

  int max_iouring_rings() const { return max_rings_; }

  // Lazy-growth attempts whose new ring failed io_uring_queue_init. Those rings
  // are discarded instead of occupying a pool slot, so this is the only visible
  // trace of the degradation (callers keep using the existing shards).
  uint64_t grow_failures() const {
    return grow_failures_.load(std::memory_order_relaxed);
  }

  // Thread-safe io_uring availability probe (does not touch the slot vector).
  // Reports whether the primary ring actually initialized; a configured entry
  // count that failed io_uring_queue_init must still use the fallback path.
  bool iouring_enabled() const { return iouring_ready_; }

  struct IOContextStats {
    int rings;
    uint64_t submitted;
    uint64_t completed;
    uint64_t async_bytes;
    uint64_t over_limit;
    uint64_t cqe_errors;
    uint64_t sync_fallbacks;
    uint64_t sync_fallback_bytes;
    int sync_workers;
    uint64_t sync_batches;
    uint64_t sync_tasks;
    uint64_t grow_failures;
  };

  // Aggregate lifetime I/O stats across all shards in the ring pool.
  IOContextStats get_io_stats() {
    IOContextStats agg{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    agg.grow_failures = grow_failures_.load(std::memory_order_relaxed);
    auto slots = snapshot_slots();
    agg.rings = static_cast<int>(slots.size());
    for (const RingSlot *s : slots) {
      const IOUring::Stats st = s->ring->stats();
      agg.submitted += st.submitted;
      agg.completed += st.completed;
      agg.async_bytes += st.bytes;
      agg.over_limit += st.over_limit;
      agg.cqe_errors += st.cqe_errors;
      agg.sync_fallbacks += st.sync_fallbacks;
      agg.sync_fallback_bytes += st.sync_fallback_bytes;
    }
    {
      std::lock_guard<std::mutex> lock(worker_pool_mutex_);
      if (worker_pool_) {
        agg.sync_workers = static_cast<int>(worker_pool_->num_workers());
        agg.sync_batches = worker_pool_->completed_batches();
        agg.sync_tasks = worker_pool_->completed_tasks();
      }
    }
    return agg;
  }

  // Lazily create the fallback worker pool. Kept off the io_uring path so
  // io_uring-only callers never spawn worker threads.
  SSDWorkerPool &ensure_worker_pool() {
    std::lock_guard<std::mutex> lock(worker_pool_mutex_);
    if (!worker_pool_) {
      const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
      const size_t workers = std::min<size_t>(32, std::max<size_t>(4, hw));
      worker_pool_ = std::make_unique<SSDWorkerPool>(workers);
    }
    return *worker_pool_;
  }

  std::vector<std::vector<int>> &get_fds(bool is_read, bool is_direct) {
    if (is_direct) {
      return fds_direct_io;
    } else {
      return fds_buffer_io;
    }
  }

private:
  struct RingSlot {
    std::mutex mutex;
    std::unique_ptr<IOUring> ring;
    RingSlot(int entries, int flags)
        : ring(std::make_unique<IOUring>(entries, flags)) {}
  };

  static int resolve_max_rings(int requested) {
    if (requested > 0) return std::max(1, requested);
    const unsigned cpus = std::max(1u, std::thread::hardware_concurrency());
    return static_cast<int>(std::min<size_t>(16, cpus));
  }

  size_t start_hint(size_t n) {
    if (n == 0) return 0;
    return static_cast<size_t>(
               next_slot_.fetch_add(1, std::memory_order_relaxed)) % n;
  }

  std::vector<RingSlot *> snapshot_slots() {
    std::lock_guard<std::mutex> sl(slots_mutex_);
    std::vector<RingSlot *> out;
    out.reserve(slots_.size());
    for (const auto &p : slots_) out.push_back(p.get());
    return out;
  }

  static int64_t probe_direct_align(int fd) {
    void *buf = nullptr;
    if (posix_memalign(&buf, 4096, 8192) != 0) {
      return 4096;
    }
    // 512-aligned but not 4096-aligned in offset and address.
    ssize_t n = pread(fd, static_cast<char *>(buf) + 512, 512, 512);
    free(buf);
    return n == 512 ? 512 : 4096;
  }

  int num_devices;
  int num_files_per_device;
  int64_t direct_align = 512;

  std::vector<std::vector<int>> fds_buffer_io;
  std::vector<std::vector<int>> fds_direct_io;

  const int iouring_entries_;
  const int iouring_flags_;
  const int max_rings_;
  // Whether slot 0's ring really came up. io_uring may be unavailable
  // (seccomp, kernel.io_uring_disabled, old kernels) even though the caller
  // asked for entries, and transfers must then use the synchronous fallback.
  bool iouring_ready_ = false;
  std::atomic<size_t> next_slot_;
  std::atomic<uint64_t> grow_failures_{0};

  // Protect slots_ structure (push_back / size); per-shard mutex serializes
  // ownership of that shard's IOUring. Never hold slots_mutex_ or grow_mutex_
  // while performing I/O.
  std::vector<std::unique_ptr<RingSlot>> slots_;
  std::mutex slots_mutex_;
  std::mutex grow_mutex_;

  std::unique_ptr<SSDWorkerPool> worker_pool_;
  std::mutex worker_pool_mutex_;
};

void transfer_kv_blocks_ssd(
    SSDIOCTX &ioctx, const torch::Tensor &cpu_layer_id_list,
    int64_t cpu_tensor_ptr, const torch::Tensor &ssd_block_ids,
    const torch::Tensor &cpu_block_ids, int64_t cpu_layer_stride_in_bytes,
    int64_t cpu_kv_stride_in_bytes, int64_t ssd_layer_stride_in_bytes,
    int64_t ssd_kv_stride_in_bytes, int64_t chunk_size_in_bytes,
    int64_t block_stride_in_bytes, bool is_read, int num_blocks_per_file,
    int round_robin = 1, int num_threads_per_device = 16,
    int kv_dim = 2, bool ssd_io_opt = true);

} // namespace flexkv
