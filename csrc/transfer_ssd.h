#pragma once
#include <algorithm>
#include <errno.h>
#include <liburing.h>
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

    rt_supported = (syscall(SYS_ioprio_set, 1, 0,
                            IOPRIO_PRIO_VALUE(IOPRIO_CLASS_RT, 0)) == 0);
    if (rt_supported) {
      syscall(SYS_ioprio_set, 1, 0, IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 4));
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
  // in ~IOUring(). Callers must keep user buffers (and iovec storage for any
  // in-flight vectored I/O) alive until drain() returns.
  void drain() noexcept {
    if (entries <= 0) {
      return;
    }

    // Unsubmitted SQEs have not been published to the kernel SQ tail yet.
    // Rewinding sqe_tail back to the kernel-consumed head discards them
    // without ever submitting them.
    ring.sq.sqe_tail = io_uring_load_sq_head(&ring);
    prepared = 0;

    constexpr int MAX_CQES = 32;
    io_uring_cqe *cqes[MAX_CQES];
    while (inflight > 0) {
      unsigned count = io_uring_peek_batch_cqe(&ring, cqes, MAX_CQES);
      if (count == 0) {
        io_uring_cqe *one = nullptr;
        const int rc = io_uring_wait_cqe(&ring, &one);
        if (rc < 0) {
          if (rc == -EINTR || rc == -EAGAIN) {
            continue;
          }
          // Ring is broken (e.g. fd closed); stop waiting to avoid hanging.
          break;
        }
        count = 1;
        cqes[0] = one;
      }

      for (unsigned i = 0; i < count; i++) {
        if (failed(cqes[i])) {
          cqe_err++;
        }
      }
      total_completed += count;
      inflight -= count;
      io_uring_cq_advance(&ring, count);
    }

    // Fold errors from the aborted batch into lifetime stats without leaking
    // them into the next batch's wait_completion() result.
    total_cqe_err += cqe_err;
    cqe_err = 0;
    inflight = 0;
    prepared = 0;
    total_completed = total_submitted;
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

      for (unsigned i = 0; i < count; i++) {
        if (failed(cqes[i])) {
          cqe_err++;
        }
      }
      total_completed += count;
      inflight -= count;
      io_uring_cq_advance(&ring, count);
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
    if (force || total_cqe_err || total_over_limit) {
      const char *status =
          total_cqe_err || total_over_limit ? "degraded" : "success";
      if (total_cqe_err || total_over_limit) {
        FLEXKV_LOG_WARNING(
            "operation=io_uring act=summary status=%s entries=%d "
            "inflight=%d prepared=%d submitted=%lu completed=%lu "
            "over_limit=%lu cqe_errors=%lu",
            status, entries, inflight, prepared, total_submitted,
            total_completed, total_over_limit, total_cqe_err);
      } else {
        FLEXKV_LOG_DEBUG(
            "operation=io_uring act=summary status=%s entries=%d "
            "inflight=%d prepared=%d submitted=%lu completed=%lu "
            "over_limit=%lu cqe_errors=%lu",
            status, entries, inflight, prepared, total_submitted,
            total_completed, total_over_limit, total_cqe_err);
      }
    }
  }

private:
  // Every SQE carries its expected byte count: a short read/write is as much a
  // failure as a negative result (the kernel caps one I/O at ~2 GiB, and a
  // network filesystem may return early).
  static bool failed(const io_uring_cqe *c) {
    return c->res < 0 ||
           static_cast<uint64_t>(c->res) !=
               reinterpret_cast<uint64_t>(io_uring_cqe_get_data(c));
  }

  int prepare() {
    if (prepared >= entries / 2) {
      if (submit() < 0) {
        return -1;
      }
    }

    if (inflight + prepared == entries) {
      if (io_uring_peek_cqe(&ring, &cqe)) {
        return -1;
      }

      if (failed(cqe)) {
        cqe_err++;
      }

      io_uring_cqe_seen(&ring, cqe);
      total_completed++;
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
  uint64_t total_submitted;
  uint64_t total_completed;
  uint64_t total_over_limit;
  uint64_t total_cqe_err;
};

class SSDIOCTX {
public:
  SSDIOCTX(std::map<int, std::vector<std::string>> &ssd_files, int num_devices,
           int iouring_entries, int iouring_flags)
      : iouring(iouring_entries, iouring_flags), fds_buffer_io(num_devices),
        fds_direct_io(num_devices) {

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

  IOUring &get_iouring() { return iouring; }

  std::vector<std::vector<int>> &get_fds(bool is_read, bool is_direct) {
    if (is_direct) {
      return fds_direct_io;
    } else {
      return fds_buffer_io;
    }
  }

private:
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

  IOUring iouring;
  std::vector<std::vector<int>> fds_buffer_io;
  std::vector<std::vector<int>> fds_direct_io;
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
