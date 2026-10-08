#pragma once

// Runtime-independent state machine, also used by the fault-injection tests.
// A failed/cancelled operation still owns every accepted copy until its signal
// is terminal. A deadline stops submission; it NEVER authorizes early reuse.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <vector>

namespace flexkv::hsa_detail {
enum Error : int {
  Cancelled = -1001, Deadline = -1002, CopyFailed = -1003,
  NotifyFailed = -1004, DispatchFailed = -1005
};

struct Operation {
  std::vector<std::vector<size_t>> ranks, layers;
  std::unique_ptr<std::atomic<int>[]> submitted;
  std::atomic<int> error{0};
  std::atomic<size_t> failed_index{SIZE_MAX};
  std::vector<uint64_t> ready_ns;
  std::chrono::steady_clock::time_point deadline;

  Operation(size_t count, size_t nranks, size_t nlayers, int timeout_ms)
      : ranks(nranks), layers(nlayers),
        submitted(new std::atomic<int>[count]), ready_ns(nlayers, 0),
        deadline(std::chrono::steady_clock::now() +
                 std::chrono::milliseconds(timeout_ms)) {
    for (size_t i = 0; i < count; ++i) submitted[i].store(0);
  }
  void fail(int code, size_t index = SIZE_MAX) noexcept {
    int expected = 0;
    if (error.compare_exchange_strong(expected, code)) failed_index.store(index);
  }
  void check_deadline() noexcept {
    if (std::chrono::steady_clock::now() >= deadline) fail(Deadline);
  }
};

// submit and wait are non-throwing runtime adapters. wait must use an acquire
// load and a finite polling interval. Negative signals mean a completed ERROR,
// zero means success, positive means the copy still owns its buffers.
template <class Dispatch, class Submit, class Wait, class Notify>
void execute(Operation &op, Dispatch dispatch, Submit submit, Wait wait,
             Notify notify) {
  std::vector<std::future<void>> futures;
  futures.reserve(op.ranks.size()); // all allocations before first submission
  for (size_t rank = 0; rank < op.ranks.size(); ++rank) {
    try {
      futures.emplace_back(dispatch(rank, [&, rank] {
        for (size_t i : op.ranks[rank]) {
          op.check_deadline();
          if (op.error.load()) {
            op.submitted[i].store(-1, std::memory_order_release);
            continue;
          }
          const int status = submit(i);
          if (status) op.fail(status, i);
          op.submitted[i].store(status ? -1 : 1, std::memory_order_release);
        }
      }));
    } catch (...) {
      op.fail(DispatchFailed);
      for (size_t i : op.ranks[rank])
        op.submitted[i].store(-1, std::memory_order_release);
    }
  }
  for (size_t layer = 0; layer < op.layers.size(); ++layer) {
    for (size_t i : op.layers[layer]) {
      int state;
      while ((state = op.submitted[i].load(std::memory_order_acquire)) == 0) {
        op.check_deadline();
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      }
      if (state < 0) continue;
      int64_t value;
      do {
        value = wait(i);
        op.check_deadline();
      } while (value > 0);
      if (value < 0) op.fail(CopyFailed, i);
    }
    // Even after error, continue draining ALL layers, not just this one.
    if (!op.error.load()) {
      if (!notify(layer)) op.fail(NotifyFailed);
      else op.ready_ns[layer] = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
    }
  }
  for (auto &future : futures) future.get();
}
} // namespace flexkv::hsa_detail
