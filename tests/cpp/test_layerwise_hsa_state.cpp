#include "layerwise_hsa_state.h"
#include <cassert>
#include <iostream>
#include <stdexcept>

using namespace flexkv::hsa_detail;
using namespace std::chrono_literals;

struct FakeRuntime {
  std::atomic<int> accepted{0}, drained{0}, notified{0};
  int reject = -1, negative = -1, notify_failure = -1, dispatch_failure = -1;
  std::chrono::microseconds delay{0};
  std::future<void> dispatch(size_t rank, std::function<void()> fn) {
    if (int(rank) == dispatch_failure) throw std::runtime_error("dispatch");
    return std::async(std::launch::async, std::move(fn));
  }
  int submit(size_t i) noexcept {
    if (int(i) == reject) return 17;
    ++accepted;
    return 0;
  }
  int64_t wait(size_t i) noexcept {
    std::this_thread::sleep_for(delay);
    ++drained;
    return int(i) == negative ? -9 : 0;
  }
  bool notify(size_t layer) noexcept {
    if (int(layer) == notify_failure) return false;
    ++notified;
    return true;
  }
  void run(Operation &op) {
    execute(op, [&](size_t r, auto fn) { return dispatch(r, fn); },
        [&](size_t i) noexcept { return submit(i); },
        [&](size_t i) noexcept { return wait(i); },
        [&](size_t l) noexcept { return notify(l); });
    assert(accepted == drained); // failure is never observable before drain
  }
};

void populate(Operation &op) {
  op.ranks[0] = {0, 2}; op.ranks[1] = {1, 3};
  op.layers[0] = {0, 1}; op.layers[1] = {2, 3};
}

int main() {
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.run(op);
    assert(op.error == 0 && rt.notified == 2 && op.ready_ns[0] <= op.ready_ns[1]); }
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.reject = 2; rt.run(op);
    assert(op.error == 17 && op.ready_ns[1] == 0); }
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.negative = 1; rt.run(op);
    assert(op.error == CopyFailed && rt.notified == 0); }
  { Operation op(4, 2, 2, 1); populate(op); FakeRuntime rt; rt.delay = 5000us; rt.run(op);
    assert(op.error == Deadline && rt.notified == 0 && rt.drained > 0); }
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.delay = 5000us;
    auto f = std::async(std::launch::async, [&] { rt.run(op); });
    while (!rt.accepted) std::this_thread::yield();
    op.fail(Cancelled); f.get(); assert(op.error == Cancelled && rt.notified == 0);
    Operation next(4, 2, 2, 1000); populate(next); FakeRuntime healthy; healthy.run(next);
    assert(next.error == 0 && healthy.notified == 2); }
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.dispatch_failure = 1; rt.run(op);
    assert(op.error == DispatchFailed && op.ready_ns[1] == 0); }
  { Operation op(4, 2, 2, 1000); populate(op); FakeRuntime rt; rt.notify_failure = 0; rt.run(op);
    assert(op.error == NotifyFailed && rt.notified == 0); }
  { Operation op(1, 2, 3, 1000); op.ranks[1] = {0}; op.layers[1] = {0};
    FakeRuntime rt; rt.run(op); assert(op.error == 0 && rt.notified == 3); }
  // A pending signal past the deadline stays owned. Do not return until the
  // simulated DMA actually completes, then allow an unrelated operation.
  { Operation op(1, 1, 1, 1); op.ranks[0] = {0}; op.layers[0] = {0};
    op.deadline = std::chrono::steady_clock::time_point::max();
    std::atomic<bool> release{false}, pending_past_deadline{false}, returned{false};
    auto f = std::async(std::launch::async, [&] {
      execute(op, [](size_t, auto fn) { return std::async(std::launch::async, fn); },
        [](size_t) noexcept { return 0; },
        [&](size_t) noexcept -> int64_t {
          // The only submitter published its one copy before wait was entered.
          // Expire the deadline here, after the simulated DMA has been accepted.
          if (op.error == Deadline) pending_past_deadline = true;
          else op.deadline = std::chrono::steady_clock::time_point::min();
          std::this_thread::sleep_for(1ms);
          return release ? 0 : 1;
        },
        [](size_t) noexcept { return true; }); returned = true;
    });
    while (!pending_past_deadline && !returned) std::this_thread::yield();
    assert(pending_past_deadline && !returned && op.error == Deadline);
    release = true; f.get(); assert(returned && op.ready_ns[0] == 0); }
  std::cout << "9 HSA state-machine scenarios passed\n";
}
