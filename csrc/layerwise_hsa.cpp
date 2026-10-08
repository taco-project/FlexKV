#include "rocm_utils.h"
#include "layerwise_hsa.h"
#include "layerwise_hsa_state.h"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace flexkv {
namespace {
void check_hip(hipError_t s, const char *where) {
  if (s != hipSuccess)
    throw std::runtime_error(std::string(where) + ": " + hipGetErrorString(s));
}
void check_hsa(hsa_status_t s, const char *where) {
  if (s != HSA_STATUS_SUCCESS)
    throw std::runtime_error(std::string(where) + ": HSA status " + std::to_string(s));
}
struct DeviceGuard {
  int saved;
  DeviceGuard() { check_hip(hipGetDevice(&saved), "hipGetDevice"); }
  ~DeviceGuard() { (void)hipSetDevice(saved); }
  void restore() { check_hip(hipSetDevice(saved), "restore HIP device"); }
};
struct AgentSearch { uint32_t bdf, domain; hsa_agent_t agent{0}; int matches = 0; };
hsa_status_t find_agent(hsa_agent_t a, void *opaque) {
  auto &s = *static_cast<AgentSearch *>(opaque);
  hsa_device_type_t type;
  uint32_t bdf = 0, domain = 0;
  if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS ||
      type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  if (hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf) == HSA_STATUS_SUCCESS &&
      hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain) == HSA_STATUS_SUCCESS &&
      bdf == s.bdf && domain == s.domain) { s.agent = a; ++s.matches; }
  return HSA_STATUS_SUCCESS;
}
// One resident submission thread per rank. Waiting stays on the CPU caller;
// neither HIP callbacks nor AQL wait packets are used for HSA completion.
class RankPool {
  struct Slot {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<std::function<void()>> tasks;
    bool stop = false;
    std::thread thread;
  };
  std::vector<std::unique_ptr<Slot>> slots;
public:
  explicit RankPool(size_t count) {
    try {
      for (size_t i = 0; i < count; ++i) {
        slots.emplace_back(new Slot);
        Slot *s = slots.back().get();
        s->thread = std::thread([s] {
          for (;;) {
            std::function<void()> task;
            {
              std::unique_lock<std::mutex> lock(s->mutex);
              s->cv.wait(lock, [&] { return s->stop || !s->tasks.empty(); });
              if (s->tasks.empty()) return;
              task = std::move(s->tasks.front()); s->tasks.pop();
            }
            task();
          }
        });
      }
    } catch (...) { shutdown(); throw; }
  }
  ~RankPool() { shutdown(); }
  void shutdown() {
    for (auto &s : slots) {
      { std::lock_guard<std::mutex> lock(s->mutex); s->stop = true; }
      s->cv.notify_one();
    }
    for (auto &s : slots) if (s->thread.joinable()) s->thread.join();
  }
  template <class F> std::future<void> dispatch(size_t rank, F fn) {
    auto task = std::make_shared<std::packaged_task<void()>>(std::move(fn));
    auto result = task->get_future();
    auto &s = *slots.at(rank);
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      if (s.stop) throw std::runtime_error("HSA submission pool closed");
      s.tasks.emplace([task] { (*task)(); });
    }
    s.cv.notify_one();
    return result;
  }
};
}

struct LayerwiseHsaTransfer::Impl {
  std::vector<int> devices;
  std::vector<hsa_agent_t> agents;
  std::vector<hsa_signal_t> signals;
  std::unique_ptr<RankPool> pool;
  std::mutex run_mutex, state_mutex;
  std::shared_ptr<hsa_detail::Operation> active;
  bool closed = false;
  explicit Impl(const std::vector<int> &ids) : devices(ids) {
    if (devices.empty()) throw std::invalid_argument("HSA requires GPU devices");
    DeviceGuard guard;
    for (int id : devices) {
      check_hip(hipSetDevice(id), "hipSetDevice");
      hipDeviceProp_t p{};
      check_hip(hipGetDeviceProperties(&p, id), "hipGetDeviceProperties");
      AgentSearch s{uint32_t((p.pciBusID << 8) | (p.pciDeviceID << 3)), uint32_t(p.pciDomainID)};
      check_hsa(hsa_iterate_agents(find_agent, &s), "find HSA agent");
      if (s.matches != 1) throw std::runtime_error("HSA GPU agent mapping is not unique");
      agents.push_back(s.agent);
    }
    guard.restore();
    pool.reset(new RankPool(devices.size()));
  }
  ~Impl() { for (auto s : signals) (void)hsa_signal_destroy(s); }
};

LayerwiseHsaTransfer::LayerwiseHsaTransfer(const std::vector<int> &devices)
    : impl_(new Impl(devices)) {}
LayerwiseHsaTransfer::~LayerwiseHsaTransfer() { close(); }
void LayerwiseHsaTransfer::cancel() {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->active) impl_->active->fail(hsa_detail::Cancelled);
}
void LayerwiseHsaTransfer::close() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->closed = true;
    if (impl_->active) impl_->active->fail(hsa_detail::Cancelled);
  }
  std::lock_guard<std::mutex> drained(impl_->run_mutex);
  impl_->pool->shutdown();
}

std::vector<uint64_t> LayerwiseHsaTransfer::run(
    const std::vector<HsaRectangle> &input, const std::vector<int> &fds,
    int layers, int timeout_ms) {
  auto &c = *impl_;
  std::lock_guard<std::mutex> serial(c.run_mutex);
  if (layers <= 0 || timeout_ms <= 0 || input.empty() ||
      fds.size() != c.devices.size() * size_t(layers))
    throw std::invalid_argument("invalid HSA operation dimensions/deadline");
  {
    std::lock_guard<std::mutex> lock(c.state_mutex);
    if (c.closed) throw std::runtime_error("HSA backend is closed");
  }
  // Prepare everything before submission; any failure here has no DMA owner.
  auto rects = input;
  auto op = std::make_shared<hsa_detail::Operation>(rects.size(), c.devices.size(), layers, timeout_ms);
  struct ActiveGuard {
    Impl &c;
    ~ActiveGuard() {
      std::lock_guard<std::mutex> lock(c.state_mutex);
      c.active.reset();
    }
  } active_guard{c};
  {
    std::lock_guard<std::mutex> lock(c.state_mutex);
    if (c.closed) throw std::runtime_error("HSA backend is closed");
    c.active = op;
  }
  for (int fd : fds) {
    if (fd >= 0) {
      int flags = fcntl(fd, F_GETFL);
      if (flags < 0 || !(flags & O_NONBLOCK))
        throw std::invalid_argument("HSA eventfds must be valid and nonblocking");
    }
  }
  DeviceGuard guard;
  for (size_t rank = 0; rank < c.devices.size(); ++rank) {
    check_hip(hipSetDevice(c.devices[rank]), "map HSA host pointers");
    for (size_t i = 0; i < rects.size(); ++i) {
      auto &r = rects[i];
      if (r[6] >= c.devices.size() || r[7] >= size_t(layers) || !r[0] || !r[1] ||
          !r[4] || !r[5] || r[4] > UINT32_MAX || r[5] > UINT32_MAX ||
          r[4] > r[2] || r[4] > r[3] ||
          r[2] > UINT64_MAX / r[5] || r[3] > UINT64_MAX / r[5] ||
          r[0] > UINT64_MAX - r[2] * r[5] || r[1] > UINT64_MAX - r[3] * r[5])
        throw std::invalid_argument("invalid HSA rectangle");
      if (r[6] != rank) continue;
      void *mapped = nullptr;
      check_hip(hipHostGetDevicePointer(&mapped, reinterpret_cast<void *>(r[1]), 0), "map HSA source");
      r[1] = reinterpret_cast<uint64_t>(mapped);
      op->ranks[rank].push_back(i); op->layers[r[7]].push_back(i);
    }
  }
  guard.restore();
  c.signals.reserve(rects.size());
  while (c.signals.size() < rects.size()) {
    hsa_signal_t signal{};
    check_hsa(hsa_signal_create(0, 0, nullptr, &signal), "create HSA completion signal");
    c.signals.push_back(signal);
  }
  for (size_t i = 0; i < rects.size(); ++i) hsa_signal_store_screlease(c.signals[i], 1);
  bool drain_warning = false;
  hsa_detail::execute(*op,
    [&](size_t rank, auto fn) { return c.pool->dispatch(rank, std::move(fn)); },
    [&](size_t i) noexcept -> int {
      const auto &r = rects[i];
      hsa_pitched_ptr_t src{reinterpret_cast<void *>(r[1]), r[3], r[3] * r[5]};
      hsa_pitched_ptr_t dst{reinterpret_cast<void *>(r[0]), r[2], r[2] * r[5]};
      hsa_dim3_t offset{0, 0, 0}, range{uint32_t(r[4]), uint32_t(r[5]), 1};
      return hsa_amd_memory_async_copy_rect(&dst, &offset, &src, &offset, &range,
          c.agents[r[6]], hsaHostToDevice, 0, nullptr, c.signals[i]);
    },
    [&](size_t i) noexcept -> int64_t {
      // Finite wait plus a short sleep also bounds CPU consumption on runtimes
      // which return early. Acquire establishes visibility before eventfd.
      auto value = hsa_signal_wait_scacquire(c.signals[i], HSA_SIGNAL_CONDITION_LT,
          1, 1000000, HSA_WAIT_STATE_BLOCKED);
      if (value > 0 && op->error.load() && !drain_warning) {
        drain_warning = true;
        std::fprintf(stderr, "[FlexKV HSA] operation stopped (status=%d), retaining "
            "host/GPU blocks until accepted DMA drains; rectangle=%zu\n", op->error.load(), i);
      }
      if (value > 0) std::this_thread::sleep_for(std::chrono::microseconds(20));
      return value;
    },
    [&](size_t layer) noexcept {
      for (size_t rank = 0; rank < c.devices.size(); ++rank) {
        int fd = fds[rank * layers + layer];
        if (fd < 0) continue;
        uint64_t one = 1; ssize_t n;
        do { n = write(fd, &one, sizeof(one)); } while (n < 0 && errno == EINTR);
        if (n != sizeof(one)) return false;
      }
      return true;
    });
  if (op->error.load())
    throw std::runtime_error("HSA layerwise failed after draining accepted copies: status=" +
        std::to_string(op->error.load()) + " rectangle=" + std::to_string(op->failed_index.load()));
  return op->ready_ns;
}
} // namespace flexkv
