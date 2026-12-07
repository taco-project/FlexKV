#include "control_wait.h"

#include <torch/extension.h>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#include "cache_utils.h"
#include "radix_tree.h"

namespace py = pybind11;

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

void release_prefix(py::list& fifo, Py_ssize_t count) {
    if (count && PyList_SetSlice(fifo.ptr(), 0, count, nullptr) != 0) {
        throw py::error_already_set();
    }
}

Py_ssize_t wait_control_sends(py::list fifo, Py_ssize_t limit) {
    if (limit < 0) throw py::value_error("limit must be nonnegative");
    const auto count = std::min<Py_ssize_t>(py::len(fifo), limit);
    std::vector<c10::intrusive_ptr<c10d::Work>> batch;
    batch.reserve(count);
    for (Py_ssize_t i = 0; i < count; ++i) {
        batch.push_back(fifo[i].cast<c10::intrusive_ptr<c10d::Work>>());
    }
    Py_ssize_t consumed = 0;
    try {
        py::gil_scoped_release unlock;
        for (const auto& work : batch) {
            work->wait();
            ++consumed;
        }
    } catch (...) {
        release_prefix(fifo, consumed);
        throw;
    }
    release_prefix(fifo, consumed);
    return consumed;
}

std::shared_ptr<flexkv::CMatchResult> match_prefix_keep_gil(
    flexkv::CRadixTreeIndex& index,
    torch::Tensor& block_hashes,
    int num_blocks,
    bool update_cache_info) {
    return index.match_prefix(block_hashes, num_blocks, update_cache_info);
}

void gen_hashes_nogil(
    flexkv::Hasher& hasher,
    const torch::Tensor& token_ids,
    int tokens_per_block,
    torch::Tensor& block_hashes) {
    py::gil_scoped_release unlock;
    flexkv::gen_hashes(hasher, token_ids, tokens_per_block, block_hashes);
}

void gen_hashes_chained_nogil(
    const torch::Tensor& token_ids,
    int tokens_per_block,
    const torch::Tensor& prior_hash,
    torch::Tensor& block_hashes) {
    py::gil_scoped_release unlock;
    flexkv::gen_hashes_chained(token_ids, tokens_per_block, prior_hash, block_hashes);
}

bool poll_two_fds_idle(int fd0, int fd1) {
    if (fd0 < 0 || fd1 < 0) {
        return false;
    }
    struct pollfd pfds[2];
    pfds[0].fd = fd0;
    pfds[0].events = POLLIN;
    pfds[0].revents = 0;
    pfds[1].fd = fd1;
    pfds[1].events = POLLIN;
    pfds[1].revents = 0;
    const int rc = ::poll(pfds, 2, 0);
    return rc == 0 && pfds[0].revents == 0 && pfds[1].revents == 0;
}

constexpr size_t kMaxRanks = 16;
constexpr size_t kRingSlots = 1024;
constexpr size_t kRingMask = kRingSlots - 1;
constexpr uint64_t kStoppedBit = 1ULL << 63;

struct alignas(64) RankCursor {
    std::atomic<uint64_t> ack_seq;
    char pad[56];
};

struct alignas(64) RingSlot {
    std::atomic<uint64_t> seq;
    int64_t task_id;
    int64_t hit_length;
    int64_t check_tag;
    char pad[32];
};

struct alignas(64) ShmLookupRing {
    // Bit 63 (kStoppedBit): ring stopped; bits 0..62: highest published seq.
    std::atomic<uint64_t> state;
    char pad0[56];
    RankCursor cursors[kMaxRanks];
    RingSlot slots[kRingSlots];
};

static_assert(sizeof(RankCursor) == 64, "RankCursor must be 64B");
static_assert(sizeof(RingSlot) == 64, "RingSlot must be 64B");

inline ShmLookupRing* ring_from_addr(uintptr_t addr) {
    if (!addr || (addr % 64) != 0) {
        throw std::runtime_error("unaligned shm lookup ring address");
    }
    return reinterpret_cast<ShmLookupRing*>(addr);
}

size_t shm_ring_bytes() {
    return sizeof(ShmLookupRing);
}

std::pair<uint64_t, bool> shm_ring_state(uintptr_t addr) {
    ShmLookupRing* ring = ring_from_addr(addr);
    uint64_t st = ring->state.load(std::memory_order_acquire);
    return {st & ~kStoppedBit, (st & kStoppedBit) != 0};
}

bool shm_ring_publish(
    uintptr_t addr,
    int world_size,
    uint64_t seq,
    int64_t task_id,
    int64_t hit_length,
    double timeout_s,
    int64_t check_tag,
    bool stop_on_timeout) {
    if (seq == 0 || (seq & kStoppedBit) != 0) {
        throw std::runtime_error("shm lookup seq must be positive and < 2^63");
    }
    if (world_size <= 0 || static_cast<size_t>(world_size) > kMaxRanks) {
        throw std::runtime_error("invalid world_size for shm lookup ring");
    }
    ShmLookupRing* ring = ring_from_addr(addr);
    uint64_t st = ring->state.load(std::memory_order_acquire);
    if (st & kStoppedBit) {
        throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
    }
    if ((st & ~kStoppedBit) != seq - 1) {
        ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
        throw std::runtime_error(
            "FlexKV shm lookup publisher sequence desync (" +
            std::to_string(st & ~kStoppedBit) + " != " + std::to_string(seq - 1) + ")");
    }
    if (seq > kRingSlots && world_size > 1) {
        bool need_wait = false;
        for (int r = 1; r < world_size; ++r) {
            if (ring->cursors[r].ack_seq.load(std::memory_order_acquire) + kRingSlots < seq) {
                need_wait = true;
                break;
            }
        }
        if (need_wait) {
            bool timed_out_slice = false;
            {
                py::gil_scoped_release unlock;
                const auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::duration<double>(timeout_s);
                for (int r = 1; r < world_size; ++r) {
                    uint64_t spins = 0;
                    while (ring->cursors[r].ack_seq.load(std::memory_order_acquire) + kRingSlots < seq) {
                        if (ring->state.load(std::memory_order_acquire) & kStoppedBit) {
                            throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
                        }
                        cpu_relax();
                        if ((++spins & 4095) == 0) {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                if (!stop_on_timeout) {
                                    timed_out_slice = true;
                                    break;
                                }
                                ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
                                throw std::runtime_error("FlexKV shm lookup fallback: backpressure timeout");
                            }
                            std::this_thread::yield();
                        }
                    }
                    if (timed_out_slice) {
                        break;
                    }
                }
            }
            if (timed_out_slice) {
                return false;
            }
        }
    }
    RingSlot& slot = ring->slots[seq & kRingMask];
    slot.task_id = task_id;
    slot.hit_length = hit_length;
    slot.check_tag = check_tag;
    slot.seq.store(seq, std::memory_order_release);
    uint64_t expected = seq - 1;
    if (!ring->state.compare_exchange_strong(
            expected, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {
        if (expected & kStoppedBit) {
            throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
        }
        ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
        throw std::runtime_error(
            "FlexKV shm lookup publisher sequence desync (" +
            std::to_string(expected) + " != " + std::to_string(seq - 1) + ")");
    }
    return true;
}

py::object shm_ring_wait(
    uintptr_t addr,
    int rank,
    uint64_t seq,
    double timeout_s,
    int64_t expected_tag,
    bool stop_on_timeout) {
    if (seq == 0 || (seq & kStoppedBit) != 0) {
        throw std::runtime_error("shm lookup seq must be positive and < 2^63");
    }
    if (rank <= 0 || static_cast<size_t>(rank) >= kMaxRanks) {
        throw std::runtime_error("invalid follower rank for shm lookup ring");
    }
    ShmLookupRing* ring = ring_from_addr(addr);
    RingSlot& slot = ring->slots[seq & kRingMask];
    uint64_t st = ring->state.load(std::memory_order_acquire);
    if ((st & ~kStoppedBit) >= seq) {
        int64_t tid = slot.task_id;
        int64_t hit = slot.hit_length;
        int64_t tag = slot.check_tag;
        ring->cursors[rank].ack_seq.store(seq, std::memory_order_release);
        if (tag != expected_tag) {
            ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
            throw std::runtime_error(
                "FlexKV shm lookup rank desync: check_tag mismatch (" +
                std::to_string(tag) + " != " + std::to_string(expected_tag) + ")");
        }
        return py::make_tuple(tid, hit);
    }
    if (st & kStoppedBit) {
        throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
    }
    int64_t tid = -1;
    int64_t hit = 0;
    int64_t tag = 0;
    bool timed_out_slice = false;
    {
        py::gil_scoped_release unlock;
        // Bound pure hot-spin to ~1.5-2ms (covering normal <1ms lookup_kv P99.9)
        // before falling back to yield + deadline checks to avoid excessive CPU burn.
        constexpr uint64_t kMaxHotSpins = 300000;
        const uint64_t hot_limit = timeout_s <= 0.0
            ? 0
            : std::min<uint64_t>(
                  kMaxHotSpins,
                  static_cast<uint64_t>(timeout_s * 1.5e8) + 1024);
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::duration<double>(timeout_s);
        uint64_t spins = 0;
        while (true) {
            st = ring->state.load(std::memory_order_acquire);
            if ((st & ~kStoppedBit) >= seq) {
                break;
            }
            if (st & kStoppedBit) {
                throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
            }
            cpu_relax();
            if (++spins >= hot_limit) {
                while (true) {
                    st = ring->state.load(std::memory_order_acquire);
                    if ((st & ~kStoppedBit) >= seq) {
                        break;
                    }
                    if (st & kStoppedBit) {
                        throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
                    }
                    bool ready = false;
                    for (int k = 0; k < 256; ++k) {
                        cpu_relax();
                        st = ring->state.load(std::memory_order_acquire);
                        if ((st & ~kStoppedBit) >= seq) {
                            ready = true;
                            break;
                        }
                        if (st & kStoppedBit) {
                            throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
                        }
                    }
                    if (ready) {
                        break;
                    }
                    if (std::chrono::steady_clock::now() >= deadline) {
                        if (!stop_on_timeout) {
                            timed_out_slice = true;
                            break;
                        }
                        uint64_t prev = ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
                        if ((prev & ~kStoppedBit) >= seq) {
                            // Publisher committed seq right before fetch_or; consume seq normally
                            // so every rank stops cleanly at (prev & ~kStoppedBit) + 1.
                            break;
                        }
                        throw std::runtime_error("FlexKV shm lookup fallback: follower timeout");
                    }
                    std::this_thread::yield();
                }
                break;
            }
        }
        if (!timed_out_slice) {
            tid = slot.task_id;
            hit = slot.hit_length;
            tag = slot.check_tag;
            ring->cursors[rank].ack_seq.store(seq, std::memory_order_release);
        }
    }
    if (timed_out_slice) {
        return py::none();
    }
    if (tag != expected_tag) {
        ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
        throw std::runtime_error(
            "FlexKV shm lookup rank desync: check_tag mismatch (" +
            std::to_string(tag) + " != " + std::to_string(expected_tag) + ")");
    }
    return py::make_tuple(tid, hit);
}

void shm_ring_close(uintptr_t addr) {
    if (addr && (addr % 64) == 0) {
        reinterpret_cast<ShmLookupRing*>(addr)->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
    }
}

}  // namespace

namespace flexkv {

void register_control_wait_bindings(py::module_& m) {
    m.def("wait_control_sends", &wait_control_sends);
    m.def("match_prefix_keep_gil", &match_prefix_keep_gil);
    m.def("gen_hashes_nogil", &gen_hashes_nogil);
    m.def("gen_hashes_chained_nogil", &gen_hashes_chained_nogil);
    m.def("poll_two_fds_idle", &poll_two_fds_idle);
    m.def("shm_ring_bytes", &shm_ring_bytes);
    m.def("shm_ring_state", &shm_ring_state);
    m.def(
        "shm_ring_publish",
        &shm_ring_publish,
        py::arg("addr"),
        py::arg("world_size"),
        py::arg("seq"),
        py::arg("task_id"),
        py::arg("hit_length"),
        py::arg("timeout_s"),
        py::arg("check_tag") = 0,
        py::arg("stop_on_timeout") = true);
    m.def(
        "shm_ring_wait",
        &shm_ring_wait,
        py::arg("addr"),
        py::arg("rank"),
        py::arg("seq"),
        py::arg("timeout_s"),
        py::arg("expected_tag") = 0,
        py::arg("stop_on_timeout") = true);
    m.def("shm_ring_close", &shm_ring_close);
}

}  // namespace flexkv

#ifdef FLEXKV_STANDALONE_CONTROL_WAIT
PYBIND11_MODULE(_control_wait, m) {
    py::module_::import("flexkv.c_ext");
    flexkv::register_control_wait_bindings(m);
}
#endif
