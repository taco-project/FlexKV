#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace flexkv {
// dst, src, dst_pitch, src_pitch, width, height, rank, original_layer.
using HsaRectangle = std::array<uint64_t, 8>;

class LayerwiseHsaTransfer {
public:
  explicit LayerwiseHsaTransfer(const std::vector<int> &devices);
  ~LayerwiseHsaTransfer();
  // Serialized, synchronous ownership boundary; layer eventfds remain async
  // with respect to later layers. Returns readiness timestamps for diagnostics.
  std::vector<uint64_t> run(const std::vector<HsaRectangle> &rectangles,
                            const std::vector<int> &eventfds, int layers,
                            int timeout_ms);
  void cancel(); // current operation only; an idle cancel is a no-op
  void close();  // reject new work, cancel and drain before destroying signals
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace flexkv
