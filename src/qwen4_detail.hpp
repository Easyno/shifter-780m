#pragma once
#include "checkpoint.hpp"
#include <array>

namespace eng::q4 {
// --verify-detail only. Offsets in 32-bit elements within ONE token.
struct Detail {
  uint64_t head, taps, routes, a8, stride;
  std::array<uint32_t, 15> width;
  explicit Detail(const sq::Config &c) {
    const uint32_t h = c.hidden, z = c.linValueHeads * 128;
    const uint32_t qkv = 2 * c.linKeyHeads * 128 + z;
    width = {h, qkv, qkv, z, h, h, 2 * c.expertFf, h, 2 * c.linValueHeads, z,
             c.heads * 256, c.heads * 256, 640, 256, 512}; // indexer FP32, packed FP16 Q, pool IDs
    head = uint64_t(c.layers) * c.hcCount * h;
    taps = head + h + c.vocab;
    routes = taps;
    for (auto n : width) routes += n;
    a8 = routes + uint64_t(c.layers) * c.topK;
    stride = a8 + 4 + h / 2; // EXL3 header and two packed int8 vectors, no padding
  }
  uint64_t tap(size_t slot) const {
    uint64_t base = taps;
    for (size_t j = 0; j < slot; ++j) base += width.at(j);
    return base;
  }
};
} // namespace eng::q4
