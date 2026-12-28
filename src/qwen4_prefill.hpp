#pragma once
#include <cstdint>

namespace eng::q4 {
// The last three dense rows have 512 complete pools plus a partial
// pool. Keep their split-K schedule independent of the outer chunk.
constexpr uint32_t dense_prefix(uint32_t pos, uint32_t rows, uint32_t pools) {
  const uint32_t edge = pools * 4u;
  return pos < edge && rows > edge - pos ? edge - pos : rows;
}
} // namespace eng::q4
