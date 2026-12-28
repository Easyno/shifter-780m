#pragma once
#include <cstdint>

namespace eng::q4 {
// The last three dense rows have 512 complete pools plus a partial
// pool. Keep their split-K schedule independent of the outer chunk.
constexpr uint32_t dense_prefix(uint32_t pos, uint32_t rows, uint32_t pools) {
  const uint32_t edge = pools * 4u;
  return pos < edge && rows > edge - pos ? edge - pos : rows;
}

// Keep the initially unaligned sparse tiles on the same 1K boundaries
// as K12's reference prefill. Once aligned, all full batches are multiples
// of 16, so a larger outer chunk cannot change tile membership.
constexpr uint32_t sparse_rows(uint32_t pos, uint32_t rows) {
  const uint32_t untilBoundary = 1024u - pos % 1024u;
  return pos % 16u && rows > untilBoundary ? untilBoundary : rows;
}
} // namespace eng::q4
