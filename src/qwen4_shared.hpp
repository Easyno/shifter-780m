// Shared expert projections for Qwen4 target decode and speculative verification.
#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <set>

namespace eng::q4 {

struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvSqPush { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvSqBPush { uint64_t w, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };

// Select the pair together. SQ copies carry their own H512 signs and output
// scales and cannot be combined with input scaling from the INT8 weights.
inline bool shared_sq(sq::Codec routed, const sq::Weight &gate, const sq::Weight &down,
                      const std::set<std::string> &unit) {
  if (routed != sq::Codec::EXL3 || gate.dq.empty() || down.dq.empty() ||
      !unit.count(gate.name) || !unit.count(down.name))
    return false;
  for (auto *w : {&gate, &down})
    if ((w->dqBits != 4 && w->dqBits != 5) || w->dqSigns.empty() || w->dqScale.empty())
      throw sq::Error("invalid shared SQ copy: " + w->name);
  return true;
}

inline void shared_gemv(vk::Gpu &gpu, const std::map<std::string, vk::Pipeline> &pipes,
                        uint32_t bits, uint32_t tokens, const GemvSqPush &p) {
  const uint32_t groups = (p.rowsPerExpert + 3) / 4;
  if (tokens == 1) {
    gpu.dispatch(pipes.at(bits == 4 ? "sq4_32" : "sq5_32"), p, groups);
  } else {
    // Dense mode: all tokens share these rows. A8 stride is bytes, output stride is floats.
    GemvSqBPush b{p.w, p.a8, p.scaleOut, p.out, 0, 0, 0, p.K, p.rowsPerExpert,
                  p.a8Stride, p.outStride, tokens};
    gpu.dispatch(pipes.at(bits == 4 ? "sqbv4_32" : "sqbv5_32"), b, groups);
  }
}

} // namespace eng::q4
