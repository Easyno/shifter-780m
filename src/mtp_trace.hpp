// Read-only summaries for the opt-in Qwen4 stdio diagnostic.
#pragma once
#include "qwen4_detail.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>

namespace eng::mtp_trace {
using nlohmann::json;
constexpr uint32_t serial = 171280, observed = 180063;

// Word-wise fingerprint for locating differences, not an accuracy threshold.
inline uint64_t fingerprint(const void *data, size_t words) {
  const auto *p = static_cast<const unsigned char *>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < words; ++i) {
    uint32_t u;
    std::memcpy(&u, p + 4*i, 4);
    h = (h ^ u) * 1099511628211ull;
  }
  return h;
}

inline json scores(std::span<const float> logits) {
  if (logits.size() <= observed ||
      !std::all_of(logits.begin(), logits.end(), [](float x){ return std::isfinite(x); }))
    throw std::runtime_error("mtp-trace: invalid logit row");
  auto best = std::max_element(logits.begin(), logits.end());
  json result{{"top", best - logits.begin()}, {"top_logit", *best},
          {"171280", logits[serial]}, {"180063", logits[observed]},
          {"margin", double(logits[serial]) - logits[observed]},
          {"hash", fingerprint(logits.data(), logits.size())}};
  // The three 8K comparisons share the same full-vocabulary readback.
  for (auto [a,b] : {std::pair{169966u,271u}, {328u,149290u}, {87908u,150684u}}) {
    result[std::to_string(a)] = logits[a];
    result[std::to_string(b)] = logits[b];
    result[std::to_string(a) + "-" + std::to_string(b)] = double(logits[a]) - logits[b];
  }
  return result;
}

inline json stages(const sq::Config &c, const std::vector<float> &data, size_t t, size_t count, uint32_t pos = 0) {
  const q4::Detail d(c);
  if (data.size() != count * d.stride || t >= count)
    throw std::runtime_error("mtp-trace: invalid readback layout");
  const float *x = data.data() + t * d.stride;
  json out = json::array();
  auto add = [&](const std::string &name, size_t off, size_t n) {
    out.push_back({name, fingerprint(x + off, n)});
  };
  const char *names[] = {"input", "qkv", "conv", "gated", "output", "ffn-input",
                         "shared-gu", "shared-down", "ab", "z", "q", "attention-gated",
                         "indexer.qk", "indexer.q-rotated", "indexer.pools"};
  const size_t width = size_t(c.hcCount) * c.hidden;
  bool firstAttention = true;
  for (size_t i = 0; i < c.layers; ++i) {
    const auto layer = "L" + std::to_string(i) + ".";
    auto tap = [&](size_t k){ add(layer + names[k], d.tap(k), d.width[k]); };
    if (!i && !c.fullAttention[i])
      for (auto k : {0,1,8,9,2,3,4,5}) tap(k);
    if (c.fullAttention[i] && firstAttention) {
      tap(12);
      tap(13);
      tap(10);
      if (pos >= 2051) tap(14);
      tap(11);
      firstAttention = false;
    }
    json routes = json::array();
    for (size_t j = 0; j < c.topK; ++j)
      routes.push_back(std::bit_cast<uint32_t>(x[d.routes + i*c.topK + j]));
    out.push_back({layer + "routes", routes});
    if (!i && !c.fullAttention[i]) { tap(6); tap(7); }
    add(layer + "residual", i*width, width);
  }
  add("head.input", d.head, c.hidden);
  add("head.a8.header", d.a8, 4);
  add("head.a8.primary", d.a8 + 4, c.hidden / 4);
  add("head.a8.residual", d.a8 + 4 + c.hidden / 4, c.hidden / 4);
  add("head.pre_lora", d.head + c.hidden, c.vocab);
  return out;
}
} // namespace eng::mtp_trace
