// Exercise the target shared expert without loading a checkpoint.
#include "qwen4_shared.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace eng::q4;

namespace {
constexpr uint32_t T = 5;
template<uint32_t Rec>
struct Record {
  float scale;
  uint32_t count, col[32];
  float residual[32];
  uint8_t pad[248];
  int8_t codes[Rec - 512];
};
static_assert(sizeof(Record<4608>) == 4608 && offsetof(Record<8704>, codes) == 512);

void check(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

void selection() {
  sq::Weight g{}, d{};
  g.name = "gate";
  d.name = "down";
  const std::set<std::string> unit{g.name, d.name};
  for (auto w : {&g, &d}) {
    w->dqBits = 5;
    w->dq = "packed";
    w->dqScale = "scales";
    w->dqSigns = "signs";
  }
  check(shared_sq(sq::Codec::EXL3, g, d, unit), "SQ5 pair");
  check(!shared_sq(sq::Codec::GGML, g, d, unit), "non-EXL3 route");
  check(!shared_sq(sq::Codec::EXL3, g, d, {g.name}), "non-unit scale");
  g.dqBits = d.dqBits = 4;
  check(shared_sq(sq::Codec::EXL3, g, d, unit), "SQ4 pair");
  d.dq.clear();
  check(!shared_sq(sq::Codec::EXL3, g, d, unit), "missing down copy");
  g.dq.clear();
  check(!shared_sq(sq::Codec::EXL3, g, d, unit), "INT8");
}

uint16_t bf16(float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); }

template<uint32_t Rec = 4608>
void projection(vk::Gpu &gpu, uint32_t bits, bool down, uint32_t K, uint32_t rows, uint32_t split = 0) {
  check(K + 512 <= Rec && split < rows, "projection dimensions");
  const uint32_t stride = down ? 2 * K : K, block = 4 * bits + 1;
  auto weights = gpu.alloc_host(rows * (K / 32) * block, "SQ");
  auto scales = gpu.alloc_host(rows * 2, "scales");
  auto signs = gpu.alloc_host(K * 2, "H512");
  auto input = gpu.alloc_host(T * stride * 4, "input");
  auto recs = gpu.alloc_host(T * Rec, "A8");
  auto output = gpu.alloc_host((T + 1) * rows * 4, "output");
  auto z = gpu.alloc_host((T + 1) * (rows - split) * 4, "Z");
  auto w = static_cast<uint8_t *>(weights.map);
  auto x = static_cast<float *>(input.map);
  auto a = static_cast<Record<Rec> *>(recs.map);
  auto y = static_cast<float *>(output.map);
  std::mt19937 rng(812);
  std::vector<int> coeff(rows * K);
  // Independent scalar model. Pack the same signed codes, with all four states
  // in each block and negative/positive extremes crossing byte boundaries.
  std::memset(w, 0, weights.size);
  for (uint32_t i = 0; i < rows * K; ++i) {
    auto p = w + (i / 32) * block;
    uint32_t st = (i / 8 + i / 32) % 4;
    p[block - 1] |= st << (2 * (i % 32 / 8));
    int code = int(rng() % (1u << bits)) - (1 << (bits - 1));
    coeff[i] = (2 * code + int(st & 1)) * (1 << (st >> 1));
    for (uint32_t j = 0; j < bits; ++j) {
      uint32_t b = i % 32 * bits + j;
      p[b / 8] |= ((uint32_t(code) >> j) & 1) << (b % 8);
    }
  }
  auto scale = [](uint32_t r) { return (1 + r % 7) / 1024.f; };
  for (uint32_t r = 0; r < rows; ++r)
    static_cast<uint16_t *>(scales.map)[r] = bf16(scale(r));

  std::map<std::string, vk::Pipeline> pipes;
  pipes[bits == 4 ? "sq4_32" : "sq5_32"] =
      gpu.pipeline("build/spv/gemv_sq.spv", sizeof(GemvSqPush), {bits, 32, 0});
  pipes[bits == 4 ? "sqbv4_32" : "sqbv5_32"] =
      gpu.pipeline("build/spv/gemv_sq_b.spv", sizeof(GemvSqBPush), {bits, 32, 8});
  auto quant = gpu.pipeline("build/spv/quant.spv", sizeof(QuantPush), {K / 16, uint32_t(down), 0, 512, 4});
  auto run = [&](uint32_t t, uint32_t n, bool rotate) {
    gpu.begin();
    const uint64_t rec = recs.address + t * Rec;
    if (rotate) {
      QuantPush q{input.address + t * stride * 4, signs.address, 0, 0, 0, 0, rec, K, stride, 0, 0, Rec};
      gpu.dispatch(quant, q, n);
      gpu.barrier();
    }
    GemvSqPush p{weights.address, rec, scales.address, output.address + t * rows * 4, 0, K, rows, Rec, rows};
    if (split && n > 1) {
      // Batched query writes QKV and Z separately. Decode uses a contiguous row.
      p.rowsPerExpert = p.outStride = split;
      shared_gemv(gpu, pipes, bits, n, p);
      p.w += uint64_t(split) * (K / 32) * block;
      p.scaleOut += split * 2;
      p.out = z.address;
      p.rowsPerExpert = p.outStride = rows - split;
      shared_gemv(gpu, pipes, bits, n, p);
    } else {
      shared_gemv(gpu, pipes, bits, n, p);
    }
    gpu.host_barrier();
    gpu.submit_wait();
  };

  // Dyadic scales and sparse corrections keep the scalar check exact.
  std::vector<float> ref(T * rows);
  for (uint32_t t = 0; t < T; ++t) {
    a[t] = {};
    a[t].scale = (t + 1) / 128.f;
    for (uint32_t i = 0; i < K; ++i) a[t].codes[i] = int(rng() % 255) - 127;
    a[t].count = t * 8;
    for (uint32_t j = 0; j < a[t].count; ++j) {
      uint32_t c = a[t].col[j] = (j + 1) * K / a[t].count - 1;
      a[t].codes[c] = 0;
      a[t].residual[j] = int(j) - 5.5f;
    }
    for (uint32_t r = 0; r < rows; ++r) {
      auto row = coeff.data() + r * K;
      int dot = 0;
      for (uint32_t i = 0; i < K; ++i) dot += row[i] * a[t].codes[i];
      float sum = dot * a[t].scale;
      for (uint32_t j = 0; j < a[t].count; ++j) sum += row[a[t].col[j]] * a[t].residual[j];
      ref[t * rows + r] = sum * scale(r);
    }
  }
  std::vector<Record<Rec>> single(T);
  auto verify = [&](bool rotate) {
    for (uint32_t n = 2; n <= T; ++n) {
      if (rotate) std::memset(a, 0, T * Rec);
      std::fill_n(y, (T + 1) * rows, -99999.f);
      auto zy = static_cast<float *>(z.map);
      std::fill_n(zy, (T + 1) * (rows - split), -99999.f);
      run(0, n, rotate);
      if (rotate) check(!std::memcmp(a, single.data(), n * Rec), "A8 header, outliers or codes");
      if (split) {
        for (uint32_t j = n * split; j < (T + 1) * rows; ++j)
          check(y[j] == -99999.f, "QKV overrun");
        for (uint32_t j = n * (rows - split); j < (T + 1) * (rows - split); ++j)
          check(zy[j] == -99999.f, "Z overrun");
        for (uint32_t j = n; j-- > 0;) {
          std::memmove(y + j * rows, y + j * split, split * 4);
          std::memcpy(y + j * rows + split, zy + j * (rows - split), (rows - split) * 4);
        }
      }
      for (uint32_t i = 0; i < n * rows; ++i) {
        if (std::bit_cast<uint32_t>(y[i]) != std::bit_cast<uint32_t>(ref[i])) {
          std::fprintf(stderr, "SQ%u K=%u T=%u rotated=%d token=%u row=%u actual=%a expected=%a\n",
                       bits, K, n, rotate, i / rows, i % rows, y[i], ref[i]);
          throw std::runtime_error("batched SQ mismatch");
        }
      }
      for (uint32_t i = n * rows; i < (T + 1) * rows; ++i)
        check(y[i] == -99999.f, "output past batch");
    }
  };
  for (uint32_t t = 0; t < T; ++t) run(t, 1, false);
  check(!std::memcmp(y, ref.data(), T * rows * 4), "sequential SQ vs CPU");
  verify(false);
  for (uint32_t i = 0; i < K; ++i)
    static_cast<uint16_t *>(signs.map)[i] = bf16(i % 3 ? 1.f : -1.f);
  // A signed impulse has a known Walsh pattern, also after SwiGLU with a
  // positive gate. Include a dense row to check nontrivial activation scales.
  std::memset(a, 0, T * Rec);
  for (uint32_t t = 0; t < T; ++t) {
    uint32_t pos = (t * 549 + 3) % K;
    for (uint32_t i = 0; i < K; ++i) {
      float v = t == T - 1 ? (int(rng() % 201) - 100) / 64.f : float(i == pos);
      if (split && t == 3 && i < 512) v += i % 3 ? 1.f : -1.f;
      x[t * stride + i] = down ? float(t + 1) : v;
      if (down) x[t * stride + K + i] = v;
    }
    run(t, 1, true);
    single[t] = a[t];
    if (split && t == 3) {
      check(a[t].count == 1 && a[t].col[0] == 0 && a[t].codes[0] == 0 &&
            a[t].residual[0] > 22.f, "rotated sparse record");
      continue;
    }
    if (t == T - 1) continue;
    check(a[t].count == 0 && a[t].scale > 0, "impulse A8 header");
    for (uint32_t i = 0; i < K; ++i) {
      int sign = (pos % 3 ? 1 : -1) * (std::popcount(pos & i & 511u) % 2 ? -1 : 1);
      check(a[t].codes[i] == (pos / 512 == i / 512 ? sign * 127 : 0), "H512 sign or column");
    }
  }
  for (uint32_t i = 0; i < T * rows; ++i) {
    check(std::isfinite(y[i]), "nonfinite output");
    ref[i] = y[i];
  }
  verify(true);
  for (auto buf : {&z, &output, &recs, &input, &signs, &scales, &weights}) gpu.free(*buf);
  std::printf("SQ%u K=%u N=%u split=%u CPU and Vulkan T=2..5 OK\n", bits, K, rows, split);
}
} // namespace

int main(int argc, char **argv) {
  selection();
  vk::Gpu gpu;
  std::printf("Device %s\n", gpu.info().name.c_str());
  if (argc == 2 && std::string(argv[1]) == "--dense") {
    projection(gpu, 5, false, 2048, 12288, 8192);
    projection(gpu, 5, false, 2048, 9216);
    projection(gpu, 5, false, 4096, 2048);
    projection<8704>(gpu, 5, false, 8192, 128);
    return 0;
  }
  for (uint32_t bits : {4u, 5u})
    for (bool down : {false, true}) projection(gpu, bits, down, down ? 512 : 2048, down ? 2048 : 1024);
}
