// No checkpoint. Isolate EXL3 weight decoding from A8 quantization and HC mixing.
#include "vk.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
void check(bool ok, const char *msg) {
  if (!ok) throw std::runtime_error(msg);
}

void codebook() {
  // Each trellis decoder produces 16-bit windows, irrespective of storage bpw.
  // Decode dots the four signed hash bytes against four copies of the same A8.
  unsigned lossy = 0;
  for (uint32_t w = 0; w < 65536; ++w) {
    uint32_t h = w * 0x83DCD12Du;
    int sum = 0, exact = 0;
    for (int j = 0; j < 4; ++j) {
      uint8_t byte = h >> (8*j);
      sum += byte;
      exact += std::bit_cast<int8_t>(uint8_t(byte ^ 128));
    }
    int hi = (sum >> 2) - 128, lo = sum & 3;
    check(hi >= -128 && hi <= 127 && exact == 4*hi + lo, "split weight");
    lossy += exact != 4*(((sum+3) >> 2) - 128);
    for (int x = -127; x <= 127; ++x)
      check(exact*x == 4*(hi*x) + lo*x, "signed A8 product");
  }
  check(lossy > 0, "missing negative control");
  std::printf("65536 mul1 windows OK, legacy integer differences=%u\n", lossy);
}

constexpr uint32_t K = 2048, N = 256, T = 5, rec = 4608, stride = 248320;
struct Quant { uint64_t x, suh, sel, tok, out; uint32_t k, xs, os, pad; };
struct Single { uint64_t w, a, svh, y, sel; uint32_t k, n, ws, as, ys, col; };
struct Batch { uint64_t w, a, svh, y, exp, cnt, off; uint32_t k, n, ws, as, ys, col, t; };

bool projection(vk::Gpu &g, uint32_t bits) {
  auto quant = g.pipeline("build/spv/exl3_quant.spv", sizeof(Quant), {512,0,0,1});
  auto single = g.pipeline("build/spv/exl3_gemv.spv", sizeof(Single), {bits,1,0,1});
  auto w = g.alloc_host(K*N*bits/8, "trellis");
  auto su = g.alloc_host(K*2, "suh"), sv = g.alloc_host(N*2, "svh");
  auto x = g.alloc_host(K*T*4, "input");
  auto a = g.alloc_host(T*rec, "step A8"), b = g.alloc_host(T*rec, "batch A8");
  auto ref = g.alloc_host(T*stride*4, "step"), out = g.alloc_host(T*stride*4, "batch");
  std::mt19937 rng(153);
  for (size_t j = 0; j < w.size/4; ++j) static_cast<uint32_t *>(w.map)[j] = rng();
  for (auto p : {&su, &sv})
    for (size_t j = 0; j < p->size/2; ++j)
      static_cast<uint16_t *>(p->map)[j] = (rng() & 0x8000u) | (0x3800u + rng()%1024u);
  auto input = static_cast<float *>(x.map);
  for (uint32_t j = 0; j < K*T; ++j) input[j] = (int(rng()%2049)-1024)/512.f;
  std::fill_n(input+2*K, K, 0.f);
  input[3*K + 179] = 64.f;
  std::copy_n(input+K, K, input+4*K);
  std::memset(a.map, 0xcd, T*rec);
  std::memset(ref.map, 0xcd, ref.size);
  g.begin();
  for (unsigned t = 0; t < T; ++t)
    g.dispatch(quant, Quant{x.address+t*K*4,su.address,0,0,a.address+t*rec,K,K,rec,0}, 1);
  g.barrier();
  for (unsigned t = 0; t < T; ++t)
    g.dispatch(single, Single{w.address,a.address+t*rec,sv.address,ref.address+t*stride*4,0,
                              K,N,0,rec,stride,0}, N/128);
  g.host_barrier();
  g.submit_wait();
  auto y = static_cast<float *>(ref.map);
  check(std::memcmp(y, y+stride, N*4) != 0 && !std::memcmp(y+stride, y+4*stride, N*4),
        "invalid single-row controls");
  bool passed = true;
  for (uint32_t n = 2; n <= T; ++n) {
    auto batched = g.pipeline("build/spv/exl3_gemv_b.spv", sizeof(Batch), {bits,n,1,1,n==5 ? 4u : 2u});
    std::memset(b.map, 0xcd, T*rec);
    std::memset(out.map, 0xcd, out.size);
    g.begin();
    g.dispatch(quant, Quant{x.address,su.address,0,0,b.address,K,K,rec,0}, n);
    g.barrier();
    // Use the very same single-quantized records for both GEMVs.
    g.dispatch(batched, Batch{w.address,a.address,sv.address,out.address,0,0,0,K,N,0,rec,stride,0,n}, N/128);
    g.host_barrier();
    g.submit_wait();
    check(!std::memcmp(a.map,b.map,n*rec), "A8 header, primary, residual or padding mismatch");
    auto z = static_cast<float *>(out.map);
    size_t mismatches = 0;
    float peak = 0;
    for (unsigned t = 0; t < n; ++t) {
      for (unsigned j = t*stride; j < t*stride+N; ++j) {
        check(std::isfinite(y[j]) && std::isfinite(z[j]), "nonfinite output");
        mismatches += std::bit_cast<uint32_t>(y[j]) != std::bit_cast<uint32_t>(z[j]);
        peak = std::max(peak, std::abs(y[j]-z[j]));
      }
      check(!std::memcmp(y+t*stride+N, z+t*stride+N, (stride-N)*4), "output stride overrun");
    }
    for (unsigned j = n*stride; j < T*stride; ++j)
      check(std::bit_cast<uint32_t>(z[j]) == 0xcdcdcdcdu, "write past T");
    std::printf("head=%ubpw T=%u A8=equal mismatches=%zu max_abs=%.9g\n", bits,n,mismatches,peak);
    passed &= !mismatches;
  }
  for (auto p : {&w,&su,&sv,&x,&a,&b,&ref,&out}) g.free(*p);
  return passed;
}
}

int main(int argc, char **argv) {
  codebook();
  if (argc == 1) return 0;
  check(argc == 2 && std::string(argv[1]) == "--gpu", "usage: k12_head [--gpu]");
  vk::Gpu gpu;
  std::printf("Device %s\n", gpu.info().name.c_str());
  bool ok = true;
  for (unsigned bits : {5u,4u,3u})
    ok &= projection(gpu,bits);
  return ok ? 0 : 1;
}
