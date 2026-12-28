// No checkpoint. Hold inputs fixed at each boundary, including the state before position 90.
#include "vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
constexpr uint32_t T = 5;
void check(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}
void randomize(vk::Buffer &b) {
  static std::mt19937 rng(94);
  for (size_t i = 0; i < b.size / 4; ++i)
    static_cast<float *>(b.map)[i] = (int(rng() % 201) - 100) / 256.f;
}
void finish(vk::Gpu &gpu) {
  gpu.host_barrier();
  gpu.submit_wait();
}

void projection(vk::Gpu &gpu, uint32_t N = 64) {
  constexpr uint32_t K = 2048;
  struct P { uint64_t w,x,y; uint32_t k,n; };
  struct Old { uint64_t w,x,y,bias; uint32_t k,ws,xs,n,ys; };
  auto pipe = gpu.pipeline("build/spv/gemv_bf16.spv", sizeof(P));
  auto w = gpu.alloc_host(K*N*2,"bf16");
  auto x = gpu.alloc_host(T*K*4,"cur");
  auto ref = gpu.alloc_host(T*N*4,"step");
  auto out = gpu.alloc_host(T*N*4,"batch");
  auto prev = gpu.alloc_host(T*N*4,"control");
  std::fill_n(static_cast<uint16_t *>(w.map), K*N, 0x3f80);
  randomize(x);
  for (uint32_t n=2; n<=T; ++n) {
    // The indexer's last 128 rows become rawK (FP16). Use a residual
    // representable even after the FP16 store, not a subnormal.
    auto last = static_cast<float *>(x.map) + (n-1)*K;
    std::fill_n(last, K, 0.f);
    const float mag = N == 640 ? 1024.f : 1.f;
    last[0] = mag;
    last[1] = mag * 0x1p-24f;
    last[4] = -mag;
    auto old = gpu.pipeline("build/spv/gemv_bf16_b.spv", sizeof(Old), {n,0});
    gpu.begin();
    for (uint32_t t=0;t<n;++t)
      gpu.dispatch(pipe, P{w.address,x.address+t*K*4,ref.address+t*N*4,K,N}, N/4);
    gpu.dispatch(old, Old{w.address,x.address,prev.address,0,K,K,K,N,N}, N/4);
    gpu.dispatch(pipe, P{w.address,x.address,out.address,K,N}, N/4,n);
    finish(gpu);
    float a = static_cast<float *>(ref.map)[n*N-1], b = static_cast<float *>(prev.map)[n*N-1];
    std::printf("BF16 N=%u T=%u step=%a legacy=%a\n", N,n,a,b);
    check(a == last[1] && !std::memcmp(ref.map,out.map,n*N*4), "BF16 row parity");
  }
  for (auto p : {&w,&x,&ref,&out,&prev}) gpu.free(*p);
}

void convolution(vk::Gpu &gpu) {
  constexpr uint32_t C = 8192;
  struct Single { uint64_t x,w,ring,y; uint32_t c,kh,dk; float eps; };
  struct Batch { uint64_t x,w,ring,y,dst; uint32_t c,kh,dk,t,stride; float eps; };
  auto step = gpu.pipeline("build/spv/gdn_conv.spv",sizeof(Single));
  auto batch = gpu.pipeline("build/spv/gdn_conv_b.spv",sizeof(Batch),{0,0});
  auto x = gpu.alloc_host(T*C*4,"qkv");
  auto w = gpu.alloc_host(4*C*2,"bf16 convolution");
  auto initial = gpu.alloc_host(3*C*4,"initial ring");
  auto ring = gpu.alloc_host(3*C*4,"step ring");
  auto spec = gpu.alloc_host(3*C*4,"spec ring");
  auto ref = gpu.alloc_host(T*C*4,"step conv");
  auto out = gpu.alloc_host(T*C*4,"batch conv");
  randomize(x);
  randomize(initial);
  for (uint32_t i=0;i<4*C;++i)
    static_cast<uint16_t *>(w.map)[i] = 0x3e80 + i%256;
  for (uint32_t n=2;n<=T;++n) {
    std::memcpy(ring.map,initial.map,3*C*4);
    gpu.begin();
    for (uint32_t t=0;t<n;++t) {
      Single p{x.address+t*C*4,w.address,ring.address,ref.address+t*C*4,C,16,128,1e-6f};
      gpu.dispatch(step,p,C/128);
      gpu.barrier();
    }
    Batch p{x.address,w.address,initial.address,out.address,spec.address,C,16,128,n,C,1e-6f};
    gpu.dispatch(batch,p,C/128);
    finish(gpu);
    check(!std::memcmp(ring.map,spec.map,3*C*4),"GDN conv ring");
    check(!std::memcmp(ref.map,out.map,n*C*4),"GDN conv values");
  }
  for (auto p : {&x,&w,&initial,&ring,&spec,&ref,&out}) gpu.free(*p);
  std::puts("GDN convolution and ring T=2..5 OK");
}

void recurrence(vk::Gpu &gpu) {
  constexpr uint32_t V=32, C=8192, S=V*128*128, Z=V*128;
  struct P {
    uint64_t qkv,ab,alog,dtb,in,out,y,norm,gate;
    uint32_t kh,vh,t,c,stride;
    float eps;
  };
  auto rec = gpu.pipeline("build/spv/gdn_rec_s4.spv",sizeof(P),{1,4,128});
  auto norm = gpu.pipeline("build/spv/gdn_norm_gate.spv",sizeof(P),{1});
  auto input = gpu.alloc_host(T*C*4,"conv");
  auto gate = gpu.alloc_host(T*Z*4,"Z");
  auto ab = gpu.alloc_host(T*2*V*4,"ab");
  auto params = gpu.alloc_host((2*V+128)*4,"alog dtb norm");
  auto initial = gpu.alloc_host(S*4,"initial");
  auto state = gpu.alloc_host(S*4,"step state");
  auto spec = gpu.alloc_host(S*4,"spec state");
  auto ref = gpu.alloc_host(T*Z*4,"step gated");
  auto out = gpu.alloc_host(T*Z*4,"batch gated");
  for (auto p : {&input,&gate,&ab,&params,&initial}) randomize(*p);
  std::memcpy(state.map,initial.map,S*4);
  gpu.begin();
  auto run = [&](uint32_t t, uint32_t count, uint64_t src, uint64_t dst, uint64_t y) {
    P p{input.address+t*C*4,ab.address+t*2*V*4,params.address,params.address+V*4,
        src,dst,y+t*Z*4,params.address+2*V*4,gate.address+t*Z*4,16,V,count,C,count==1 ? 0u : Z,1e-6f};
    gpu.dispatch(rec,p,V*4);
    gpu.barrier();
    gpu.dispatch(norm,p,V,count);
    gpu.barrier();
  };
  for (uint32_t t=0;t<T;++t) run(t,1,state.address,state.address,ref.address);
  run(0,T,initial.address,spec.address,out.address);
  finish(gpu);
  check(!std::memcmp(state.map,spec.map,S*4), "GDN final state");
  check(!std::memcmp(ref.map,out.map,T*Z*4), "GDN gated");
  for (auto p : {&input,&gate,&ab,&params,&initial,&state,&spec,&ref,&out}) gpu.free(*p);
  std::puts("GDN gated rows and final state OK");
}

void attention(vk::Gpu &gpu) {
  constexpr uint32_t H=16, KV=2, cap=256, stride=272;
  struct P { uint64_t q,k,v,y; uint32_t nh,nkv,n,capacity,chunks; };
  auto pipe = gpu.pipeline("build/spv/attn_dec.spv",sizeof(P),{1});
  auto q = gpu.alloc_host(T*H*256*4,"q");
  auto k = gpu.alloc_host(KV*cap*stride,"k");
  auto v = gpu.alloc_host(KV*cap*stride,"v");
  auto ref = gpu.alloc_host(T*H*2*258*4,"step");
  auto out = gpu.alloc_host(T*H*2*258*4,"batch");
  randomize(q);
  for (uint32_t r=0;r<KV*cap;++r) {
    auto key = static_cast<int8_t *>(k.map)+r*stride;
    auto val = static_cast<int8_t *>(v.map)+r*stride;
    for (int j=0;j<256;++j) {
      key[j] = int((r*7+j)%251)-125;
      val[j] = int((r+3*j)%253)-126;
    }
    for (auto p : {key,val}) std::fill_n(reinterpret_cast<uint16_t *>(p+256),8,0x3c00);
  }
  for (uint32_t pos : {90u,126u}) {
    for (uint32_t n=2;n<=T;++n) {
      const uint32_t chunks=(pos+n+127)/128, bytes=H*chunks*258*4;
      std::memset(ref.map,0xab,T*H*2*258*4);
      std::memset(out.map,0xab,T*H*2*258*4);
      gpu.begin();
      for (uint32_t t=0;t<n;++t) {
        P p{q.address+t*H*256*4,k.address,v.address,ref.address+t*bytes,H,KV,pos+t+1,cap,chunks};
        gpu.dispatch(pipe,p,KV,(p.n+127)/128);
      }
      gpu.dispatch(pipe,P{q.address,k.address,v.address,out.address,H,KV,pos+1,cap,chunks},KV,chunks,n);
      finish(gpu);
      check(!std::memcmp(ref.map,out.map,T*H*2*258*4), "Q8 causal attention or unused slots");
    }
  }
  // Equal scores, V code 1 with unit scale. In the WMMA path even V
  // alone incurs a half conversion. No Q or softmax rounding is needed.
  std::memset(q.map,0,T*H*256*4);
  for (uint32_t r=0;r<KV*cap;++r)
    std::memset(static_cast<char *>(v.map)+r*stride,1,256);
  gpu.begin();
  gpu.dispatch(pipe,P{q.address,k.address,v.address,out.address,H,KV,91,cap,1},KV,1,T);
  finish(gpu);
  auto mean = [](vk::Buffer &b) {
    auto p = static_cast<float *>(b.map) + (T-1)*H*258;
    check(p[1] == 95.f, "row 4 causal length");
    return p[2]/p[1];
  };
  float value = mean(out);
  check(std::abs(value - 1.f/127) < 1e-8f, "Q8 V precision");
  if (gpu.info().cooperativeMatrix) {
    auto old = gpu.pipeline("build/spv/attn_dec_b.spv",sizeof(P),{T,1});
    gpu.begin();
    gpu.dispatch(old,P{q.address,k.address,v.address,ref.address,H,KV,90,cap,1},KV,1);
    finish(gpu);
    std::printf("Q8 V row=4 parallel=%.10g legacy WMMA=%.10g\n",value,mean(ref));
  }
  for (auto p : {&q,&k,&v,&ref,&out}) gpu.free(*p);
  std::puts("Q8 dense attention pos=90,126 T=2..5 OK");
}
}
int main(int argc, char **argv) {
  vk::Gpu gpu;
  std::printf("Device %s\n",gpu.info().name.c_str());
  if (argc==2 && !std::strcmp(argv[1],"--indexer")) {
    projection(gpu,640);
    return 0;
  }
  projection(gpu);
  convolution(gpu);
  recurrence(gpu);
  attention(gpu);
}
