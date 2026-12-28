// 8K QSA counterexample and row parity. No checkpoint or model loading.
#include "vk.hpp"
#include "qwen4_prefill.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint32_t H=16, KV=2, T=5, CAP=49152, R=272, D=256, K=512, C=K/32;
constexpr uint32_t QW=(2*H+2*KV)*D, row=H*D, partial=H*C*258;
constexpr float q0=1.f, q1=1.f+0x1p-12f;
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }

// 512 complete four-cell pools, keys and values alternating +/-1. All
// 16 partials are identical. The gate is sigmoid(0). Simulate only d=0.
float decode(float q) {
  float m=-1e30f, l=0, o=0;
  for (unsigned j=0; j<128; ++j) {
    float k=j%2 ? -1.f : 1.f, score=q*k/16, next=std::max(m,score);
    float alpha=std::exp(m-next), p=std::exp(score-next);
    l=std::fma(l,alpha,p);
    o=std::fma(p,k,o*alpha);
    m=next;
  }
  float sum=0, norm=0;
  for (unsigned c=0; c<C; ++c) { sum+=o; norm+=l; }
  return sum/norm*.5f;
}

void witness() {
  // Position 2048, Q[0]=20. First 9 blocks have K=1,V=0, the rest
  // K=0,V=1. Split-K rescales the later partials in float at merge.
  const float p=std::exp(-20.f/16);
  auto fp16=[](float x) { return float(static_cast<_Float16>(x)); };
  auto dense=[&](float weight) { return fp16(.5f*1473*weight/(576+1473*p)); };
  check(dense(p)!=dense(fp16(p)), "split-K witness");
  for (uint32_t chunk : {1024u,2048u,4096u}) {
    const uint32_t start=2048/chunk*chunk;
    const uint32_t prefix=start==2048 ? 0 : eng::q4::dense_prefix(start,2051-start,K);
    check(start+prefix==2048 && eng::q4::dense_prefix(start+prefix,3,K)==3, "dense tail partition");
  }
  check(eng::q4::dense_prefix(0,1024,K)==1024, "short dense prefix");
  std::printf("gated dense split %a unsplit %a\n",dense(p),dense(fp16(p)));

  // Position 3071 selects 1..512. V=1 only for pool 16, K=1 only
  // for pool 17. A masked pool 0 added by row 3072 puts 16 and 17
  // in the same block, so the V weight now rounds before accumulation.
  auto sparse=[&](float weight) { return fp16(.5f*4*weight/(4+2044*p)); };
  check(sparse(p)!=sparse(fp16(p)), "masked union witness");
  std::printf("gated sparse %a extra masked pool %a\n",sparse(p),sparse(fp16(p)));
  auto tiles=[](unsigned chunk, unsigned cap) {
    std::vector<unsigned> ends;
    for (unsigned pos=2051;pos<8192;) {
      const unsigned avail=std::min(cap,chunk-pos%chunk);
      const unsigned bt=eng::q4::sparse_rows(pos,avail);
      check(bt && bt<=avail,"sparse bounds");
      for (unsigned i=0;i<bt;i+=16) ends.push_back(pos+std::min(i+16,bt));
      pos+=bt;
    }
    return ends;
  };
  const auto baseline=tiles(1024,512);
  check(baseline.at(63)==3072 && baseline.back()==8192,"reference tile ends");
  for (unsigned cap=128;cap<=512;cap+=16)
    for (unsigned chunk : {1024u,2048u,4096u})
      check(tiles(chunk,cap)==baseline,"chunk-dependent QSA tiles");

  // Around 1, adjacent binary16 values are separated by 2^-10.
  auto half=[](float x) { return std::round(x*1024.f)/1024.f; };
  check(half(q0)==half(q1) && decode(q0)!=decode(q1), "lost FP32 Q witness");
  std::printf("FP32 gated %a vs %a; both packed Q=%a\n",decode(q0),decode(q1),half(q0));
}

struct Attn { uint64_t q,k,v,sel,part,gate; uint32_t nh,nkv,pos,cap,chunks,top,stride; };
struct Merge { uint64_t part,gate,y; uint32_t chunks,n0,stride,nh,size; };
struct Union { uint64_t sel,buf,cnt; uint32_t pos,n,top,max; };
struct Group { uint64_t q,k,v,buf,cnt,part; uint32_t nh,nkv,pos,cap,chunks,pad; };
struct Combine { uint64_t part,gate,y,cnt; uint32_t chunks,stride,nh,pad; };

void gpu_test() {
  vk::Gpu gpu;
  std::printf("device=%s cooperative=%u\n",gpu.info().name.c_str(),unsigned(gpu.info().cooperativeMatrix));
  auto sparse=gpu.pipeline("build/spv/qwen4_qsa_attn.spv",sizeof(Attn),{1,0,1});
  auto merge=gpu.pipeline("build/spv/attn_merge.spv",sizeof(Merge),{0});
  auto q=gpu.alloc_host(T*row*4,"q"), gate=gpu.alloc_host(T*QW*4,"gate");
  auto k=gpu.alloc_host(KV*CAP*R,"q8 k"), v=gpu.alloc_host(KV*CAP*R,"q8 v");
  auto sel=gpu.alloc_host(T*K*4,"top512"), ref=gpu.alloc_host(T*row*4,"step");
  auto out=gpu.alloc_host(T*row*4,"batch"), part=gpu.alloc_host(T*partial*4,"partials");
  for (auto *p : {&q,&gate,&k,&v}) std::memset(p->map,0,p->size);
  for (unsigned h=0; h<KV; ++h) for (unsigned i=0; i<8256; ++i) {
    auto off=(h*CAP+i)*R;
    for (auto *p : {&k,&v}) {
      auto cell=static_cast<int8_t *>(p->map)+off;
      cell[0]=i%2 ? -127 : 127;
      std::fill_n(reinterpret_cast<uint16_t *>(cell+256),8,0x3c00);
    }
    // Distinct pools, heads and causal tails in the other dimensions.
    static_cast<int8_t *>(v.map)[off+1]=int((i+7*h)%251)-125;
  }
  for (unsigned t=0; t<T; ++t) {
    for (unsigned h=0; h<H; ++h)
      static_cast<float *>(q.map)[t*row+h*D]=h%2 ? q1 : q0;
    std::fill_n(static_cast<float *>(gate.map)+t*QW,row,float(t)/8);
    for (unsigned j=0; j<K; ++j)
      static_cast<uint32_t *>(sel.map)[t*K+j]=4*j+t%4;
  }
  for (unsigned pos : {8191u,8194u,8207u,8222u}) for (unsigned n=2;n<=T;++n) {
    std::memset(ref.map,0xff,n*row*4);
    std::memset(out.map,0,n*row*4);
    gpu.begin();
    auto run=[&](unsigned t,unsigned count,uint64_t y) {
      Attn a{q.address+t*row*4,k.address,v.address,sel.address+t*K*4,part.address+t*partial*4,
             gate.address+t*QW*4,H,KV,pos+t,CAP,C,K,QW};
      gpu.dispatch(sparse,a,KV,C,count);
      gpu.barrier();
      Merge m{a.part,a.gate,y+t*row*4,C,(C-1)*128+1,count==1 ? 0u : QW,H,128};
      gpu.dispatch(merge,m,H,count);
      gpu.barrier();
    };
    for (unsigned t=0;t<n;++t) run(t,1,ref.address);
    run(0,n,out.address);
    gpu.host_barrier();
    gpu.submit_wait();
    auto x=static_cast<float *>(ref.map);
    check(std::all_of(x,x+n*row,[](float f){return std::isfinite(f);}),"nonfinite attention");
    check(!std::memcmp(ref.map,out.map,n*row*4),"QSA step/verify mismatch");
    if (pos==8207) check(x[0]!=x[D],"FP32 Q lost before merge");
  }
  std::puts("Q8 QSA attention+gate T=2..5 bitwise equal");
  if (gpu.info().cooperativeMatrix) {
    // Same two queries in a single token, identical masks and gates.
    constexpr uint32_t n=4, chunks=1+n*C;
    auto un=gpu.pipeline("build/spv/qwen4_qsa_union.spv",sizeof(Union));
    auto old=gpu.pipeline("build/spv/qwen4_qsa_attn_b.spv",sizeof(Group),{n,1});
    auto combine=gpu.pipeline("build/spv/qwen4_qsa_merge.spv",sizeof(Combine));
    auto buf=gpu.alloc_host(8192*8,"union"), cnt=gpu.alloc_host(4,"count");
    auto tmp=gpu.alloc_host(n*H*chunks*258*4,"legacy partials");
    gpu.begin();
    gpu.dispatch(un,Union{sel.address,buf.address,cnt.address,8207,n,K,8192},1);
    gpu.barrier();
    gpu.dispatch(old,Group{q.address,k.address,v.address,buf.address,cnt.address,tmp.address,
                           H,KV,8207,CAP,chunks,0},KV,chunks);
    gpu.barrier();
    gpu.dispatch(combine,Combine{tmp.address,gate.address,out.address,cnt.address,chunks,QW,H,0},H,n);
    gpu.host_barrier();
    gpu.submit_wait();
    auto x=static_cast<float *>(out.map);
    std::printf("legacy grouped WMMA QSA %a vs %a\n",x[0],x[D]);
    check(std::isfinite(x[0]) && x[0]==x[D] && x[0]>0,"legacy negative control");
    for (auto *p : {&buf,&cnt,&tmp}) gpu.free(*p);
  } else std::puts("SKIP legacy WMMA (cooperative matrix unavailable)");
  for (auto *p : {&q,&gate,&k,&v,&sel,&ref,&out,&part}) gpu.free(*p);
}
}
int main(int argc, char **argv) {
  witness();
  if (argc==2 && !std::strcmp(argv[1],"--gpu")) gpu_test();
}
