// Verify the existing HC shader reads coherent mapped input exactly like a staged copy.
#include "vk.hpp"
#include <cstdio>
#include <cstring>

int main() {
  vk::Gpu gpu;
  struct Push { uint64_t src, dst; uint32_t hidden, pad; };
  auto pipeline = gpu.pipeline("build/spv/qwen4_hc_replicate.spv", sizeof(Push));
  constexpr uint32_t H = 2048, offset = 4096;
  for (uint32_t rows : {1u, 17u, 1024u, 2048u, 4096u}) {
    size_t bytes = rows * H * sizeof(float);
    auto io = gpu.alloc_host(offset + bytes, "input");
    auto staged = gpu.alloc(bytes, "copy");
    auto result = gpu.alloc(4 * bytes, "output");
    auto *input = reinterpret_cast<float *>(static_cast<char *>(io.map) + offset);
    std::vector<float> output(rows * H * 4);
    for (bool direct : {false, true}) {
      for (unsigned j = 0; j < rows * H; ++j)
        input[j] = (int(j % 65537) - 32768 + int(direct)) / 8192.f;
      gpu.begin();
      if (!direct) {
        gpu.copy(io, offset, staged, 0, bytes);
        gpu.barrier();
      }
      Push push{direct ? io.address + offset : staged.address, result.address, H, 0};
      gpu.dispatch(pipeline, push, rows);
      gpu.host_barrier();
      gpu.submit_wait();
      gpu.download(result, 0, output.data(), 4 * bytes);
      for (unsigned i = 0; i < rows * 4; ++i)
        if (std::memcmp(output.data() + i * H, input + i / 4 * H, H * sizeof(float)))
          throw vk::Error("HC replication mismatch");
    }
    gpu.free(result);
    gpu.free(staged);
    gpu.free(io);
    std::printf("HC mapped and copied rows=%u OK\n", rows);
  }
}
