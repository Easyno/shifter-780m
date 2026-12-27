#include "qwen4_lora.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace eng;

static void check_vulkan() {
  constexpr uint32_t H = HeadLora::Hidden, V = HeadLora::Vocab;
  vk::Gpu gpu(true);
  auto dot = gpu.pipeline("build/spv/qwen4_lora.spv", sizeof(HeadLoraPush), {0});
  auto add = gpu.pipeline("build/spv/qwen4_lora.spv", sizeof(HeadLoraPush), {1});
  // Single token, K=3 verification with bonus, and maximum verification batch.
  for (uint32_t rows : {1u, 4u, 8u}) {
    uint32_t stride = V + (rows == 4 ? 0 : 17);
    std::vector<float> w(H + V), x(rows * H), base(rows * stride, -13.0f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (int(i % 37) - 18) / 64.f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 53) - 26) / 16.f;
    auto weights = gpu.alloc(w.size() * 4, "weights");
    auto hidden = gpu.alloc(x.size() * 4, "hidden");
    auto dots = gpu.alloc(rows * 4, "dots");
    auto logits = gpu.alloc(base.size() * 4, "logits");
    gpu.upload(weights, 0, w.data(), w.size() * 4);
    gpu.upload(hidden, 0, x.data(), x.size() * 4);
    for (float scale : {0.f, -0.75f, 1.f}) {
      gpu.upload(logits, 0, base.data(), base.size() * 4);
      gpu.begin();
      apply_head_lora(gpu, dot, add, {hidden.address, weights.address, dots.address, logits.address,
                                     stride, scale}, rows);
      gpu.submit_wait();
      auto actual = base;
      gpu.download(logits, 0, actual.data(), actual.size() * 4);
      if (!scale && std::memcmp(actual.data(), base.data(), base.size() * 4))
        throw std::runtime_error("zero scale changed logits");
      for (uint32_t t = 0; t < rows; ++t) {
        double ah = 0;
        for (uint32_t i = 0; i < H; ++i) ah += double(w[i]) * x[t * H + i];
        for (uint32_t v = 0; v < stride; ++v) {
          auto j = t * stride + v;
          double expected = base[j] + (v < V ? scale * ah * w[H + v] : 0);
          if (!(std::abs(actual[j] - expected) <= 2e-6))
            throw std::runtime_error("CPU/Vulkan mismatch at " + std::to_string(j));
        }
      }
    }
    gpu.free(logits);
    gpu.free(dots);
    gpu.free(hidden);
    gpu.free(weights);
    std::printf("LoRA %u rows OK\n", rows);
  }
}

int main(int argc, char **argv) try {
  if (argc == 2 && std::string(argv[1]) == "--vulkan") {
    check_vulkan();
  } else if (argc == 4) {
    auto l = load_head_lora(argv[1], argv[2], std::stof(argv[3]));
    std::printf("%g %g %g\n", l.scale, l.weights.front(), l.weights[HeadLora::Hidden]);
  } else return 2;
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
