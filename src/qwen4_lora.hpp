#pragma once

#include "vk.hpp"

namespace eng {

struct HeadLora {
  static constexpr uint32_t Hidden = 2048, Vocab = 248320;
  std::vector<float> weights; // A then B
  float scale;
};

HeadLora load_head_lora(const std::filesystem::path &dir, const std::filesystem::path &model,
                        float scale);

struct HeadLoraPush {
  uint64_t hidden, weights, dots, logits;
  uint32_t stride;
  float scale;
};

// Call after the head GEMV barrier. The original FP32 HC output is still live.
inline void apply_head_lora(vk::Gpu &gpu, const vk::Pipeline &dot, const vk::Pipeline &add,
                            const HeadLoraPush &p, uint32_t rows) {
  if (p.scale == 0) return;
  gpu.dispatch(dot, p, rows);
  gpu.barrier();
  gpu.dispatch(add, p, (HeadLora::Vocab + 255) / 256, rows);
  gpu.barrier();
}

} // namespace eng
