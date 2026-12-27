// Distribution checks for the exact sampler used by next_spec, including
// a target token missing from the draft and a draft forbidden by the grammar.
#include "sampler.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

int main() {
  using namespace eng;
  std::mt19937_64 rng(7781);
  const std::vector<float> logits{0.7f, -0.1f, 0.2f, 0.8f, -0.9f};
  const std::vector<float> draft{1.1f, 0.5f, 0.3f};
  const std::vector<uint32_t> ids{1, 0, 3};
  Allow mask{[](uint32_t i) { return i != 1; }, true};
  for (float temperature : {0.f, 0.7f, 1.2f}) {
    for (bool constrained : {false, true}) {
      SampleParams s;
      s.temperature = temperature;
      s.topK = 4;
      s.topP = 0.95f;
      s.repetition = 1.1f;
      auto p = sample_dist(logits, {}, s, {3}, constrained ? &mask : nullptr);
      auto q = sample_dist(draft, ids, s, {3});
      constexpr unsigned N = 200000;
      std::vector<unsigned> counts(logits.size());
      std::vector<double> expected(logits.size());
      for (auto [id, prob] : p.items) expected.at(id) = prob;
      for (unsigned n = 0; n < N; ++n) {
        auto d = draw_dist(q, rng);
        uint32_t correction = 0;
        ++counts.at(verify_sample(d, q, p, rng, correction) ? d : correction);
      }
      for (unsigned i = 0; i < counts.size(); ++i) {
        double prob = expected[i];
        double tolerance = 6 * std::sqrt(prob * (1 - prob) / N);
        if (!(std::abs(double(counts[i]) / N - prob) <= tolerance))
          throw std::runtime_error("speculative output distribution differs from target");
      }
    }
  }
  std::puts("K12 sampler: six target distributions OK");
}
