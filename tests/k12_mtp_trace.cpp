// CPU-only sanity checks for the opt-in stdio trace, including nonzero row offsets.
#include "mtp_trace.hpp"
#include <cassert>
#include <limits>
#include <iostream>

int main() {
  using namespace eng;
  std::vector<float> v(248320);
  v[171280] = 10.25f;
  v[180063] = 10.5f;
  auto score = mtp_trace::scores(v);
  assert(score.at("top") == 180063 && score.at("margin") == -0.25);
  v[13] = std::numeric_limits<float>::quiet_NaN();
  try {
    mtp_trace::scores(v);
    return 1;
  } catch (const std::runtime_error &) {}

  sq::Config c{};
  c.layers = 2;
  c.fullAttention = {false, true};
  c.hidden = 32;
  c.hcCount = 4;
  c.expertFf = 8;
  c.linKeyHeads = c.linValueHeads = c.heads = 1;
  c.vocab = 256;
  c.topK = 2;
  q4::Detail d(c);
  std::vector<float> data(4*d.stride);
  data[3*d.stride + d.tap(8)] = 1;
  data[3*d.stride + d.routes + 3] = std::bit_cast<float>(13u);
  auto a = mtp_trace::stages(c, data, 0, 4);
  auto b = mtp_trace::stages(c, data, 3, 4);
  size_t differences = 0;
  for (size_t i=0; i<a.size(); ++i) {
    if (a[i] == b[i]) continue;
    ++differences;
    assert(b[i][0] == "L0.ab" || (b[i][0] == "L1.routes" && b[i][1][1] == 13));
  }
  assert(differences == 2);
  std::puts("MTP trace scores, nonfinite rejection, row offsets and routes OK");
}
