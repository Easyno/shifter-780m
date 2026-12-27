#include "qwen4_lora.hpp"

#include <bit>
#include <cmath>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>

namespace eng {
namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(std::string("lm_head LoRA: ") + message);
}

void check_tokenizer(const fs::path &model, const fs::path &dir) {
  const auto tok = json::parse(std::ifstream(model / "tokenizer.json"));
  const auto &vocab = tok.at("model").at("vocab");
  const auto &added = tok.at("added_tokens");
  require(tok.at("model").at("type") == "BPE" && vocab.is_object() && added.is_array(),
          "expected Qwen4 BPE tokenizer");
  std::vector<bool> seen(HeadLora::Vocab);
  for (const auto &id : vocab) {
    require(id.is_number_unsigned() && id < seen.size() && !seen[id.get<size_t>()], "invalid vocabulary");
    seen[id.get<size_t>()] = true;
  }
  for (size_t i = 0; i < 248044; ++i) require(seen[i], "incomplete Qwen4 vocabulary");
  // The output matrix includes padding beyond the tokenizer's last token.
  std::map<uint32_t, std::string> special;
  for (const auto &token : added) {
    const auto &id = token.at("id");
    require(id.is_number_unsigned() && id < seen.size() &&
            special.emplace(id.get<uint32_t>(), token.at("content").get<std::string>()).second,
            "invalid added token");
  }
  require(special[248044] == "<|endoftext|>" && special[248045] == "<|im_start|>" &&
          special[248046] == "<|im_end|>" && special[248056] == "<|image_pad|>",
          "incompatible Qwen4 token IDs");
  if (fs::exists(dir / "tokenizer.json")) {
    auto other = json::parse(std::ifstream(dir / "tokenizer.json"));
    require(other.at("model") == tok.at("model") && other.at("added_tokens") == added,
            "adapter tokenizer mismatch");
  }
}

} // namespace

HeadLora load_head_lora(const fs::path &dir, const fs::path &model, float scale) {
  const auto cfg = json::parse(std::ifstream(dir / "adapter_config.json"));
  require(cfg.at("base_model_name_or_path") == "Qwen/Qwen4-35B-A3B", "wrong base model");
  require(cfg.at("peft_type") == "LORA" && cfg.at("target_modules") == json::array({"lm_head"}) &&
          cfg.at("r").is_number_integer() && cfg.at("r") == 1 && cfg.at("bias") == "none" &&
          !cfg.value("fan_in_fan_out", false) && !cfg.value("use_dora", false) &&
          !cfg.value("use_rslora", false) && !cfg.value("lora_bias", false),
          "expected plain rank-1 PEFT lm_head");
  for (auto key : {"rank_pattern", "alpha_pattern", "modules_to_save", "alora_invocation_tokens"})
    require(!cfg.contains(key) || cfg.at(key).empty(), "unsupported PEFT override");
  require(cfg.at("lora_alpha").is_number(), "expected numeric lora_alpha");
  float alpha = cfg.at("lora_alpha").get<float>();
  require(alpha > 0 && std::isfinite(alpha) && std::isfinite(scale * alpha), "invalid alpha or scale");
  HeadLora result{{}, scale * alpha}; // r = 1
  constexpr size_t H = HeadLora::Hidden, V = HeadLora::Vocab;
  std::ifstream f(dir / "adapter_model.safetensors", std::ios::binary);
  uint64_t len = 0;
  require(f.read(reinterpret_cast<char *>(&len), 8) && len && len <= 65536, "invalid header size");
  std::string header(len, ' ');
  require(bool(f.read(header.data(), len)), "truncated header");
  auto tensors = json::parse(header);
  tensors.erase("__metadata__");
  require(tensors.size() == 2, "expected only A and B");
  const auto &a = tensors.at("base_model.model.lm_head.lora_A.weight");
  const auto &b = tensors.at("base_model.model.lm_head.lora_B.weight");
  require(a.at("shape") == json::array({1, H}) && b.at("shape") == json::array({V, 1}),
          "wrong hidden size, rank or vocabulary");
  const auto &dtype = a.at("dtype");
  require(dtype == b.at("dtype") && (dtype == "BF16" || dtype == "F16" || dtype == "F32"),
          "unsupported dtype");
  const size_t width = dtype == "F32" ? 4 : 2;
  const auto &ao = a.at("data_offsets"), &bo = b.at("data_offsets");
  bool aFirst = ao == json::array({0, H * width}) && bo == json::array({H * width, (H + V) * width});
  require(aFirst || (bo == json::array({0, V * width}) && ao == json::array({V * width, (H + V) * width})),
          "invalid tensor offsets");
  result.weights.resize(H + V);
  auto read = [&](float *dst, size_t n) {
    if (width == 4) {
      f.read(reinterpret_cast<char *>(dst), n * 4);
    } else {
      std::vector<uint16_t> data(n);
      f.read(reinterpret_cast<char *>(data.data()), n * 2);
      bool bf = dtype == "BF16";
      for (size_t i = 0; i < n; ++i)
        dst[i] = bf ? std::bit_cast<float>(uint32_t(data[i]) << 16) : float(std::bit_cast<_Float16>(data[i]));
    }
    require(bool(f), "truncated tensor");
    for (size_t i = 0; i < n; ++i) require(std::isfinite(dst[i]), "non-finite weight");
  };
  float *w = result.weights.data();
  if (aFirst) read(w, H);
  read(w + H, V);
  if (!aFirst) read(w, H);
  require(f.peek() == EOF, "trailing data");
  check_tokenizer(model, dir);
  return result;
}

} // namespace eng
