// Stdio worker for serve.py: one JSON request per input line, JSON replies.
//   {"op":"info"}                         -> {"vocab":..,"capacity":..,"pos":..,"spec_k":..}
//   {"op":"reset"}
//   {"op":"snapshot","slot":0,"kv":false} / {"op":"restore","slot":0} -> {"ok":bool,"pos":..}
//   {"op":"save_snapshot","slot":0,"path":"..."} / {"op":"load_snapshot","slot":0,"path":"..."} -> {"ok":bool}
//   {"op":"feed","ids":[...]}             -> {"pos":..}  (consumes the tokens)
//   {"op":"begin","stop":[ids],"temperature":..,"top_k":..,"top_p":..,
//    "min_p":..,"presence_penalty":..,"repetition_penalty":..,"seed":..}  -> sampling for a request
//   {"op":"next"[,"force_token":id]}  -> {"tok":id,"consumed":bool,"pos":..}
//   {"op":"next_spec","max":N} -> {"toks":[...],"consumed":[...],"pos":..,"drafted":..,"accepted":..}
//   {"op":"token_table","bytes_b64":[...],"special":[ids]} -> {"ok":true,"size":N}  (caps.tool_grammar)
//   begin may carry "grammar":{"trigger":id,"think_open":id|null,"think_close":id|null,"in_think":bool,
//    "tools":[{"name":..,"params":[..]|null,"required":[..]}]}: tool calls are then constrained to the
//    chat template's Qwen XML form (tool_grammar.hpp) in every sampled, drafted and verified token.
#include "serve.hpp"
#include "mtp_trace.hpp"

#include "prompt_lookup.hpp"
#include "sampler.hpp"
#include "tool_grammar.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace eng {

using json = nlohmann::json;

static std::vector<uint8_t> decode_b64(const std::string &in) {
  static const int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve((in.size() / 4) * 3);
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    int d = T[c];
    if (d < 0) continue;
    val = (val << 6) | uint32_t(d);
    bits += 6;
    if (bits >= 0) {
      out.push_back(uint8_t((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return out;
}

// The `grammar` of a begin request (see the protocol above).
static GrammarSpec parse_grammar(const json &gj) {
  auto token = [&](const char *key) -> std::optional<uint32_t> {
    if (!gj.contains(key) || gj[key].is_null())
      return std::nullopt;
    return gj[key].get<uint32_t>();
  };
  GrammarSpec spec;
  spec.trigger = gj.at("trigger").get<uint32_t>();
  spec.thinkOpen = token("think_open");
  spec.thinkClose = token("think_close");
  spec.inThink = gj.value("in_think", false);
  for (const auto &tj : gj.at("tools")) {
    ToolSpec t;
    t.name = tj.at("name").get<std::string>();
    if (!tj.contains("params") || tj["params"].is_null()) {
      t.anyParams = true;
    } else {
      t.params = tj["params"].get<std::vector<std::string>>();
      const auto req = tj.value("required", std::vector<std::string>{});
      for (const auto &name : t.params)
        t.required.push_back(std::find(req.begin(), req.end(), name) != req.end());
    }
    spec.tools.push_back(std::move(t));
  }
  return spec;
}

static void reply(const json &j) {
  std::string s = j.dump();
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

// Compare only committed prefixes. The draft cache is shifted one token and
// has a separate namespace; rejected future slots are deliberately excluded.
std::map<std::string, uint64_t> Model::mtp_trace_state() {
  if (!isQwen4_ || !opt_.verifyDetail || !pos_)
    throw std::runtime_error("mtp_state requires Qwen4 --verify-detail and a prefix");
  std::map<std::string, uint64_t> result;
  std::vector<uint32_t> tmp;
  auto record = [&](const std::string &key, const vk::Buffer &buf, uint64_t off, uint64_t bytes) {
    if (off > buf.size || bytes > buf.size-off || bytes % 4)
      throw std::runtime_error("mtp_state invalid buffer range");
    if (!bytes) return;
    tmp.resize(bytes / 4);
    gpu_.download(buf, off, tmp.data(), bytes);
    result[key] = mtp_trace::fingerprint(tmp.data(), tmp.size());
  };
  const auto &c = config();
  const uint64_t matrix = uint64_t(c.linValueHeads)*128*128*4, ring = 3*8192*4;
  const uint64_t stride = uint64_t(opt_.capacity)*kv_row_bytes();
  uint32_t g = 0, a = 0;
  auto kv = [&](const std::string &prefix, uint32_t layer, uint32_t length) {
    const auto &bank = kv_bank(kvLayout_.bank(layer));
    const auto base = kvLayout_.offset(layer);
    for (uint32_t s = 0; s < 2*c.kvHeads; ++s) {
      const auto name = prefix + (s < c.kvHeads ? "k" : "v") + std::to_string(s % c.kvHeads);
      record(name, bank, base+s*stride, uint64_t(length)*kv_row_bytes());
    }
  };
  for (uint32_t i = 0; i < c.layers; ++i) {
    const auto layer = "L" + std::to_string(i) + ".";
    if (c.fullAttention[i]) kv(layer, a++, pos_);
    else {
      const uint64_t offset = g++ * (matrix+ring);
      record(layer+"state", state_, offset, matrix);
      record(layer+"ring", state_, offset+matrix, ring);
    }
  }
  const uint64_t hidden = uint64_t(c.hidden)*c.hcCount*4;
  if (pleTable_) {
    record("ple.ring", state_, pleRingOff_, 9*hidden);
    result["ple.tokens"] = mtp_trace::fingerprint(&pleTokenRing_[0], 2);
  }
  if (mtpEnabled_) {
    kv("draft.", mtpKvLayer_, pos_-1);
    record("draft.hidden", scratch_, off_.at("mtp_last_h"), hidden);
  }
  return result;
}

int serve_stdio(Model &m, bool traceMtp) {
  if (traceMtp && (!m.is_qwen4() || !m.checkpoint().is_exl3()))
    throw std::runtime_error("--mtp-trace requires Qwen4 EXL3");
  auto traceRow = [&](uint32_t pos, const std::vector<float> &v, size_t t, size_t count) {
    json row = mtp_trace::scores(v);
    row["input_pos"] = pos;
    if (!m.verify_detail().empty()) {
      row["stages"] = mtp_trace::stages(m.config(), m.verify_detail(), t, count);
      const q4::Detail d(m.config());
      const float *x = m.verify_detail().data() + t * d.stride;
      row["head_bits"] = m.checkpoint().weight("text.output_head").exl3Bits;
      row["a8"] = {x[d.a8], x[d.a8 + 1], x[d.a8 + 2]};
      row["pre_lora"] = mtp_trace::scores({x + d.head + m.config().hidden, m.config().vocab});
    }
    return row;
  };
  // Opt-in wall times for the local benchmark. Commit includes KV refresh and
  // state replay on partial acceptance, so report the two cases separately.
  const bool profile = std::getenv("ENGINE_MTP_PROFILE") != nullptr;
  using Clock = std::chrono::steady_clock;
  auto tick = [&] { return profile ? Clock::now() : Clock::time_point{}; };
  auto elapsedMs = [&](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(tick() - start).count();
  };
  std::string line;
  std::mt19937_64 rng(0x5eed);
  SampleParams sp;
  std::unordered_set<uint32_t> stop, seen;
  std::optional<uint32_t> pendingTok;
  TokenBytes tokenBytes;
  // Prompt-lookup drafting (ENGINE_PROMPT_LOOKUP = max n-gram length). `hist` mirrors the KV
  // positions; it is only trusted while its size equals m.position(). A wrong history costs
  // acceptance, never correctness: drafts are verified.
  PromptLookup hist;
  std::unordered_map<uint32_t, std::vector<uint32_t>> histSlots;
  if (const char *e = std::getenv("ENGINE_PROMPT_LOOKUP"); e && std::atoi(e) > 0) {
    const char *mn = std::getenv("ENGINE_PROMPT_LOOKUP_MIN");
    hist = PromptLookup(uint32_t(std::atoi(e)), mn && std::atoi(mn) > 0 ? uint32_t(std::atoi(mn)) : 2u);
  }
  const bool lookupOn = hist.enabled();
  std::optional<ToolGrammar> grammar;   // the request's tool-call grammar (begin), if any
  ToolGrammar::State gst;               // its state after the committed tokens
  // The grammar's mask for the next token after state `st`; null when it allows everything.
  auto allowAt = [&](const ToolGrammar::State &st) -> std::optional<Allow> {
    if (!grammar || !ToolGrammar::active(st))
      return std::nullopt;
    auto mask = grammar->mask(st);
    const bool narrow = mask.narrow();
    return Allow{std::move(mask), narrow};
  };
  auto ptr = [](const std::optional<Allow> &a) -> const Allow * { return a ? &*a : nullptr; };
  // The state after `tok` (a committed token: sampled under the mask, or forced).
  auto after = [&](ToolGrammar::State st, uint32_t tok) {
    if (grammar)
      grammar->force(st, tok);
    return st;
  };
  reply({{"ready", true}, {"vocab", m.config().vocab}, {"capacity", m.capacity()},
         {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()}, {"vision", m.vision_enabled()},
         {"kv_row_bytes", m.kv_row_bytes()}, {"kv_pos_bytes", m.kv_bytes_per_position()},
         {"caps", {{"force_token", true}, {"tool_grammar", true}}}});
  while (std::getline(std::cin, line)) {
    if (line.empty())
      continue;
    try {
      json r = json::parse(line);
      std::string op = r.value("op", "");
      if (profile && op == "mtp_profile") {
        reply({{"max_k", m.max_verify() - 1}, {"shortlist", m.mtp_shortlist().size()},
               {"confidence", spec_conf_thresholds()}});
      } else if (traceMtp && op == "mtp_state") {
        reply({{"pos", m.position()}, {"state", m.mtp_trace_state()}});
      } else if (traceMtp && op == "mtp_probe") {
        // Diagnostic worker only. No new draft, sampling or commit. The
        // caller restores the snapshot before taking any further steps.
        auto batch = r.at("batch").get<std::vector<uint32_t>>();
        if (!m.mtp_enabled() || pendingTok || !m.position() || r.at("pos") != m.position() ||
            batch.size() < 2 || batch.size() > m.max_verify() ||
            batch.size() > m.capacity()-m.position() ||
            std::any_of(batch.begin(), batch.end(), [&](auto id){ return id >= m.config().vocab; }))
          throw std::runtime_error("invalid mtp_probe batch or state");
        std::vector<std::vector<float>> rows;
        m.verify_forward(batch, rows);
        json values = json::array();
        for (size_t t = 0; t < rows.size(); ++t)
          values.push_back(traceRow(m.position()+t, rows[t], t, rows.size()));
        reply({{"pos", m.position()}, {"batch", batch}, {"rows", values}});
      } else if (op == "info") {
        reply({{"vocab", m.config().vocab}, {"capacity", m.capacity()},
               {"pos", m.position()}, {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()},
               {"vision", m.vision_enabled()}, {"caps", {{"force_token", true}, {"tool_grammar", true}}}});
      } else if (op == "reset") {
        m.reset();
        pendingTok.reset();
        hist.clear();
        reply({{"pos", m.position()}});
      } else if (op == "snapshot") {
        bool kv = r.value("kv", false);
        m.snapshot(r.value("slot", 0u), kv);
        if (lookupOn) {
          if (hist.size() == m.position())
            histSlots[r.value("slot", 0u)] = hist.history();
          else
            histSlots.erase(r.value("slot", 0u));
        }
        reply({{"ok", true}, {"pos", m.position()}, {"kv", kv}});
      } else if (op == "restore") {
        bool ok = m.restore(r.value("slot", 0u));
        pendingTok.reset();
        if (lookupOn && ok) {
          auto it = histSlots.find(r.value("slot", 0u));
          if (it != histSlots.end() && it->second.size() == m.position())
            hist.assign(it->second);
          else
            hist.clear();
        }
        reply({{"ok", ok}, {"pos", m.position()}});
      } else if (op == "save_snapshot") {
        bool ok = m.save_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "load_snapshot") {
        bool ok = m.load_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        histSlots.erase(r.value("slot", 0u));
        reply({{"ok", ok}});
      } else if (op == "free_snapshot") {
        m.free_snapshot(r.value("slot", 0u));
        histSlots.erase(r.value("slot", 0u));
        reply({{"ok", true}});
      } else if (op == "trim_kv") {
        uint32_t left = m.trim_kv(r.value("keep", 0u));
        reply({{"ok", true}, {"committed", left}, {"allocated_bytes", m.gpu_allocated()}});
      } else if (op == "mem_info") {
        const auto &gi = m.gpu_info();
        reply({{"allocated_bytes", m.gpu_allocated()},
               {"device_local_bytes", gi.deviceLocalBytes},
               {"device_local_budget", gi.deviceLocalBudget},
               {"host_bytes", gi.hostBytes},
               {"host_budget", gi.hostBudget},
               {"pos", m.position()}});
      } else if (op == "feed") {
        auto ids = r["ids"].get<std::vector<uint32_t>>();
        if (m.position() + ids.size() > m.capacity())
          throw std::runtime_error("context capacity exceeded");
        pendingTok.reset();
        auto t0 = std::chrono::steady_clock::now();
        auto lastEmit = t0;
        struct ProgressGuard {
          Model &m;
          ~ProgressGuard() { m.set_progress_cb({}); }
        } pg{m};
        m.set_progress_cb([&](uint32_t done, uint32_t total) {
          auto now = std::chrono::steady_clock::now();
          if (std::chrono::duration<double>(now - lastEmit).count() >= 0.5) {
            double elapsed = std::chrono::duration<double>(now - t0).count();
            reply({{"progress", true}, {"done", done}, {"total", total}, {"seconds", elapsed}});
            lastEmit = now;
          }
        });
        if (r.contains("images") && r["images"].is_array() && !r["images"].empty()) {
          if (!m.vision_enabled() || !m.vision())
            throw std::runtime_error("feed with images requires --mmproj");
          std::vector<ImageSpan> spans;
          const uint32_t factor = m.vision()->patch_size() * m.vision()->spatial_merge();
          for (const auto &im : r["images"]) {
            ImageSpan spn;
            spn.tokenOffset = im.at("offset").get<uint32_t>();
            uint32_t w = im.at("width").get<uint32_t>();
            uint32_t h = im.at("height").get<uint32_t>();
            std::vector<uint8_t> rgb = decode_b64(im.at("rgb_b64").get<std::string>());
            if (rgb.size() != size_t(w) * h * 3u)
              throw std::runtime_error("image rgb_b64 byte length mismatch");
            spn.nx = w / factor;
            spn.ny = h / factor;
            m.vision()->encode_rgb_u8(rgb.data(), w, h, spn.emb);
            spans.push_back(std::move(spn));
          }
          m.prefill_multimodal(ids, spans);
        } else {
          m.prefill(ids);
        }
        if (lookupOn)
          for (uint32_t t : ids)
            hist.append(t);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (auto tm = m.last_timing(); !tm.empty()) {
          std::fprintf(stderr, "feed %zu tokens @%u: %.1f ms wall\n", ids.size(),
                       m.position() - uint32_t(ids.size()), s * 1e3);
          for (auto &[k, v] : tm)
            std::fprintf(stderr, "   %-12s %8.2f ms\n", k.c_str(), v);
        }
        reply({{"pos", m.position()}, {"seconds", s}});
      } else if (op == "begin") {
        sp = SampleParams{};
        sp.temperature = r.value("temperature", 0.0f);
        sp.topK = r.value("top_k", 0u);
        sp.topP = r.value("top_p", 1.0f);
        sp.minP = r.value("min_p", 0.0f);
        sp.presence = r.value("presence_penalty", 0.0f);
        sp.repetition = r.value("repetition_penalty", 1.0f);
        if (!(sp.repetition > 0.0f))
          throw std::runtime_error("repetition_penalty must be > 0");
        if (r.contains("seed") && !r["seed"].is_null())
          rng.seed(r["seed"].get<uint64_t>());
        stop.clear();
        if (r.contains("stop"))
          for (auto &t : r["stop"])
            stop.insert(t.get<uint32_t>());
        seen.clear();
        pendingTok.reset();
        grammar.reset();
        if (r.contains("grammar") && !r["grammar"].is_null()) {
          grammar.emplace(tokenBytes, parse_grammar(r["grammar"]));
          gst = grammar->start();
        }
        reply({{"ok", true}});
      } else if (op == "token_table") {
        // A table this worker cannot take leaves the previous one in place; the server then goes on
        // without the tool-call grammar (the reply's "token table:" marks it as a request error).
        std::vector<std::string> bytes;
        std::vector<bool> special;
        try {
          auto b64 = r.at("bytes_b64").get<std::vector<std::string>>();
          if (b64.size() != m.config().vocab)
            throw std::runtime_error("size " + std::to_string(b64.size()) + " is not the vocabulary size " +
                                     std::to_string(m.config().vocab));
          bytes.reserve(b64.size());
          for (const auto &e : b64) {
            auto raw = decode_b64(e);
            bytes.emplace_back(raw.begin(), raw.end());
          }
          special.assign(bytes.size(), false);
          for (const auto &t : r.at("special")) {
            const auto id = t.get<uint32_t>();
            if (id >= special.size())
              throw std::runtime_error("special id " + std::to_string(id) + " out of range");
            special[id] = true;
          }
        } catch (const std::exception &e) {
          throw std::runtime_error(std::string("token table: ") + e.what());
        }
        grammar.reset();
        tokenBytes.set(std::move(bytes), std::move(special));
        reply({{"ok", true}, {"size", tokenBytes.size()}});
      } else if (op == "next") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next before any feed");
        // Optional forced token, fully validated before any state changes.
        std::optional<uint32_t> forced;
        if (r.contains("force_token")) {
          const auto &ft = r["force_token"];
          if (!ft.is_number_integer())
            throw std::runtime_error("force_token must be an integer");
          if (pendingTok)
            throw std::runtime_error("force_token not allowed with pending token");
          const uint64_t vocab = m.config().vocab;
          if (ft.is_number_unsigned()) {
            const uint64_t id = ft.get<uint64_t>();
            if (id >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          } else {
            const int64_t id = ft.get<int64_t>();
            if (id < 0 || uint64_t(id) >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          }
        }
        uint32_t tok;
        if (forced) {
          tok = *forced;
        } else if (pendingTok) {
          tok = *pendingTok;
          pendingTok.reset();
        } else {
          auto allow = allowAt(gst);
          tok = sample(logits, sp, rng, seen, ptr(allow));
        }
        seen.insert(tok);
        bool consumed = false;
        if (!stop.count(tok) && m.position() < m.capacity()) {
          m.step(tok);
          consumed = true;
          if (lookupOn)
            hist.append(tok);
          gst = after(gst, tok);
        }
        json result{{"tok", tok}, {"consumed", consumed}, {"pos", m.position()}};
        if (traceMtp && consumed)
          result["step"] = traceRow(m.position()-1, m.current_logits(), 0, 1);
        reply(result);
      } else if (op == "next_spec") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next_spec before any feed");
        uint32_t maxNew = r.value("max", 16u);
        if (maxNew == 0) {
          reply({{"toks", json::array()}, {"consumed", json::array()},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }
        const uint32_t startPos = m.position();
        json trace;
        if (traceMtp) {
          trace = {{"start", startPos}, {"max", maxNew}, {"before", mtp_trace::scores(logits)},
                   {"pending_in", pendingTok ? json(*pendingTok) : json(nullptr)}};
        }
        auto sendRound = [&](json &result, const char *path, uint32_t first) {
          if (traceMtp) {
            trace["path"] = path;
            trace["pending_out"] = pendingTok ? json(*pendingTok) : json(nullptr);
            trace["keep"] = m.position() - startPos;
            if (!trace.contains("batch")) {
              trace["batch"] = json::array({first});
              trace["rows"] = json::array();
              if (m.position() > startPos)
                trace["rows"].push_back(traceRow(startPos, m.current_logits(), 0, 1));
            }
            result["trace"] = std::move(trace);
          }
          reply(result);
        };
        uint32_t tok0;
        if (pendingTok) {
          tok0 = *pendingTok;
          pendingTok.reset();
        } else {
          auto allow = allowAt(gst);
          tok0 = sample(logits, sp, rng, seen, ptr(allow));
        }
        seen.insert(tok0);
        // Grammar state along the round: stAfter[i] follows batch[0..i].
        std::vector<ToolGrammar::State> stAfter{after(gst, tok0)};
        if (stop.count(tok0) || m.position() >= m.capacity()) {
          json result{{"toks", {tok0}}, {"consumed", {false}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}};
          sendRound(result, "stop", tok0);
          continue;
        }
        uint32_t remCap = m.capacity() - m.position();
        uint32_t K = 0;
        if (m.spec_k() > 0 && m.position() > 0 && maxNew > 1 && remCap > 1)
          K = std::min({m.spec_k(), m.max_verify() - 1, maxNew - 1, remCap - 1});
        // Lookup drafting needs no MTP head; it only needs a history that mirrors the KV.
        uint32_t lookK = 0;
        if (lookupOn && m.position() > 0 && hist.size() == m.position() && maxNew > 1 && remCap > 1)
          lookK = std::min({m.max_verify() - 1, maxNew - 1, remCap - 1});
        if (K == 0 && lookK == 0) {
          m.step(tok0);
          if (lookupOn)
            hist.append(tok0);
          gst = stAfter[0];
          json result{{"toks", {tok0}}, {"consumed", {true}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}};
          sendRound(result, "step", tok0);
          continue;
        }

        auto startDraft = tick();
        // Draft up to K tokens with MTP (lossless cumulative-confidence early-exit).
        std::vector<uint32_t> batch{tok0};
        batch.reserve(1 + K);
        std::vector<SparseDist> draftDists;
        draftDists.reserve(K);
        auto draftSeen = seen;
        uint32_t cur = tok0;
        const auto &sl = m.mtp_shortlist();
        const bool useShort = !sl.empty();
        std::span<const uint32_t> idMap = useShort ? std::span<const uint32_t>(sl)
                                                   : std::span<const uint32_t>{};
        const auto specConf = spec_conf_thresholds();
        const bool useConf = specConf[0] > 0.f || specConf[1] > 0.f || specConf[2] > 0.f;
        float cumConf = 1.0f;
        bool lookedUp = false;   // no MTP pass ran, so the commit must write the MTP KV row of tok0 too
        if (lookK > 0) {
          for (uint32_t dtok : hist.propose(tok0, lookK)) {
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            if (stop.count(dtok)) break;
          }
          lookedUp = batch.size() > 1;
        }
        if (lookedUp) {
        } else if (K == 0) {
        } else if (m.dspark_enabled()) {
          auto props = m.dspark_draft_block(tok0, K);
          for (uint32_t dtok : props) {
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;   // a draft the grammar refuses would be rejected anyway: stop drafting here
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            if (stop.count(dtok)) break;
          }
        } else if (sp.temperature <= 0.f && sp.presence == 0.f && sp.repetition == 1.0f) {
          for (uint32_t d = 0; d < K; ++d) {
            float peak = 1.0f;
            uint32_t dtok = m.mtp_draft_greedy(cur, m.position() - 1 + d, d > 0, useShort,
                                               useConf ? &peak : nullptr);
            if (useConf) {
              cumConf *= peak;
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr) break;
            }
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok)) break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0]) break;
          }
        } else {
          for (uint32_t d = 0; d < K; ++d) {
            auto dl = m.mtp_draft(cur, m.position() - 1 + d, d > 0, useShort);
            if (useConf) {
              cumConf *= draft_confidence(dl);
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr)
                break;
            }
            auto allowD = allowAt(stAfter.back());
            auto q = sample_dist(dl, idMap, sp, draftSeen, ptr(allowD));
            if (q.items.empty())
              break;   // nothing in the draft shortlist fits the grammar
            uint32_t dtok = draw_dist(q, rng);
            stAfter.push_back(after(stAfter.back(), dtok));
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok))
              break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0])
              break;
          }
        }
        const uint32_t drafted = uint32_t(batch.size() - 1);
        double draftMs = elapsedMs(startDraft);
        if (drafted == 0) {
          m.step(tok0);
          if (lookupOn)
            hist.append(tok0);
          gst = stAfter[0];
          json result{{"toks", {tok0}}, {"consumed", {true}},
                      {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}};
          if (profile) result["draft_ms"] = draftMs;
          sendRound(result, "empty-draft-step", tok0);
          continue;
        }

        // Verify all tokens in one GPU submission.
        std::vector<std::vector<float>> tlogits;
        auto startVerify = tick();
        m.verify_forward(batch, tlogits);
        double verifyMs = elapsedMs(startVerify), commitMs = 0;

        if (traceMtp) {
          trace["batch"] = batch;
          trace["rows"] = json::array();
          trace["decisions"] = json::array();
          for (size_t t = 0; t < tlogits.size(); ++t)
            trace["rows"].push_back(traceRow(startPos+t, tlogits[t], t, tlogits.size()));
        }

        std::vector<uint32_t> outToks{tok0};
        std::vector<bool> outConsumed{true};
        uint32_t keep = 1, accepted = 0;
        bool done = false;
        auto commit = [&] {
          auto start = tick();
          m.verify_commit(batch, keep, tlogits[keep - 1], !lookedUp);
          commitMs = elapsedMs(start);
        };

        for (uint32_t d = 0; d < drafted; ++d) {
          // The target distribution under the grammar at this point: a refused draft is rejected and the
          // correction is drawn from allowed tokens only, so the round stays lossless w.r.t. the masked model.
          auto allowV = allowAt(stAfter[d]);
          auto p = sample_dist(tlogits[d], {}, sp, seen, ptr(allowV));
          if (p.items.empty())
            p = sample_dist(tlogits[d], {}, sp, seen);
          uint32_t corr = 0;
          bool ok = verify_sample(batch[d + 1], draftDists[d], p, rng, corr);
          uint32_t emit = ok ? batch[d + 1] : corr;
          if (traceMtp)
            trace["decisions"].push_back({{"row", d}, {"kind", ok ? "accept" : "correction"}, {"id", emit}});
          seen.insert(emit);
          if (stop.count(emit)) {
            commit();
            outToks.push_back(emit);
            outConsumed.push_back(false);
            done = true;
            break;
          }
          if (ok) {
            ++accepted;
            ++keep;
            outToks.push_back(emit);
            outConsumed.push_back(true);
          } else {
            m.ple_prefetch_after_commit(batch, keep, emit);
            commit();
            pendingTok = emit;
            done = true;
            break;
          }
        }
        if (!done) {
          auto allowB = allowAt(stAfter[keep - 1]);
          uint32_t bonus = sample(tlogits[keep - 1], sp, rng, seen, ptr(allowB)); // before the commit (no rng use there)
          if (traceMtp)
            trace["decisions"].push_back({{"row", keep-1}, {"kind", "bonus"}, {"id", bonus}});
          m.ple_prefetch_after_commit(batch, keep, bonus);
          commit();
          seen.insert(bonus);
          if (stop.count(bonus) && outToks.size() < maxNew) {
            outToks.push_back(bonus);
            outConsumed.push_back(false);
          } else {
            pendingTok = bonus;
          }
        }
        gst = stAfter[keep - 1];   // the committed tokens: tok0 and the accepted drafts
        if (lookupOn)
          for (uint32_t i = 0; i < keep; ++i)
            hist.append(batch[i]);
        json result{{"toks", outToks}, {"consumed", outConsumed},
                    {"pos", m.position()}, {"drafted", drafted}, {"accepted", accepted},
                    {"lookup", lookedUp ? 1 : 0}};
        if (profile) {
          result["draft_ms"] = draftMs;
          result["verify_ms"] = verifyMs;
          if (keep < batch.size()) result["rollback_gpu_ms"] = m.rollback_gpu_ms();
          result[keep < batch.size() ? "rollback_commit_ms" : "full_commit_ms"] = commitMs;
        }
        if (traceMtp) trace["discarded"] = batch.size() - keep;
        sendRound(result, keep < batch.size() ? "partial" : "full", tok0);
      } else {
        reply({{"error", "unknown op " + op}});
      }
    } catch (const std::exception &e) {
      hist.clear();   // a failed op may have moved the KV position
      reply({{"error", e.what()}});
    }
  }
  return 0;
}

} // namespace eng
