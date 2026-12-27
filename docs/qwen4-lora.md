# Qwen4 EXL3 rank-1 output adapter

Use a local PEFT directory with the original Qwen4-35B-A3B EXL3 checkpoint.
The example targets the [Korean langfix adapter](https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix).
Review its license and pin the revision when comparing runs.

```sh
make -j4
uv sync --frozen
git clone https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix models/ko-langfix
git -C models/ko-langfix checkout bfa94b4a16e3d5639913ce2935b73ab014f01af7
export QWEN4_LORA="$PWD/models/ko-langfix/adapter"
export QWEN4_TEST_MODEL="$PWD/models/qwen4-exl3-4.17bpw"
export QWEN4_ENGRAM="$PWD/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export ENGINE_KV_Q8=1 ENGINE_DENSE_SQ=5

build/engine --model "$QWEN4_TEST_MODEL" --engram "$QWEN4_ENGRAM" \
  --capacity 49152 --spec-k 3 --mtp-vocab 65536 --ids 760,6511,314 --gen 32 \
  --lora "$QWEN4_LORA" --lora-scale 1

.venv/bin/python serve.py --model "$QWEN4_TEST_MODEL" --engram "$QWEN4_ENGRAM" \
  --host 127.0.0.1 --port 8000 --capacity 49152 --spec-k 3 --mtp-vocab 65536 \
  --lora "$QWEN4_LORA" --lora-scale 1
```

Adjust paths for your [EXL3 and PLE setup](qwen4.md). Use one process at a time.
The server selects one adapter at startup. A finite multiplier defaults to 1.
Zero validates the adapter and skips all LoRA GPU work. Omitting both options
also skips file checks and preserves the original cache identity.

## Format and computation

* `adapter_config.json` must declare plain PEFT LORA for `Qwen/Qwen4-35B-A3B`,
  rank 1, positive finite alpha, no bias, and only `lm_head`.
* `adapter_model.safetensors` contains exactly
  `base_model.model.lm_head.lora_A.weight` [1, 2048] and
  `base_model.model.lm_head.lora_B.weight` [248320, 1] in BF16, F16 or F32
  with matching types. Both storage orders work.
* The engine checks EXL3 text geometry, BPE ID coverage and Qwen4 special IDs.
  When present, the adapter's tokenizer.json must also match the model's
  BPE model and added tokens. The linked adapter carries no tokenizer.
  Use the original tokenizer because structural checks alone cannot detect
  all permutations of ordinary tokens.
* Two Vulkan passes compute `W(h) + scale * (alpha / r) * B * (A h)`.
  They use the FP32 HC output before head quantization and update target
  logits for decode, prefill, logprobs and each MTP verification row.
  The draft head and EXL3 files stay unchanged. SQ5 is the existing runtime
  option for dense projections and is independent of the adapter.
* The server fingerprints both complete PEFT files and the scale, including
  zero. Persistent prefixes are isolated by this fingerprint. Restart after
  changing files. A worker restart rejects an unexpected checksum change.

## Radeon 780M validation and rollback

On a test machine with 32 GB dual-channel DDR5-5600, Mesa RADV and the
4.17bpw_h5_ng8 model, set the exports above and stop any competing inference
process. Run from the checkout.

```sh
make test-grammar test-lora-vulkan
make test-lora
.venv/bin/python -m unittest discover -s tests
```

The standalone shader test checks all logits against a CPU reference,
including padded strides and zero scale. With QWEN4_TEST_MODEL and QWEN4_LORA
set, the hardware test reloads the model for each case. It compares decode and
prefill outputs byte-for-byte at zero scale, checks active logits and perplexity,
and checks batched verification and rollback against sequential decoding.
Check that the hardware test ran and inspect per-row KL output. Without the
two variables the hardware test is skipped.

For an API check start the server above, then in another shell run

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"서울의 봄을 두 문장으로 설명해 주세요."}],"temperature":0,"max_tokens":128}'
```

Check the startup log for Q8 KV, SQ5 and K=3. Compare Korean output, cache
hits on repeated long prompts, peak memory, MTP acceptance and throughput
under identical conditions with and without the adapter. Exercise a prompt
near 48K with room for generation. The configured capacity alone does not
exercise long-context memory pressure.

To roll back, stop the test server and restart the same command without
both LoRA flags. Original prefix caches remain usable. No model conversion,
file restoration or cache deletion is needed.

## Recorded K12 Radeon 780M validation (2026-12-27)

Reported by the K12 operator for implementation commit
[`cc0c9012f645ee3d9a46eb6f836b8f43d5a69878`](https://github.com/Easyno/shifter-780m/commit/cc0c9012f645ee3d9a46eb6f836b8f43d5a69878),
based on `39d364651808908d2157614e93500992a6b6e28f`, with the pinned
Korean adapter above. These results apply to that implementation, not
automatically to a later merge with upstream changes.

- K12: Radeon 780M (Mesa RADV PHOENIX), 32 GB dual-channel DDR5-5600,
  Qwen4-35B-A3B EXL3 4.17 bpw, Q8 KV, SQ5, MTP K=3,
  capacity 49,152 tokens and chunk size 1024.
- The actual model tokenizer and adapter passed the C++ loader check at
  scales 0 and 1. The standalone Radeon shader test matched the CPU
  reference for 1, 4 and 8 rows, including byte-identical zero-scale output.
- Full-model inference completed both without the adapter and at scale 0.
  Scale 1 subsequently loaded twice in approximately 42 seconds and
  completed the short and long-context requests.

| Measured metric | Stock | Scale 1 |
| --- | ---: | ---: |
| Short-request prefill (tokens/s) | 213.26 | 211.23 |
| Short-request generation (tokens/s) | 26.82 | 28.50 |
| MTP acceptance | 39.18% | 41.70% |
| Korean answers with unintended Han characters | 1/3 | 0/3 |
| Near-capacity request time to first token (s) | 55.98 | 55.66 |

At scale 1, the 47,566-token input returned the requested Korean
verification phrase. Tool names and arguments were correct in 2/2 cases.
Initialization reached host memory PSI full avg10 of 4.68% during the
successful trial; the test continued after stabilization. No OOM or GPU
errors were observed. These are operator-reported measurements using
previously collected stock results, not a new paired benchmark or a
statistically established speedup or language-quality improvement.
The small sample does not establish a general absence of language leakage,
and a factual word-choice error was observed after deployment. Dedicated
full-model logprob/perplexity, cache isolation and batched-versus-sequential
verification/rollback results were not included in this operator report.

Scale 1 was subsequently deployed on K12 using the previously validated
binary, with the existing context, KV, SQ, MTP, chunk and API settings.
The operator confirmed API and OpenClaw responses, Korean generation,
tool calls (2/2), memory guard and telemetry operation, and preservation of
the stock binary and service configuration for rollback. The original
model weights were not modified.

For future upgrades, keep the tested commit or binary as a rollback
baseline, integrate upstream changes on a separate branch, and rerun the
relevant tests before deploying. At the time of documenting this report,
the fork's `master` included 47 additional commits beyond the tested base;
merging the PR into that branch does not validate the combined source on K12.
