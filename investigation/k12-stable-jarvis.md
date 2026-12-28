# 자비스용 K12 통합판 실기 검증

[병합 기록](../docs/k12-stable.md)의 두 부모를 먼저 확인한다. 기존 운영판의 실기 결과는 대조 자료로 보존한다. 아래는 **별도 유휴 K12**에서 새 트리만 검사하는 절차다. 운영 서비스·모델·유닛을 바꾸거나 패치를 재적용하지 않는다.

## 준비

Radeon 780M RADV, DDR5-5600 32GB 듀얼채널, Qwen4-35B-A3B EXL3 4.17bpw_h5_ng8, 49152, Q8 KV, SQ5, chunk 1024, K=3, 65536을 사용한다. 실제 한국어 LoRA는 bfa94b4 배율 1이다. 대조군과 ko3 재현에서는 아래 지정 조건을 사용한다. 원래 7건의 템플릿 적용 후 prefill ID와 90개짜리 ko2를 포함한 JSON 경로를 K12_CASES로, 전달받은 PR head SHA를 REV로 미리 지정한다.

기존 보호기·메모리 감시·독립 타이머가 유지되는 격리 환경에서 한 번에 한 모델만 실행한다. 가용 메모리 3.5 GiB 이하, 보호기 중단, 시간 초과 또는 첫 실패 시 실험만 중단하고 로그를 보존한다. 아래 사전 점검과 timeout은 상시 감시를 대신하지 않는다. 같은 Bash 세션에서 실행한다.

```bash
set -euo pipefail
cd /home/jino/.openclaw/workspace/shifter-780m
test -s "${K12_CASES:?original prefill JSON required}"
export K12_CASES="$(realpath "$K12_CASES")" K12_TOKENS=96
git fetch origin refs/heads/integration/k12-stable
test "$(git rev-parse FETCH_HEAD)" = "${REV:?PR head SHA required}"
test "$(git rev-parse FETCH_HEAD^1)" = 2f84cd0de606aa8d5fbd858106ad6e419dc666eb
test "$(git rev-parse FETCH_HEAD^2)" = a6a07b593ff3a9939e70de780a915f53940df36c
W=$(dirname "$PWD")
tree="$W/shifter-stable-${REV:0:12}"
git worktree add --detach "$tree" FETCH_HEAD
cd "$tree"
uv sync --frozen
make -j2 all build/k12_head build/k12_parity build/k12_shared_sq build/lora_test
make test-device test-grammar test-sampler test-kv-layout test-gdn-split test-fa-slice test-k12-ko3 test-k12-head
c++ -std=c++20 -O2 -Isrc tests/qwen4_qsa_window.cpp build/vk.o -lvulkan -o build/qsa_check
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
unset ENGINE_KV_Q4 QWEN4_QSA_WINDOW ENGINE_PROMPT_LOOKUP ENGINE_PROMPT_LOOKUP_MIN
unset ENGINE_SPEC_CONF ENGINE_MTP_PROFILE ENGINE_MTP_VOCAB_FILE ENGINE_K12_PIN_TOKENS
unset ENGINE_LAZY_STAGING ENGINE_Q4_DIRECT_EMBED EXL3_MOE_RES ENGINE_PLE_TRACE
unset ENGINE_NO_GDN_SPLIT ENGINE_GDN_SPL ENGINE_NO_PLE_EARLY ENGINE_NO_HC_SPLIT
export ENGINE_KV_Q8=1 ENGINE_DENSE_SQ=5
export MODEL_DIR="$W/shifter-780m/models/qwen4-exl3-4.17bpw"
export ENGRAM_PATH="$W/shifter-780m/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export LORA_DIR="$W/shifter-780m-lora-cc0c901/adapter-ko-bfa94b4"
export QWEN4_TEST_MODEL="$MODEL_DIR" QWEN4_ENGRAM="$ENGRAM_PATH" QWEN4_LORA="$LORA_DIR"
run=$(mktemp -d "$PWD/build/stable.XXXXXX")
echo "$run"
git rev-list --parents -1 HEAD > "$run/revision"
sha256sum build/engine build/spv/*.spv vocab/qwen4_mtp_ko.txt "$K12_CASES" > "$run/hashes"
run_k12() {
  if pgrep -x engine >/dev/null || pgrep -f '(^|/| )serve[.]py( |$)' >/dev/null; then return 1; fi
  if systemctl --user is-active --quiet qwen4-local-chat.service; then return 1; fi
  systemctl --user is-active --quiet qwen4-chat-guard.service || return 1
  systemctl --user is-active --quiet qwen4-memory-telemetry.service || return 1
  awk '/^MemAvailable:/{ok=($2>3670016)} END{exit !ok}' /proc/meminfo || return 1
  flock -n "$XDG_RUNTIME_DIR/shifter-ko2-diagnostic.lock" "$@"
}
```

## GPU 커널과 고정 입력

```bash
run_k12 make test-k12-head-vulkan test-k12-parity test-fa-slice-gpu 2>&1 | tee "$run/kernels.log"
grep -E '^Device .*780M' "$run/kernels.log"
test "$(grep -cE '^head=[345]bpw T=[2345] A8=equal mismatches=0 max_abs=0$' "$run/kernels.log")" -eq 12
run_k12 build/qsa_check build/spv 2>&1 | tee "$run/qsa.log"
for mode in none zero one; do
  run_k12 timeout -k 15s 8m bash investigation/reproduce.sh "$mode" 5 \
    > "$run/$mode.out" 2> "$run/$mode.err"
  grep -F 'Q8 rows (272 B' "$run/$mode.err"
  grep -F 'rotated SQ5' "$run/$mode.err"
  .venv/bin/python -m tools.k12.pos94 "$run/$mode.out" "$run/$mode.err"
done
D="$run/ko3"
run_k12 timeout -k 15s 8m .venv/bin/python -m tools.k12.ko3 --head-widths \
  --model "$MODEL_DIR" --engram "$ENGRAM_PATH" --out "$D" 2>&1 | tee "$run/ko3.log"
for f in "$D"/k{0,3}.log; do
  grep -F 'head=5bpw' "$f"
  grep -F 'Q8 rows (272 B' "$f"
  grep -F 'rotated SQ5' "$f"
done
jq -e '.generated_75.k0 == 171280 and .generated_75.k3 == 171280 and
  ([.rows[] | select(.committed and .input_pos == 154)] | length == 1) and
  all(.rows[]; .history_vs_clean.logits_equal_hash and
      (.clean_vs_step == null or .clean_vs_step.logits_equal_hash))' "$D/report.json"
jq -e '.passed and (.checks | length == 14) and all(.checks[]; .ok)' "$D/head.json"
```

- 12개 헤드 조합에서 비트 차이가 0이어야 한다. BF16·GDN·Q8의 위치 90·126과 폭 2~5, FA 분할, 두 QSA 선택기의 CPU 대조도 통과해야 한다.
- [ko2 판정 기준](pos94-jarvis.md)에 따라 LoRA 없음·0·1 각각 위치 90과 94의 순차 기준 ID 148726과 75654, 모든 행 argmax·경로·롤백과 기존 KL 검사를 유지한다.
- [ko3 관측값과 판독법](ko3-head-jarvis.md)에 따라 LoRA 없이 실제 K=0과 K=3에서 첫 74개 일치, 75번째 171280을 요구한다. 고정 B=153, T=4 입력은 [86576, 13, 271, 550]이다. T=5는 경계 검사다. 위치 154에서 171280과 180063의 마진은 양수여야 한다. A8, LoRA 직전, 최종 지문과 최초 차이 탭을 보고한다.

## 전체 회귀와 KV 복원

```bash
run_k12 env K12_OUT="$run/replay" bash tools/k12/validate.sh verify 2>&1 | tee "$run/verify.log"
run_k12 env K12_OUT="$run/regression" bash tools/k12/validate.sh check 2>&1 | tee "$run/check.log"
run_k12 .venv/bin/python tests/qwen_kv_snapshot.py build/engine \
  --model "$MODEL_DIR" --engram "$ENGRAM_PATH" --lora "$LORA_DIR" --lora-scale 1 \
  --capacity 49152 --chunk 1024 --spec-k 3 --mtp-vocab 65536 2>&1 | tee "$run/snapshot.log"
```

1. verify는 SQ4·SQ5 공유 전문가 커널과 원본 입력을 검사한다. LoRA 3조건, K=0 및 K=3 기본·한국어 사전에서 replay.jsonl의 divergence와 zero_vs_off가 모두 null, unverified가 모두 false여야 한다. ko2 생성 꼬리 폭별 검사도 통과해야 한다.
2. check는 샘플러, 문법, UMA, LoRA Vulkan과 Python 회귀를 실행한다. 실제 어댑터와 본체를 쓰는 test_target_and_verify가 건너뛰어지지 않았는지 확인한다. 기본·직접 읽기·지연 staging의 ID와 로짓 파일은 바이트 단위로 같아야 한다.
3. snapshot은 12,291개 입력 후 trim과 메모리·디스크 복원을 대조한다. 스냅샷 해시와 토큰·초안 수·채택 수·위치가 일치해야 한다. 이 프로브만 신뢰도 중단을 꺼 검증 배치를 유도한다. 48K에서 실제 bank 분할 여부는 장치 한도에 따른다. 분할 로그가 없으면 다중 bank 실기 통과로 기록하지 않는다.
4. 별도 시간 창에서만 Adaptive MTP 비교가 필요하면 `run_k12 env K12_OUT="$run/confidence" bash tools/k12/validate.sh confidence`를 실행한다. greedy 불일치가 있으면 정책을 채택하지 않는다. 결과가 달라지면 제출 단위 4와 기존 2를 같은 입력에서 분리해 확인한다. 운영 설정은 변경하지 않는다.

장치와 RADV 버전, revision, hashes, 각 명령의 종료 상태, 최초 불일치 행과 로그를 반환한다. 실패·누락을 통과로 처리하지 않는다. 이 절차에는 master 병합이나 배포가 포함되지 않는다.
