# K12 ko3 출력층 원인 분석과 자비스 실기 검증

기준 커밋은 `18107013fe211683c769edca127cf83abe4b5308`이다. 아래 실기 수치는 수정 전 기록이다. 수정 후 Radeon 780M에서 토큰 역전이 사라지는지와 성능 영향은 아직 확인하지 않았다.

## 위치 153에서 갈라진 연산

81개 프롬프트 뒤 생성 75번째 토큰의 절대 위치는 155다. 이를 예측한 입력은 B=153의 `[86576, 13, 271, 550]` 중 행 1(0부터 시작), 위치 154의 13이다. 실제 이력과 깨끗한 상태에서 같은 배치를 넣었을 때 4행 모두 로짓 지문이 같았다. 깨끗한 배치와 한 행씩 처리한 대조군의 첫 관측 차이는 `head.pre_lora`였다. 이 재현에는 이전 롤백 이력이 필요하지 않았다.

| 수정 전 780M | 171280 | 180063 | 앞 토큰 로짓 − 뒤 토큰 로짓 |
|---|---:|---:|---:|
| 순차 | 15.508534 | 15.493197 | +0.015337 |
| T=4 행 1 | 15.518095 | 15.537435 | −0.019340 |

두 로짓의 증가량이 각각 0.009561과 0.044238로 달라 마진이 0.034677 감소했다. 기존 계측에서는 HC 혼합 입력과 LoRA 직전 사이에 A8 양자화와 출력 GEMV가 모두 있었다. 이번 상세 계측에서 그 사이를 세 구간으로 나눴다.

| 항목 | 순차 T=1 | 검증 T=2~5 |
|---|---|---|
| 가중치 | `text.output_head`의 원본 EXL3 `lm_head.trellis`, FP16 `suh/svh` | 같은 주소와 비트 수 |
| HC 혼합 후 | FP32 2048개, scratch의 cur | 행당 FP32 2048개, batch의 cur |
| A8 | `exl3_q2048_r1` 한 그룹, a8 | 같은 셰이더 T개 그룹, recd |
| GEMV | `exl3_gemv` N_WAVES=1 | `exl3_gemv_b` FIXED_T=1, T≤4는 N_WAVES=2, T=5는 4 |
| 출력 | FP32 248320개 | 행 간격 248320개, 993280바이트 |
| 정수 부분합 → FP32 | K 타일 번호를 4로 나눈 나머지별로 누산 | 기존 2개 또는 1개 부분합을 논리적 4개로 변경 |

- [로더](../src/exl3_loader.cpp)의 `native_exl3_bits`가 [K/16, N/16, 16×bpw]에서 비트 수를 읽는다. 4.17bpw_h5_ng8의 헤드는 5bpw로 예상하며 SQ5 설정은 이 가중치를 재양자화하지 않는다. 실제 파일은 실기 로그와 `head_bits`로 확인한다.
- [qwen4_head](../src/qwen4.cpp)는 두 경우 모두 [같은 양자화](../src/shaders/exl3_quant.comp)를 사용한다. suh를 곱하고 H128 적용 후 q1=max(amax, 1e-12)/127, q2=q1/254로 주 코드와 잔차를 각각 반올림해 −127~127로 제한한다. 4608바이트마다 오프셋 0/4/8/12에 q1, q2, 복원값 합, 0이 있고 16부터 주 코드 2048바이트, 2064부터 잔차 2048바이트다. 뒤 496바이트는 실기 지문에서 제외한다.
- [순차 GEMV](../src/shaders/exl3_gemv.comp)는 각 16비트 창의 mul1 해시 바이트 합 S에 대해 같은 활성값 x를 네 번 복제해 (S−512)x를 INT32로 누산한다. 기존 [배치 GEMV](../src/shaders/exl3_gemv_b.comp)는 4×(⌊(S+3)/4⌋−128)x와 평균 편향 보정을 썼다. 서로 다른 S가 같은 정수로 축소되어 평균 보정으로 원래 값을 복원할 수 없다.
- 고정 폭 헤드에서만 h=⌊S/4⌋−128, l=S mod 4를 각각 네 개씩 패킹해 두 signed dot으로 4h+l=S−512를 복원한다. A1과 A2에 모두 적용한다. 각 논리적 부분합은 최대 512×512×127로 INT32 범위 안이다. 순차와 같은 `K_INV × (q1 × acc1 + q2 × acc2)`를 구하고 `(1536 × K_INV + K_BIAS) × sumTot`에서 시작해 부분합 0~3을 더한 뒤 H128과 svh를 적용한다.
- 한 번의 배치 디스패치, 폭별 타일 로드, T행 가중치 공유와 packed dot을 유지했다. 동적 MoE와 prefill, ko2 투영·공유 전문가, LoRA, MTP 채택·롤백은 그대로다. 기존 근사 경로보다 dot과 공유 메모리 사용량이 늘어 이전 성능 수치는 다시 측정해야 한다. 상세 복사와 지문은 선택형이다.

## 클라우드에서 확인한 범위

CPU에서 65,536개 창 중 기존 정수 계수가 다른 경우는 49,151개였다. 새 분해는 모든 창과 signed A8 범위에서 일치했다. 합성 입력은 K=2048, N=256, 실제 출력 행 간격을 쓰며 서로 다른 행, 0행, 큰 값, 반복 행을 포함한다. 단일 양자화와 배치 양자화의 레코드를 비교한 후 두 GEMV에는 같은 버퍼를 전달한다.

아래는 Mesa llvmpipe의 16레인 두 그룹을 공유 메모리로 묶어 Wave32 동작을 모사한 임시 셰이더 실험이다. A8은 모두 같았다. 표는 5bpw의 비트 불일치 원소 수다. 실기용 셰이더와 테스트에는 모사 코드를 포함하지 않았다.

| 실험 | T=2 | T=3 | T=4 | T=5 |
|---|---:|---:|---:|---:|
| 기존 | 512 | 512 | 768 | 1024 |
| 정수 계수와 편향만 복원 | 347 | 347 | 512 | 723 |
| FP32 부분합 순서까지 일치 | 0 | 0 | 0 | 0 |

T=4의 최대 절댓값 차이는 각각 1.22029877, 0.0000305175781, 0이었다. 최종 3·4bpw도 네 폭 모두 0이었다. 합성값의 크기로 실제 마진 변화를 추정하지 않는다. 엔진과 Vulkan 1.3 셰이더 빌드, `test-k12-head`, `test-k12-ko3`를 확인했다. Python 전체 195개 중 189개 통과, 6개 건너뜀. 원본 모델과 Radeon이 없는 환경이다.

## 자비스 실행 순서

기존 [ko3 절차](ko3-jarvis.md)와 [ko2 보호 조건](pos94-jarvis.md)을 유지한다. 유휴 K12에서 격리 실행하고 기존 보호기·메모리 감시·독립 복구 타이머를 유지한다. 가용 메모리가 3.5 GiB 이하이거나 보호기가 중지되면 시험을 중단한다. 운영 서비스 중지, 동시 모델 적재, 모델 변경, 운영 배포와 병합은 하지 않는다. 아래 블록은 같은 Bash 세션에서 실행한다.

### 1. 새 트리와 합성 회귀

`REV`에 전달받은 GitHub 커밋 SHA를 설정한다. 기존 패치를 재적용하지 않는다.

```bash
set -euo pipefail
cd /home/jino/.openclaw/workspace/shifter-780m
git fetch origin refs/heads/fix/k12-mtp-ko3-head
test "$(git rev-parse FETCH_HEAD)" = "${REV:?Set REV to the supplied commit SHA}"
test "$(git rev-parse FETCH_HEAD^)" = 18107013fe211683c769edca127cf83abe4b5308
W=$(dirname "$PWD")
tree="$W/shifter-ko3-head-${REV:0:12}"
git worktree add --detach "$tree" FETCH_HEAD
cd "$tree"
uv sync --frozen
make -j2 build/engine build/spv/.stamp build/k12_head
make test-k12-head test-k12-ko3
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
unset ENGINE_NO_GDN_SPLIT ENGINE_GDN_SPL ENGINE_NO_PLE_EARLY ENGINE_NO_HC_SPLIT
unset ENGINE_MTP_VOCAB_FILE ENGINE_LAZY_STAGING ENGINE_Q4_DIRECT_EMBED ENGINE_K12_PIN_TOKENS
unset EXL3_MOE_RES
run=$(mktemp -d "$PWD/build/ko3-head.XXXXXX")
echo "$run"
git rev-parse HEAD > "$run/revision"
sha256sum build/engine build/spv/*.spv > "$run/hashes"
idle_k12() {
  if pgrep -x engine >/dev/null || pgrep -f '(^|/| )serve[.]py( |$)' >/dev/null; then return 1; fi
  if systemctl --user is-active --quiet qwen4-local-chat.service; then return 1; fi
  systemctl --user is-active --quiet qwen4-chat-guard.service || return 1
  systemctl --user is-active --quiet qwen4-memory-telemetry.service || return 1
  awk '/^MemAvailable:/{ok=($2>3670016)} END{exit !ok}' /proc/meminfo
}
run_k12() {
  idle_k12 || return 1
  flock -n "$XDG_RUNTIME_DIR/shifter-ko2-diagnostic.lock" "$@"
}
run_k12 make test-k12-head-vulkan 2>&1 | tee "$run/head-vulkan.log"
grep -E '^Device .*780M' "$run/head-vulkan.log"
test "$(grep -cE '^head=[345]bpw T=[2345] A8=equal mismatches=0 max_abs=0$' "$run/head-vulkan.log")" -eq 12
```

장치와 12개 조합을 모두 확인한다. 비트 불일치, 비유한 출력, 범위 밖 쓰기, 레코드 차이가 하나라도 있으면 모델 적재 전 중단한다. 합성 시험 실패 시 해당 bpw, 폭, 드라이버 버전과 원본 로그를 남긴다.

### 2. ko3 실제 생성과 고정 입력

```bash
export MODEL_DIR="$W/shifter-780m/models/qwen4-exl3-4.17bpw"
export ENGRAM_PATH="$W/shifter-780m/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export LORA_DIR="$W/shifter-780m-lora-cc0c901/adapter-ko-bfa94b4"
export QWEN4_TEST_MODEL="$MODEL_DIR" QWEN4_ENGRAM="$ENGRAM_PATH" QWEN4_LORA="$LORA_DIR"
D="$run/ko3"
run_k12 timeout -k 15s 8m .venv/bin/python -m tools.k12.ko3 --head-widths \
  --model "$MODEL_DIR" --engram "$ENGRAM_PATH" --out "$D" 2>&1 | tee "$run/ko3.log"
for f in "$D"/k{0,3}.log; do
  grep -F 'head=5bpw' "$f"
  grep -F 'Q8 rows (272 B' "$f"
  grep -F 'rotated SQ5' "$f"
done
jq '{generated_75,start,batch,keep,path,first_tap_change,first_target_state_change}' "$D/report.json"
jq -e '.generated_75.k0 == 171280 and .generated_75.k3 == 171280 and
  ([.rows[] | select(.committed and .input_pos == 154)] | length == 1) and
  all(.rows[]; .history_vs_clean.logits_equal_hash and
      (.clean_vs_step == null or .clean_vs_step.logits_equal_hash))' "$D/report.json"
jq -e '.passed and (.checks | length == 14) and all(.checks[]; .ok)' "$D/head.json"
jq '[.steps[1], .batches["4"][1]] | map({input_pos,head_bits,a8,pre_lora,top,margin,
    head:[.stages[] | select(.[0] | startswith("head."))]})' "$D/head.json"
```

- ko3 재현 조건은 LoRA 없음, 49152, chunk 1024, SQ5, Q8 KV, 기본 65536, greedy, seed 771, K=0과 K=3이다. `--head-widths`가 상세 계측을 켠다. 먼저 실제 `next_spec`을 기록한다. 첫 74개 출력이 fixture와 같고 두 생성 모두 75번째가 171280이어야 한다. 실제 결정은 `report.json`과 `k3.jsonl`에서 확인한다. 새 배치 구성이 바뀌어도 과거 초안을 강제하지 않는다.
- 이어 같은 K=3 워커에서 깨끗한 81개 prefill과 위치 152까지의 순차 접두를 다시 만든다. 위치 153의 같은 KV 스냅샷에서 폭별 검증 후 매번 복원한다. T=2·3은 관측 배치의 접두, T=4는 실측 4개, T=5는 뒤에 13을 붙인 경계 시험이다. K=3 실제 생성 최대 폭은 4다. 고정 ID는 비교용 입력으로만 사용한다.
- 14개 행 모두 첫 관측 탭 차이가 없어야 한다. `a8`은 q1, q2, sumTot이다. `head.input` → `head.a8.header/primary/residual` → `head.pre_lora` → 최종 로짓 지문 순으로 보고, 행 1에서 top=171280과 양의 마진을 요구한다. 64비트 지문은 위치를 좁히는 도구다. 합성 시험은 모든 출력 원소를 직접 비교한다.
- 실패하면 `head.json`의 `checks[] | select(.ok == false)`, `report.json`, 원본 로그와 해시를 보관한다. 입력부터 다르면 이전 레이어, A8부터 다르면 양자화와 행 주소, 동일 A8에서 pre_lora부터 다르면 헤드와 컴파일러의 FP32 연산, 실제 이력에서만 다르면 커밋 경계와 pending을 조사한다. 이전 바이너리의 capture.json을 새 결과와 섞지 않는다.

### 3. 기존 ko2 및 전체 회귀

```bash
for mode in none zero one; do
  run_k12 timeout -k 15s 8m bash investigation/reproduce.sh "$mode" 5 \
    > "$run/$mode.out" 2> "$run/$mode.err"
  .venv/bin/python -m tools.k12.pos94 "$run/$mode.out" "$run/$mode.err"
done
export K12_CASES="${K12_CASES:?Set K12_CASES to original prefill IDs JSON}" K12_TOKENS=96
run_k12 env K12_OUT="$run/replay" bash tools/k12/validate.sh verify
run_k12 env K12_OUT="$run/regression" bash tools/k12/validate.sh check
```

전체 회귀는 기존 7건과 ko2를 포함한 입력 파일 및 충분한 시험 시간이 확보된 경우 진행한다. 세 LoRA 조건에서 ko2 위치 90·94, 폭별 argmax, 미래 토큰 대조와 부분 롤백을 통과해야 한다. 원래 검사기의 KL 및 정확성 기준을 유지한다. 전 건 divergence와 zero_vs_off가 null이고 unverified=false인지 확인한다. 한 단계라도 실패하거나 누락되면 전체 통과로 보고하지 않는다. 결과 디렉터리, 장치와 RADV 버전, 최초 실패 행을 전달한다.
