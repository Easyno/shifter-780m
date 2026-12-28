# 자비스용 K12 실기 판정

목표는 GMKtec K12, Radeon 780M RADV, 32GB 듀얼채널 DDR5-5600, Qwen4-35B-A3B EXL3 4.17bpw, 49152, Q8 KV, chunk 1024, SQ5, K=3, 기본 65536, 한국어 bfa94b4 배율 1이다. 실기 확인 전 후보 상태다. 48K는 이 시험의 용량이며 ko2의 접두는 정확히 90개다.

## 1. 새 트리만 사용

원본 Git 저장소에서 시작한다. PKG는 결과 ZIP을 푼 절대 경로다. 전체 패치 하나만 적용한다. 번들과 series는 보관·원인 분리용이다. 인계의 기존 두 패치는 이미 반영돼 있다.

```bash
set -euo pipefail
PKG=/absolute/path/k12-result
base=4de6aa49c620b1a239fed4130f72a6e92aa63a35
root=$(git rev-parse --show-toplevel)
W=$(dirname "$root")
git worktree add -b fix/k12-sq5-pos94 "$W/shifter-pos94" "$base"
cd "$W/shifter-pos94"
git apply --check "$PKG/pos94.patch"
git apply --index "$PKG/pos94.patch"
git diff --cached --check
git commit -m 'K12 SQ5 pos94 candidate and regression probes'
echo 'c6ad88c949b01ea97d1a785af924501c128620d6ce85ed745231de3bc6a253aa  investigation/ko2-ids.txt' | sha256sum -c -
uv sync --frozen
make -j2 build/engine build/spv/.stamp build/k12_shared_sq build/k12_parity
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
unset ENGINE_NO_GDN_SPLIT ENGINE_GDN_SPL ENGINE_MTP_VOCAB_FILE ENGINE_NO_HC_SPLIT
run=$(mktemp -d "$PWD/build/pos94.XXXXXX")
git rev-parse HEAD >"$run/revision"
sha256sum build/engine build/spv/*.spv >"$run/hashes"
make test-k12-shared-sq test-k12-parity 2>&1 | tee "$run/kernels.log"
```

기존 빌드·로그를 덮어쓰지 않는다. 소형 시험도 별도 GPU 또는 보호기와 계측이 허용하는 유휴 시점에만 수행한다. Device가 780M이고 명령이 성공해야 한다. SQ/A8·분할, BF16, GDN, Q8 전 항목 통과를 확인한다. BF16 row=4의 step은 0x1p-24, 기존 경로 예상은 0이다. Q8 V의 parallel은 약 1/127, 기존 WMMA 예상은 0.00787353516이다. WMMA 출력이 빠지거나 예상과 다르면 드라이버와 특수화를 확인한다. 실패 시 모델 적재를 중지한다.

## 2. 고정 입력으로 한 번에 한 모델

**운영 중단 권한을 부여하는 절차가 아니다.** 별도 장치나 유휴 시험 호스트 우선. 운영 K12밖에 없다면 아래 명령과 기존 독립 원복 타이머, 작업별 중단 상한(예시로 첫 진단 1회 최대 10분, 8분에 강제 종료 시작), 기존 유닛·환경 해시와 복구 절차를 제시하고 별도 승인 전 대기한다. 전체 회귀는 별도 시간 창이 필요하다. 기존 승인된 격리 감독기에서 가용 RAM 3.5 GiB 이하 즉시 중단과 독립 타이머가 실제로 동작하는지 먼저 확인한다. 아래 timeout은 타이머·메모리 보호기를 대체하지 않는다. 모델 동시 적재, 서비스 직접 중단, 보호기 해제, bench.py 직접 실행 금지.

```bash
export MODEL_DIR="$W/shifter-780m/models/qwen4-exl3-4.17bpw"
export ENGRAM_PATH="$W/shifter-780m/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export LORA_DIR="$W/shifter-780m-lora-cc0c901/adapter-ko-bfa94b4"
export QWEN4_TEST_MODEL="$MODEL_DIR" QWEN4_ENGRAM="$ENGRAM_PATH" QWEN4_LORA="$LORA_DIR"
idle() {
  if pgrep -x engine >/dev/null || pgrep -f '(^|/| )serve[.]py( |$)' >/dev/null; then return 1; fi
  if systemctl --user is-active --quiet qwen4-local-chat.service; then return 1; fi
  systemctl --user is-active --quiet qwen4-chat-guard.service || return 1
  systemctl --user is-active --quiet qwen4-memory-telemetry.service || return 1
  awk '/^MemAvailable:/{ok=($2>3670016)} END{exit !ok}' /proc/meminfo
}
probe94() (
  set -euo pipefail
  set -C
  idle || exit 1
  mode=$1
  flock -n "$XDG_RUNTIME_DIR/shifter-ko2-diagnostic.lock" \
    timeout -k 15s 8m bash investigation/reproduce.sh "$mode" 5 \
    >"$run/$mode.out" 2>"$run/$mode.err"
  grep -F 'Q8 rows (272 B' "$run/$mode.err"
  grep -F 'rotated SQ5' "$run/$mode.err"
  grep '^verify-detail verify-vs-step T=5 row=4 ' "$run/$mode.out"
  .venv/bin/python -m tools.k12.pos94 "$run/$mode.out" "$run/$mode.err"
)
probe94 none
```

경로는 기존 호스트 기준이다. 별도 장치에서는 같은 해시의 로컬 경로로 바꾸고 동등한 감독기를 사용한다. 첫 실행 후 로그를 확인한다. 통과하면 승인된 창 안에서 아래 두 건을 각각 실행한다.

```bash
probe94 one
probe94 zero
grep -E '^verify-(stage T=5 .* row=4 |route T=5 |detail verify-vs-step T=5 )' "$run/one.out"
```

- 입력 꼬리는 재생성하지 않는다. stdout과 stderr는 분리한다. T=2..5 모든 행의 순차·배치 ID가 148726,148726,22535,174209,75654의 해당 접두와 일치하고 부분 롤백도 모두 OK여야 한다. 위치 94에서 60 또는 97335가 다시 나오면 실패다. CLI 종료값 단독으로 판정하지 않는다.
- 새 검사기는 기존 widths_ok와 행별 ID, 유한성, 재실행 전 행 및 미래 토큰 대조 행 0의 차이 0, 라우팅 일치와 주요 탭 존재를 검사한다. 추가로 전 행의 max_abs·RMS·KL, 헤드 전후, 75654 대 60 마진과 nextKL을 원본 기준으로 확인한다. 기존 기준은 그대로 유지한다. 설명되지 않은 수치 오차가 남으면 해결 판정을 보류한다. 기존 KL 표기는 역방향이다.
- 첫 차이를 L0 QKV/Z·a/b → conv → gated → 공유 전문가 → 층별 잔차와 첫 QSA Q/gated → 헤드 순으로 추적한다. GDN 벡터 element의 128 몫과 나머지가 헤드·채널이다. QKV는 각각 2048,2048,4096으로 나눠 구간 내 인덱스를 쓴다. 같은 층의 앞 행도 확인한다. 라우팅 로그는 배치/순차 ID다. 상세 계측에 따른 차이는 동일 명령에서 --verify-detail만 제외한 실행으로 구분한다.
- 원인 입증이 필요하면 별도 새 worktree에서 series의 0001만 적용해 같은 계측의 기준선을 만든다. 0001+0002는 BF16만, 0001+0002+0003은 두 수정이다. 각 트리에서 git am으로 순서대로 적용하고 각각 make -j2 build/engine build/spv/.stamp로 빌드해 같은 입력·같은 배율을 사용한다. 0001만으로는 신규 검사기가 없으므로 완성 트리에서 로그를 읽는다. 기준선의 첫 차이가 해당 단계 수정 후 사라지는지, 위치 94의 역전이 어느 단계에서 해소되는지 비교한다. 같은 입력에서 두 수정으로 설명되지 않으면 실기 로그와 첫 차이의 입력·상태를 보존하고 중지한다. 기존 SQ4/비활성 대조는 필요할 때만 재수집한다.

## 3. 원본 회귀와 복구

원본 7건의 템플릿 적용 후 전체 prefill ID를 이름→배열 JSON으로 준비한다. ko2는 90개, 7건 외 항목이면 추가한다. 기존 가장 늦은 분기보다 충분히 긴 생성 길이를 잡는다. 원래 제약이 있던 요청은 해당 실행기에서도 확인한다. 아래 verify는 K=0/3, 기본·한국어 64K, LoRA 없음/0/1의 greedy 재생과 별도의 ko2 생성 꼬리 폭 검사를 포함한다. 고정 꼬리 시험과 구별한다.

```bash
export K12_CASES=/absolute/path/mismatch-prefill.json K12_TOKENS=96
idle || exit 1
K12_OUT="$run/replay" bash tools/k12/validate.sh verify
idle || exit 1
K12_OUT="$run/regression" bash tools/k12/validate.sh check
```

두 명령 성공, replay.jsonl 전 건 divergence와 zero_vs_off가 null, unverified=false, 모든 폭·롤백과 기존 LoRA·문법·UMA·KV 검사 통과가 필요하다. 진행 중 운영 중단 상한, 메모리, 보호기, 계측 조건 위반 또는 시험 실패 시 즉시 실험만 중단하고 기존 독립 원복 절차를 따른다. 기존 운영 트리와 유닛 해시, API 8000의 capacity 49152 응답, 보호기·계측·타이머 복구를 확인한다. 시험 바이너리 복사, 운영 배포, master 병합, 정확성 확인 전 성능 측정은 하지 않는다.
