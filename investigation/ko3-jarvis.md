# K12 ko3 생성 75번째 토큰 진단

기준은 `fix/k12-mtp-sq5-pos94`의 `d8689300a4fcd4da8e6fb6a9ea393def94f85456`이다. ko2 위치 90·94는 Radeon 780M에서 LoRA 없음·0·1 모두 통과한 상태를 유지한다. 이번 변경은 선택형 계측이다. 원인과 수정 여부는 실기 기록을 보고 결정한다.

## 확인된 사실

- 첨부한 ko3-fixture.json의 81개 프롬프트와 공통 생성 74개를 그대로 쓴다. 마지막 입력은 절대 위치 154의 13이다. 이 행이 위치 155에 올 생성 75번째 토큰을 예측한다. 순차 171280과 MTP 180063은 관측된 출력이다. 실제 초안은 원본 자료에 없다.
- 원본 집계는 96개 생성 전체에서 롤백 50회다. 어느 회차에서 처음 갈라졌는지는 알 수 없다. K=3은 T≤4이고 관련 문맥은 2051보다 짧아 dense attention을 사용한다. 기존 SQ5+Q8의 병렬 경로가 적용된다. 정적 분석만으로 롤백, PLE, GDN, KV, 라우팅 중 한 원인을 특정할 근거가 없다.
- `next_spec`에서 기각 시 보정 ID, 전부 채택 시 보너스 ID를 pending으로 넘길 수 있다. 이때 출력 호출보다 앞선 결정 행에 주목한다. 신뢰도 조건으로 유효 초안이 없으면 step이 예측하고 다음 호출에서 샘플링한다. 위치 154를 기각된 꼬리에 포함한 이전 배치는 원인 행으로 선택하지 않는다.

## 준비

별도 유휴 K12 또는 승인된 격리 환경에서만 실행한다. 운영 중단·배포·병합은 하지 않는다. 운영과 동시 모델 적재를 금지한다. 기존 보호기·계측과 3.5 GiB 중단선, 독립 복구 타이머를 유지한다. 장치 또는 승인된 시간 창이 없으면 보류한다. 아래는 K12의 기존 경로를 사용하는 Bash 예시다. 빌드와 모든 출력은 새 트리에 남는다.

```bash
set -euo pipefail
cd /home/jino/.openclaw/workspace/shifter-780m
git fetch origin refs/heads/fix/k12-mtp-ko3
git merge-base --is-ancestor d8689300a4fcd4da8e6fb6a9ea393def94f85456 FETCH_HEAD
W=$(dirname "$PWD")
git worktree add --detach "$W/shifter-ko3-diag" FETCH_HEAD
cd "$W/shifter-ko3-diag"
uv sync --frozen
make -j2 build/engine build/spv/.stamp
make test-k12-ko3
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
unset ENGINE_NO_GDN_SPLIT ENGINE_GDN_SPL ENGINE_NO_PLE_EARLY ENGINE_NO_HC_SPLIT
unset ENGINE_MTP_VOCAB_FILE ENGINE_LAZY_STAGING ENGINE_Q4_DIRECT_EMBED
run=$(mktemp -d "$PWD/build/ko3.XXXXXX")
git rev-parse HEAD | tee "$run/revision"
printf '%s\n' "$run"
model="$W/shifter-780m/models/qwen4-exl3-4.17bpw"
engram="$W/shifter-780m/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ko3() (
  set -euo pipefail
  if pgrep -x engine >/dev/null || pgrep -f '(^|/| )serve[.]py( |$)' >/dev/null; then exit 1; fi
  if systemctl --user is-active --quiet qwen4-local-chat.service; then exit 1; fi
  systemctl --user is-active --quiet qwen4-chat-guard.service
  systemctl --user is-active --quiet qwen4-memory-telemetry.service
  awk '/^MemAvailable:/{ok=($2>3670016)} END{exit !ok}' /proc/meminfo
  flock -n "$XDG_RUNTIME_DIR/shifter-ko2-diagnostic.lock" \
    .venv/bin/python -m tools.k12.ko3 --model "$model" --engram "$engram" "$@"
)
ko3 --detail --out "$run/solo"
```

실행 전 메모리 확인은 상시 감시를 대체하지 않는다. 모니터에서 중단선에 닿거나 보호기가 중지되면 실험만 중단한다. 동일 모델·Engram·드라이버를 사용한다. 도구가 K=0 프로세스를 완전히 종료한 후 K=3을 적재한다. 각 워커에서 `reset → feed(81) → begin → next_spec`을 호출한다. LoRA 없음, 기본 65536, Q8, SQ5, capacity 49152, chunk 1024, greedy, seed 771, 신뢰도 0.40/0.15/0.25를 사용한다. 매 호출의 max는 96에서 실제 출력 수를 뺀 값이다. 75번째가 반환된 회차까지 기록하고 생성은 종료한다. 따라서 롤백 총수가 50일 필요는 없다.

## 판독

```bash
D="$run/solo"
grep -E 'Q8 rows|rotated SQ5|780M' "$D"/k{0,3}.log
jq '{generated_75, start, batch, keep, path, first_tap_change, first_target_state_change,
     target: [.rows[] | select(.input_pos == 154 and .committed)]}' "$D/report.json"
jq -c 'select(.trace.start <= 154 and .pos > 154) |
  {toks, consumed, pos, drafted, accepted, trace: (.trace | del(.rows[].stages))}' "$D/k3.jsonl"
```

1. 먼저 K=0의 75번째가 171280인지와 양쪽 첫 74개 ID 일치를 확인한다. `generated_75.reproduced=true`는 180063 역전이 재현됐다는 뜻이다. 프로그램 종료 코드 0은 진단 완료만 의미한다. ko2 검사기나 완화된 임계값으로 판정하지 않는다.
2. k0.jsonl, k3.jsonl은 호출별 원본 응답이다. trace.start는 배치 시작 B, batch는 선행 입력과 모든 실제 검증 초안, keep은 선행 입력을 포함한 커밋 수, accepted는 채택 초안 수, discarded는 버린 행 수다. partial/full과 empty-draft-step을 구분한다. decisions는 행별 accept/correction/bonus를 기록한다. before는 호출 직전 본체 로짓이다. pending_in이 있으면 선행 토큰은 앞 호출에서 정해졌다. 연속한 호출의 pending과 커밋한 행의 로짓 지문이 이어져야 한다.
3. report.json의 rows에서 input_pos=154이고 committed인 행을 본다. history_vs_clean의 두 값은 실제 MTP 이력과 깨끗한 K=3 상태에서 같은 배치를 실행한 결과다. clean_vs_step은 깨끗한 배치와 같은 상태에서 한 토큰씩 강제 입력한 결과다. 실제 경로가 단일 step이면 후자는 null이다. history_boundaries의 history_vs_k0는 실제 이력과 원래 K=0 기준을 비교한다. top은 마스크 적용 전 최상위 ID다. margin은 L[171280] − L[180063]이다. 두 ID 외에 더 높은 로짓이 있는지도 확인한다.
4. 깨끗한 상태는 같은 K=3 워커를 reset하고 81개만 prefill한 후 B 직전까지 공통 ID를 step으로 쌓는다. 그 상태의 전체 KV 스냅샷으로 실제 T행을 검증하고 복원한 뒤 동일 배치를 step으로 진행한다. 기각된 stop ID까지 비교하기 위해 강제 입력 대조에만 stop 목록을 비운다. 실제 생성 경로는 변경하지 않는다. 같은 배치에서 clean도 180063, step은 171280이면 이전 롤백 없이 직접 재현된 것이다. history에서만 뒤집히면 상태·이력 의존성을 조사한다. 깨끗한 K=3 step부터 K=0과 다르면 모델 초기화·접두 상태와 MTP 활성화 차이부터 본다.
5. 상세 모드에서 first_tap_change와 first_target_state_change는 각각 K=0 대비 첫 관측 탭과 커밋 경계 차이다. checkpoints는 K=3끼리 동일 위치에서 비교한다. target에는 레이어별 GDN state/ring, PLE ring/tokens, 본체 K/V가 들어간다. draft에는 한 칸 밀린 유효 MTP KV와 마지막 hidden이 들어간다. 기각된 미래 KV는 제외한다. 같은 커밋에서 target만 달라졌는지, 직전 partial/full/step 때부터 달랐는지 확인한다. 커밋 뒤 차이만으로 롤백 결함을 확정하지 않는다.
6. first_different_tap은 기존 L0 전체 투영·conv·gated·공유 전문가, 첫 attention의 Q와 gated, 매 층 경로 ID와 잔차, 헤드 전후 중 처음 다른 **관측값**이다. 순서가 병렬인 투영 간의 인과관계는 판정하지 않는다. 지문은 64비트 원시 데이터 요약으로 차이 크기를 나타내지 않는다. 지문 차이가 첫 토큰 역전이나 결함을 의미하지 않는다. 해당 레이어와 이전 행을 후속 동일 입력 시험 대상으로 남긴다.

## 필요한 경우만 추가 실행

- 단독 ko3에서 재현되지 않으면 원본 ko1·ko2 prefill ID가 있는 JSON 객체를 사용한다. 두 워커에서 ko1과 ko2를 각 최대 96개 생성하고 reset한 후 ko3를 실행한다. 상세 계측의 동기화 영향을 확인하려면 별도 출력 경로에 `--detail`을 빼고 실행한다.
- 저장한 capture.json으로 이전에 관측한 특정 B를 재조사할 때는 아래 replay를 쓴다. K=3만 적재하고 저장된 실제 이력과 새 clean 재생을 비교한다. 엔진, 셰이더, 설정 파일, fixture, 모델·Engram 경로와 상세 모드가 같아야 한다. 모델 가중치 자체를 해시하지는 않는다.

```bash
# 단독 미재현 때만 실행
ko3 --detail --prior /absolute/path/mismatch-prefill.json --out "$run/prior"
# 기존 로그에서 조사할 실제 배치 시작 위치를 선택
B=$(jq -r '.first_tap_change.start // .generated_75.start' "$D/report.json")
ko3 --detail --replay "$D/capture.json" --start "$B" --out "$run/replay-$B"
```

기록은 로컬에 보관한다. 회신에는 revision, 모델·드라이버 식별 정보, 단독/선행 이력 여부, generated_75, 해당 배치와 앞뒤 호출, 두 로짓·마진, 첫 탭·상태 차이를 포함한다. 실패 시 기존 JSONL과 stderr를 보존한다. 일반 실행에는 `--mtp-trace`를 넣지 않는다. 계측 시간으로 성능을 보고하지 않는다.
