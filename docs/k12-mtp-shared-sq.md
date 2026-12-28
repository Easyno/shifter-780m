# K12 MTP 공유 전문가 검증

## 변경 범위

기준은 PR #2의 `15cedd754fdc3e16f2846717b77727ce26945192`다. K12에서 받은
`inference-1341/report.md`에 따르면 단수 안내(ko2)의 첫 검증 행에서 순차 148726,
배치 58이 나왔다. SQ5를 켰을 때 0층 공유 Gate/Up의 최대 절대 차이는 0.0530790,
Down은 0.0480630이었다. LoRA 보정 전부터 순위가 뒤집혔다. SQ5를 끄면 두 투영의 차이는
0이지만 최종 로짓에는 0.902316의 차이가 남았다. 모두 **수정 전 실기 기록**이다.

모든 타깃 층의 EXL3 공유 전문가에서 두 SQ 사본이 있고 입력 스케일이 모두 1인 경우에만
순차와 검증이 함께 SQ를 선택한다. 그 외에는 기존 경로를 유지한다. 각 투영에서
자기 `dqSigns`로 H512 회전 후 A8로 양자화하고 `dq`와 BF16 `dqScale`을 읽는다.

| 연산 | K | 입력 행 간격 (float) | A8 행 간격 (바이트) | 출력 행 간격 (float) |
|---|---:|---:|---:|---:|
| Gate/Up | 2048 | 2048 | 4608 | 1024 |
| SwiGLU 후 Down | 512 | 1024 | 4608 | 2048 |

검증은 기존 `gemv_sq_b`의 dense 모드를 쓴다. 토큰별로 같은 가중치를 반복해서
디코딩하지 않는다. 32개당 SQ4는 17바이트, SQ5는 21바이트의 압축 블록을 직접 읽는다.
추가 가중치, GPU 버퍼, 배리어가 없다. 공유 전문가의 일반 prefill에는 INT8 사본을
유지한다. 원본 파일, 초기 MTP draft, LoRA, 허용 오차와 캐시 설정은 변경하지 않는다.

## 패치 적용과 빌드

운영과 분리된 작업 트리에서만 실행한다. 아래 경로는 K12의 실제 경로로 지정한다.
먼저 `git status`로 K12 진단 코드가 해당 브랜치에 커밋되어 있는지 확인한다.
미커밋 계측 파일과 원본 로그는 새 작업 트리로 자동 복사되지 않는다.

```bash
set -euo pipefail
patch=/absolute/path/k12-mtp-shared-sq.patch
git merge-base --is-ancestor 15cedd754fdc3e16f2846717b77727ce26945192 debug/k12-mtp-verify
git worktree add -b test/k12-mtp-sq ../shifter-mtp-sq debug/k12-mtp-verify
cd ../shifter-mtp-sq
git am -3 "$patch"
git diff --check debug/k12-mtp-verify HEAD
git diff debug/k12-mtp-verify HEAD -- src/qwen4.cpp
uv sync --frozen
make -j4 build/engine build/spv/.stamp build/k12_shared_sq
```

계측 코드와 충돌하면 원본 브랜치를 덮어쓰지 않는다. 새 트리에서 `git am --abort`로
중단할 수 있다. 패치 자체의 대조군은 위 명령에서 브랜치 대신 `15cedd7`을 사용한다.
진단용으로 추가된 버퍼 읽기와 대기는 성능 측정에서 제외한다.

## 자비스 실기 절차

보호기와 자동 복구가 준비된 기존 격리 실행기에서만 진행한다. 실행 중인 API나 워커가
있으면 `validate.sh`가 중단된다. 보호기를 끄거나 운영 워커를 직접 종료하지 않는다.

1. K12 원본 기록을 로컬 JSON 객체 하나로 정리한다. 키는 고유 요청명, 값은 템플릿이
   적용된 **전체 prefill 토큰 ID 배열**이다. `ko2`에는 90개만 넣고 생성 ID 332와
   진단 꼬리는 제외한다. 기존 7건 전부를 넣고 ko2가 그 밖의 요청이면 추가한다.
   원본 `probe-inputs.jsonl`의 필드명은 K12에서 확인한다. 텍스트 재토큰화나 임의 ID로
   대체하지 않는다. 도구 문법, 강제 토큰 등 별도 제약이 있던 요청은 원래 실행기에서도
   같은 조건으로 재생한다. 이 도구의 ID 재생은 제약 없는 greedy이다.
2. 다음 명령은 한 번에 한 모델만 로딩한다. 이전의 가장 늦은 분기 위치보다 길게
   `K12_TOKENS`를 정한다. 긴 입력은 생성분을 포함해 49152 한도를 지킨다.

```bash
export QWEN4_TEST_MODEL=/absolute/path/qwen4-exl3-4.17bpw
export QWEN4_ENGRAM=/absolute/path/engram-q8_0.bin
export QWEN4_LORA=/absolute/path/adapter
export K12_CASES=/absolute/path/mismatch-prefill.json
export K12_TOKENS=96
make test-k12-shared-sq
K12_OUT=build/sq-replay tools/k12/validate.sh verify
K12_OUT=build/sq-regression tools/k12/validate.sh check
```

3. `verify`는 SQ5, Q8 KV, 49152, chunk 1024에서 LoRA 미적용·0·1 각각에 대해
   K=0과 K=3(기본 64K, 한국어 64K)을 대조한다. `replay.jsonl`의 `divergence`와
   `zero_vs_off`는 null, `unverified`는 false여야 한다. 분기 인덱스는 생성 첫 토큰부터
   0으로 센다. K=3이 실제로 초안을 만들지 않았으면 미검증이다. 출력 디렉터리는
   매번 새 이름으로 지정한다. 로그와 토큰 ID는 로컬에서 관리한다.
4. ko2의 SQ5/LoRA 1 순차 시작 ID가 332, 148726인지 확인하고 첫 6개 확정 ID로
   `--check-verify`를 실행한다. 원래 기각된 초안 복원은 별도 기록이 필요하다.
   `ko2-widths.log`에서 T=2..5 전 행의 배치/순차 argmax, 첫 행 148726과 KL을,
   `ko2-widths.txt`에서 부분 롤백 후 다음 argmax까지 확인한다. CLI의 KL은
   KL(순차∥배치)이고 보고서는 KL(배치∥순차)이다. 두 숫자를 직접 비교하지 않는다.
   `check`는 기존 LoRA 로짓·PPL, 도구 문법, UMA, KV 회귀 검사를 포함한다.
5. 계측 트리에서는 기존 `investigation/ko2-probe.sh`, `ko2-layer0.sh`의 바이너리
   경로가 새 트리인지 먼저 확인한다. 원본 `command.txt`와 입력을 사용해 기존 격리
   실행기에서 재실행한다. 같은 입력에서 0층의 Gate/Up과 Down 차이가 모두 0인지,
   SQ5를 끈 대조군과 LoRA 세 설정, 미래 토큰 변경·반복 실행에서 첫 행이 보존되는지
   확인한다. 로짓 최대 절대 차이, KL, 상위 두 후보 간격도 남긴다. 첫 토큰 일치만으로
   성공 판정을 내리지 않는다.

## 잔여 차이 추적과 성능

GDN과 attention의 `qwen4_linear`는 이미 두 경로가 SQ 사본을 공유한다.
라우팅된 전문가는 같은 EXL3 원본을 쓰고 HC도 동일한 가중치를 읽는다.
BF16 GDN a_projection, 전문가 라우터, QSA indexer는 같은 가중치를 쓰지만
`gemv_bf16`은 4개 누산기를, `gemv_bf16_b`는 토큰마다 단일 누산기를 쓴다.
별도 소프트웨어 Vulkan 실험에서 같은 합성 가중치와 입력(K=2048, T=2~5)을 넣었을 때
출력 64·257·640행의 최대 절대 차이는 각각 8.94e-8, 1.19e-7, 1.34e-7이었다.
실제 모델의 로짓 차이에 미치는 영향은 추가 계측이 필요하다.

분기가 남으면 마지막 일치 토큰까지 같은 순차 prefix에서 시작해 층별 첫 차이를 좁힌다.
GDN 전체 QKV와 게이트, 라우터 점수와 선택 ID·순서·계수, 공유 전문가의 A8 코드와
희소 보정, 라우팅된 전문가 결과(토큰과 전문가 ID로 재정렬), HC 잔차 및 QSA 선택을 비교한다.
마지막으로 head 입력, LoRA 적용 전후 로짓, 부분 롤백 직후 상태를 분리해 기록한다.
기존 판정 기준을 유지하고 첫 분기가 남은 구성은 성능 후보에서 제외한다.

```bash
K12_OUT=build/sq-mtp tools/k12/validate.sh mtp
K12_OUT=build/sq-long tools/k12/validate.sh long
```

계측이 없는 `15cedd7`과 같은 기준에 패치를 적용한 트리에서 같은 명령을 실행한다.
`results.json`과 CSV에서 언어·요청·K·사전별 greedy 일치, 수락률(수락 합계/초안 합계),
생성 tok/s 중앙값, draft/verify/rollback 시간, `allocated_bytes`, `peak_kib`,
`swap_kib`를 비교한다. `pressure-*.jsonl`에서 가용 메모리와 PSI도 확인한다.
UMA의 GPU 할당량과 RSS를 더하지 않는다. 비교는 동일한 모델과 전력·온도 조건에서
워밍업 후 최소 3회 반복한다. 47,566토큰 입력은 별도로 TTFT를 보고한다.

## 검증 범위와 원복

클라우드에서 원본 SPIR-V를 CPU의 Mesa lavapipe로 실행했다. 배포판 llvmpipe는
1024비트 설정에서도 실제 compute 연산이 16레인으로 제한됐다. 임시 Mesa 25.0.7
빌드에서 벡터 폭 상한과 compute 레인 상한을 각각 1024와 32로 높이고 합산과
셔플을 독립 확인했다. 이 드라이버는 패치에 포함되지 않는다. 합성 입력의 SQ4/5
정수 내적·희소 보정과 스케일을 CPU 기준값에, H512·SwiGLU를 포함한 배치 결과를
순차 Vulkan에 비트 단위로 비교했다. Radeon 780M과 운영 모델, 7건의 원본 입력,
K12 진단 브랜치는 클라우드에 없어 실기 정확성과 성능은 미확인이다.

실패하면 실험을 중단하고 격리 실행기의 기존 복구 절차로 돌아간다. 테스트 워크트리의
바이너리를 운영에 복사하지 않는다. 원래 브랜치와 운영 설정은 그대로 남는다.
API 8000의 49152 응답, 보호기·계측, 타이머, 기존 유닛 해시를 원본 기록과 대조한다.
