# K12 8K 정확성 조사 및 자비스 실기 절차

기준은 운영 커밋 `a6a07b593ff3a9939e70de780a915f53940df36c`이다. 이 브랜치는 검증용이다. 운영 배포와 master 병합은 하지 않는다.

## 확인된 범위

ZIP의 SHA256SUMS 57건, 8K 결과 7조건 × 3회, 첫 차이 15건을 대조했다. 조건별 64개 생성 ID는 세 번 모두 같았다. 입력 8,192개는 원래 tokenizer와 벤치로 복원한 ID다. 당시 전송 원문과 호출별 검증 배치, 로짓, 롤백 기록은 없다. 아래 위치는 생성 번호만 1부터 세고 나머지는 0부터 센다.

|비교|첫 차이|전체 위치|예측한 입력 행|ID|
|---|---:|---:|---:|---|
|1024 K=0 → K=3 기본|17|8208|8207|169966 → 271|
|K=3 기본 1024 → 2048 또는 4096|22|8213|8212|328 → 149290|
|1024 K=3 기본 → 한국어 64K 및 short|32|8223|8222|87908 → 150684|

2048과 4096도 K=3에서 24번째부터 다르다. K=0의 두 큰 청크는 미측정이다. direct와 lazy는 각자 기본 K=3과 64개가 같다. 한국어 조합도 K=0과는 17번째부터 달라 32번째 비교는 이미 다른 접두부 위에서 일어난다. 사전과 정책의 독립 효과나 세 사건의 동일 원인은 아직 확정할 수 없다.

## 연산별 근거와 변경

* `02dda05`는 운영 산술을 유지한 계측판이다. ko3의 실제 next_spec 기록, 채택 상태 검증과 clean 재생을 재사용한다. 하나의 feed 안에서 각 원래 청크의 GPU 완료와 PLE 갱신 뒤 상태를 읽는다. 계측은 요청 시에만 동작한다.
* `53a4a5e`는 SQ5/Q8 타깃 indexer의 BF16 투영을 decode와 같은 네 FMA 누산열로 맞춘다. 기존 배치의 단일 누산열은 K=2048, N=640, 단위 가중치에 x[0]=1024, x[1]=2^-14, x[4]=-1024일 때 0을 만든다. 네 누산열은 2^-14를 남긴다. FP16 rawK에 저장할 때도 구분되는 값이다. Y축에 모든 행을 병렬 배치한다.
* `2018507`은 SQ5/Q8 긴 문맥 검증에서 QSA의 Q와 확률을 FP16으로 바꾸고 다른 행의 풀과 합치던 경로를 조정한다. 512개 풀에서 K,V가 ±1로 교대하고 gate=0이면 Q=1과 1+2^-12는 FP32 출력이 서로 다르지만 WMMA 입력은 동일하다. Q8 KV 행은 272바이트로 유지한다. 단일 경로와 같은 FP32 Q, 32풀씩 16분할, 온라인 softmax와 merge를 사용하고 한 dispatch의 Z축에 전체 T를 둔다. gate stride는 9216이다. 행 사이 KV 재사용 방식이 달라져 Radeon 성능 확인이 필요하다.
* `0bcef90`는 협력 행렬 SQ5/Q8 프리필에서 2048~2050 세 행의 split-K를 1024 기준과 일치시킨다. 기본 fa_splits에서 3행은 9블록씩 4분할, 2051행은 단일 구간이다. 위치 2048에서 Q[0]=20, 첫 576키는 K=1,V=0, 이후 K=0,V=1이면 exp(-1.25)를 FP32 병합 때 적용할지 FP16 확률로 먼저 저장할지에 따라 gated FP16 값이 0.21142578125와 0.2115478515625로 갈린다.
* `5126f6a`는 같은 프리필의 초기 희소 타일을 기준 청크와 정렬한다. 위치 2051부터 시작하는 첫 두 소배치는 512행과 509행이다. 기존 큰 청크에서 위치 3071의 타일에 3072~3074가 더 들어가면 정렬된 합집합이 달라질 수 있다. 예를 들어 1..512를 선택한 행에서 16번 풀에만 V=1, 17번 풀에만 K=1이면 마스킹된 0번 풀이 추가될 때 두 풀이 한 16풀 블록에 놓여 FP16 반올림이 달라진다. 마스크를 우회해 미래 값을 읽었다는 증거는 없다. 바깥 청크, GEMM 배치와 이후 정렬된 타일은 유지한다.

위 반례는 연산 단위 증거다. 실제 모델에서 어느 층이 17·22·32번째 순위를 뒤집었는지는 아래 실측으로 판정한다. GDN 프리필은 32행 블록과 정렬된 청크, FP16 행렬 입력과 FP32 순환 상태를 사용한다. GDN, Q8 저장 형식, ko2 공유 전문가, ko3 EXL3 출력층, LoRA, draft와 롤백 코드는 변경하지 않았다.

## 클라우드 결과

엔진과 SPIR-V 빌드 성공. Python K12 25건 통과(ko3 6건 포함), LoRA 5건 통과와 2건 건너뜀. C++ 계측, 샘플러 6분포, 출력 헤드 65,536창, QSA CPU 반례와 8192까지의 타일 경계 비교 통과. 소프트웨어 Vulkan의 BF16 인덱서에서 폭 2~5 모두 기존 0과 수정 2^-14를 확인했다.

**GPU 검증 미통과.** llvmpipe LLVM 19.1.7의 강제 1024비트 벡터 설정에서 기존 GDN conv ring과 새 QSA 검사가 실패했다. QSA는 위치 8191 폭 2에서 8192개 중 24개가 달랐다. 별도 동일 step 반복 대조도 불일치했고 단일 스레드 실험은 비정상 종료했다. 이 환경은 WMMA를 지원하지 않는다. 드라이버와 커널 중 어느 쪽이 원인인지 확정하지 않았다. 780M, 실제 모델, 토큰 회복 및 속도는 미검증이다.

## 자비스 실행 순서

운영 모델이 없는 유휴 Radeon 780M에서 기존 독립 보호 실행기 안에서만 실행한다. 16 GiB 제한, swap 금지, 메모리 감시와 독립 복구를 유지한다. 아래 스크립트는 보호 실행기를 설정하지 않는다. 기존 서비스나 벤치가 있으면 중단하고 해당 프로세스를 종료하지 않는다. GPU 리셋, 메모리 압박, 실행 실패 시 후속 케이스를 진행하지 않는다. 원본 ZIP과 결과는 저장소 밖에 둔다.

Bash에서 REPO는 기존 저장소, WORK는 새 작업 디렉터리, PKG는 ZIP을 푼 README의 디렉터리다. PY는 tokenizers가 설치된 Python 3.11 이상 절대 경로다. MODEL은 운영 EXL3 4.17bpw, ENGRAM은 해당 PLE 경로, LORA는 bfa94b4 어댑터 디렉터리다. 실행 전 모두 절대 경로로 설정한다.

```bash
set -euo pipefail
umask 077
: "${REPO:?}" "${WORK:?}" "${PKG:?}" "${PY:?}" "${MODEL:?}" "${ENGRAM:?}" "${LORA:?}"
mkdir "$WORK"
(cd "$PKG" && sha256sum -c SHA256SUMS)
git -C "$REPO" fetch origin refs/heads/fix/k12-8k-parity
git -C "$REPO" worktree add --detach "$WORK/new" FETCH_HEAD
git -C "$REPO" worktree add --detach "$WORK/diag" 02dda0581f0377c071080788692f1b4f7aaa89f5
cd "$WORK/new"
git rev-parse HEAD
"$PY" -m tools.k12.long_context audit "$PKG"
make -j2 build/engine build/spv/.stamp test-k12-qsa test-k12-head test-k12-sampling
"$PY" -m unittest discover -s tests -p 'test_k12*.py'
make test-k12-qsa-vulkan
make test-k12-parity test-k12-head-vulkan
```

장치가 Radeon 780M이고 cooperative=1이어야 한다. BF16 폭 2~5, dense/sparse 음성 대조의 반올림 차이, 동일 step 반복과 QSA 폭 2~5의 비트 일치, 기존 ko2·ko3 시험을 확인한다. SKIP이나 실패가 있으면 로그를 보존하고 모델을 올리지 않는다. 소프트웨어 드라이버 강제 옵션을 사용하지 않는다.

### 운영 산술 재현

```bash
cd "$WORK/diag"
make -j2 build/engine build/spv/.stamp
OUT="$WORK/original"
run_case() {
  local name="$1"
  shift
  "$PY" -m tools.k12.long_context capture --package "$PKG" --model "$MODEL" \
    --engram "$ENGRAM" --lora "$LORA" --detail --case "$name" --out "$OUT/$name" "$@"
}
compare_cases() {
  "$PY" -m tools.k12.long_context compare "$OUT/$1" "$OUT/$2" \
    > "$OUT/$1-vs-$2.json"
}
run_case 8k-k0
run_case 8k-base --at 17 32
compare_cases 8k-k0 8k-base
run_case k0-c2048
run_case k0-c4096
compare_cases 8k-k0 k0-c2048
compare_cases 8k-k0 k0-c4096
compare_cases k0-c2048 k0-c4096
run_case 8k-final --at 32
compare_cases 8k-base 8k-final
```

각 조건은 seed 770 워밍업과 771 본측정 한 번씩이다. greedy, top-k 40, top-p 0.95, 64개, LoRA 1, capacity 49152, Q8 KV, SQ5, direct 및 lazy off를 유지한다. 과거 결과가 있는 운영 산술 조건은 changed_from_archive가 null인지 먼저 확인한다. 다르면 실제 첫 차이를 기준으로 재분석한다. 같은 이름의 출력 경로를 재사용하지 않는다.

* prefill.json의 chunks는 누적 위치를 쓴다. 2048, 4096, 6144, 8192 중 양쪽에 존재하는 경계와 최초 생성 로짓을 비교한다. K=0에서 이미 차이가 나면 해당 차이는 MTP 없이 재현된 것이다. 상태만 달라져도 기록한다. K=0이 모두 같을 때만 필요에 따라 8k-c2048, 8k-c4096을 --at 22로 실행해 8k-base와 비교한다.
* rounds.jsonl에서 trace.start, batch, rows, decisions, keep, discarded, pending_in/out과 accepted, drafted를 함께 본다. predictors.json은 반환 시점과 실제 채택된 예측 행을 구분한다. 세 마진은 표의 왼쪽 ID 로짓에서 오른쪽을 뺀 값이다. 거절된 행을 다음 토큰의 원인으로 세지 않는다.
* replay-N.json의 history_vs_clean은 이력과 깨끗한 접두부에서 동일 배치를 비교한다. clean_vs_step은 같은 입력의 배치와 단일 행 비교다. 단일 호출이면 후자는 null이다. checkpoints의 target과 draft를 분리한다. 이력만 다르면 직전 partial 전후의 state, ring, rawK, pooledK, k0/k1, v0/v1, PLE를 확인한다. 배치만 다르면 first_different_tap을 따라 첫 GDN, 첫 QSA의 indexer.qk, 회전 Q, 선택 풀, attention-gated, 각 층 routes와 residual, head.input, A8, pre_lora와 최종 로짓 순으로 좁힌다. 최초 관측 지점이 원인 층과 다를 수 있다.
* 32번째는 양쪽의 31개 공통 생성 ID와 최초 차이 지문을 먼저 비교한다. 17번째와 같은 연산 차이가 사라지는지 확인한 뒤 차이가 남을 때만 k3-ko64-default 및 k3-base64-short를 각각 run_case로 추가해 기본과 한국어 조합 양쪽에 비교한다. 토큰 차이가 남으면 최적 구성으로 채택하지 않는다.

추가 재생은 기존 capture.json을 사용한다. 예시는 22번째다. 동일 빌드, 같은 조건에서만 실행한다.

```bash
"$PY" -m tools.k12.long_context capture --package "$PKG" --model "$MODEL" \
  --engram "$ENGRAM" --lora "$LORA" --case 8k-base --detail --at 22 \
  --reuse "$OUT/8k-base" --out "$OUT/replay-base-22"
```

### 수정판 판정

```bash
cd "$WORK/new"
OUT="$WORK/candidate"
run_case 8k-k0
run_case 8k-base --at 17
run_case k0-c2048
run_case k0-c4096
run_case 8k-final --at 32
for other in 8k-base k0-c2048 k0-c4096 8k-final
do
  "$PY" -m tools.k12.long_context compare --strict "$OUT/8k-k0" "$OUT/$other" \
    > "$OUT/check-$other.json"
done
```

수정판 8k-k0의 changed_from_archive는 null이어야 한다. 같은 빌드에서만 compare를 쓴다. 64개 ID 전부, 공통 경계 타깃 상태, 프리필 및 채택된 행의 전체 로짓 지문과 계측 지점이 모두 같아야 한다. 재생의 두 비교도 같은 입력에서 지문이 같고 target 차이가 없어야 한다. draft 차이는 별도로 기록한다. 실패 시 원본 결과와 첫 차이 부근의 요청 이력을 보존한다. 필요 시 각 원인 커밋을 별도 worktree로 열어 해당 조건만 비교한다.

계측 시간은 성능 판정에 사용하지 않는다. 정확성 통과 후 필요할 때만 첨부 replay.py의 8k-base 한 조건으로 비계측 실행을 기존 자료와 대조한다. 메모리, prefill_s, generation_tps, verify_ms, drafted, accepted, rollbacks를 함께 기록한다. 측정이 부족하면 성능 보존 판정을 유보한다. 운영 설정, 모델과 서비스는 그대로 둔다.
