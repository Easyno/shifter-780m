# K12 운영판과 master 통합 기록

`integration/k12-stable`은 [자비스용 Radeon 검증](../investigation/k12-stable-jarvis.md)을 기다리는 후보이다. 운영판의 780M 실기 통과 기록은 병합 전 커밋에 해당한다.

## 이력과 범위

| 기준 | 커밋 | 공통 조상 이후 고유 커밋 |
|---|---|---:|
| master, 첫 번째 부모 | `2f84cd0de606aa8d5fbd858106ad6e419dc666eb` | 49 |
| fix/k12-mtp-ko3-head, 두 번째 부모 | `a6a07b593ff3a9939e70de780a915f53940df36c` | 14 |
| 공통 조상 | `cc0c9012f645ee3d9a46eb6f836b8f43d5a69878` | 0 |

PR [#2](https://github.com/Easyno/shifter-780m/pull/2)의 head `15cedd7`과 [#3](https://github.com/Easyno/shifter-780m/pull/3)의 head `70a7bba`는 모두 운영판의 조상이다. 이후 `d868930`의 ko2 BF16·Q8 수정, `1810701`의 MTP 계측, `a6a07b5`의 EXL3 헤드 수정도 같은 이력이다. 두 부모를 직접 병합했으며 cherry-pick이나 기존 패치의 재적용은 없다.

## 충돌 해결

| 파일 | 통합 결정 | 확인 항목 |
|---|---|---|
| Makefile | Qwen3.6 FA 분할과 K12의 SQ·parity·ko3·헤드 타깃을 모두 유지 | 전체 빌드와 양쪽 시험 바이너리 |
| src/model.hpp | attention 부분합 한도 `PartMaxTokens=1280`과 `rollback_gpu_ms()`를 함께 유지 | scratch 상한, MTP 프로파일 |
| src/serve.cpp | 중단·기각·전부 채택 분기는 같은 계측 래퍼를 한 번 호출한다. `verify_commit(..., !lookedUp)`으로 lookup 초안의 선행 KV를 기록한다. 실제 채택 접두만 history에 추가하고 응답에 lookup, 선택형 trace·시간을 유지한다. | 부분 롤백, pending, 빈 초안, lookup과 MTP 교대 |
| src/shaders/attn_dec.comp | master의 `kv_ld8`과 FP16/Q8/Q4 행 간격을 사용한다. K 로드와 마스크는 행마다 `n=p.n+gl_WorkGroupID.z`를 적용한다. | SQ5+Q8은 병렬 T행, 위치 90·126과 청크 경계 |

자동 병합된 부분도 점검했다. `mtp_state`가 분할된 KV를 읽을 때 각 레이어의 bank와 bank 내부 오프셋을 사용하도록 수정했다. K12 접두 캐시에서는 워커 재시작 시 Q8에서 Q4로 바뀌어도 기존 캐시 식별자가 유지되는 경우를 모의 워커로 재현했다. 캐시를 쓰는 동안 행 크기가 바뀌면 교체 워커를 거부하고 새 서버 초기화를 요구한다. 같은 형식의 재시작은 계속 허용한다.

## upstream 영향과 기본 동작

- LoRA rank-1 로더와 배율 적용, 한국어 사전, SQ4·SQ5 공유 전문가 선택, EXL3 헤드 셰이더는 운영판 파일과 동일하다. SQ5 BF16 투영의 독립 FMA 누산과 Q8 병렬 dense attention 분기를 유지했다. SQ4 가중치와 Q4 KV는 별개다.
- master의 KV 레이어 분할, scratch 축소, GDN 분할 검증, Qwen3.6 FA 분할과 비협력 행렬 장치용 긴 QSA 제출 제한을 수용했다. Q8이 Q4보다 우선하며 지원되지 않는 장치의 FP16 대체는 K12 통과로 인정하지 않는다.
- master 기본 제출 단위는 4개 레이어다. 기존 운영판은 2개였다. 비교용 옵션은 `--layers-per-submit 2`이다. CPU 샘플러의 AVX-512 선택, SwiGLU·ViT 커널, 장치 선택, 슬롯 API, 메트릭, 키릴 문자 사전 도구와 Docker 변경도 포함된다. 통합 성능 수치는 아직 없다.
- 한국어 사전은 `ENGINE_MTP_VOCAB_FILE`로 선택한다. 기존 Adaptive MTP 기본값 0.40/0.15/0.25를 유지한다. 실험용 정책은 [K12 실험 문서](k12-optimization.md)의 confidence 검사에서만 별도로 지정한다. 해당 문서의 커밋 비교표와 성능 수치는 당시 기록이다.
- 직접 임베딩 읽기, 지연 staging, 제한된 접두 핀, prompt lookup, Q4 KV, QSA window, MTP 프로파일·상세 추적은 기본적으로 꺼져 있다. K12 검증 워커는 외부 셸의 lookup, Q4, QSA window와 사전 설정을 제거한 뒤 시험할 사전만 선택한다. lookup은 K=0에서도 초안을 만들 수 있으므로 이 격리가 필요하다. 일반 추론의 선택 기능은 유지한다.

## 클라우드 검증

새 worktree에서 `uv sync --frozen --offline` 후 `make -j3 all`을 실행했다. 엔진, 기본 벤치마크 9개, Vulkan 1.3 SPIR-V 123개가 빌드됐다. 기존 exl3_loader.cpp와 main.cpp의 변수 가림 경고 5건이 있었다. 선택형 ROCm/HSA는 빌드하지 않았다.

```bash
make -j2 test-grammar test-device test-sampler test-gdn-split test-kv-layout \
  test-fa-slice test-k12-sampling test-k12-ko3 test-k12-head test-lora
make -j2 build/k12_uma build/k12_shared_sq build/k12_parity build/fa_slice_gpu
c++ -std=c++20 -O2 -Isrc tests/qwen4_qsa_window.cpp build/vk.o -lvulkan -o build/qsa_check
.venv/bin/python -m unittest discover -s tests -v
```

- 위 CPU 타깃과 GPU 시험 빌드가 성공했다. K12 샘플링 분포 6개와 mul1 창 65,536개를 검사했다. 한국어 순위 파일 SHA-256은 `11c340484dd7e1c6a5cff43e252a521532e06cc9c4a794b6a23421f10e0f56b7`이다.
- Python 전체 273개 중 272개 통과, 실패 0개, `test_target_and_verify` 1개 건너뜀. 기존 호환 토크나이저·Jinja를 테스트 경로에 연결하고 `QWEN4_TOKENIZER`와 [고정된 실제 어댑터](qwen4-lora.md)의 `QWEN4_LORA`를 지정했다. 가중치와 어댑터는 커밋에 포함하지 않았다.
- 클라우드에는 /dev/dri와 EXL3 본체가 없고 기본 llvmpipe의 subgroup 크기는 8이다. 엔진이 요구하는 Wave32 GPU 실행, 실제 토큰·롤백·장문·성능은 아래 실기 절차의 대상이다.
