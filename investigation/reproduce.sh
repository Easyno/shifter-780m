#!/usr/bin/env bash
# Runs a single diagnostic model. Use a dedicated, otherwise idle GPU.
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the EXL3 checkpoint directory}"
: "${ENGRAM_PATH:?Set ENGRAM_PATH to the Engram file}"
mode=${1:?none, zero, or one}; sq=${2:?off or 5}
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
case "$mode" in
  none) lora=();;
  zero|one)
    : "${LORA_DIR:?Set LORA_DIR to the Korean LoRA adapter directory}"
    scale=0; [[ "$mode" != one ]] || scale=1
    lora=(--lora "$LORA_DIR" --lora-scale "$scale");;
  *) exit 2;;
esac
case "$sq" in off) unset ENGINE_DENSE_SQ;; 5) export ENGINE_DENSE_SQ=5;; *) exit 2;; esac
export ENGINE_KV_Q8=1
unset ENGINE_MTP_VOCAB_FILE ENGINE_Q4_DIRECT_EMBED ENGINE_LAZY_STAGING ENGINE_K12_PIN_TOKENS
exec build/engine --model "$MODEL_DIR" --engram "$ENGRAM_PATH" \
  --capacity 49152 --chunk 1024 --spec-k 3 --mtp-vocab 65536 \
  --ids "$(cat "$here/ko2-ids.txt")" "${lora[@]}" --check-verify --verify-detail
