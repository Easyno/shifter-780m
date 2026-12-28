#!/usr/bin/env bash
# Run from an isolated test checkout on an idle K12. Never manage system services.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-smoke}
case "$mode" in
    smoke|mtp|vocab|confidence|all|prefill|long|sample|uma|trace|verify|check) ;;
    *) echo "usage: $0 [smoke|mtp|vocab|confidence|all|prefill|long|sample|uma|trace|verify|check]" >&2; exit 2 ;;
esac
: "${QWEN4_TEST_MODEL:?set EXL3 directory}" "${QWEN4_LORA:?set PEFT directory}" "${QWEN4_ENGRAM:?set engram file}"
for path in "$QWEN4_TEST_MODEL"/{config.json,tokenizer.json,model.safetensors.index.json} \
            "$QWEN4_LORA"/adapter_{config.json,model.safetensors} "$QWEN4_ENGRAM"; do
    [[ -s "$path" ]] || { echo "Missing $path" >&2; exit 1; }
done
if pgrep -x engine >/dev/null || pgrep -f '(^|/| )serve[.]py( |$)' >/dev/null; then
    echo "A worker or server is already running. Use an idle test host." >&2
    exit 1
fi
if [[ ! -e /dev/dri/renderD128 ]] && ! compgen -G '/dev/dri/renderD*' >/dev/null; then
    echo "A DRM render device is required" >&2
    exit 1
fi
export ENGINE_KV_Q8=1 ENGINE_DENSE_SQ=5
export QWEN4_TOKENIZER="$QWEN4_TEST_MODEL/tokenizer.json"
out=${K12_OUT:-build/k12-$mode-$(date -u +%Y%m%dT%H%M%SZ)}
common=(--model "$QWEN4_TEST_MODEL" --engram "$QWEN4_ENGRAM" --lora "$QWEN4_LORA")
run=(.venv/bin/python tools/k12/bench.py "${common[@]}" --out "$out")
case "$mode" in
    verify)
        : "${K12_CASES:?set the original token-ID cases JSON}"
        make build/engine test-k12-shared-sq
        .venv/bin/python -m tools.k12.verify "${common[@]}" --out "$out" \
            --cases "$K12_CASES" --tokens "${K12_TOKENS:-96}"
        ;;
    check)
        mkdir "$out"
        make test-k12-sampling test-grammar test-k12-uma test-lora-vulkan
        make build/lora_test
        .venv/bin/python -m unittest discover -s tests -v
        # Exercise two full chunks and a short tail, including the MTP KV refresh.
        ids=$(.venv/bin/python -c 'print(",".join(str(100 + i % 2000) for i in range(2051)))')
        for opt in base mapped lazy; do
            direct=0; lazy=0
            if [[ $opt == mapped ]]; then direct=1; fi
            if [[ $opt == lazy ]]; then lazy=1; fi
            ENGINE_Q4_DIRECT_EMBED=$direct ENGINE_LAZY_STAGING=$lazy \
              build/engine "${common[@]}" --lora-scale 1 --capacity 49152 --chunk 1024 \
                --spec-k 3 --mtp-vocab 65536 --ids "$ids" --prefill --gen 32 \
                --logits "$out/$opt.bin" > "$out/$opt.ids" 2> "$out/$opt.log"
            [[ -s "$out/$opt.ids" && $(stat -c %s "$out/$opt.bin") == 993280 ]]
            cmp "$out/base.bin" "$out/$opt.bin"
            cmp "$out/base.ids" "$out/$opt.ids"
        done
        ;;
    long) "${run[@]}" --suite prefill --length 47566 --tokens 32 --repeat 1 --warmup 0 ;;
    sample) make test-k12-sampling; "${run[@]}" --suite smoke --temperature 0.7 ;;
    trace) ENGINE_PLE_TRACE=1 "${run[@]}" --suite prefill --timing --repeat 1 --warmup 0 ;;
    uma) ENGINE_Q4_DIRECT_EMBED=1 "${run[@]}" --suite prefill ;;
    *) "${run[@]}" --suite "$mode" ;;
esac
echo "Results in $out"
