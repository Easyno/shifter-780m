"""Replay saved prefill IDs on an idle test host via validate.sh verify."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from itertools import zip_longest

from . import bench


def prompts_from(cases, limit):
    if not isinstance(cases, dict) or not isinstance(cases.get("ko2"), list) or len(cases["ko2"]) != 90:
        raise ValueError("expected ko2 with exactly 90 prefill IDs")
    for name, ids in cases.items():
        if (not name or not isinstance(ids, list) or not ids or len(ids) + limit + 1 > bench.CAPACITY
                or any(type(i) is not int or not 0 <= i < 248320 for i in ids)):
            raise ValueError(f"invalid prompt or context length for {name}")
    if len({tuple(ids) for ids in cases.values()}) < 7:
        raise ValueError("include all seven distinct mismatch requests")
    # Exact prefill ID replay, without the synthetic tools benchmark's forced token.
    return {"case/" + name: ids for name, ids in cases.items()}


def difference(expected, actual):
    for i, (ref, got) in enumerate(zip_longest(expected, actual)):
        if ref != got:
            return dict(index=i, expected=ref, actual=got)
    return None


def widths_ok(report, diagnostics):
    # maxKL on stdout uses std::max and can hide a NaN in an individual row.
    per_token = [line for line in diagnostics.splitlines() if "per-tok KL:" in line]
    if len(per_token) != 4:
        return False
    for t, line in enumerate(per_token, 2):
        if f"T={t} per-tok KL:" not in line or re.search("nan|inf", line, re.I):
            return False
        rows = re.findall(r"\[(\d+)\]=[^() ]+\((\d+)/(\d+)\)", line)
        if [int(i) for i, _, _ in rows] != list(range(t)) or any(a != b for _, a, b in rows):
            return False
        if rows[0][1] != "148726":
            return False
    lines = [line for line in report.splitlines() if line.startswith("check-verify ")]
    if len(lines) != 4:
        return False
    for t, line in enumerate(lines, 2):
        if (not line.startswith(f"check-verify T={t} (pos=90):") or line.count("argmax=OK") != 2
                or "DIFF" in line or re.search("nan|inf", line, re.I)):
            return False
    return True


def check_widths(a, prefix, tail):
    # Qwen4 --check-verify reserves five verify IDs and one rollback ID.
    cmd = [a.engine, "--model", a.model, "--engram", a.engram, "--capacity", str(bench.CAPACITY),
           "--chunk", "1024", "--spec-k", "3", "--mtp-vocab", "65536", "--lora", a.lora,
           "--lora-scale", "1", "--check-verify", "--ids", ",".join(map(str, prefix + tail[:6]))]
    env = dict(os.environ, ENGINE_KV_Q8="1", ENGINE_DENSE_SQ="5")
    env.pop("ENGINE_MTP_VOCAB_FILE", None)
    with (a.out / "ko2-widths.log").open("x") as log:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    (a.out / "ko2-widths.txt").write_text(result.stdout)
    return result.returncode == 0 and widths_ok(result.stdout, (a.out / "ko2-widths.log").read_text())


def replay(a, prompts):
    baseline, plain = {}, {}
    failed = False
    with (a.out / "replay.jsonl").open("x") as f:
        for mode, scale in enumerate((None, 0, 1)):
            for i, config in enumerate(bench.matrix("smoke")):
                index = 3 * mode + i
                print("worker", index, "LoRA", scale, config, flush=True)
                for row in bench.execute(a, config, prompts, None, index, lora_scale=scale):
                    name, tokens = row["category"], row["tokens"]
                    if row["k"] == 0:
                        baseline[name] = tokens
                    key = name, row["k"], row["order"]
                    if scale is None:
                        plain[key] = tokens
                    row.update(lora_scale=scale, divergence=difference(baseline[name], tokens),
                               zero_vs_off=difference(plain[key], tokens) if scale == 0 else None)
                    row["unverified"] = bool(row["k"] and not row["drafted"])
                    if row["divergence"] or row["zero_vs_off"] or row["unverified"]:
                        failed = True
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    tail = baseline["case/ko2"]
    if len(tail) < 6 or tail[:2] != [332, 148726]:
        raise SystemExit("ko2 SQ5/LoRA 1 sequential control differs from report or lacks six tokens")
    if not check_widths(a, prompts["case/ko2"], tail) or failed:
        raise SystemExit("verification failed or incomplete, inspect replay.jsonl and ko2-widths.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "engram", "lora", "out", "cases"):
        ap.add_argument("--" + flag, type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=96)
    ap.set_defaults(engine=bench.ROOT / "build/engine", order=bench.ROOT / "vocab/qwen4_mtp_ko.txt",
                    timing=False, temperature=0, warmup=0, repeat=1)
    a = ap.parse_args()
    if a.tokens < 6:
        ap.error("at least six generated tokens required")
    prompts = prompts_from(json.loads(a.cases.read_text()), a.tokens)
    a.out.mkdir(parents=True, exist_ok=False)
    files = [a.engine, a.cases, a.order, a.model / "config.json", a.lora / "adapter_model.safetensors",
             a.lora / "adapter_config.json", a.model / "tokenizer.json"]
    manifest = dict(args=vars(a), sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bench.ROOT, text=True).strip())
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    replay(a, prompts)


if __name__ == "__main__":
    main()
