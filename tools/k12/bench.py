"""Sequential K12 worker benchmarks. Never attach to an existing server."""
import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from statistics import median
import sys
from time import perf_counter

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shifter_serve.tool_grammar import token_byte_table

CAPACITY = 49152
STOP = [248044, 248046]
TIMES = ("draft_ms", "verify_ms", "rollback_gpu_ms", "rollback_commit_ms", "full_commit_ms")
CONF = {"default": "0.40,0.15,0.25", "short": "0.55,0.25,0.35",
        "long": "0.25,0.10,0.15", "fixed": "0"}
PROMPTS = {
    "ko": "지역 도서관에서 진행할 어린이 과학 수업 계획을 우리말로 자세히 작성해 주세요.",
    "en": "Explain how an operating system serves a file read, from the page cache to the SSD.",
    "code": "Write a Python LRU cache with a capacity limit and tests for eviction and duplicate keys.",
    "tools": "Use the weather tool with parameter city to check the weather in 서울. Return a tool call.",
}


def matrix(suite):
    # Include production and K=0 controls without taking a full Cartesian product.
    yield 0, 65536, "default", "base", 1024
    yield 3, 65536, "default", "base", 1024
    if suite == "prefill":
        for chunk in (2048, 4096):
            yield 3, 65536, "default", "base", chunk
        return
    yield 3, 65536, "default", "ko", 1024
    if suite in ("mtp", "all"):
        for k in (1, 2, 4):
            for order in ("base", "ko"):
                yield k, 65536, "default", order, 1024
    if suite in ("confidence", "all"):
        for policy in ("short", "long", "fixed"):
            yield 3, 65536, policy, "ko", 1024
    if suite in ("vocab", "all"):
        for size in (16384, 24576, 32768, 49152):
            for order in ("base", "ko"):
                yield 3, size, "default", order, 1024


def snapshot(pid):
    def fields(filename):
        return {parts[0].rstrip(":"): int(parts[1]) for line in Path(filename).read_text().splitlines()
                if len(parts := line.split()) > 1 and parts[1].isdigit()}
    status = fields(f"/proc/{pid}/status")
    io = fields(f"/proc/{pid}/io")
    mem = fields("/proc/meminfo")
    vm = fields("/proc/vmstat")
    return dict(rss_kib=status["VmRSS"], peak_kib=status["VmHWM"], swap_kib=status["VmSwap"],
                available_kib=mem["MemAvailable"], read_bytes=io["read_bytes"], rchar=io["rchar"],
                pgmajfault=vm["pgmajfault"], pswpin=vm["pswpin"], pswpout=vm["pswpout"])


def watch(pid, path, done):
    """Include startup and reclaim pressure even if the worker fails to say hello."""
    start = perf_counter()
    with path.open("x") as f:
        while not done.is_set():
            try:
                row = snapshot(pid)
            except (OSError, KeyError):
                return  # worker has exited
            for resource in ("memory", "io"):
                try:
                    lines = Path(f"/proc/pressure/{resource}").read_text().splitlines()
                except OSError:
                    continue
                for line in lines:
                    kind, avg10, *_ = line.split()
                    row[f"{resource}_{kind}_avg10"] = float(avg10.split("=")[1])
            print(json.dumps(dict(seconds=perf_counter() - start, **row)), file=f, flush=True)
            done.wait(1)


def request(proc, op=None, **kw):
    if op:
        proc.stdin.write(json.dumps(dict(op=op, **kw)) + "\n")
        proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker stopped during {op or 'startup'}, see engine log")
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError(f"{op}: {msg['error']}")
        if not msg.get("progress"):
            return msg


def encode(tok, category, length):
    body = PROMPTS[category]
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        add_special_tokens=False).ids
    ids = tok.encode(body, add_special_tokens=False).ids
    if length:
        n = length - len(prefix) - len(suffix)
        if n < len(ids):
            raise ValueError("input length is too short")
        filler = tok.encode("자료를 검토합니다. " + body + "\n", add_special_tokens=False).ids
        ids = (filler * (n // len(filler) + 1))[:n - len(ids)] + ids
    return prefix + ids + suffix


def measure(proc, ids, category, limit, temp, seed):
    request(proc, "reset")
    before = snapshot(proc.pid)
    start = perf_counter()
    fed = request(proc, "feed", ids=ids)
    if fed["pos"] != len(ids) or fed["seconds"] <= 0:
        raise RuntimeError("invalid feed result")
    grammar = None
    if category == "tools":
        grammar = dict(trigger=248058, tools=[dict(name="weather", params=["city"], required=["city"])])
    request(proc, "begin", temperature=temp, seed=seed, top_k=40, top_p=0.95, stop=STOP, grammar=grammar)
    if grammar:
        if request(proc, "next", force_token=248058)["tok"] != 248058:
            raise RuntimeError("tool grammar trigger failed")
    t0 = perf_counter()
    tokens = []
    sums = dict.fromkeys(TIMES, 0.0)
    rounds = drafted = accepted = partial = empty = 0
    while len(tokens) < limit:
        result = request(proc, "next_spec", max=limit - len(tokens))
        if not tokens:
            first = perf_counter()
        new = result["toks"]
        d, a = result["drafted"], result["accepted"]
        if not new or len(tokens) + len(new) > limit or not 0 <= a <= d:
            raise RuntimeError("invalid next_spec result")
        if "rollback_commit_ms" in result and "rollback_gpu_ms" not in result:
            raise RuntimeError("missing rollback GPU timestamps")
        if d and ("draft_ms" not in result or "verify_ms" not in result):
            raise RuntimeError("missing MTP timing instrumentation")
        tokens.extend(new)
        drafted += d
        accepted += a
        rounds += 1
        empty += int(not d and "draft_ms" in result)
        partial += int("rollback_commit_ms" in result)
        for key in TIMES:
            sums[key] += result.get(key, 0)
        if tokens[-1] in STOP:
            break
    end = perf_counter()
    after = snapshot(proc.pid)
    mem = request(proc, "mem_info")
    stats = {key: after[key] - before[key] for key in ("read_bytes", "rchar", "pswpin", "pswpout", "pgmajfault")}
    stats.update({key: after[key] for key in ("rss_kib", "peak_kib", "swap_kib", "available_kib")})
    return dict(category=category, seed=seed, temperature=temp, prompt=len(ids),
                prefill_s=fed["seconds"], prefill_tps=len(ids) / fed["seconds"], ttft_s=first - start,
                generated=len(tokens), generation_s=end - t0, generation_tps=len(tokens) / (end - t0),
                rounds=rounds, empty_drafts=empty, accepted=accepted, drafted=drafted, rollbacks=partial,
                acceptance=accepted / drafted if drafted else None, tokens=tokens,
                allocated_bytes=mem["allocated_bytes"], **sums, **stats)


def worker_env(**overrides):
    # Prompt lookup can draft even at K=0. Keep both reference and MTP
    # runs on the original K12 paths, independent of the calling shell.
    env = dict(os.environ, ENGINE_KV_Q8="1", ENGINE_DENSE_SQ="5", **overrides)
    for key in ("ENGINE_MTP_VOCAB_FILE", "ENGINE_PROMPT_LOOKUP", "ENGINE_PROMPT_LOOKUP_MIN",
                "ENGINE_KV_Q4", "QWEN4_QSA_WINDOW"):
        env.pop(key, None)
    return env


def execute(args, config, prompts, table, index, *, lora_scale=1):
    k, size, policy, order, chunk = config
    env = worker_env(ENGINE_MTP_PROFILE="1", ENGINE_SPEC_CONF=CONF[policy])
    if order == "ko":
        env["ENGINE_MTP_VOCAB_FILE"] = str(args.order)
    cmd = [args.engine, "--serve", "--model", args.model, "--engram", args.engram,
           "--capacity", str(CAPACITY),
           "--chunk", str(chunk), "--spec-k", str(k), "--mtp-vocab", str(size)]
    if lora_scale is not None:
        cmd.extend(["--lora", args.lora, "--lora-scale", str(lora_scale)])
    if args.timing:
        cmd.append("--timing")
    start = perf_counter()
    with (args.out / f"worker-{index}.log").open("x") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, stderr=log)
        done = threading.Event()
        watcher = threading.Thread(target=watch, args=(proc.pid, args.out / f"pressure-{index}.jsonl", done))
        watcher.start()
        try:
            hello = request(proc)
            startup = perf_counter() - start
            loaded = snapshot(proc.pid)
            info = request(proc, "mtp_profile")
            if (not hello.get("ready") or hello["spec_k"] != k or hello["capacity"] != CAPACITY
                    or hello["kv_row_bytes"] != 272 or hello["vocab"] != 248320
                    or k > info["max_k"] or (k and info["shortlist"] != size)):
                raise RuntimeError(f"worker settings differ: {hello}, {info}")
            if table:
                if not request(proc, "token_table", **table).get("ok"):
                    raise RuntimeError("missing tool grammar support")
            for rep in range(-args.warmup, args.repeat):
                for category, ids in prompts.items():
                    row = measure(proc, ids, category, args.tokens, args.temperature, 771 + rep)
                    if rep >= 0:
                        yield dict(worker=index, k=k, shortlist=size if k else 0, policy=policy,
                                   confidence=CONF[policy], order=order, chunk=chunk, rep=rep,
                                   load_s=startup, load_peak_kib=loaded["peak_kib"],
                                   load_read_bytes=loaded["read_bytes"], **row)
            request(proc, "reset")
            trimmed = request(proc, "trim_kv", keep=0)
            (args.out / f"worker-{index}.json").write_text(json.dumps(
                dict(hello=hello, profile=info, loaded=loaded, trimmed=trimmed), indent=2))
        finally:
            done.set()
            watcher.join()
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"worker exited {proc.returncode}")


def compare(rows):
    """Rank tested settings on paired greedy prompts, never change a running server."""
    summary = []
    for worker in sorted({r["worker"] for r in rows}):
        subset = [r for r in rows if r["worker"] == worker]
        groups = {name: [r for r in subset if r["category"] == name]
                  for name in sorted({r["category"] for r in subset})}
        rates = {name: median(r["generation_tps"] for r in group) for name, group in groups.items()}
        eligible = (all(r["greedy_match"] is True for r in subset)
                    and all(len(g) >= 3 for g in groups.values()))
        params = {key: subset[0][key] for key in ("worker", "k", "shortlist", "policy", "order", "chunk")}
        summary.append(dict(**params, eligible=eligible, median_tps=rates,
                            balanced_tps=len(rates) / sum(1 / rate for rate in rates.values())))
    return sorted(summary, key=lambda r: (r["eligible"], r["balanced_tps"]), reverse=True)


def run(args, prompts, table):
    reference, rows = {}, []
    with (args.out / "results.csv").open("x", newline="") as f:
        for i, config in enumerate(matrix(args.suite)):
            print("worker", i, config, flush=True)
            for row in execute(args, config, prompts, table, i):
                key = row["category"], row["rep"]
                if not row["k"]:
                    reference[key] = row["tokens"]
                row["greedy_match"] = row["tokens"] == reference[key] if args.temperature == 0 else None
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=[k for k in row if k != "tokens"], extrasaction="ignore")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
                temp = args.out / "results.tmp"
                temp.write_text(json.dumps(rows, indent=2, allow_nan=False))
                temp.replace(args.out / "results.json")
    if any(r["greedy_match"] is False for r in rows):
        raise SystemExit("greedy token mismatch, inspect results.json before considering any change")
    (args.out / "summary.json").write_text(json.dumps(compare(rows), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "engram", "lora", "out"):
        ap.add_argument("--" + flag, type=Path, required=True)
    ap.add_argument("--engine", type=Path, default=ROOT / "build/engine")
    ap.add_argument("--order", type=Path, default=ROOT / "vocab/qwen4_mtp_ko.txt")
    ap.add_argument("--suite", choices=["smoke", "mtp", "confidence", "vocab", "prefill", "all"], default="smoke")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--length", type=int, default=0)
    ap.add_argument("--timing", action="store_true", help="include engine feed timestamps in worker logs")
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    if (a.repeat < 1 or a.warmup < 0 or a.tokens < 2 or not 0 <= a.temperature <= 2 or
            a.length < 0 or a.length + a.tokens + 1 > CAPACITY):
        ap.error("invalid run size, sampling temperature or context")
    if not a.engram.is_file() or not a.engine.is_file():
        ap.error("missing engram or engine")
    tokenizer = a.model / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    categories = ["ko"] if a.suite == "prefill" else PROMPTS
    prompts = {name: encode(tok, name, a.length or (8192 if a.suite == "prefill" else 0))
               for name in categories}
    if max(map(len, prompts.values())) + a.tokens + 1 > CAPACITY:
        ap.error("prompt plus generation exceeds 48K")
    table = None
    if "tools" in prompts:
        if tok.token_to_id("<tool_call>") != 248058:
            ap.error("unexpected Qwen4 tool trigger")
        byte_table = token_byte_table(json.loads(tokenizer.read_text()), 248320)
        if not byte_table:
            ap.error("tool workload requires a ByteLevel BPE tokenizer")
        data, special = byte_table
        table = dict(bytes_b64=[base64.b64encode(b).decode() for b in data], special=special)
    a.out.mkdir(parents=True, exist_ok=False)
    files = [a.engine, a.order, tokenizer, a.model / "config.json", a.lora / "adapter_config.json",
             a.lora / "adapter_model.safetensors"]
    overrides = {k: os.getenv(k) for k in ("ENGINE_Q4_DIRECT_EMBED", "ENGINE_LAZY_STAGING",
                                           "ENGINE_GDN_SPL", "ENGINE_PLE_TRACE", "ENGINE_NO_PLE_EARLY")}
    manifest = dict(args=vars(a), overrides=overrides,
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    run(a, prompts, table)


if __name__ == "__main__":
    main()
