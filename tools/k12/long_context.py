"""One isolated 8K worker per capture. Audit and compare never load a model."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from contextlib import contextmanager

from . import bench, ko3
from .ko3 import require, save, request

N, LIMIT = 8192, 64
SETTINGS = dict(temperature=0, top_k=40, top_p=.95, stop=bench.STOP, seed=771)
PAIRS = {17: (169966, 271), 22: (328, 149290), 32: (87908, 150684)}
CASES = {
    "8k-k0": (0, 1024, "base", "default"),
    "8k-base": (3, 1024, "base", "default"),
    "8k-final": (3, 1024, "ko", "short"),
    "k3-ko64-default": (3, 1024, "ko", "default"),
    "k3-base64-short": (3, 1024, "base", "short"),
}
for size in (2048, 4096):
    CASES[f"k0-c{size}"] = (0, size, "base", "default")
    CASES[f"8k-c{size}"] = (3, size, "base", "default")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def prompt(package):
    path = package/"fixtures/prompt-8192.json"
    require(digest(path) == "b568bf9da7e9a5bf4a6742dc262cc935c7a54ba169ca9bb78ba215441f94b054",
            "unexpected reconstructed prompt")
    ids = load(path)
    require(len(ids) == N and all(type(x) is int and 0 <= x < 248320 for x in ids), "invalid IDs")
    return ids


def first(left, right):
    require(len(left) == len(right) == LIMIT, "need complete 64-token samples")
    return next((i for i, (a, b) in enumerate(zip(left, right), 1) if a != b), None)


def audit(package):
    prompt(package)
    rows = {}
    for line in (package/"evidence/rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["prompt"] != N:
            continue
        key = (row["name"], row["rep"])
        require(key not in rows and row["seed"] == 771+row["rep"] and row["temperature"] == 0,
                "duplicate or incompatible sample")
        rows[key] = row["tokens"]
    cases = sorted({name for name, _ in rows})
    require(len(rows) == 21 and len(cases) == 7, "unexpected case count")
    for name in cases:
        require(all(rows[name, i] == rows[name, 0] for i in range(3)), "inconsistent repetitions")
    events = load(package/"fixtures/first-divergences.json")
    require(len(events) == 15, "incomplete evidence")
    for event in events:
        rep = event["rep"]
        a, b = (rows[event[field], rep] for field in ("reference", "candidate"))
        n = first(a, b)
        require(n == event["generated_position_1based"] and N+n-1 == event["absolute_token_index_0based"]
                and a[:n-1] == event["common_generation"]
                and (a[n-1], b[n-1]) == (event["reference_id"], event["candidate_id"]), "fixture mismatch")
    return {name: {ref: first(rows[ref, 0], rows[name, 0]) for ref in ("8k-k0", "8k-base", "8k-c2048")}
            for name in cases}


def identity(args):
    p = load(args.package/"fixtures/input-provenance.json")
    paths = {"tokenizer": args.model/"tokenizer.json", "model_config": args.model/"config.json",
             "shortlist_ko": args.order, "bench": bench.ROOT/"tools/k12/bench.py"}
    hashes = {key: digest(path) for key, path in paths.items()}
    require(all(p[key+"_sha256"] == value for key, value in hashes.items()), "model/bench/order mismatch")
    shaders = sorted((args.engine.parent/"spv").glob("*.spv"))
    require(shaders, "missing SPIR-V")
    hashes.update(engine=digest(args.engine), adapter=digest(args.lora/"adapter_model.safetensors"),
                  lora_config=digest(args.lora/"adapter_config.json"),
                  shaders=hashlib.sha256("".join(f"{x.name}:{digest(x)}" for x in shaders).encode()).hexdigest(),
                  prompt=p["prompt_file_sha256"], model=str(args.model.resolve()),
                  engram=str(args.engram.resolve()), detail=args.detail)
    return hashes


@contextmanager
def worker(args):
    k, chunk, order, policy = CASES[args.case]
    for flag, pattern in (("-x","engine"), ("-f",r"(^|/| )serve[.]py( |$)")):
        require(subprocess.run(["pgrep",flag,pattern],stdout=subprocess.DEVNULL).returncode == 1,
                "active engine/server or process check failed")
    env = {key: val for key, val in os.environ.items() if not key.startswith("ENGINE_")}
    env.update(ENGINE_Q4_DIRECT_EMBED="0", ENGINE_LAZY_STAGING="0", ENGINE_KV_Q8="1",
               ENGINE_DENSE_SQ="5", ENGINE_MTP_PROFILE="1", ENGINE_SPEC_CONF=bench.CONF[policy])
    if order == "ko":
        env["ENGINE_MTP_VOCAB_FILE"] = str(args.order.resolve())
    cmd = [args.engine.resolve(), "--serve", "--mtp-trace", "--model", args.model.resolve(),
           "--engram", args.engram.resolve(), "--lora", args.lora.resolve(), "--lora-scale", "1",
           "--capacity", "49152", "--chunk", str(chunk), "--mtp-vocab", "65536", "--spec-k", str(k)]
    if args.detail:
        cmd.append("--verify-detail")
    with (args.out/"worker.log").open("x") as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as proc:
        try:
            info, profile = request(proc), request(proc, "mtp_profile")
            save(args.out/"settings.json", dict(info=info, profile=profile, config=CASES[args.case]))
            require(info["ready"] and info["spec_k"] == k and info["mtp"] == bool(k)
                    and info["kv_row_bytes"] == 272 and info["capacity"] == 49152
                    and info["vocab"] == 248320 and profile["shortlist"] == (65536 if k else 0)
                    and len(profile["confidence"]) == 3 and all(
                        math.isclose(x, float(y), abs_tol=1e-7)
                        for x,y in zip(profile["confidence"], bench.CONF[policy].split(","))), "worker mismatch")
            yield proc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        require(proc.returncode == 0, "worker failed")


def capture(proc, args, ids):
    # Preserve the original warm-up and remaining-token budget, including on the target round.
    bench.measure(proc, ids, "ko", LIMIT, 0, 770)
    fed = ko3.begin(proc, ids, settings=SETTINGS, trace_chunks=args.detail)
    chunks = fed.get("chunks", [])
    if args.detail:
        size = CASES[args.case][1]
        require([c["pos"] for c in chunks] == list(range(size, N+1, size)), "missing native chunk")
    history = dict(initial=chunks[-1]["state"] if chunks else {}, chunks=chunks,
                   logits=fed["logits"], rounds=[])
    save(args.out/"prefill.json", history)
    n = 0
    with (args.out/"rounds.jsonl").open("x") as log:
        while n < LIMIT:
            result = request(proc, "next_spec", max=LIMIT-n)
            result["state"] = ko3.state(proc, result["pos"], args.detail)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            require(result["toks"] and result["toks"][-1] not in bench.STOP, "early stop, inspect rounds.jsonl")
            n += len(result["toks"])
            history["rounds"].append(result)
    return history


def validate(run, target):
    h = run["history"]
    k = CASES[run["case"]][0]
    tokens, source = ko3.validate_rounds(h, k, N, LIMIT, N+target-2)
    require(len(tokens) == LIMIT and h["logits"]["hash"] == h["rounds"][0]["trace"]["before"]["hash"],
            "wrong output length or initial logits")
    for result in h["rounds"]:
        tr = result["trace"]
        require(tr["batch"][0] == tr["before"]["top"], "non-greedy first token")
        for decision in tr.get("decisions", []):
            require(decision["id"] == tr["rows"][decision["row"]]["top"], "non-greedy decision")
    return tokens, source


def prediction(run, target):
    tokens, source = validate(run, target)
    h = run["history"]
    tr = source["trace"] if source else None
    index = N+target-2-tr["start"] if tr else None
    row = tr["rows"][index] if tr else h["logits"]
    returned = next(r["trace"] for r in h["rounds"] if r["pos"] >= N+target)
    require(row["top"] == tokens[target-1], "predictor does not match emitted token")
    return dict(generated=target, token=tokens[target-1], predictor=N+target-2,
                start=tr["start"] if tr else None, row=index, batch=tr["batch"] if tr else [],
                keep=tr["keep"] if tr else None, returned_start=returned["start"],
                pending_at_return=returned["pending_in"], logits=row)


def compare(left, right):
    require(left["identity"] == right["identity"], "different build, model, LoRA or detail")
    a, b = left["history"], right["history"]
    at = first(validate(left, 17)[0], validate(right, 17)[0])
    boundaries = {c["pos"]: c["state"] for c in a["chunks"]}
    states = {c["pos"]: ko3.changes(boundaries[c["pos"]], c["state"])
              for c in b["chunks"] if c["pos"] in boundaries}
    # Compare only the same consumed input prefix, never an uncommitted proposal.
    def committed(h):
        return {row["input_pos"]: row for r in h["rounds"] for row in r["trace"]["rows"][:r["trace"]["keep"]]}
    x, y = committed(a), committed(b)
    stop = N + (at-1 if at else LIMIT)
    events = [dict(pos=p, **ko3.compare(x[p], y[p])) for p in range(N, stop)]
    commits = {r["pos"]: r["state"] for r in a["rounds"]}
    changed = {r["pos"]: ko3.changes(commits[r["pos"]], r["state"]) for r in b["rounds"]
               if r["pos"] in commits and r["pos"] <= stop}
    return dict(cases=[left["case"], right["case"]], first_token_difference=at,
                prefill_logits=[a["logits"], b["logits"]], prefill_states=states,
                prefill_logits_equal=a["logits"]["hash"] == b["logits"]["hash"],
                committed_state_changes=changed,
                first_row_change=next((e for e in events if not e["logits_equal_hash"] or
                                       e.get("first_different_tap")), None),
                first_tap_change=next((e for e in events if e.get("first_different_tap")), None),
                source=[prediction(run, at) for run in (left, right)] if at else None)


def require_equal(report):
    require(report["prefill_states"].get(N) == [] and report["committed_state_changes"].get(N+LIMIT) == [],
            "missing or unequal final states, use --detail")
    require(report["first_token_difference"] is None and report["prefill_logits_equal"]
            and report["first_row_change"] is None and not any(report["prefill_states"].values())
            and not any(report["committed_state_changes"].values()), "8K parity failure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    audit_cmd = commands.add_parser("audit")
    audit_cmd.add_argument("package", type=Path)
    diff = commands.add_parser("compare")
    diff.add_argument("--strict", action="store_true", help="fail on token, logit, tap or target state drift")
    diff.add_argument("inputs", type=Path, nargs=2)
    capture_cmd = commands.add_parser("capture")
    for key in ("package", "model", "engram", "lora", "out"):
        capture_cmd.add_argument("--"+key, type=Path, required=True)
    capture_cmd.add_argument("--engine", type=Path, default=bench.ROOT/"build/engine")
    capture_cmd.add_argument("--order", type=Path, default=bench.ROOT/"vocab/qwen4_mtp_ko.txt")
    capture_cmd.add_argument("--case", choices=CASES, required=True)
    capture_cmd.add_argument("--detail", action="store_true")
    capture_cmd.add_argument("--at", type=int, nargs="+", default=[], help="one-based generated positions to replay")
    capture_cmd.add_argument("--reuse", type=Path, help="previous capture directory for extra replay only")
    args = parser.parse_args()
    if args.op == "audit":
        print(json.dumps(audit(args.package), indent=2))
        return
    if args.op == "compare":
        runs = [load(x/"capture.json") for x in args.inputs]
        report = compare(*runs)
        print(json.dumps(report, indent=2))
        if args.strict:
            for run in runs:
                h = run["history"]
                require(run["identity"]["detail"] and h["initial"] and
                        all(c["state"] for c in h["chunks"]) and all(
                            r["state"] and all(row.get("stages") for row in r["trace"]["rows"])
                            for r in h["rounds"]), "strict comparison requires complete --detail captures")
            require_equal(report)
        return

    ids = prompt(args.package)
    run = dict(identity=identity(args), case=args.case)
    require(all(2 <= n <= LIMIT for n in args.at) and len(set(args.at)) == len(args.at), "bad replay positions")
    require(not args.at or CASES[args.case][0] == 3, "verify replay requires K=3")
    if args.reuse:
        saved = load(args.reuse/"capture.json")
        require(args.at and all(saved[key] == value for key, value in run.items()), "incompatible capture")
        run = saved
    args.out.mkdir(parents=True, exist_ok=False)
    with worker(args) as proc:
        if not args.reuse:
            run["history"] = capture(proc, args, ids)
            save(args.out/"capture.json", run)
        tokens, _ = validate(run, 17)
        save(args.out/"predictors.json", [prediction(run, n) for n in PAIRS])
        originals = [json.loads(line) for line in (args.package/"evidence/rows.jsonl").read_text().splitlines()]
        old = next((r["tokens"] for r in originals if r["name"] == args.case and r["rep"] == 0), None)
        print(json.dumps(dict(case=args.case, changed_from_archive=first(old, tokens) if old else "unmeasured",
                              observed={n: tokens[n-1] for n in PAIRS})))
        for n in args.at:
            _, chosen = validate(run, n)
            report = ko3.replay(proc, run["history"], chosen, args.detail,
                                prompt=ids, common=ids+tokens, settings=SETTINGS)
            report["prediction"] = prediction(run, n)
            save(args.out/f"replay-{n}.json", report)


if __name__ == "__main__":
    main()
