"""Capture real ko3 next_spec rounds and isolate the predictor of generated token 75."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from .bench import request, ROOT

FIXTURE = ROOT / "investigation/ko3-fixture.json"
F = json.loads(FIXTURE.read_text())
S = F["settings"]
PROMPT = F["prompt_ids"]
COMMON = F["common_context_ids"]
TARGET = 154  # input row, predicts absolute position 155


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    with path.open("x") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


@contextmanager
def worker(args, k):
    env = dict(os.environ, ENGINE_KV_Q8="1", ENGINE_DENSE_SQ="5", ENGINE_MTP_PROFILE="1",
               ENGINE_SPEC_CONF=S["engine_spec_conf"])
    env.pop("ENGINE_MTP_VOCAB_FILE", None)
    cmd = [args.engine, "--serve", "--mtp-trace", "--model", args.model, "--engram", args.engram,
           "--capacity", str(S["capacity"]), "--chunk", str(S["chunk"]), "--spec-k", str(k),
           "--mtp-vocab", str(S["mtp_vocab"])]
    if args.detail:
        cmd.append("--verify-detail")
    with (args.out / f"k{k}.log").open("x") as log:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              text=True, env=env) as proc:
            try:
                info = request(proc)
                profile = request(proc, "mtp_profile")
                save(args.out / f"k{k}-info.json", dict(cmd=list(map(str, cmd)), info=info, profile=profile))
                require(info["ready"] and info["spec_k"] == k and info["kv_row_bytes"] == 272
                        and info["capacity"] == 49152 and info["vocab"] == 248320
                        and (not k or profile["shortlist"] == 65536)
                        and len(profile["confidence"]) == 3
                        and all(math.isclose(a, float(b), abs_tol=1e-7)
                                for a, b in zip(profile["confidence"], S["engine_spec_conf"].split(","))),
                        "unexpected worker settings")
                yield proc
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            require(proc.returncode == 0, "engine did not exit cleanly")


def begin(proc, ids, *, forcing=False, settings=S, trace_chunks=False):
    require(request(proc, "reset")["pos"] == 0, "reset")
    fed = request(proc, "feed", ids=ids, **({"trace_chunks": True} if trace_chunks else {}))
    require(fed["pos"] == len(ids), "feed")
    # A rejected suffix may include a stop ID. The forced step control must
    # evaluate it just like verify_forward, without early termination.
    request(proc, "begin", **{key: settings[key] for key in ("temperature", "seed", "top_k", "top_p")},
            stop=[] if forcing else settings["stop"], grammar=None)
    return fed


def state(proc, pos, detail):
    if not detail:
        return {}
    result = request(proc, "mtp_state")
    require(result["pos"] == pos and result["state"], "unexpected state position")
    return result["state"]


def capture(proc, k, out, detail):
    begin(proc, PROMPT)
    rounds, emitted = [], []
    initial = state(proc, len(PROMPT), detail)
    with (out / f"k{k}.jsonl").open("x") as log:
        while len(emitted) < 75:
            result = request(proc, "next_spec", max=S["limit"]-len(emitted))
            result["state"] = state(proc, result["pos"], detail)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            require(result["toks"], "empty response")
            rounds.append(result)
            emitted.extend(result["toks"])
            if emitted[-1] in S["stop"] or emitted[:74] != F["common_generated_ids"][:len(emitted)]:
                break
    return dict(initial=initial, rounds=rounds)


def validate_rounds(run, k, prompt_len, limit, target):
    """Ignore uncommitted speculative rows covering the target in earlier rounds."""
    tokens, pending, source, previous_hash = [], None, None, None
    for result in run["rounds"]:
        tr = result["trace"]
        pos, batch, keep = tr["start"], tr["batch"], tr["keep"]
        n = len(batch)
        require(pos == prompt_len+len(tokens) and tr["max"] == limit-len(tokens), "round gap/max")
        require(1 <= keep <= n <= k+1 and result["drafted"] == n-1
                and result["accepted"] == keep-1 and result["pos"] == pos+keep
                and result["toks"] == batch[:keep] and result["consumed"] == [True]*keep,
                "unexpected stop, keep or consumed prefix")
        require(all(type(token) is int and 0 <= token < 248320 for token in batch), "invalid draft ID")
        if tokens:
            require(tr["before"]["hash"] == previous_hash, "current logits differ from committed row")
        require(tr["pending_in"] == pending and (pending is None or batch[0] == pending), "pending chain")
        require([r["input_pos"] for r in tr["rows"]] == list(range(pos, pos+n)), "missing row")
        for row in [tr["before"], *tr["rows"]]:
            require(all(math.isfinite(row[key]) for key in ("171280", "180063", "margin", "top_logit")),
                    "invalid logits")
        pending = tr["pending_out"]
        if n > 1:
            decisions = tr["decisions"]
            require(tr["discarded"] == n-keep and tr["path"] == ("full" if keep == n else "partial")
                    and len(decisions) == keep and pending is not None, "invalid commit")
            for i, choice in enumerate(decisions):
                kind = "accept" if i+1 < keep else ("bonus" if keep == n else "correction")
                require(choice == dict(row=i, kind=kind, id=batch[i+1] if i+1 < keep else pending),
                        "invalid decision")
        else:
            require(pending is None and tr["path"] in ("step", "empty-draft-step"), "step with pending")
        if pos <= target < pos+keep:
            source = result
        previous_hash = tr["rows"][keep-1]["hash"]
        tokens.extend(result["toks"])
    return tokens, source


def validate(run, k):
    tokens, source = validate_rounds(run, k, len(PROMPT), S["limit"], TARGET)
    require(len(tokens) >= 75 and PROMPT + tokens[:74] == COMMON and source is not None,
            "missing target or earlier divergence; inspect raw trace")
    return tokens[74], source


def changes(a, b, draft=False):
    return sorted(key for key in a.keys() | b.keys()
                  if key.startswith("draft.") == draft and a.get(key) != b.get(key))


def compare(a, b):
    require(a["input_pos"] == b["input_pos"], "different input positions")
    out = {key: [a[key], b[key]] for key in ("top", "171280", "180063", "margin")}
    for key in ("169966-271", "328-149290", "87908-150684"):
        if key in a and key in b:
            out[key] = [a[key], b[key]]
    out["logits_equal_hash"] = a["hash"] == b["hash"]
    if "stages" in a and "stages" in b:
        require([s[0] for s in a["stages"]] == [s[0] for s in b["stages"]], "incompatible taps")
        out["first_different_tap"] = next(
            ([key, x, y] for (key, x), (_, y) in zip(a["stages"], b["stages"]) if x != y), None)
    return out


def boundaries(serial, history):
    """Compare only accepted inputs, at the same absolute positions."""
    steps = {r["pos"]-1: r for r in serial["rounds"]}
    events = [dict(pos=81, path="prefill", state=changes(history["initial"], serial["initial"]))]
    for result in history["rounds"]:
        t = result["trace"]
        for i, row in enumerate(t["rows"][:t["keep"]]):
            p = row["input_pos"]
            if p > TARGET:
                break
            event = dict(input_pos=p, path=t["path"], start=t["start"], row=i,
                         history_vs_k0=compare(row, steps[p]["trace"]["rows"][0]))
            if i+1 == t["keep"]:
                event["state_after_commit"] = changes(result["state"], steps[p]["state"])
            events.append(event)
    return events


def force(proc, pos, token):
    reply = request(proc, "next", force_token=token)
    require(reply["consumed"] and reply["tok"] == token and reply["pos"] == pos+1, "force step")
    return reply["step"]


def probes(proc, start, batches):
    snap = request(proc, "snapshot", slot=0, kv=True)
    require(snap["ok"] and snap["kv"] and snap["pos"] == start, "snapshot")
    rows = {}
    for batch in batches:
        result = request(proc, "mtp_probe", pos=start, batch=batch)
        require(result["pos"] == start and result["batch"] == batch
                and len(result["rows"]) == len(batch), "probe mismatch")
        rows[len(batch)] = result["rows"]
        restored = request(proc, "restore", slot=0)
        require(restored["ok"] and restored["pos"] == start, "restore")
    request(proc, "free_snapshot", slot=0)
    return rows


HEAD_BATCH = [86576, 13, 271, 550, 13]  # First four observed at B=153. Last ID only for T=5.


def head_widths(proc):
    start = 153
    require(COMMON[start:] == HEAD_BATCH[:2], "wrong ko3 prefix")
    begin(proc, PROMPT, forcing=True)
    for pos in range(len(PROMPT), start):
        force(proc, pos, COMMON[pos])
    batches = probes(proc, start, [HEAD_BATCH[:n] for n in range(2, 6)])
    steps = [force(proc, start+i, token) for i, token in enumerate(HEAD_BATCH)]
    checks = []
    for n, rows in batches.items():
        for i, row in enumerate(rows):
            ref = steps[i]
            diff = compare(row, ref)
            taps = dict(row["stages"])
            valid = all(key in taps for key in ("head.input", "head.a8.header", "head.a8.primary",
                                                "head.a8.residual", "head.pre_lora"))
            ok = (valid and row["input_pos"] == start+i and row["head_bits"] == ref["head_bits"] == 5
                  and row["a8"] == ref["a8"] and row["a8"][0] > 0 and row["a8"][1] > 0
                  and row["pre_lora"] == ref["pre_lora"] and diff["first_different_tap"] is None
                  and diff["logits_equal_hash"] and row["top"] == ref["top"]
                  and (i != 1 or (row["top"] == 171280 and row["margin"] > 0)))
            checks.append(dict(width=n, row=i, ok=ok, **diff))
    return dict(start=start, inputs=HEAD_BATCH, batches=batches, steps=steps, checks=checks,
                passed=all(check["ok"] for check in checks))


def replay(proc, history, selected, detail, *, prompt=PROMPT, common=COMMON, settings=S):
    """Same K=3 engine, fresh prompt feed, then decode exactly up to B."""
    t = selected["trace"]
    start, batch = t["start"], t["batch"]
    begin(proc, prompt, forcing=True, settings=settings)
    points = {r["pos"]: r["state"] for r in history["rounds"]}
    points[len(prompt)] = history["initial"]
    checkpoints = []

    def boundary(p):
        if detail and p in points:
            actual = state(proc, p, True)
            checkpoints.append(dict(pos=p, target=changes(points[p], actual),
                                    draft=changes(points[p], actual, True)))

    boundary(len(prompt))
    for pos in range(len(prompt), start):
        force(proc, pos, common[pos])
        boundary(pos+1)
    if len(batch) > 1:
        clean = probes(proc, start, [batch])[len(batch)]
    steps = []
    for i, token in enumerate(batch):
        steps.append(force(proc, start+i, token))
        if i+1 == t["keep"]:
            boundary(start+i+1)
    if len(batch) == 1:
        clean = steps  # actual path was step; do not invent a verify batch
    rows = []
    for i, (observed, direct, step) in enumerate(zip(t["rows"], clean, steps)):
        rows.append(dict(row=i, input_pos=start+i, committed=i < t["keep"],
                         history_vs_clean=compare(observed, direct), clean_vs_step=compare(direct, step) if len(batch) > 1 else None))
    return dict(start=start, batch=batch, path=t["path"], keep=t["keep"], checkpoints=checkpoints,
                rows=rows, clean=clean, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "engram", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=ROOT/"build/engine")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--head-widths", action="store_true", help="also check B=153, T=2..5 with detail")
    parser.add_argument("--prior", type=Path, help="local JSON with original ko1 and ko2 prompt IDs")
    parser.add_argument("--replay", type=Path, help="saved capture.json; reuse history and only load K=3")
    parser.add_argument("--start", type=int, help="earlier recorded round start B to inspect")
    args = parser.parse_args()
    if args.head_widths:
        args.detail = True
    require(not (args.prior and args.replay), "cannot change prior prompts of saved history")
    args.out.mkdir(parents=True, exist_ok=False)
    identity = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (
        ("engine", args.engine), ("fixture", FIXTURE), ("config", args.model/"config.json"))}
    identity["detail"] = args.detail
    identity["model"] = str(args.model.resolve())
    identity["engram"] = str(args.engram.resolve())
    shaders = sorted((args.engine.parent/"spv").glob("*.spv"))
    require(shaders, "no SPIR-V files next to engine")
    identity["shaders"] = hashlib.sha256(b"".join(
        s.name.encode() + hashlib.sha256(s.read_bytes()).digest() for s in shaders)).hexdigest()
    if args.replay:
        saved = json.loads(args.replay.read_text())
        require(saved["identity"] == identity, "capture identity mismatch")
        serial, history = saved["serial"], saved["history"]
        used_prior = saved["prior"]
    else:
        prior = json.loads(args.prior.read_text()) if args.prior else {}
        used_prior = bool(prior)
        if args.prior:
            require(all(prior.get(name) for name in ("ko1", "ko2")), "missing original ko1/ko2 IDs")

        def warm(proc):
            if prior:
                for name in ("ko1", "ko2"):
                    begin(proc, prior[name])
                    n = 0
                    while n < S["limit"]:
                        toks = request(proc, "next_spec", max=S["limit"]-n)["toks"]
                        require(toks, "empty prior response")
                        n += len(toks)
                        if toks[-1] in S["stop"]:
                            break

        with worker(args, 0) as proc:
            warm(proc)
            serial = capture(proc, 0, args.out, args.detail)
    expected, _ = validate(serial, 0)
    require(expected == 171280, "K=0 control changed")
    with worker(args, 3) as proc:
        if not args.replay:
            warm(proc)
            history = capture(proc, 3, args.out, args.detail)
            save(args.out/"capture.json", dict(identity=identity, prior=bool(prior), serial=serial, history=history))
        actual, source = validate(history, 3)
        selected = source
        if args.start is not None:
            selected = next((r for r in history["rounds"]
                             if r["trace"]["start"] == args.start and args.start <= TARGET), None)
            require(selected is not None, "not an observed start before the divergence")
        report = replay(proc, history, selected, args.detail)
        if args.head_widths:
            head = head_widths(proc)
            save(args.out/"head.json", head)
    tr = source["trace"]
    index = TARGET-tr["start"]
    returned = next(r for r in history["rounds"] if r["pos"] > TARGET+1)["trace"]
    prediction = dict(k0=expected, k3=actual, reproduced=actual == 180063,
                      start=tr["start"], row=index, path=tr["path"],
                      decision=tr["decisions"][index] if "decisions" in tr else "next sample",
                      returned_start=returned["start"], pending_in_at_return=returned["pending_in"])
    report.update(prior=used_prior, detail=args.detail, generated_75=prediction,
                  history_boundaries=boundaries(serial, history))
    events = report["history_boundaries"]
    report["first_tap_change"] = next((e for e in events[1:] if
        e["history_vs_k0"].get("first_different_tap")), None)
    report["first_target_state_change"] = next((e for e in events if
        e.get("state_after_commit") or e.get("state")), None)
    save(args.out/"report.json", report)
    print(json.dumps(report["generated_75"]))
    for row in report["rows"]:
        print(json.dumps(row))
    if args.head_widths:
        require(head["passed"], "head width mismatch; inspect head.json")
        require(actual == expected, "K=3 token 75 differs from K=0")


if __name__ == "__main__":
    main()
