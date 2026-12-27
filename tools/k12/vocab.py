"""Reproduce the K12 shortlist from pinned public texts. No model or GPU needed."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from build_mtp_vocab import DEFAULT_ORDER_FIRST, SPECIAL, count

BASE = "cc0c9012f645ee3d9a46eb6f836b8f43d5a69878"
SIZES = (16384, 24576, 32768, 49152, 65536)
DEFAULT = [DEFAULT_ORDER_FIRST] + [i for i in range(131072) if i != DEFAULT_ORDER_FIRST]
BLOBS = {
    "tokenizer_config.json": ("BroWang1/ai-archive", "3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca"),
    "k12-vocab.json": ("BroWang1/ai-archive", "c36b3f76fb349636411f482a284d25df1bf7fdd1"),
    "k12-merges.txt": ("johnfink8/sfnx", "8a3e6bda772e39bf37ee230954da5fd472ad2e01"),
    "ratings_train.txt": ("e9t/nsmc", "ac0dba272895dc1d0b3dd5f11afbeaeb7abe7876"),
    "ratings_test.txt": ("e9t/nsmc", "b6cfcd8cd1557bcd9bf06617b0e429ed73e9a367"),
    **{name + ".md": ("kubernetes/website", blob) for name, blob in {
        "deployment": "422016efc51e0bc375e69fc2dc389a4e3506de34",
        "images": "6af4af42815b5ecd25fa672d5b14a996a32cbdd6",
        "service": "5dd4bb052c7464c22101675cb531bbde02001d4f",
        "volumes": "39aa4f94656f340d237bb1613209cd8919542841",
        "components": "099c988128d3b56f822bb297eb304e3e22cdc66a",
        "nodes": "11f428854f67e344a34c25d542dcb2b6c26a79e5",
    }.items()},
}


def sources(folder, fetch):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (repo, blob) in BLOBS.items():
        path = folder / name
        if not path.exists() and fetch:
            data = subprocess.check_output(["gh", "api", f"repos/{repo}/git/blobs/{blob}",
                                            "-H", "Accept: application/vnd.github.raw+json"])
            with path.open("xb") as f:
                f.write(data)
        if subprocess.check_output(["git", "hash-object", path], text=True).strip() != blob:
            raise ValueError(f"unexpected source content: {path}")


def tokenizer(folder, local):
    vocab = folder / "k12-vocab.json"
    merges = folder / "k12-merges.txt"
    # The archived Qwen4 tokenizer-compat LFS object uses CRLF and a final newline.
    raw = (merges.read_text().rstrip("\n") + "\n").replace("\n", "\r\n").encode()
    if sha256(raw).hexdigest() != "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd":
        raise ValueError("Qwen4 merges mismatch")
    added = json.loads((folder / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    if local:
        tok = Tokenizer.from_file(str(local))
        if tok.get_vocab(with_added_tokens=False) != json.loads(vocab.read_text()):
            raise ValueError("Qwen4 vocabulary mismatch")
        for i, token in added.items():
            if tok.token_to_id(token["content"]) != int(i):
                raise ValueError("Qwen4 control token mismatch")
        return tok
    tok = Tokenizer(models.BPE.from_file(str(vocab), str(merges), ignore_merges=True))
    pattern = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
               r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)])
    for i, token in added.items():
        tok.add_tokens([AddedToken(**token)])
        if tok.token_to_id(token["content"]) != int(i):
            raise ValueError("unexpected special token order")
    return tok


def split(folder):
    samples = json.loads(Path(__file__).with_name("answers.json").read_text())
    for part, docs, code, english in [
        ("train", ["deployment", "images", "service", "volumes"], "tools/qwen4_ref.py", "ARCHITECTURE.md"),
        ("test", ["components", "nodes"], "tools/bench_ctx_curve.py", "SERVING.md"),
    ]:
        group = samples[part]
        group["technical"] = [(folder / (name + ".md")).read_text() for name in docs]
        lines = (folder / f"ratings_{part}.txt").read_text().splitlines()[1:]
        group["general"] = [line.split("\t")[1] for line in lines]
        for category, path in [("code", code), ("english", english)]:
            group[category] = [subprocess.check_output(["git", "show", f"{BASE}:{path}"],
                                                       cwd=ROOT, text=True)]
    for part, paths in [("train", ["shifter_serve/engine.py", "src/main.cpp", "tools/eval_compaction.py"]),
                        ("test", ["tools/trace_compare.py", "src/vision.cpp"])]:
        for path in paths:
            samples[part]["code"].append(subprocess.check_output(["git", "show", f"{BASE}:{path}"],
                                                                  cwd=ROOT, text=True))
    seen = set()
    for part in ("train", "test"):
        for name, rows in samples[part].items():
            clean = []
            for row in rows:
                key = " ".join(unicodedata.normalize("NFKC", row).casefold().split())
                if key and key not in seen:
                    seen.add(key)
                    clean.append(row)
            samples[part][name] = clean
    return samples


def rank(train):
    weights = dict(general=4, technical=3, assistant=1, tools=1, english=2, code=2)
    score = Counter()
    for name, freq in train.items():
        total = sum(freq.values())
        for i, n in freq.items():
            if 0 <= i < 248044:
                score[i] += weights[name] * n / total
    for r, i in enumerate(DEFAULT):
        score[i] += 0.004 * sum(weights.values()) / (r + 100)
    # Keep a floor of 75% of the baseline at every tested size, including byte fallback.
    order = dict.fromkeys(DEFAULT[:4096])
    candidates = iter(sorted(score, key=lambda i: (-score[i], i)))
    for size in SIZES:
        limit = size - len(SPECIAL)
        order.update(dict.fromkeys(DEFAULT[:limit * 3 // 4]))
        while len(order) < limit:
            order[next(candidates)] = None
    return list(order)[:SIZES[-1] - len(SPECIAL)]


def coverage(order, test):
    result = {}
    for size in SIZES:
        selected = set(SPECIAL) | set(order[:size - len(SPECIAL)])
        if len(selected) != size:
            raise ValueError("duplicate, reserved or missing IDs")
        result[size] = {key: sum(n for i, n in freq.items() if i in selected)
                        for key, freq in test.items()}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "build/k12-data")
    ap.add_argument("--fetch", action="store_true", help="get missing pinned Git blobs via gh")
    ap.add_argument("--tokenizer", type=Path, help="actual EXL3 tokenizer.json")
    ap.add_argument("--out", type=Path, default=ROOT / "build/k12-ko.txt")
    args = ap.parse_args()
    sources(args.data, args.fetch)
    tok = tokenizer(args.data, args.tokenizer)
    samples = split(args.data)
    train = {k: count(tok, v) for k, v in samples["train"].items()}
    order = rank(train)
    test = {k: count(tok, v) for k, v in samples["test"].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("# Qwen4 K12 proposal order, see docs/k12-optimization.md\n" +
                        "".join(f"{i}\n" for i in order))
    result = dict(tokens={k: sum(v.values()) for k, v in test.items()},
                  documents={p: {k: len(v) for k, v in rows.items()} for p, rows in samples.items()},
                  default=coverage(DEFAULT, test), korean=coverage(order, test),
                  sha256=sha256(args.out.read_bytes()).hexdigest(),
                  tokenizer=sha256(args.tokenizer.read_bytes()).hexdigest() if args.tokenizer else "Qwen4 BPE")
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print("size order", *test)
    for n in SIZES:
        for name in ("default", "korean"):
            print(n, name, *(f"{100 * hits / result['tokens'][k]:.2f}" for k, hits in result[name][n].items()))


if __name__ == "__main__":
    main()
