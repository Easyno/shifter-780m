"""Exercise the driver with deterministic protocol fixtures, never report them as measurements."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.k12 import bench


class Driver(unittest.TestCase):
    def test_matrix(self):
        cases = list(bench.matrix("all"))
        self.assertEqual(len(cases), len(set(cases)))
        self.assertEqual({c[0] for c in cases}, set(range(5)))
        self.assertEqual({c[1] for c in cases}, {16384, 24576, 32768, 49152, 65536})
        self.assertEqual({c[4] for c in bench.matrix("prefill")}, {1024, 2048, 4096})

    def test_lookup_cannot_draft_for_k0_control(self):
        flags = dict(ENGINE_PROMPT_LOOKUP="3", ENGINE_PROMPT_LOOKUP_MIN="2",
                     ENGINE_MTP_VOCAB_FILE="other.txt", ENGINE_KV_Q4="1", QWEN4_QSA_WINDOW="1")
        with patch.dict("os.environ", flags, clear=True):
            env = bench.worker_env(ENGINE_SPEC_CONF=bench.CONF["default"])
            self.assertFalse(flags.keys() & env.keys())
            self.assertEqual(env["ENGINE_KV_Q8"], "1")
            self.assertEqual(env["ENGINE_DENSE_SQ"], "5")
            self.assertEqual(env["ENGINE_SPEC_CONF"], "0.40,0.15,0.25")

    def test_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            worker = path / "worker"
            worker.write_text("""#!/usr/bin/env python3
import json, os, sys
k = int(sys.argv[sys.argv.index('--spec-k') + 1])
print(json.dumps(dict(ready=True, spec_k=k, capacity=49152, kv_row_bytes=272, vocab=248320)), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    op = r['op']
    result = dict(ok=True)
    if op == 'mtp_profile':
        result = dict(max_k=4, shortlist=65536)
    elif op == 'feed':
        print(json.dumps(dict(progress=True)))
        result = dict(pos=len(r['ids']), seconds=1)
    elif op == 'next_spec':
        if k:
            result = dict(toks=[1,2], drafted=2, accepted=1, draft_ms=1, verify_ms=2,
                          rollback_commit_ms=3, rollback_gpu_ms=2)
        else:
            result = dict(toks=[1 if r['max'] == 2 else 2], drafted=0, accepted=0)
    elif op == 'mem_info':
        result = dict(allocated_bytes=50)
    print(json.dumps(result), flush=True)
""")
            worker.chmod(0o700)
            args = SimpleNamespace(engine=worker, out=path, order=path, model=path, engram=path,
                                   lora=path, tokens=2, warmup=1, repeat=1, temperature=0, suite="smoke", timing=False)
            bench.run(args, {"ko": [4, 5]}, None)
            rows = json.loads((path / "results.json").read_text())
            self.assertEqual(len(rows), 3)
            with (path / "results.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            self.assertIsNone(rows[0]["acceptance"])
            self.assertEqual(rows[1]["acceptance"], 0.5)
            self.assertEqual(rows[2]["rollback_gpu_ms"], 2)
            self.assertTrue(all(r["greedy_match"] for r in rows))

    def test_adaptive_comparison(self):
        rows = [dict(worker=w, k=3, shortlist=65536, order="ko", policy=policy, chunk=1024,
                     category=c, greedy_match=True, generation_tps=rate)
                for w, policy, rates in [(0, "short", [3, 3, 100]), (1, "default", [5, 6, 6])]
                for c in ("ko", "code") for rate in rates]
        self.assertEqual(bench.compare(rows)[0]["policy"], "default")
        rows[-1]["greedy_match"] = None
        self.assertFalse(bench.compare(rows)[1]["eligible"])

    def test_mismatch_fails_after_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = SimpleNamespace(out=Path(tmp), suite="smoke", temperature=0)
            def fixture(args, config, prompts, table, index):
                yield dict(k=config[0], category="ko", rep=0, tokens=[index])
            with patch.object(bench, "execute", fixture), self.assertRaises(SystemExit):
                bench.run(a, {}, None)
            self.assertFalse(json.loads((a.out / "results.json").read_text())[1]["greedy_match"])
