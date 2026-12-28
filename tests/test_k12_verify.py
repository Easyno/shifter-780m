import io
from contextlib import redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.k12 import verify


class Verify(unittest.TestCase):
    def test_exact_inputs(self):
        cases = {"ko2": [1] * 90, **{str(i): [i, i + 1] for i in range(6)}}
        self.assertEqual(verify.prompts_from(cases, 96)["case/ko2"], cases["ko2"])
        for change in ({"ko2": [1] * 91}, {"0": [1, 2]}, {"1": [True]}, {"2": [248320]}):
            with self.assertRaises(ValueError):
                verify.prompts_from({**cases, **change}, 96)

    def test_widths(self):
        report = "".join(f"check-verify T={t} (pos=90): verify=1 ms maxKL=0 argmax=OK | "
                         f"rollback(keep=1)=1 ms nextKL=0 argmax=OK\n" for t in range(2, 6))
        diagnostics = "\n".join(f"  T={t} per-tok KL:" + "".join(
            f" [{i}]=0.00e+00(148726/148726)" for i in range(t)) for t in range(2, 6))
        self.assertTrue(verify.widths_ok(report, diagnostics))
        for bad in ("", diagnostics.replace("0.00e+00", "nan"), diagnostics.replace("148726/", "58/"),
                    diagnostics.replace("148726", "58")):
            self.assertFalse(verify.widths_ok(report, bad))
        for bad in (report.replace("OK |", "DIFF |"), report.replace("OK\n", "DIFF\n"),
                    report.replace("nextKL=0", "nextKL=nan"), report.replace("T=4", "T=3"),
                    report.replace("pos=90", "pos=91")):
            self.assertFalse(verify.widths_ok(bad, diagnostics))

    def test_matrix_and_failures(self):
        for fault in ("none", "mismatch", "zero", "no_drafts", "control"):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                def worker(args, config, prompts, table, index, *, lora_scale):
                    k, _, _, order, _ = config
                    tokens = [332, 148726, 3, 4, 5, 6]
                    if fault == "control":
                        tokens[0] = 7
                    if fault == "mismatch" and k and order == "ko":
                        tokens[1] = 58
                    if fault == "zero" and lora_scale == 0:
                        tokens.pop()
                    yield dict(k=k, category="case/ko2", order=order, tokens=tokens,
                               drafted=0 if fault == "no_drafts" else k)
                args = SimpleNamespace(out=Path(tmp))
                prompts = {"case/ko2": [1] * 90}
                with patch.object(verify.bench, "execute", worker), patch.object(
                        verify, "check_widths", return_value=True), redirect_stdout(io.StringIO()):
                    if fault == "none":
                        verify.replay(args, prompts)
                    else:
                        with self.assertRaises(SystemExit):
                            verify.replay(args, prompts)
                rows = list(map(json.loads, (args.out / "replay.jsonl").read_text().splitlines()))
                self.assertEqual(len(rows), 9)
                if fault == "mismatch":
                    self.assertEqual(rows[-1]["divergence"], dict(index=1, expected=148726, actual=58))
                if fault == "zero":
                    self.assertEqual(rows[3]["zero_vs_off"]["index"], 5)
