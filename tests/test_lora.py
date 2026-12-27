"""Rank-1 head loader, cache isolation, and optional Qwen4 EXL3 hardware checks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from shifter_serve.engine import Engine, model_fingerprint, prefix_key

ROOT = Path(__file__).resolve().parents[1]
H, V = 2048, 248320
A = "base_model.model.lm_head.lora_A.weight"
B = "base_model.model.lm_head.lora_B.weight"


@unittest.skipUnless((ROOT / "build/lora_test").exists(), "run make test-lora")
class Loader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = Path(cls.tmp.name)
        special = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
                   248056: "<|image_pad|>"}
        cls.tokenizer = dict(model=dict(type="BPE", vocab={str(i): i for i in range(248044)}),
                             added_tokens=[dict(id=i, content=s) for i, s in special.items()])
        (cls.model / "tokenizer.json").write_text(json.dumps(cls.tokenizer))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.cfg = dict(base_model_name_or_path="Qwen/Qwen4-35B-A3B", peft_type="LORA",
                        r=1, lora_alpha=2, target_modules=["lm_head"], bias="none")
        self.header = {A: dict(shape=[1, H], dtype="BF16", data_offsets=[2 * V, 2 * (V + H)]),
                       B: dict(shape=[V, 1], dtype="BF16", data_offsets=[0, 2 * V])}
        self.data = struct.pack("<H", 0xc000) * V + struct.pack("<H", 0x3f80) * H

    def write(self):
        (self.path / "adapter_config.json").write_text(json.dumps(self.cfg))
        header = json.dumps(self.header).encode()
        (self.path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + self.data)

    def load(self, ok=True, path=None):
        self.write()
        p = subprocess.run([ROOT / "build/lora_test", path or self.path, self.model, "0.25"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0 if ok else 1, p.stderr)
        return p.stdout.strip()

    def test_alpha_and_order(self):
        self.assertEqual(self.load(), "0.5 1 -2")
        for dtype, fmt in (("F16", "e"), ("F32", "f")):
            width = struct.calcsize(fmt)
            self.header[A].update(dtype=dtype, data_offsets=[0, width * H])
            self.header[B].update(dtype=dtype, data_offsets=[width * H, width * (H + V)])
            self.data = struct.pack("<" + fmt, 1) * H + struct.pack("<" + fmt, -2) * V
            self.assertEqual(self.load(), "0.5 1 -2")

    def test_reject_config(self):
        for key, value in dict(r=2, base_model_name_or_path="other", lora_alpha=0, use_dora=True,
                               target_modules=["q_proj"], alpha_pattern={"lm_head": 3}).items():
            with self.subTest(key=key), mock.patch.dict(self.cfg, {key: value}):
                self.load(False)

    def test_reject_tensors(self):
        for name, change in [(A, dict(shape=[1, H - 1])), (B, dict(shape=[V + 1, 1])),
                             (B, dict(data_offsets=[0, 2 * V + 1])), (A, dict(dtype="I16"))]:
            with self.subTest(change=change), mock.patch.dict(self.header[name], change):
                self.load(False)
        self.data = self.data[:-1]
        self.load(False)
        self.data = self.data[:-1] + b"\x80\x7f"
        self.load(False)

    def test_reject_tokenizer(self):
        (self.path / "tokenizer.json").write_text(json.dumps(dict(self.tokenizer, added_tokens=[])))
        self.load(False)

    @unittest.skipUnless(os.getenv("QWEN4_LORA"), "optional real adapter")
    def test_adapter(self):
        self.assertEqual(float(self.load(path=os.environ["QWEN4_LORA"]).split()[0]), 0.25)

    @mock.patch.object(Engine, "_spawn")
    def test_cache_and_argv(self, spawn):
        self.write()
        def engine(**kwargs):
            return Engine(str(self.model), 512, "build/engine", **kwargs)
        plain = engine()
        self.assertEqual(plain.model_fp, model_fingerprint(self.model))
        self.assertNotIn("--lora", plain.cmd)
        active = engine(lora=str(self.path))
        self.assertIn("--lora", active.cmd)
        zero = engine(lora=str(self.path), lora_scale=0)
        self.assertEqual(zero.cmd[zero.cmd.index("--lora-scale") + 1], "0")
        self.data = self.data[:-2] + b"\x00\x00"
        self.write()
        changed = engine(lora=str(self.path))
        self.cfg["lora_alpha"] = 1
        self.write()
        updated = engine(lora=str(self.path))
        self.assertEqual(len({prefix_key(e.model_fp, [1, 2]) for e in
                              (plain, active, zero, changed, updated)}), 5)
        with self.assertRaises(ValueError):
            engine(lora=str(self.path), lora_scale=float("nan"))


@unittest.skipUnless(os.getenv("QWEN4_TEST_MODEL") and os.getenv("QWEN4_LORA"), "requires Radeon and EXL3")
class Hardware(unittest.TestCase):
    def test_target_and_verify(self):
        import numpy as np
        cmd = [ROOT / "build/engine", "--model", os.environ["QWEN4_TEST_MODEL"], "--capacity", "49152",
               "--ids", ",".join(str(i) for i in range(100, 116)), "--spec-k", "3"]
        if os.getenv("QWEN4_ENGRAM"):
            cmd += ["--engram", os.environ["QWEN4_ENGRAM"]]
        adapter = ["--lora", os.environ["QWEN4_LORA"]]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "logits"
            def logits(args):
                subprocess.run(cmd + args + ["--logits", file], check=True)
                out = np.fromfile(file, dtype="<f4")
                self.assertEqual(out.size, V)
                self.assertTrue(np.isfinite(out).all())
                return out
            for mode in ([], ["--prefill"]):
                plain = logits(mode)
                self.assertEqual(plain.tobytes(), logits(mode + adapter + ["--lora-scale", "0"]).tobytes())
                self.assertFalse(np.array_equal(plain, logits(mode + adapter)))
            tokens = Path(tmp) / "tokens"
            tokens.write_bytes(struct.pack("<16I", *range(100, 116)))
            ppl = cmd + ["--ppl", tokens, "--ppl-ctx", "16"]
            baseline = subprocess.check_output(ppl, text=True)
            self.assertIn("over 8 tokens", baseline)
            self.assertEqual(baseline, subprocess.check_output(ppl + adapter + ["--lora-scale", "0"], text=True))
            score = subprocess.check_output(ppl + adapter, text=True)
            self.assertRegex(score, r"PPL [0-9]+[.][0-9]+ over 8 tokens")
        report = subprocess.check_output(cmd + adapter + ["--check-verify"], text=True)
        self.assertIn("check-verify T=4 ", report)
        self.assertNotIn("DIFF", report)
        self.assertNotIn("nan", report.lower())
