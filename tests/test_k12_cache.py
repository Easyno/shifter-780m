import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shifter_serve.engine import k12_cache_fingerprint, prefix_key
from test_sessions import SimWorker, make_engine


class Cache(unittest.TestCase):
    @patch.dict(os.environ, ENGINE_K12_PIN_TOKENS="512")
    def test_variable_tail_and_exact_match(self):
        worker = SimWorker()
        engine = make_engine([worker])
        stable = list(range(512))
        for tail in [1, 2]:
            prompt = stable + [tail] * 12 + [9]
            worker.fed = 0
            engine.prepare(prompt, sys_split=524)
            self.assertEqual(worker.fed, 525 if tail == 1 else 13)
            self.assertEqual(worker.seq, prompt)
            self.assertFalse(worker.corrupt)
        worker.fed = 0
        engine.prepare([7] + stable[1:] + [3] * 13, sys_split=524)
        self.assertEqual(worker.fed, 525)

    @patch.dict(os.environ, ENGINE_K12_PIN_TOKENS="512")
    def test_disk_lazy_and_fingerprint(self):
        worker = SimWorker()
        engine = make_engine([worker])
        with tempfile.TemporaryDirectory() as folder:
            engine.cache_dir = folder
            for fp in (engine.model_fp, "different-lora"):
                tokens = list(range(512))
                key = prefix_key(fp, tokens)
                (Path(folder) / (key + ".kv")).touch()
                (Path(folder) / (key + ".json")).write_text(json.dumps(
                    dict(version=1, model_fp=fp, tokens=tokens)))
            with patch.object(engine, "call") as call:
                engine._load_disk_cache()
                call.assert_not_called()
            self.assertEqual(len(engine.disk_pins), 1)
            self.assertFalse(engine.pinned)
            order = Path(folder) / "order"
            with patch.dict(os.environ, ENGINE_MTP_VOCAB_FILE=str(order)):
                order.write_text("1")
                old = k12_cache_fingerprint("adapter", 3, 65536, "")
                order.write_text("2")
                self.assertNotEqual(old, k12_cache_fingerprint("adapter", 3, 65536, ""))
                self.assertNotEqual(old, k12_cache_fingerprint("adapter", 3, 32768, ""))

    @patch.dict(os.environ, ENGINE_K12_PIN_TOKENS="65536")
    def test_reject_oversize(self):
        with self.assertRaises(ValueError):
            make_engine([SimWorker()])

    @patch.dict(os.environ, ENGINE_K12_PIN_TOKENS="512")
    def test_kv_format_separates_pins_and_survives_worker_restart(self):
        fps = set()
        for size in (144, 272, 512):
            engine = make_engine([SimWorker(kv_row_bytes=size)])
            initial = engine.model_fp
            fps.add(initial)
            with patch("shifter_serve.engine.subprocess.Popen", return_value=SimWorker(kv_row_bytes=size)):
                engine._recover("restart")
            self.assertIsNone(engine.broken_reason)
            self.assertEqual(engine.model_fp, initial)
        self.assertEqual(len(fps), 3)

    @patch.dict(os.environ, ENGINE_K12_PIN_TOKENS="512")
    def test_replacement_cannot_reuse_q8_pin_identity_for_q4(self):
        engine = make_engine([SimWorker(kv_row_bytes=272)])
        with patch("shifter_serve.engine.subprocess.Popen", return_value=SimWorker(kv_row_bytes=144)):
            engine._recover("changed format")
        self.assertIsNone(engine.p)
        self.assertIn("KV row size changed", engine.broken_reason)
