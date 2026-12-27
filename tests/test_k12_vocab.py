import hashlib
import json
import unittest

from tools.k12 import vocab


class Shortlist(unittest.TestCase):
    def test_shipped_order(self):
        path = vocab.ROOT / "vocab/qwen4_mtp_ko.txt"
        report = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), report["sha256"])
        order = [int(line) for line in path.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(len(order), 65536 - 56)
        self.assertEqual(order[:4096], vocab.DEFAULT[:4096])
        self.assertTrue(all(0 <= i < 248044 for i in order))
        for n in vocab.SIZES:
            ids = set(order[:n - 56]) | set(vocab.SPECIAL)
            self.assertEqual(len(ids), n)
            self.assertTrue(set(vocab.DEFAULT[:(n - 56) * 3 // 4]) <= ids)
            for category in report["tokens"]:
                self.assertGreaterEqual(report["korean"][str(n)][category],
                                        report["default"][str(n)][category])

    def test_order_determinism_and_reserved_ids(self):
        freq = {200002: 3, 200001: 3, 248044: 1000}
        order = vocab.rank({"general": freq})
        self.assertEqual(order, vocab.rank({"general": dict(reversed(freq.items()))}))
        self.assertLess(order.index(200001), order.index(200002))
        hits = vocab.coverage(order, {"fixture": freq})
        self.assertEqual(hits[16384]["fixture"], 1006)
        self.assertNotIn(248044, order)
