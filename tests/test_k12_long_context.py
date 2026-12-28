"""Synthetic protocol tests, no checkpoint or archived proposals."""
import unittest
from unittest.mock import patch

from tools.k12 import long_context as lc


def fixture(case, changed=None, partial=False):
    tokens = list(range(1, 66))
    if changed:
        tokens[changed-1] = 271

    def logits(i):
        return {"top": tokens[i], "top_logit": 10., "hash": tokens[i], "171280": 1.,
                "180063": 1., "margin": 0., "input_pos": lc.N+i-1,
                "stages": [["L3.indexer.qk", tokens[i]]]}

    history = dict(initial={}, logits=logits(0), chunks=[], rounds=[])
    pending = None
    for i in range(64):
        pos = lc.N+i
        t = dict(start=pos, before=logits(i), pending_in=pending, max=64-i, keep=1,
                 batch=[tokens[i]], rows=[logits(i+1)], path="step")
        pending = None
        if partial and i in (14, 15):
            pending = tokens[i+1]
            # Earlier discarded rows must not be mistaken for the predictor.
            t["batch"].extend([800, 801])
            t["rows"].extend([logits(i+2), logits(i+3)])
            t.update(path="partial", discarded=2,
                     decisions=[dict(row=0, kind="correction", id=pending)])
        t["pending_out"] = pending
        history["rounds"].append(dict(trace=t, pos=pos+1, state={}, accepted=0,
                                      toks=[tokens[i]], drafted=len(t["batch"])-1, consumed=[True]))
    return dict(identity={}, case=case, history=history)


class LongTest(unittest.TestCase):
    def test_pending_and_discarded(self):
        run = fixture("8k-base", 17, True)
        report = lc.compare(fixture("8k-k0"), run)
        self.assertEqual(report["first_token_difference"], 17)
        source = report["source"][1]
        self.assertEqual((source["start"], source["row"], source["pending_at_return"]), (8207, 0, 271))
        self.assertEqual(report["first_tap_change"]["pos"], 8207)
        run["history"]["rounds"][16]["trace"]["pending_in"] = None
        with self.assertRaises(ValueError):
            lc.validate(run, 17)

    def test_prefill_boundary_and_first_token(self):
        a, b = fixture("8k-k0"), fixture("k0-c2048", 1)
        a["history"]["chunks"] = [dict(pos=1024, state={}), dict(pos=2048, state={"L3.rawK": 2})]
        b["history"]["chunks"] = [dict(pos=2048, state={"L3.rawK": 3})]
        r = lc.compare(a, b)
        self.assertEqual(r["prefill_states"], {2048: ["L3.rawK"]})
        self.assertFalse(r["prefill_logits_equal"])
        self.assertEqual(r["source"][0]["predictor"], 8191)
        self.assertIsNone(r["source"][0]["row"])
        self.assertIsNone(r["first_tap_change"])

    def test_same_tokens_different_state(self):
        a, b = fixture("8k-base"), fixture("8k-final")
        b["history"]["rounds"][30]["state"] = {"L0.state": 99, "draft.k0": 2}
        r = lc.compare(a, b)
        self.assertIsNone(r["first_token_difference"])
        self.assertEqual(r["committed_state_changes"][8223], ["L0.state"])
        b["identity"]["adapter"] = "different"
        with self.assertRaises(ValueError):
            lc.compare(a, b)

    def test_strict_same_ids_are_insufficient(self):
        a, b = fixture("8k-k0"), fixture("k0-c4096")
        with self.assertRaises(ValueError):
            lc.require_equal(lc.compare(a,b))
        for run in (a,b):
            run["history"]["chunks"] = [dict(pos=lc.N, state={"L0.state": 9})]
        lc.require_equal(lc.compare(a,b))
        b["history"]["rounds"][15]["trace"]["rows"][0]["stages"][0][1] = 777
        with self.assertRaises(ValueError):
            lc.require_equal(lc.compare(a,b))

    def test_policy_controls(self):
        cases = [lc.CASES[name] for name in ("8k-base", "k3-ko64-default", "k3-base64-short", "8k-final")]
        self.assertEqual(set(cases), {(3, 1024, o, p) for o in ("base", "ko") for p in ("default", "short")})

    def test_long_replay_forces_recorded_suffix(self):
        run = fixture("8k-base", 17, True)
        tokens, chosen = lc.validate(run, 17)
        forced = []
        def step(_, pos, token):
            forced.append(token)
            return chosen["trace"]["rows"][pos-8207] if pos >= 8207 else {}
        with patch.object(lc.ko3, "begin"), patch.object(lc.ko3, "force", step), \
             patch.object(lc.ko3, "probes", return_value={3: chosen["trace"]["rows"]}):
            report = lc.ko3.replay(None, run["history"], chosen, False,
                                   prompt=[0]*8192, common=[0]*8192+tokens, settings=lc.SETTINGS)
        self.assertEqual(forced, tokens[:16]+[800,801])
        self.assertTrue(report["rows"][0]["clean_vs_step"]["logits_equal_hash"])
        self.assertFalse(report["rows"][1]["committed"])
