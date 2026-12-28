"""Synthetic round metadata only. No guessed ko3 proposals used for hardware runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.k12 import ko3


def row(pos, value=None):
    return {"input_pos": pos, "171280": 10, "180063": 9, "margin": 1,
            "top": 171280, "top_logit": 10, "hash": pos,
            "stages": [["L0.qkv", 1], ["L0.gated", value or pos]]}


def rounds(special=None, last=180063):
    special = special or {}
    seq = ko3.COMMON + [last, 81, 82]
    out = []
    start, pending = 81, None
    while start <= 155:
        keep, n = special.get(start, (1, 1))
        tokens = seq[start:start+keep]
        batch = tokens + [900+i for i in range(n-keep)]
        trace = dict(start=start, max=96-(start-81), before=row(start-1), pending_in=pending,
                     batch=batch, keep=keep, rows=[row(start+i) for i in range(n)])
        pending = None
        if n > 1:
            pending = seq[start+keep]
            trace.update(path="partial" if n > keep else "full", discarded=n-keep,
                         decisions=[dict(row=i, kind="accept", id=tokens[i+1]) for i in range(keep-1)]
                         + [dict(row=keep-1, kind="correction" if keep < n else "bonus", id=pending)])
        else:
            trace["path"] = "empty-draft-step"
        trace["pending_out"] = pending
        start += keep
        out.append(dict(trace=trace, toks=tokens, consumed=[True]*keep, pos=start, drafted=n-1,
                        accepted=keep-1, state={"L0.state": start}))
    return dict(initial={}, rounds=out)


class Ko3(TestCase):
    def test_fixture(self):
        f = ko3.F
        self.assertEqual((len(ko3.PROMPT), len(ko3.COMMON), ko3.COMMON[-1]), (81, 155, 13))
        for path, token in (("serial_ids", 171280), ("mtp_ids", 180063)):
            self.assertEqual(ko3.PROMPT + f[path][:74], ko3.COMMON)
            self.assertEqual(f[path][74], token)
        self.assertIsNone(f["actual_batch"])

    def test_pending_source_not_discarded_or_next_call(self):
        for special, start, kind in (({152: (1, 4), 153: (2, 4)}, 153, "correction"),
                                     ({152: (3, 3)}, 152, "bonus"), ({154: (2, 3)}, 154, "accept")):
            actual, chosen = ko3.validate(rounds(special), 3)
            t = chosen["trace"]
            self.assertEqual((actual, t["start"]), (180063, start))
            self.assertEqual(t["decisions"][154-start]["kind"], kind)
        self.assertEqual(ko3.validate(rounds(), 3)[1]["trace"]["path"], "empty-draft-step")

    def test_reject_incomplete_history(self):
        for key, value in (("max", 1), ("rows", []), ("pending_out", 171280), ("discarded", 0)):
            run = rounds({153: (2, 4)})
            run["rounds"][-2]["trace"][key] = value
            with self.assertRaises(ValueError):
                ko3.validate(run, 3)

    def test_limit_and_round_state(self):
        history = rounds({153: (2, 4)})
        calls = []
        it = iter(history["rounds"])

        def send(_, op, **kwargs):
            if op == "next_spec":
                calls.append(kwargs["max"])
                return next(it)
            return {"pos": 81 if op == "feed" else 0}

        with TemporaryDirectory() as tmp, patch.object(ko3, "request", send):
            run = ko3.capture(None, 3, Path(tmp), False)
        self.assertEqual(calls[-1], 22)
        self.assertEqual(run, history | {"rounds": [r | {"state": {}} for r in history["rounds"]]})

    def test_compare_and_replay(self):
        history = rounds({153: (2, 4)})
        _, selected = ko3.validate(history, 3)
        selected["trace"]["rows"][1] = row(154, 99)
        selected["state"]["L0.state"] = 42
        events = ko3.boundaries(rounds(last=171280), history)
        self.assertEqual(events[-1]["state_after_commit"], ["L0.state"])
        forced, probes = [], []

        def send(_, op, **kwargs):
            if op == "next":
                p = len(forced)+81
                forced.append(kwargs["force_token"])
                return dict(tok=forced[-1], consumed=True, pos=p+1, step=row(p))
            if op == "begin":
                self.assertEqual(kwargs["stop"], [])
            if op == "mtp_probe":
                probes.append(kwargs)
                return dict(**kwargs, rows=[row(p) for p in range(153, 157)])
            if op == "feed":
                self.assertEqual(kwargs["ids"], ko3.PROMPT)
                return dict(pos=81)
            if op == "restore":
                del forced[72:]
            return dict(ok=True, kv=True, pos=0 if op == "reset" else 153)

        with patch.object(ko3, "request", send):
            report = ko3.replay(None, history, selected, False)
        self.assertEqual(probes, [dict(batch=ko3.COMMON[153:]+[900, 901], pos=153)])
        self.assertEqual(forced, ko3.COMMON[81:]+[900, 901])
        self.assertEqual(report["rows"][1]["history_vs_clean"]["first_different_tap"],
                         ["L0.gated", 99, 154])
        self.assertFalse(report["rows"][2]["committed"])

    def test_head_widths(self):
        def detail(pos):
            r = row(pos)
            r["stages"] += [["head."+k, pos] for k in
                            ("input", "a8.header", "a8.primary", "a8.residual", "pre_lora")]
            return dict(r, head_bits=5, a8=[1, .01, 0], pre_lora={"hash": pos})

        def send(_, op, **kwargs):
            if op == "mtp_probe":
                batch = kwargs["batch"]
                self.assertEqual(batch, [86576, 13, 271, 550, 13][:len(batch)])
                rows = [detail(153+i) for i in range(len(batch))]
                if corrupt and len(batch) == 4:
                    rows[1]["stages"][-2][1] += 1
                return dict(**kwargs, rows=rows)
            return dict(ok=True, kv=True, pos=153)

        for corrupt in (False, True):
            with patch.object(ko3, "begin"), patch.object(ko3, "request", side_effect=send) as req, \
                    patch.object(ko3, "force", lambda _, p, t: detail(p)):
                out = ko3.head_widths(None)
            self.assertEqual(sum(c.args[1] == "restore" for c in req.call_args_list), 4)
            self.assertEqual(len(out["checks"]), 14)
            self.assertEqual(out["passed"], not corrupt)
            if corrupt:
                failed, = [c for c in out["checks"] if not c["ok"]]
                self.assertEqual(failed["first_different_tap"], ["head.a8.residual", 155, 154])
