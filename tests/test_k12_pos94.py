import unittest

from tools.k12.pos94 import check, EXPECTED


class Pos94(unittest.TestCase):
    def test_fixed_tail(self):
        out, err = [], []
        for t in range(2, 6):
            out.append(f"check-verify T={t} (pos=90): verify=1 ms maxKL=0 argmax=OK | "
                       f"rollback(keep={t//2})=1 ms nextKL=0 argmax=OK")
            err.append(f"T={t} per-tok KL:" + "".join(
                f" [{j}]=0({token}/{token})" for j, token in enumerate(EXPECTED[:t])))
            for j, token in enumerate(EXPECTED[:t]):
                for kind in ("verify-vs-step", "head-pre-lora", "replay-control", "future-token-control"):
                    if j and kind == "future-token-control":
                        continue
                    out.append(f"verify-detail {kind} T={t} row={j} pos={90+j} max_abs=0 id=0 "
                               f"KL(candidate||reference)=0 argmax={token}/{token}")
                for name in ("L0-gdn-qkv", "L0-gdn-z", "L0-gdn-ab", "L0-gdn-conv", "L0-gdn-gated",
                             "L0-shared-gate-up", "L0-shared-down", "QSA-q", "QSA-gated", "head-hc-mixed"):
                    out.append(f"verify-stage T={t} {name} index=0 row={j} pos={90+j} batch=0 step=0")
        report, diagnostics = "\n".join(out), "\n".join(err)
        check(report, diagnostics)
        for bad in ("60/75654", "97335/75654", "60/60"):
            with self.assertRaises(ValueError):
                check(report.replace("75654/75654", bad), diagnostics)
        for bad in ("", report.replace("pos=94", "pos=93"), report.replace("max_abs=0", "max_abs=nan"),
                    report.replace("OK |", "DIFF |"), report.replace("replay-control", "missing"),
                    report.replace("QSA-q", "missing"), report + "\nverify-route T=5 row=4"):
            with self.assertRaises(ValueError):
                check(bad, diagnostics)
