"""Fail closed on incomplete or divergent fixed ko2 SQ5 --verify-detail output."""
import argparse
import math
from pathlib import Path
import re

from .verify import widths_ok

EXPECTED = (148726, 148726, 22535, 174209, 75654)
SUMMARY = re.compile(
    r"^verify-detail (verify-vs-step|replay-control|future-token-control|head-pre-lora) "
    r"T=(\d+) row=(\d+) pos=(\d+) max_abs=(\S+) id=\d+ KL\(candidate\|\|reference\)=(\S+) "
    r"argmax=(\d+)/(\d+)$", re.M)


def check(report, diagnostics):
    required = {(kind, t, r) for t in range(2, 6) for r in range(t)
                for kind in ("verify-vs-step", "replay-control", "head-pre-lora")}
    required.update(("future-token-control", t, 0) for t in range(2, 6))
    for kind, t, r, pos, peak, kl, a, b in SUMMARY.findall(report):
        t, r = int(t), int(r)
        key = kind, t, r
        if key not in required or int(pos) != 90 + r:
            raise ValueError(f"unexpected or duplicate {key} pos={pos}")
        required.remove(key)
        if not all(map(math.isfinite, (float(peak), float(kl)))) or a != b:
            raise ValueError(f"{key} pos={pos} max_abs={peak} KL(step||batch for verify)={kl} ids={a}/{b}")
        if kind == "verify-vs-step" and int(b) != EXPECTED[r]:
            raise ValueError(f"wrong sequential control at {pos}: {b}")
        if kind in ("replay-control", "future-token-control") and (float(peak) or float(kl)):
            raise ValueError(f"unstable control {key}")
    if required:
        raise ValueError(f"missing {sorted(required)[0]}")
    if not widths_ok(report, diagnostics):
        raise ValueError("width, per-token or partial rollback failure")
    if "verify-route " in report:
        raise ValueError("routed expert mismatch")
    for row in range(5):
        for name in ("L0-gdn-qkv", "L0-gdn-z", "L0-gdn-ab", "L0-gdn-conv", "L0-gdn-gated",
                     "L0-shared-gate-up", "L0-shared-down", "QSA-q", "QSA-gated", "head-hc-mixed"):
            if not re.search(rf"^verify-stage T=5 {name} .* row={row} pos={90+row} ", report, re.M):
                raise ValueError(f"missing {name} row={row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stdout", type=Path)
    parser.add_argument("stderr", type=Path)
    args = parser.parse_args()
    try:
        check(args.stdout.read_text(), args.stderr.read_text())
    except ValueError as error:
        raise SystemExit(str(error))
    print("ko2 controls, routes, argmax and rollback OK. Review numerical deltas separately.")
