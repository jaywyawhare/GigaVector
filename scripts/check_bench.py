#!/usr/bin/env python3
"""Compare a bench_regress run against the committed baseline.

Recall is deterministic up to graph-build races, so a drop beyond
--recall-tol fails. QPS depends on the machine: it fails only when
--qps-tol is given (same-machine runs), otherwise it is reported.

    python3 scripts/check_bench.py RESULT.json [--baseline FILE] [--qps-tol 0.3]
    python3 scripts/check_bench.py RESULT.json --update   # rewrite the baseline

Exit status: 0 within tolerance, 1 regression or missing index.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "benchmarks" / "baseline.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--recall-tol", type=float, default=0.02)
    ap.add_argument("--qps-tol", type=float, default=None,
                    help="fail when QPS drops by more than this fraction")
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()

    cur = json.loads(args.result.read_text())
    if args.update:
        args.baseline.write_text(json.dumps(cur, indent=2) + "\n")
        print(f"baseline written to {args.baseline}")
        return 0
    base = json.loads(args.baseline.read_text())
    if cur["workload"] != base["workload"]:
        print(f"workload changed: {cur['workload']} vs baseline {base['workload']}; rerun with --update")
        return 1

    rows, errs = [], []
    for name, b in base["indexes"].items():
        c = cur["indexes"].get(name)
        if c is None or c["recall"] < 0:
            errs.append(f"{name}: missing or failed in this run")
            continue
        dr = c["recall"] - b["recall"]
        qr = c["qps"] / b["qps"] - 1.0 if b["qps"] else 0.0
        if dr < -args.recall_tol:
            errs.append(f"{name}: recall {c['recall']:.4f} < baseline {b['recall']:.4f}")
        if args.qps_tol is not None and qr < -args.qps_tol:
            errs.append(f"{name}: qps {c['qps']:.0f} < baseline {b['qps']:.0f} by {-qr:.0%}")
        rows.append(f"| {name} | {c['recall']:.4f} | {dr:+.4f} | {c['qps']:.0f} | {qr:+.0%} |")

    table = "\n".join(["| index | recall@k | vs base | qps | vs base |",
                       "|---|---|---|---|---|", *rows])
    print(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("### bench_regress\n\n" + table + "\n")
    for e in errs:
        print(e)
    if errs:
        print(f"\n[FAIL] {len(errs)} benchmark regression(s).")
        return 1
    print("\n[ok] within tolerance of the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
