"""Certify necessary and sufficient entangling budgets without a processor."""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

from blackout import Lab
from blackout._io import write

CAPS = (6000, 6164, 10_000, 20_000, 50_000, 100_000, 124_109)


def scan():
    lab = Lab.empty(2, source="gate-curve", anytime=True, budget=200000, batch=200000)
    q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5}, anchors=())
    plan = lab.joint(q, gain=0.01, disagreement=0.05, matched=True)
    grid = []
    for n in CAPS:
        bracket = plan.gate_budget(copies=n).refine(10)
        checked = lab.verify(bracket)
        print(n, checked["minimum_gates_lower"], checked["sufficient_gates"], flush=True)
        doc = bracket.dump()
        del doc["design"]
        grid.append(doc)
    return dict(format="blackout.gate-curve/1", design=plan.dump(), grid=grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if any(p and p.exists() for p in (args.out, args.profile)):
        parser.error("Use new paths")
    start = time.process_time()
    write(args.out, scan())
    if args.profile:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(
            args.profile,
            dict(
                cpu_seconds=time.process_time() - start,
                peak_bytes=peak * (1 if sys.platform == "darwin" else 1024),
            ),
        )


if __name__ == "__main__":
    main()
