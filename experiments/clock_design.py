"""Discover joint deadlines without changing either local clock histogram."""

from __future__ import annotations

import json
from fractions import Fraction as F
from pathlib import Path
from random import Random

from blackout.clock_design import design, stars


def main():
    # Each of these two-party schedules has a known adverse stress. Slots
    # arranged on staggered clocks can be masked by setting a cell to null.
    radio = dict(
        rows=[5, 2, 1, 2, 2],
        columns=[2, 1, 2, 2, 5],
        bonus=[
            [None, None, "19/20", "9/10", "4/5"],
            [None, None, None, "4/5", "3/4"],
            ["19/20", None, None, None, "7/10"],
            ["9/10", "4/5", None, None, None],
            ["4/5", "3/4", "7/10", None, None],
        ],
    )
    cases = [stars(4), stars(7, "49/50"), stars(7, "9/10"), stars(4, "1", "4/5")]
    sample = stars(4)["optimal"]["spec"]
    Path("examples/clocks.json").write_text(json.dumps(sample, indent=2) + "\n")
    Path("examples/corridor.json").write_text(json.dumps(radio, indent=2) + "\n")
    rng = Random(8101)
    tests = []
    for t in range(24):
        rows = 2 + t % 4
        cols = 3 + t % 3
        witness = [[rng.randint(0, 5) for _ in range(cols)] for _ in range(rows)]
        for i in range(max(rows, cols)):
            witness[i % rows][i % cols] += 1
        trials = [
            [None if e == 0 else str(F(rng.randint(-50, 100), 100)) for e in row] for row in witness
        ]
        tests.append(
            design(
                {
                    "rows": list(map(sum, witness)),
                    "columns": list(map(sum, zip(*witness))),
                    "bonus": trials,
                }
            )
        )
    out = dict(clocks=cases, restricted=design(radio), other=tests, seed=8101)
    for x in cases:
        print(
            x["leaves"],
            x["retention"],
            x["visibility"],
            x["crossed"]["margin_units"],
            x["optimal"]["guaranteed_pp"],
            flush=True,
        )
    print("restricted", out["restricted"]["margin_units"], len(tests), "held-out solver checks")
    Path("results/clock-designs.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
