"""Compute the timing frontier and check the rational strict comparisons."""

import json
from fractions import Fraction as F
from pathlib import Path

from blackout.timegraph import analyze, links_beaten, solve_clock, uniform


def main():
    results = []
    for k in (2, 3, 4, 8, 16, 32, 64):
        d = analyze(k)
        assert F(d["upper"]) < F(d["witness_fraction"]) <= F(d["next_upper"])
        d["coherence_sweep"] = []
        for tau in (10, 50, 100, 500, 2000):
            score = solve_clock(uniform(k), visibility=0.98, coherence=tau, jitter=0.03)
            d["coherence_sweep"].append(
                dict(time_constant=tau, score=score, beaten=links_beaten(k, F(score)))
            )
        results.append(d)
    print(results[4])
    Path("results/clocks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
