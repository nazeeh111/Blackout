"""Ablations on adaptive timing. Includes timing reversal and unseen label tests."""

from __future__ import annotations

import json
from fractions import Fraction as F
from math import pi
from pathlib import Path
from statistics import mean

from blackout.contrarian import (
    design,
    expected,
    fit_counts,
    learn_from_log,
    stop_probabilities,
    theoretical,
)
from blackout.game import classical, edge_list, mass
from blackout.pulses import Rule, exact_score, fixed_ns, fresh_ns


def benchmark():
    pilot = json.loads(Path("results/pulses.json").read_text())
    m = pilot["matrix"]
    # Independent review baseline. Use only Z, X, and their two bisectors.
    hand = []
    for a, b in [(0.0, pi / 2), (pi / 4, -pi / 4)]:
        hand.append(
            [
                Rule(False, 1, (1, 1), (a, 0, 0)),
                Rule(False, 1, (1, 1), (b, 0, 0)),
                Rule(True, 1, (1, 1), (0, a, b)),
            ]
        )

    def predictable(i):
        return (i % 3 == 0) == (i // 3 != 2)

    hits = [
        sum(abs(w) for i, j, w in edge_list(m) if cond(i, j)) / mass(m)
        for cond in [
            lambda i, j: predictable(i),
            lambda i, j: predictable(j),
            lambda i, j: predictable(i) and predictable(j),
        ]
    ]
    return {
        "trained": pilot["seeds"][0]["score"],
        "hand": float(exact_score(m, hand)),
        "clock_predictability": hits,
    }


def case(seed, hard=2, easy=3, scale=1, fill=0):
    m, key = design(seed, hard, easy, scale, fill)
    schedule = [[int(v < F(1, 2)) for v in stop_probabilities(m, s)] for s in range(2)]
    model = learn_from_log(m)
    if not all(v != w for a, b in zip(key, schedule) for v, w in zip(a, b)):
        raise ValueError("timing shortcut")
    W = mass(m)
    return dict(
        seed=seed,
        hard=hard,
        easy=easy,
        scale=scale,
        fill=fill,
        matrix=m,
        expected_times=key,
        frequency_times=schedule,
        now_probabilities=[[float(x) for x in stop_probabilities(m, s)] for s in range(2)],
        classical=float(classical(m).rate),
        fixed_ns={k: v / W for k, v in fixed_ns(m).items()},
        fresh_ns=fresh_ns(m) / W,
        learned=model,
        score=float(expected(m, model["policy"])),
        noisy=float(expected(m, model["policy"], F(97, 100))),
        infinite_data_measure_majority=float(expected(m, fit_counts(m, times=schedule)["policy"])),
    )


def main():
    prior = benchmark()
    print("original pilot", prior, flush=True)
    ideal = case(89)
    dense = case(89, scale=6, fill=1)
    print("theory", theoretical(), flush=True)
    for item in (ideal, dense):
        print(
            "contrast",
            item["fill"],
            item["classical"],
            item["score"],
            item["noisy"],
            item["fixed_ns"],
            item["fresh_ns"],
            item["learned"]["times"],
            flush=True,
        )
    rows = []
    for s in range(350, 382):
        m, key = design(s)
        row = {"seed": s, "frozen": float(expected(m, ideal["learned"]["policy"])), "adapted": {}}
        for n in (64, 256, 1024, 4096):
            model = learn_from_log(m, n, 71)
            row["adapted"][str(n)] = {
                "right_times": model["times"] == key,
                "score": float(expected(m, model["policy"])),
            }
        rows.append(row)
    print("frozen", mean(r["frozen"] for r in rows), flush=True)
    for n in rows[0]["adapted"]:
        scores = [r["adapted"][n] for r in rows]
        print(
            n,
            mean(d["score"] for d in scores),
            sum(d["right_times"] for d in scores),
            sum(d["score"] > theoretical()["fixed_ns_upper"] for d in scores),
            flush=True,
        )
    result = {"prior": prior, "ideal": ideal, "dense": dense, "theory": theoretical(), "heldout": rows}
    Path("results/contrarian.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
