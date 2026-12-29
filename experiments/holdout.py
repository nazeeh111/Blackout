"""A separate fresh test of recovered programs. Allocate alpha over all 64 possible tests."""

import json
from pathlib import Path
from random import Random

from blackout.contrarian import design
from blackout.game import edge_list
from blackout.holdout import test_policy
from blackout.identify import identify
from blackout.pulses import evidence


def independent_questions(m, seed, n):
    rng = Random(seed)
    edges = edge_list(m)
    counts = [[0] * 9 for _ in range(9)]
    for i, j, w in rng.choices(edges, weights=[abs(w) for _, _, w in edges], k=n):
        counts[i][j] += 1 if w > 0 else -1
    return counts


def main():
    rows = []
    n = 25000
    for dense in (False, True):
        for i in range(32):
            m, _ = design(350 + i, scale=6 if dense else 1, fill=int(dense))
            training = evidence(m, Random(1000 + i), 64)
            result = identify(training)
            row = {"seed": 350 + i, "dense": dense, "fit": result["status"], "training": training}
            if result["status"] == "unique":
                k = 872000 + 1000 * int(dense) + i
                test = independent_questions(m, k, n)
                proof = test_policy(
                    result["first_fit"], test, total=n, alpha=0.05 / 64, visibility=".97", price=".002"
                )
                inconsistent = sum(
                    abs(w)
                    for a, r in enumerate(test)
                    for b, w in enumerate(r)
                    if w * result["recovered_signs"][a][b] <= 0
                )
                row.update(
                    holdout_seed=k,
                    counts=test,
                    certificate=proof,
                    contradicting_trials=inconsistent,
                    program=result["first_fit"],
                )
            rows.append(row)
        cases = [r for r in rows if r["dense"] == dense and "certificate" in r]
        print(
            "dense",
            dense,
            "conditional fits",
            len(cases),
            "signalled contradictions",
            sum(r["contradicting_trials"] > 0 for r in cases),
            "positive gaps",
            sum(r["certificate"]["lower"] > 0 for r in cases),
            "min lower",
            min(r["certificate"]["lower"] for r in cases),
            flush=True,
        )
    Path("results/holdout.json").write_text(json.dumps(rows, indent=2) + "\n")
    for k, source in [("training", "training"), ("program", "program"), ("holdout", "counts")]:
        a = next(r for r in rows if "certificate" in r and not r["dense"])
        Path("examples/" + k + ".json").write_text(json.dumps(a[source], indent=2) + "\n")


if __name__ == "__main__":
    main()
